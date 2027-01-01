"""Single-item SoVITS graphs with variable text, semantic and waveform lengths."""

import gc
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .bundle import Bundle, eager_imports
from .checkpoint import read_checkpoint


def load_sovits(base: Path, version: str, checkpoint=None):
    with eager_imports():
        from module.models import SynthesizerTrn, SynthesizerTrnV3

    pro = version == "v2ProPlus"
    stock = base / ("v2Pro/s2Gv2ProPlus.pth" if pro else "gsv-v5-pretrained/s2Gv5turbo.pth")
    state = read_checkpoint(checkpoint or stock, version, stock)
    cfg = state["config"]
    data = cfg["data"]
    model = (SynthesizerTrn if pro else SynthesizerTrnV3)(
        data["filter_length"] // 2 + 1, cfg["train"]["segment_size"] // data["hop_length"],
        n_speakers=data["n_speakers"], **{**cfg["model"], "version": version},
    )
    if state["lora_rank"]:
        if pro:
            raise ValueError("LoRA is only supported for v5turbo")
        from peft import LoraConfig, get_peft_model

        model.load_state_dict(read_checkpoint(stock, version)["weight"])
        rank = int(state["lora_rank"])
        config = LoraConfig(target_modules=["to_k", "to_q", "to_v", "to_out.0"], r=rank, lora_alpha=rank)
        model.cfm = get_peft_model(model.cfm, config)
        result = model.load_state_dict(state["weight"], strict=False)
        if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
            raise ValueError(f"Incompatible LoRA weights: {result}")
        model.cfm = model.cfm.merge_and_unload()
    else:
        result = model.load_state_dict(state["weight"], strict=False)
        if result.unexpected_keys or any(not key.startswith("enc_q.") for key in result.missing_keys):
            raise ValueError(f"Incompatible SoVITS checkpoint: {result}")
    model.eval()
    for module in model.modules():
        if hasattr(module, "weight_g"):
            nn.utils.remove_weight_norm(module)
    return model


def load_vocoder(base: Path):
    with eager_imports():
        from module.models import Generator

    model = Generator(
        initial_channel=100, resblock="1", resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5]] * 3, upsample_rates=[10, 6, 2, 2, 2],
        upsample_initial_channel=512, upsample_kernel_sizes=[20, 12, 4, 4, 4], gin_channels=0, is_bias=True,
    )
    model.remove_weight_norm()
    model.load_state_dict(torch.load(base / "gsv-v5-pretrained/vocoder.pth", map_location="cpu", weights_only=True))
    return model.eval()


class Prompt(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.proj = model.ssl_proj
        self.register_buffer("table", model.quantizer.vq.layers[0].codebook)

    def forward(self, ssl):
        x = self.proj(ssl).transpose(1, 2)
        # The squared norm of x is constant across each codebook search.
        scores = 2 * (x @ self.table.t()) - self.table.square().sum(1)
        return scores.argmax(dim=-1).int()


class Speaker(nn.Module):
    def __init__(self, base):
        super().__init__()
        from ERes2NetV2 import ERes2NetV2

        self.network = ERes2NetV2(baseWidth=24, scale=4, expansion=4)
        self.network.load_state_dict(torch.load(
            base / "sv/pretrained_eres2netv2w24s4ep4.ckpt", map_location="cpu", weights_only=True
        ))

    def forward(self, fbank):
        return self.network.forward3(fbank)


class Reference(nn.Module):
    def __init__(self, model, pro):
        super().__init__()
        self.style = model.ref_enc
        if pro:
            self.sv = model.sv_emb
            self.prelu = model.prelu

    def forward(self, spec, speaker=None):
        ge = self.style(spec)
        if speaker is not None:
            ge = self.prelu(ge + self.sv(speaker).unsqueeze(-1))
        return ge


def _relative_embeddings(self, table, length):
    # Equivalent to padding/cropping the 9 relative bins, even for fewer than 5 phones.
    w = self.window_size
    indices = (torch.arange(2 * length - 1) - length + w + 2).clamp(0, 2 * w + 2)
    return F.pad(table, (0, 0, 1, 1)).index_select(1, indices)


class Encoder(nn.Module):
    def __init__(self, model, pro):
        super().__init__()
        self.register_buffer("table", model.quantizer.vq.layers[0].codebook)
        self.enc = model.enc_p
        self.project = model.ge_to512 if pro else nn.Identity()
        # The original Python max() in relative attention freezes the branch when traced.
        for layer in self.enc.modules():
            if getattr(layer, "window_size", None) is not None and hasattr(layer, "_get_relative_embeddings"):
                layer._get_relative_embeddings = MethodType(_relative_embeddings, layer)

    def forward(self, codes, phones, ge):
        ge = self.project(ge.transpose(1, 2)).transpose(1, 2)
        y = F.embedding(codes, self.table).transpose(1, 2).repeat_interleave(2, dim=2)
        y_mask = torch.ones_like(y[:, :1])
        y = self.enc.encoder_ssl(self.enc.ssl_proj(y), y_mask)
        text = self.enc.text_embedding(phones).transpose(1, 2)
        text_mask = torch.ones_like(text[:, :1])
        text = self.enc.encoder_text(text, text_mask)
        y = self.enc.mrte(y, y_mask, text, text_mask, ge)
        # Return before speed interpolation so the browser can change speed without retracing.
        return self.enc.encoder2(y, y_mask)


class ProDecoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.proj = model.enc_p.proj
        self.flow = model.flow
        self.dec = model.dec

    def forward(self, encoded, ge, noise):
        mean, logs = self.proj(encoded).split(192, dim=1)
        latent = mean + noise * torch.exp(logs) * 0.5
        z = self.flow(latent, torch.ones_like(latent[:, :1]), g=ge, reverse=True)
        return self.dec(z, g=ge)


class Bridge(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.bridge = model.bridge
        self.wns = model.wns1

    def forward(self, encoded, ge, mask):
        x = self.bridge(encoded).repeat_interleave(2, dim=2)
        x = self.wns.pre(x) * mask
        x = self.wns.enc(x, mask, g=ge)
        return self.wns.proj(x) * mask


def export_speaker(bundle, base):
    import kaldi

    bank = kaldi.get_mel_banks(80, 512, 16000.0, 20.0, 0.0, 100.0, -500.0, 1.0, "cpu", torch.float32)
    bundle.data("filters", "kaldi.f32", bank.numpy().astype("<f4").tobytes())
    bundle.graph(
        "speaker", Speaker(base), ["fbank"], ["speaker_vector"], {"fbank": {1: "frames"}},
        (torch.randn(1, 80, 80) - 10,), (torch.randn(1, 321, 80) - 10,),
    )


def export_encoder(bundle, model, pro):
    bundle.graph(
        "prompt", Prompt(model), ["ssl"], ["codes"], {"ssl": {2: "frames"}, "codes": {1: "tokens"}},
        (torch.randn(1, 768, 97),), (torch.randn(1, 768, 242),),
    )
    channels = 1024 if pro else 512
    ge = torch.randn(1, channels, 1) * 0.1
    speaker = (torch.randn(1, 20480) * 0.1,) if pro else ()
    bundle.graph(
        "reference", Reference(model, pro), ["spec", "speaker"] if pro else ["spec"], ["ge"],
        {"spec": {2: "frames"}}, (torch.rand(1, 704, 72), *speaker), (torch.rand(1, 704, 217), *speaker),
    )
    bundle.graph(
        "encoder", Encoder(model, pro), ["codes", "phones", "ge"], ["encoded"],
        {"codes": {1: "tokens"}, "phones": {1: "phones_length"}, "encoded": {2: "features"}},
        (torch.randint(1024, (1, 20), dtype=torch.int32), torch.arange(12, dtype=torch.int32)[None], ge),
        (torch.randint(1024, (1, 63), dtype=torch.int32), torch.arange(4, dtype=torch.int32)[None], ge),
    )
    if pro:
        bundle.graph(
            "decoder", ProDecoder(model), ["encoded", "ge", "noise"], ["audio"],
            {"encoded": {2: "frames"}, "noise": {2: "frames"}, "audio": {2: "samples"}},
            (torch.randn(1, 192, 14) * 0.1, ge, torch.randn(1, 192, 14)),
            (torch.randn(1, 192, 47) * 0.1, ge, torch.randn(1, 192, 47)),
        )
    else:
        bundle.graph(
            "bridge", Bridge(model), ["encoded", "ge", "mask"], ["features"],
            {"encoded": {2: "frames"}, "mask": {2: "mel_frames"}, "features": {2: "mel_frames"}},
            (torch.randn(1, 192, 19), ge, torch.ones(1, 1, 38)),
            (torch.randn(1, 192, 77), ge, torch.ones(1, 1, 154)),
        )


def export_acoustic(bundle: Bundle, version: str, base: Path, only, checkpoint=None):
    pro = version == "v2ProPlus"
    bundle.meta["sampleRate"] = 32000 if pro else 48000
    if not only or "acoustic" in only or ("dit" in only and not pro):
        model = load_sovits(base, version, checkpoint)
        if not only or "acoustic" in only:
            if pro:
                export_speaker(bundle, base)
            export_encoder(bundle, model, pro)
        if not pro and (not only or "dit" in only):
            from .diffusion import export_dit

            export_dit(bundle, model.cfm.estimator)
        del model
        gc.collect()
    if not pro and (not only or "vocoder" in only):
        from librosa.filters import mel

        bank = mel(sr=32000, n_fft=1280, n_mels=100, fmin=0, fmax=None)
        bundle.data("filters", "mel.f32", bank.astype("<f4").tobytes())
        bundle.graph("vocoder", load_vocoder(base), ["mel"], ["audio"],
                     {"mel": {2: "frames"}, "audio": {2: "samples"}},
                     (torch.randn(1, 100, 15) - 4,), (torch.randn(1, 100, 86) - 4,))
