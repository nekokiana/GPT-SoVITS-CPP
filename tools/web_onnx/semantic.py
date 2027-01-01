"""Stock s1v3. One shared decoder graph for both prompt prefill and cached generation."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .bundle import Bundle, eager_imports


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.heads = model.num_head
        self.width = model.model_dim
        self.dim = self.width // self.heads
        self.layers = model.h.layers
        self.predict = model.ar_predict_layer
        # Combine the two vocabularies, folding the text-only projection bias into the table.
        text = model.ar_text_embedding.weight + model.bert_proj.bias
        self.register_buffer("tokens", torch.cat((text, model.ar_audio_embedding.weight)).detach())
        self.register_buffer("projection", model.bert_proj.weight.detach())
        self.register_buffer("positions", torch.cat([
            (pos.pe[0] * pos.alpha).detach() for pos in [model.ar_text_position, model.ar_audio_position]
        ]))

    def forward(self, ids, positions, bert, mask, past):
        x = F.embedding(ids, self.tokens) + F.linear(bert, self.projection) + F.embedding(positions, self.positions)
        present = []
        for i, layer in enumerate(self.layers):
            attention = layer.self_attn
            qkv = F.linear(x, attention.in_proj_weight, attention.in_proj_bias)
            q, k, v = qkv.reshape(-1, 3, self.heads, self.dim).permute(1, 2, 0, 3).unbind(0)
            # [layer, key/value, head, time, dim]. No CPU copy between WebGPU steps.
            kv = torch.cat([past[i], torch.stack((k, v))], dim=2)
            present.append(kv)
            attn = torch.softmax((q @ kv[0].transpose(-1, -2)) * (self.dim**-0.5) + mask, dim=-1)
            value = (attn @ kv[1]).transpose(0, 1).reshape(-1, self.width)
            x = layer.norm1(x + attention.out_proj(value))
            x = layer.norm2(x + layer.linear2(F.relu(layer.linear1(x))))
        return self.predict(x[-1:]), torch.stack(present)


def load_gpt(path: Path, stock=None):
    with eager_imports():
        from AR.models.t2s_model import Text2SemanticDecoder

    from .checkpoint import read_checkpoint

    state = read_checkpoint(path, "gpt", stock)
    model = Text2SemanticDecoder(state["config"])
    model.load_state_dict({k.removeprefix("model."): v for k, v in state["weight"].items()})
    return model.eval()


def export_gpt(bundle: Bundle, path: Path, stock=None):
    model = load_gpt(path, stock)
    decoder = Decoder(model)
    size = model.phoneme_vocab_size
    limit = model.ar_text_position.pe.shape[1]
    if (model.EOS, size, limit, model.num_head, model.num_layers, decoder.dim) != (1024, 732, 4000, 16, 24, 32):
        raise ValueError("GPT architecture is incompatible with v2ProPlus/v5turbo")
    bundle.meta.update({
        "eos": model.EOS, "textVocabulary": size, "positionOffset": limit,
        "heads": model.num_head, "layers": model.num_layers, "headSize": decoder.dim,
        "maxSteps": 1500,
    })

    def sample(text, prompt, past):
        n = text + prompt
        ids = torch.cat([torch.randint(size, (text,)), size + torch.randint(model.EOS, (prompt,))])
        pos = torch.cat([torch.arange(text), torch.arange(prompt) + limit])
        bert = torch.randn(n, 1024)
        bert[text:] = 0
        mask = torch.full((n, past + n), -1e4)
        mask[:, 1:past + text] = 0
        mask[text:, past + text:] = torch.triu(mask[text:, past + text:], diagonal=1)
        cache = torch.zeros(model.num_layers, 2, model.num_head, past, decoder.dim)
        return ids.int(), pos.int(), bert, mask, cache

    bundle.graph(
        "gpt", decoder, ["ids", "positions", "bert", "mask", "past"], ["logits", "present"],
        {"ids": {0: "n"}, "positions": {0: "n"}, "bert": {0: "n"},
         "mask": {0: "n", 1: "total"}, "past": {3: "past_length"}, "present": {3: "total"}},
        sample(12, 15, 1), sample(0, 1, 34),
    )


class BertPart(nn.Module):
    """Only the first 22 BERT layers are used by hidden_states[-3]."""

    def __init__(self, model, start, end):
        super().__init__()
        self.embedding = model.embeddings if start == 0 else None
        self.layers = model.encoder.layer[start:end]

    def forward(self, x):
        if self.embedding is not None:
            x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)[0]
        return x


def export_bert(bundle: Bundle, path: Path):
    from transformers import BertModel

    model = BertModel.from_pretrained(path, local_files_only=True, attn_implementation="eager", add_pooling_layer=False)
    count = model.config.num_hidden_layers - 2
    bundle.meta["bert"] = []
    # Keep individual downloads and peak ORT Web allocations small.
    for i, start in enumerate(range(0, count, 6)):
        part = BertPart(model, start, min(start + 6, count))
        key = f"bert-{i}"
        args = (torch.randint(200, (1, 12), dtype=torch.int32),) if i == 0 else (torch.randn(1, 12, 1024),)
        other = (torch.randint(200, (1, 23), dtype=torch.int32),) if i == 0 else (torch.randn(1, 23, 1024),)
        bundle.graph(key, part, ["x"], ["hidden"], {"x": {1: "tokens"}, "hidden": {1: "tokens"}}, args, other)
        bundle.meta["bert"].append(key)


class Hubert(nn.Module):
    def __init__(self, path: Path):
        super().__init__()
        from transformers import HubertModel

        self.hubert = HubertModel.from_pretrained(path, local_files_only=True, attn_implementation="eager")

    def forward(self, pcm):
        return self.hubert(pcm).last_hidden_state.transpose(1, 2)


def export_hubert(bundle: Bundle, path: Path):
    bundle.graph(
        "hubert", Hubert(path), ["pcm"], ["ssl"],
        {"pcm": {1: "samples"}, "ssl": {2: "frames"}},
        (torch.randn(1, 16000) * 0.05,), (torch.randn(1, 65760) * 0.05,),
    )
