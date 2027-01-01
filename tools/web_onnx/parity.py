"""Compare composed ONNX inference with the original model entry points.

This differs from check.py, which checks exported graphs one by one. No custom
PyTorch forward from the exporter is called for these reference predictions.
"""

import argparse
import gc
import json
from pathlib import Path

import onnxruntime as ort
import torch
from torch.nn import functional as F

from .acoustic import load_sovits, load_vocoder
from .export import ROOT, SOURCE, TARGETS
from .semantic import load_gpt


def compare(name, actual, expected, tolerance=1e-3):
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: {actual.shape} != {expected.shape}")
    error = (expected - actual).double().norm() / expected.double().norm().clamp(min=1e-8)
    print(f"{name:36s} relative L2 {error:.3g}", flush=True)
    if not error <= tolerance:
        raise AssertionError(f"{name}: {error} > {tolerance}")


class Graphs:
    def __init__(self, directory):
        self.directory = directory
        self.manifest = json.loads((directory / "manifest.json").read_text("utf8"))
        self.sessions = {}

    def run(self, name, **inputs):
        if name not in self.sessions:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            path = self.directory / self.manifest["files"][name]["file"]
            self.sessions[name] = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        session = self.sessions[name]
        outputs = session.run(None, {key: value.contiguous().numpy() for key, value in inputs.items()})
        return tuple(torch.from_numpy(array) for array in outputs)

    def one(self, name, **inputs):
        output, = self.run(name, **inputs)
        return output


def decode_greedy(graphs, phones, bert, prompt, length):
    """Exercise the dynamic prefill mask and subsequent, nonempty KV cache."""
    prefix, text = len(prompt), len(phones)
    n = prefix + text
    m = graphs.manifest
    ids = torch.cat((phones, prompt + m["textVocabulary"])).int()
    positions = torch.cat((torch.arange(text), torch.arange(prefix) + m["positionOffset"])).int()
    features = F.pad(bert, (0, 0, 0, prefix))
    past = torch.zeros(m["layers"], 2, m["heads"], 1, m["headSize"])
    mask = torch.zeros(n, n + 1)
    mask[:, 0] = -1e4
    mask[:, text + 1:] = torch.triu(torch.full((n, prefix), -1e4), diagonal=1 - text)
    previous = prompt.tolist()
    result = []
    for i in range(length):
        logits, past = graphs.run("gpt", ids=ids, positions=positions, bert=features, mask=mask, past=past)
        scores = logits[0, :m["eos"]] if i < 11 else logits[0]
        repeated = scores[previous]
        scores[previous] = torch.where(repeated < 0, repeated * 1.35, repeated / 1.35)
        token = int(scores.argmax())
        if token == m["eos"]:
            break
        previous.append(token)
        result.append(token)
        ids = torch.tensor([token + m["textVocabulary"]], dtype=torch.int32)
        positions = torch.tensor([m["positionOffset"] + prefix + i], dtype=torch.int32)
        features = torch.zeros(1, 1024)
        mask = torch.zeros(1, past.shape[3] + 1)
        mask[0, 0] = -1e4
    return result


def check_gpt(graphs, base):
    from transformers import BertModel

    bert = BertModel.from_pretrained(base / "chinese-roberta-wwm-ext-large", local_files_only=True,
                                     add_pooling_layer=False, attn_implementation="eager").eval()
    tokens = torch.randint(10000, (1, 17))
    reference = bert(tokens, output_hidden_states=True).hidden_states[-3]
    del bert
    hidden = tokens.int()
    for key in graphs.manifest["bert"]:
        hidden = graphs.one(key, x=hidden)
        graphs.sessions.clear()
    compare("BERT hidden_states[-3]", hidden, reference)
    model = load_gpt(base / "s1v3.ckpt")
    for n in [0, 42]:
        phones = torch.randint(300, (17,))
        prompt = torch.randint(model.EOS, (n,))
        y, _ = model.infer_panel(phones[None], torch.tensor([len(phones)]), prompt[None] if n else None,
                                 reference.transpose(1, 2), top_k=1, top_p=1., early_stop_num=18)
        expected = y[0, n:].tolist()
        actual = decode_greedy(graphs, phones, reference[0], prompt, 19)
        if expected != actual or len(actual) < 11:
            raise AssertionError(f"GPT prompt={n}: {expected} != {actual}")
        print(f"GPT prompt={n}, {len(actual)} greedy tokens identical", flush=True)



def encoded(graphs, codes, phones, ge, speed):
    y = graphs.one("encoder", codes=codes[:, 0].int(), phones=phones.int(), ge=ge)
    if speed != 1:
        y = F.interpolate(y, size=int(y.size(2) / speed) + 1, mode="linear", align_corners=False)
    return y


def check_pro(graphs, model, codes):
    references = [torch.rand(1, 1025, 141), torch.rand(1, 1025, 198)]
    speakers = [torch.randn(1, 20480) * .1 for _ in references]
    styles = [graphs.one("reference", spec=x[:, :704], speaker=s) for x, s in zip(references, speakers)]
    ge = torch.stack(styles).mean(0)
    for n, speed in [(3, 1), (23, 1.25), (45, .65)]:
        phones = torch.randint(300, (1, n))
        torch.manual_seed(888)
        expected = model.decode(codes, phones, references, sv_emb=speakers, speed=speed)
        y = encoded(graphs, codes, phones, ge, speed)
        torch.manual_seed(888)
        actual = graphs.one("decoder", encoded=y, ge=ge, noise=torch.randn(y.shape))
        compare(f"v2ProPlus.decode speed={speed}", actual, expected)


def diffuse(graphs, ref, target, prompt, steps, cfg, cache):
    """Compose the same single-item operators as src/inference/acoustic.ts."""
    n = min(500, prompt.shape[2], ref.shape[2])
    size = min(640, 1000 - n)
    features = ref[..., -n:]
    mel = prompt[..., -n:]
    results = []
    hits = 0
    layers = graphs.manifest["dit"]
    for section in target.split(size, dim=-1):
        condition = torch.cat([features, section], dim=2)
        positive, negative = graphs.run("condition", features=condition, mel=F.pad(mel, (0, section.shape[2])))
        x = torch.randn(1, 100, condition.shape[2]) * .875
        x[..., :n] = 0

        stride = cache.downsample if x.shape[2] % cache.downsample == 0 else 1
        indices = torch.arange(0, x.shape[2], stride, dtype=torch.int32)
        previous = [torch.zeros(1, len(indices), 1024) for _ in range(2)]
        residual = [None, None]

        def velocity(cond, index, branch):
            nonlocal hits
            step = torch.tensor([index * 32 // steps], dtype=torch.int32)
            trunk = graphs.one("dit-trunk", x=x, condition=cond)
            front = trunk
            for name in layers[:cache.fn]:
                front = graphs.one(name, x=front, step=step)
            if cache.enabled:
                signal, drift = graphs.run("cache-diff", front=front, trunk=trunk,
                                           previous=previous[branch], indices=indices)
                if residual[branch] is not None and index >= cache.warmup and drift.item() < cache.threshold:
                    hits += 1
                    z = graphs.one("cache-sub", left=front, right=residual[branch])
                    return graphs.one("dit-head", x=z, step=step)
            z = front
            for name in layers[cache.fn:]:
                z = graphs.one(name, x=z, step=step)
            if cache.enabled:
                residual[branch] = graphs.one("cache-sub", left=front, right=z)
                previous[branch] = signal
            return graphs.one("dit-head", x=z, step=step)

        for i in range(steps):
            v = velocity(positive, i, 0)
            if cfg:
                v += (v - velocity(negative, i, 1)) * cfg
            x += v / steps
            x[..., :n] = 0
        out = x[..., n:]
        results.append(out)
        tail = min(n, 32, section.shape[2])
        mel = torch.cat([prompt[..., -n:-tail], out[..., -tail:]], dim=-1)
        features = torch.cat([ref[..., -n:-tail], section[..., -tail:]], dim=-1)
    return torch.cat(results, dim=-1), hits


def check_turbo(graphs, model, codes, base, long):
    from module.models_v5 import synthesize_v5_mel

    spec = torch.rand(1, 1025, 142)
    ge = graphs.one("reference", spec=spec[:, :704])
    for n, speed in [(4, 1.), (27, 1.25), (33, .6)]:
        phones = torch.randint(300, (1, n))
        expected, native_style = model.decode_encp(codes, phones, spec, speed=speed)
        compare("v5turbo reference", ge, native_style)
        y = encoded(graphs, codes, phones, ge, speed)
        length = 2 * y.shape[2]
        valid = length if speed == 1 else int(codes.shape[2] * 4 / speed) + 1
        mask = (torch.arange(length) < valid).float()[None, None]
        actual = graphs.one("bridge", encoded=y, ge=ge, mask=mask)
        compare(f"v5turbo.decode_encp speed={speed}", actual, expected)
    graphs.sessions.clear()
    cases = [(4, 0., 75, 96, {}), (8, .35, 43, 68, {"cache_dit": "auto"}),
             (16, .35, 48, 68, {"cache_dit": "f4", "dbcache_threshold": .1, "dbcache_warmup": 4})]
    if long:
        cases += [(32, 0., 51, 67, {"cache_dit": "auto"}), (4, 0., 548, 693, {})]
    for steps, cfg, m, t, spec in cases:
        ref = torch.randn(1, 512, m)
        target = torch.randn(1, 512, t)
        mel = torch.rand(1, 100, m) * 2 - 1
        model.cfm.set_dbcache(spec)
        cache = model.cfm.dbcache_config(steps)
        torch.manual_seed(12)
        original = synthesize_v5_mel(model, ref, target, mel, steps, cfg)
        torch.manual_seed(12)
        output, hits = diffuse(graphs, ref, target, mel, steps, cfg, cache)
        if cache.enabled:
            actual = model.cfm.last_dbcache_stats
            assert hits == actual["hits"], (hits, actual)
            print(f"DBCache identical hits {hits}/{actual['total']} in {cache.mode}")
        compare(f"v5turbo {steps} steps, CFG {cfg}, T={t}", output, original)
    graphs.sessions.clear()
    vocoder = load_vocoder(base)
    mel = (original + 1) * 7 - 12
    compare("v5turbo vocoder", graphs.one("vocoder", mel=mel), vocoder(mel))


def check_acoustic(graphs, version, base, long):
    model = load_sovits(base, version)
    ssl = torch.randn(1, 768, 129)
    expected = model.extract_latent(ssl)
    codes = graphs.one("prompt", ssl=ssl).long()[:, None]
    if not torch.equal(expected, codes):
        raise AssertionError(f"{version}: prompt codebook mismatch")
    print(f"{version} extract_latent {codes.shape[2]} codes identical", flush=True)
    if version == "v2ProPlus":
        check_pro(graphs, model, codes)
    else:
        check_turbo(graphs, model, codes, base, long)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=SOURCE / "pretrained_models")
    parser.add_argument("--onnx", type=Path, default=ROOT / "models")
    parser.add_argument("--target", choices=TARGETS, nargs="+", default=TARGETS)
    parser.add_argument("--long", action="store_true", help="Also compare multi-chunk v5turbo inference")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    for name in args.target:
        graphs = Graphs(args.onnx / name)
        torch.manual_seed(712)
        if name == "gpt":
            check_gpt(graphs, args.models)
        else:
            check_acoustic(graphs, name, args.models, args.long)
        del graphs
        gc.collect()


if __name__ == "__main__":
    main()
