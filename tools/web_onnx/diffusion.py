"""v5turbo conditional flow matching, split so each ONNX file fits in ORT Web."""

import copy

import torch
from torch import nn
from torch.nn import functional as F


class Conditioning(nn.Module):
    """Cache the prompt and text projections once for the full denoising loop."""

    def __init__(self, dit):
        super().__init__()
        self.blocks = dit.text_embed.text_blocks
        self.register_buffer("position", dit.text_embed.freqs_cis[:1000].clone())
        self.projection = dit.input_embed.proj

    def forward(self, features, mel):
        text = self.blocks(features.transpose(1, 2) + self.position[:features.size(2)])
        projection = self.projection
        positive = F.linear(torch.cat((mel.transpose(1, 2), text), -1), projection.weight[:, 100:], projection.bias)
        negative = F.linear(text, projection.weight[:, 200:], projection.bias)
        return positive, negative


def prepare_norm(norm, times):
    # The stock UI exposes 4, 8, 16 or 32 Euler steps, all subsets of the 32-point grid.
    # Evaluate these small tables once instead of shipping 22 large time-projection matrices.
    values = norm.linear(norm.silu(times))
    norm.silu = nn.Identity()
    norm.linear = nn.Embedding.from_pretrained(values.detach())


class Trunk(nn.Module):
    def __init__(self, dit):
        super().__init__()
        self.register_buffer("noise_weight", dit.input_embed.proj.weight[:, :100].detach().contiguous())
        self.position = dit.input_embed.conv_pos_embed

    def forward(self, x, condition):
        x = F.linear(x.transpose(1, 2), self.noise_weight) + condition
        return x + self.position(x)


class Block(nn.Module):
    """One layer per graph lets the caller choose any cache-dit front depth."""

    def __init__(self, layer, times, freqs):
        super().__init__()
        self.layer = copy.deepcopy(layer)
        prepare_norm(self.layer.attn_norm, times)
        self.register_buffer("freqs", freqs.detach())

    def forward(self, x, step):
        # A single sample has no padding, so the attention mask is all true.
        return self.layer(x, step, mask=None, rope=(self.freqs[:, :x.size(1)], 1.0))


class Head(nn.Module):
    def __init__(self, dit, times):
        super().__init__()
        self.norm = copy.deepcopy(dit.norm_out)
        prepare_norm(self.norm, times)
        self.output = dit.proj_out

    def forward(self, x, step):
        return self.output(self.norm(x, step)).transpose(1, 2)


class CacheDiff(nn.Module):
    """Reduce on the model device, only the decision scalar needs to reach JS."""

    def forward(self, front, trunk, previous, indices):
        signal = torch.index_select(front - trunk, 1, indices)
        drift = (signal - previous).abs().sum() / (previous.abs().sum() + 1e-6)
        return signal, drift.reshape(1)


class Subtract(nn.Module):
    def forward(self, left, right):
        return left - right


@torch.no_grad()
def export_dit(bundle, dit):
    dit.eval()
    bundle.meta.update({"steps": [4, 8, 16, 32], "dit": []})
    bundle.graph(
        "condition", Conditioning(dit), ["features", "mel"], ["positive", "negative"],
        {"features": {2: "n"}, "mel": {2: "n"}, "positive": {1: "n"}, "negative": {1: "n"}},
        (torch.randn(1, 512, 27), torch.randn(1, 100, 27)),
        (torch.randn(1, 512, 123), torch.randn(1, 100, 123)),
    )

    def hidden(n):
        return torch.randn(1, n, 1024)

    def sample(n, index):
        return hidden(n), torch.tensor([index], dtype=torch.int32)

    def cache_inputs(n, stride):
        indices = torch.arange(0, n, stride, dtype=torch.int32)
        return hidden(n), hidden(n), hidden(len(indices)), indices

    times = dit.time_embed(torch.arange(32).float() / 32)
    freqs, scale = dit.rotary_embed.forward_from_seq_len(1000)
    assert scale == 1 and dit.depth == 22 and dit.long_skip_connection is None
    bundle.graph(
        "dit-trunk", Trunk(dit), ["x", "condition"], ["out"],
        {"x": {2: "n"}, "condition": {1: "n"}, "out": {1: "n"}},
        (torch.randn(1, 100, 24), hidden(24)), (torch.randn(1, 100, 97), hidden(97)),
    )
    for i, layer in enumerate(dit.transformer_blocks):
        key = f"dit-{i}"
        bundle.graph(
            key, Block(layer, times, freqs), ["x", "step"], ["out"],
            {"x": {1: "n"}, "out": {1: "n"}}, sample(24, 0), sample(97, 16),
        )
        bundle.meta["dit"].append(key)
    bundle.graph(
        "dit-head", Head(dit, times), ["x", "step"], ["out"],
        {"x": {1: "n"}, "out": {2: "n"}}, sample(24, 0), sample(97, 16),
    )
    bundle.graph(
        "cache-diff", CacheDiff(), ["front", "trunk", "previous", "indices"], ["signal", "drift"],
        {"front": {1: "n"}, "trunk": {1: "n"}, "previous": {1: "samples"},
         "indices": {0: "samples"}, "signal": {1: "samples"}},
        cache_inputs(24, 4), cache_inputs(97, 1),
    )
    # Store the negated middle residual. The same subtraction implements both
    # cache fill (front - mid) and reuse (new_front - stored).
    bundle.graph(
        "cache-sub", Subtract(), ["left", "right"], ["out"],
        {"left": {1: "n"}, "right": {1: "n"}, "out": {1: "n"}},
        (hidden(24), hidden(24)), (hidden(97), hidden(97)),
    )
