"""Read GPT-SoVITS inference weights without importing pickled user classes."""
import hashlib
import io
from pathlib import Path

import torch


class _Settings:
    pass


def _plain(value):
    if isinstance(value, _Settings):
        value = vars(value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def read_checkpoint(path: Path, version: str, fallback: Path | None = None):
    with path.open("rb") as stream:
        head = stream.read(8192)
        if hashlib.sha256(head).hexdigest() == "cf6d0254373005349cc691bf49722ddcb666361fb470694a451d5839d1d31f87":
            raise ValueError("v5dev is not a v5turbo checkpoint")
        stream.seek(0)
        magic = stream.read(2)
        source = path
        if magic.isdigit():
            expected = {"v2ProPlus": b"06", "v5turbo": b"08"}.get(version)
            if magic != expected:
                raise ValueError(f"{path.name} header does not match {version}")
            source = io.BytesIO(b"PK" + stream.read())
    with torch.serialization.safe_globals([(_Settings, "utils.HParams")]):
        state = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Expected a checkpoint or tensor state_dict")
    weights = state.get("weight", state.get("state_dict", state))
    if not weights or not all(isinstance(v, torch.Tensor) for v in weights.values()):
        raise ValueError("Expected a tensor state_dict")
    if "config" not in state:
        if not fallback or path.resolve() == fallback.resolve():
            raise ValueError(f"Missing config in {path.name}. Provide stock weights in --models")
        config = read_checkpoint(fallback, version)["config"]
    else:
        config = _plain(state["config"])
    return {"weight": weights, "config": config, "lora_rank": state.get("lora_rank")}
