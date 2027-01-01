"""Self-contained ONNX files and a small build-time URL manifest."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper


@contextmanager
def eager_imports():
    """Stock modules have bare @torch.jit.script decorators missing in newer torch."""
    if hasattr(torch.jit, "script"):
        yield
        return
    torch.jit.script = lambda fn: fn
    try:
        yield
    finally:
        del torch.jit.script


def store_half_weights(model: onnx.ModelProto):
    """Keep computation in fp32. Only pack weights that were fp16 in the checkpoint."""
    casts = []
    for value in model.graph.initializer:
        if value.data_type != TensorProto.FLOAT or len(value.raw_data) < 32768:
            continue
        src = numpy_helper.to_array(value)
        if np.max(np.abs(src)) > 65504:
            continue
        half = src.astype(np.float16)
        if not np.array_equal(half, src):
            continue
        name = value.name
        value.CopyFrom(numpy_helper.from_array(half, name + ".fp16"))
        casts.append(helper.make_node("Cast", [value.name], [name], to=TensorProto.FLOAT))
    # Constant folding on the client recreates the original float32 initializers.
    model.graph.node.extend(casts)
    if casts:
        nodes = list(model.graph.node)
        del model.graph.node[:]
        model.graph.node.extend(nodes[-len(casts):] + nodes[:-len(casts)])


class Bundle:
    def __init__(self, root: Path, version: str, checks: Path | None, resume=False):
        self.dest = root / version
        self.dest.mkdir(parents=True, exist_ok=True)
        # Keep the previous export intact if graph capture or validation fails.
        self.stage = TemporaryDirectory(dir=self.dest, prefix=".export-")
        self.dir = Path(self.stage.name)
        self.checks = checks / version if checks else None
        if self.checks:
            self.checks.mkdir(parents=True, exist_ok=True)
        self.path = self.dest / "manifest.json"
        self.meta = {"format": 1, "version": version, "files": {}}
        if resume:
            if not self.path.is_file():
                raise FileNotFoundError(f"--only requires an existing export: {self.path}")
            self.meta = json.loads(self.path.read_text("utf8"))
            if self.meta.get("version") != version or self.meta.get("format") != 1:
                raise ValueError(f"Cannot refresh incompatible {self.path}")

    def add(self, key, path):
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        size = path.stat().st_size
        self.meta["files"][key] = {"file": path.name, "bytes": size, "sha256": digest}
        print(f"  {key:18s} {size / 1e6:7.2f} MB", flush=True)

    def data(self, key, filename, data):
        path = self.dir / filename
        path.write_bytes(data)
        self.add(key, path)

    def graph(self, key, model, inputs, outputs, axes, example, check=None):
        """Capture single-batch inference. Check with different lengths than the trace."""
        print(f"Exporting {key} …", flush=True)
        path = self.dir / f"{key}.onnx"
        model.eval()
        with torch.no_grad():
            torch.onnx.export(
                model, example, str(path), input_names=inputs, output_names=outputs,
                dynamic_axes=axes, opset_version=18, dynamo=False,
                do_constant_folding=True, external_data=False,
            )
            graph = onnx.load(path)
            store_half_weights(graph)
            onnx.checker.check_model(graph)
            actual = [v.name for v in graph.graph.input]
            if actual != inputs:
                raise ValueError(f"{key} expected {inputs}, got {actual}")
            onnx.save(graph, path)
            del graph
            if self.checks:
                args = check if check is not None else example
                reference = model(*args)
                if torch.is_tensor(reference):
                    reference = (reference,)
                sample = {k: v.detach().numpy() for k, v in zip(inputs + outputs, (*args, *reference), strict=True)}
                np.savez(self.checks / f"{key}.npz", **sample)
        self.add(key, path)

    def finish(self):
        if not self.meta["files"]:
            raise ValueError(f"Empty model bundle: {self.path}")
        manifest = self.dir / self.path.name
        manifest.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2) + "\n", "utf8")
        for item in self.meta["files"].values():
            name = item["file"]
            if not name or Path(name).name != name:
                raise ValueError(f"Invalid asset name: {name}")
            source = self.dir / name
            if not source.exists():
                source = self.dest / name
            if not source.is_file() or source.stat().st_size != item["bytes"]:
                raise ValueError(f"Missing or truncated asset: {source}")
        for source in self.dir.iterdir():
            if source != manifest:
                source.replace(self.dest / source.name)
        lines = [f"{item['sha256']}  {item['file']}" for item in self.meta["files"].values()]
        lines.append(f"{hashlib.sha256(manifest.read_bytes()).hexdigest()}  manifest.json")
        sums = self.dir / "SHA256SUMS"
        sums.write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")
        sums.replace(self.dest / sums.name)
        manifest.replace(self.path)
        self.stage.cleanup()
        print(f"Wrote {self.path}", flush=True)
