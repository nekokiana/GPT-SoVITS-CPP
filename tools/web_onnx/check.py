"""Check the exported graphs against example-independent PyTorch outputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def check_graph(path, vectors, out=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    with np.load(vectors) as fixture:
        actual = session.run(None, {v.name: fixture[v.name] for v in session.get_inputs()})
        for item, data in zip(session.get_outputs(), actual, strict=True):
            ref = fixture[item.name]
            if data.shape != ref.shape or data.dtype != ref.dtype:
                raise AssertionError((item.name, data.shape, ref.shape, data.dtype, ref.dtype))
            if not np.isfinite(data).all():
                raise ValueError(f"Non-finite {item.name}")
            error = np.linalg.norm((data - ref).astype(np.float64)) / max(1e-8, np.linalg.norm(ref.astype(np.float64)))
            print(f"{path.stem:16} {item.name:12} {str(data.shape):28} relative L2 {error:.3g}", flush=True)
            if np.issubdtype(ref.dtype, np.integer):
                np.testing.assert_array_equal(data, ref)
            elif error > 1e-3:
                raise ValueError(f"{path.stem}/{item.name} relative error {error}")
        tensors = {}
        if out:
            out.mkdir(parents=True, exist_ok=True)
            for i, name in enumerate(fixture.files):
                value = fixture[name]
                filename = f"{path.stem}-{i}.bin"
                value.tofile(out / filename)
                tensors[name] = {"type": str(value.dtype), "shape": value.shape, "file": filename}
        return tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--checks", type=Path, default=Path(".work/checks"))
    parser.add_argument("--browser-fixtures", type=Path, help="Also write raw tensors for cross-runtime tests")
    parser.add_argument("--target", nargs="+", default=["gpt", "v2ProPlus", "v5turbo"])
    args = parser.parse_args()
    for name in args.target:
        directory = args.models / name
        manifest = json.loads((directory / "manifest.json").read_text("utf8"))
        if manifest["version"] != name or manifest["format"] != 1:
            raise ValueError(f"Invalid manifest for {name}")
        output = args.browser_fixtures / name if args.browser_fixtures else None
        tests = {}
        for key, item in manifest["files"].items():
            path = directory / item["file"]
            with path.open("rb") as f:
                if (path.stat().st_size != item["bytes"]
                        or hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]):
                    raise ValueError(f"File mismatch: {path}")
            if path.suffix == ".onnx":
                tests[key] = check_graph(path, args.checks / name / f"{path.stem}.npz", output)
        if output:
            (output / "index.json").write_text(json.dumps(tests, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    main()
