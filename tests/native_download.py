"""Exercise --native without pulling models into a compile-only build."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

tool = Path(sys.argv[1]).resolve()
manifests = Path(__file__).resolve().parents[1] / "manifests"


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf8")


def check(*args, error=None):
    proc = subprocess.run([tool, "--models", root, "--verify", *args], text=True,
                          capture_output=True)
    if error is None:
        assert proc.returncode == 0, proc.stderr
    else:
        assert proc.returncode != 0 and error in proc.stderr, proc.stderr


def stub(folder, item):
    payload = item["file"].encode()
    (folder / item["file"]).write_bytes(payload)
    item.update(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    for version in ("gpt", "v2ProPlus", "v5turbo"):
        folder = root / version
        folder.mkdir()
        data = json.loads((manifests / f"{version}.json").read_text(encoding="utf8"))
        for item in data["files"].values():
            stub(folder, item)
        save(folder / "manifest.json", data)
    check("--native", "none")
    check("--version", "v2ProPlus")
    check("--version", "v2ProPlus", "--native", "fp16", error="require v5turbo")
    check("--native", "fp32", error="Missing native-fp32.json")
    stock = json.loads((manifests / "v5turbo.json").read_text(encoding="utf8"))
    for profile in ("fp16", "fp32"):
        name = f"native-{profile}.json"
        spec = json.loads((manifests / "native" / name).read_text(encoding="utf8"))
        assert spec["source"] == [stock["files"][f"dit-{i}"]["sha256"] for i in range(22)]
        assert set(spec["files"]) == {f"dit-group-{i}" for i in (0, 4, 8, 16)}
        spec["source"] = [data["files"][f"dit-{i}"]["sha256"] for i in range(22)]
        for item in spec["files"].values():
            stub(folder, item)
        save(folder / name, spec)
        check("--native", profile)
    check("--native", "all")
    spec["source"][0] = "wrong"
    save(folder / name, spec)
    check("--native", "fp32", error="different weights")
    (folder / "native-fp16-0.onnx").write_bytes(b"corrupt")
    check("--native", "fp16", error="Missing or corrupt")
    check("--native", "none")
    print("Offline native profile checks passed")
