"""Fetch only pinned test resources. Keep signed CDN query parameters out of CI logs."""
import concurrent.futures
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def fetch(entry):
    path, info = entry
    for host in ["modelscope.cn", "www.modelscope.cn"]:
        url = f"https://{host}/models/leletxh/GPT-SoVITS-ONNX/resolve/master/{path.relative_to('models').as_posix()}"
        if not path.exists():
            # Some curl versions apply the transfer cap to redirect bodies as
            # well. The 159-byte cache graph is smaller than CDN redirect pages.
            transfer_cap = max(65536, info["bytes"])
            result = subprocess.run(["curl", "-fsSL", "--proto", "=https", "--retry", "2",
                                     "--max-time", "900", "--max-filesize", str(transfer_cap),
                                     "-o", str(path), url])
            if result.returncode:
                path.unlink(missing_ok=True)
                continue
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if path.stat().st_size == info["bytes"] and digest.hexdigest() == info["sha256"]:
            print("Verified", path, flush=True)
            return
        raise RuntimeError(f"Corrupt resource: {path}")
    raise RuntimeError(f"Unavailable resource: {path}")


if __name__ == "__main__":
    entries = []
    for manifest in Path("manifests").glob("*.json"):
        folder = Path("models") / manifest.stem
        folder.mkdir(exist_ok=True, parents=True)
        for item in json.loads(manifest.read_text())["files"].values():
            entries.append((folder / item["file"], item))
    assert len(entries) == 58
    entries.sort(key=lambda entry: -entry[1]["bytes"])
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, entries))
    for manifest in Path("manifests").glob("*.json"):
        dest = Path("models") / manifest.stem / "manifest.json"
        if not dest.exists():
            shutil.copyfile(manifest, dest)
