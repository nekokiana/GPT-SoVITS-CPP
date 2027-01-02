"""Fetch the exact desktop SDK and check the installed binaries before archiving."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

DIGESTS = {
    "onnxruntime-linux-x64-1.32.0.tgz": "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503",
    "onnxruntime-win-x64-1.32.0.zip": "aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127",
    "onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz": "f7f4bdaa2db5edd0652e9c205f2cba18317f74af3bf2fdeefa34b5af160f10f0",
    "onnxruntime-win-x64-gpu_cuda13-1.32.0.zip": "caa79b622b24861cfd8f0ad91d3e17eedad7dfc1bb9b23f6bdff70fa5a0f2351",
}
WINDOWS = os.name == "nt"
SDK = Path("ort")
DIST = Path("dist")
VERSION = os.environ["ORT"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(gpu):
    platform, suffix = ("win", "zip") if WINDOWS else ("linux", "tgz")
    variant = "-gpu_cuda13" if gpu else ""
    name = f"onnxruntime-{platform}-x64{variant}-{VERSION}.{suffix}"
    expected = DIGESTS[name]
    url = f"https://github.com/microsoft/onnxruntime/releases/download/v{VERSION}/{name}"
    subprocess.run(["curl", "--proto", "=https", "-fsSL", "--retry", "3", "-o", name, url], check=True)
    if sha(Path(name)) != expected:
        raise ValueError(f"Unexpected digest for {name}")
    # The top-level directory in an SDK need not have the archive's name.
    if WINDOWS:
        shutil.unpack_archive(name, "sdk")
    else:
        subprocess.run(["tar", "xzf", name, "--one-top-level=sdk"], check=True)
    runtime = "onnxruntime.dll" if WINDOWS else "libonnxruntime.so.1"
    [path] = Path("sdk").glob(f"*/lib/{runtime}")
    path.parent.parent.rename(SDK)


def check(gpu):
    binary = DIST / "bin"
    lib = binary if WINDOWS else DIST / "lib"
    exe = ".exe" if WINDOWS else ""
    names = ["onnxruntime.dll" if WINDOWS else "libonnxruntime.so.1"]
    if gpu:
        for provider in ("shared", "cuda", "tensorrt"):
            names.append(f"onnxruntime_providers_{provider}.dll" if WINDOWS else
                         f"libonnxruntime_providers_{provider}.so")
    for name in names:
        if sha(lib / name) != sha(SDK / "lib" / name):
            raise ValueError(f"Unexpected installed runtime: {name}")
    for tool in ("cli", "server", "download"):
        out = subprocess.check_output([binary / f"gsv-{tool}{exe}", "--help"], text=True)
        if tool == "download" and "Default v5turbo native profiles: " + ("all" if gpu else "none") not in out:
            raise ValueError("Incorrect native profile defaults")
    if gpu:
        build = Path("build/Release" if WINDOWS else "build")
        probe = binary / ("gpu-provider-test" + exe)
        shutil.copy2(build / probe.name, probe)
        try:
            subprocess.run([probe, VERSION], check=True)
        finally:
            probe.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "check"])
    parser.add_argument("flavor", choices=["cpu", "gpu"])
    args = parser.parse_args()
    (fetch if args.action == "fetch" else check)(args.flavor == "gpu")
