"""Offline desktop integration tests. Pass bin directory, model directory, WAV, transcript."""
from concurrent.futures import ThreadPoolExecutor
import csv
import http.client
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

bin_dir, models, source = map(lambda s: Path(s).resolve(), sys.argv[1:4])
transcript = sys.argv[4]
suffix = ".exe" if os.name == "nt" else ""
cli = [bin_dir / ("gsv-cli" + suffix), "--models", models]


def inspect(data, rate):
    with wave.open(io.BytesIO(data), "rb") as wav:
        assert wav.getframerate() == rate and wav.getsampwidth() == 2
        assert wav.getnchannels() == 1 and wav.getnframes() > 1000
        assert any(wav.readframes(wav.getnframes()))


with tempfile.TemporaryDirectory(prefix="语音 test ") as temp:
    root = Path(temp)
    (root / "ref.wav").write_bytes(source.read_bytes())
    jobs = root / "batch.csv"
    with jobs.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["reference", "output", "text", "speed", "freeze", "extra"])
        for name, speed, reuse, extra in [("原始", 1, "false", ""), ("fast", 1.5, "true", '["ref.wav"]')]:
            writer.writerow(["ref.wav", name + ".wav", 'Hello, "world"!\nGood morning.', speed, reuse, extra])
        writer.writerow(["ref.wav", "invalid.wav", "test", 10, "", ""])
    proc = subprocess.run([*cli, "--csv", jobs, "--seed", "137"], capture_output=True)
    assert proc.returncode == 2 and b"Record 3" in proc.stderr, proc.stderr
    rows = list(map(json.loads, proc.stdout.splitlines()))
    assert len(rows) == 2 and rows[1]["reused"] and not rows[0]["reused"], (proc.stdout, proc.stderr)
    raw, fast = (root / "原始.wav").read_bytes(), (root / "fast.wav").read_bytes()
    assert len(fast) < len(raw) and not (root / "invalid.wav").exists()
    inspect(raw, 32000)
    inspect(fast, 32000)
    print("CSV quoting, UTF-8 paths, rate, semantic reuse and error status passed", flush=True)
    # The selected alias is the only root that has acoustic weights.
    stub = root / "stub" / "gpt"
    stub.mkdir(parents=True)
    (stub / "manifest.json").write_bytes((models / "gpt" / "manifest.json").read_bytes())
    subprocess.run([cli[0], "--models", stub.parent, "--model-dir", "voice=" + str(models),
                    "--modelId", "voice", "--reference", source, "--prompt", transcript, "--promptLang", "en",
                    "--text", "你好。", "--version", "v5turbo", "--steps", "4", "--cfg", "0.25",
                    "--output", root / "voice.wav", "--seed", "5213"], check=True)
    inspect((root / "voice.wav").read_bytes(), 48000)

with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
console = False
if os.name == "nt":
    import ctypes
    kernel = ctypes.windll.kernel32
    console = bool(kernel.GetConsoleCP())
    if not console and os.getenv("GITHUB_ACTIONS") == "true":
        # Some service runners start Python without a console. Give the server
        # an actual console and its own group to target CTRL_BREAK safely.
        assert kernel.AllocConsole(), "Cannot allocate Windows test console"
        console = True
def start_server():
    return subprocess.Popen([bin_dir / ("gsv-server" + suffix), "--models", models,
                             "--port", str(port), "--model-dir", "voice=" + str(models)],
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if console else 0)


def stop_server(server):
    try:
        if console:
            server.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            server.terminate()
        server.wait(timeout=30)
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()
    if console or sys.platform.startswith("linux"):
        assert server.returncode == 0, server.returncode


server = start_server()
try:
    def request(method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        try:
            conn.request(method, path, body, headers or {})
            response = conn.getresponse()
            return response.status, response.headers, response.read()
        finally:
            conn.close()

    for _ in range(100):
        try:
            assert request("GET", "/health")[0] == 200
            break
        except ConnectionRefusedError:
            time.sleep(0.1)
    client = {"X-GSV-Client":"1"}
    assert b"/app.js" in request("GET","/")[2]
    assert request("GET","/status")[0] == 403
    assert request("POST","/model/load", b"{}", client|{"Origin":"https://example.com"})[0] == 403
    assert request("POST","/model/load", b'{"modelId":"missing"}', client)[0] == 400
    def status_info():
        return json.loads(request("GET","/status",None,client)[2])
    assert status_info()["models"] == ["default","voice"]
    if os.name == "nt" or sys.platform.startswith("linux"):
        device = status_info()["device"]
        assert 0 < device["rssMiB"] < device["totalMiB"]
        assert 0 < device["freeMiB"] <= device["totalMiB"]
    defaults = json.loads(request("GET", "/defaults")[2])
    assert request("POST", "/synthesize")[0] == 403
    opts = dict(defaults, text="你好，今天天气很好。", version="v5turbo", seed=5213, steps=8,
                prompt=transcript, promptLang="en")
    boundary = "GSV-Integration-Boundary"
    headers = {"Content-Type": "multipart/form-data; boundary=" + boundary, "X-GSV-Client": "1"}
    def body(options):
        start = (f'--{boundary}\r\nContent-Disposition: form-data; name="options"\r\n\r\n'
                 f'{json.dumps(options)}\r\n--{boundary}\r\n'
                 'Content-Disposition: form-data; name="reference"; filename="ref.wav"\r\n'
                 'Content-Type: audio/wav\r\n\r\n')
        return start.encode() + source.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    for invalid in ({"steps": 3}, {"prompt": ""}, {"unknown": True}, {"useG2pw": 0}):
        assert request("POST", "/synthesize", body(opts | invalid), headers)[0] == 400
    opts["modelId"]="voice"
    assert request("POST","/model/load", json.dumps({"modelId":"voice","version":"v5turbo"}), client)[0]==200
    assert status_info()["model"]["modelId"]=="voice"
    status, response_headers, wav = request("POST", "/synthesize", body(opts), headers)
    assert status == 200 and response_headers["X-Seed"] == "5213", wav[:250]
    inspect(wav, 48000)
    assert status_info()["last"]["latencyMs"]>0 and status_info()["last"]["steps"] == 8
    assert request("POST","/model/unload",b"",client)[0] == 200
    assert status_info()["sessions"]==0
    print("HTTP defaults, validation, v5turbo and WAV passed")
finally:
    stop_server(server)

if console or sys.platform.startswith("linux"):
    # Rebind the same port and interrupt a real inference on a second server.
    server = start_server()
    try:
        for _ in range(100):
            try:
                assert request("GET", "/health")[0] == 200
                break
            except ConnectionRefusedError:
                time.sleep(.1)
        assert server.poll() is None
        with ThreadPoolExecutor(max_workers=1) as pool:
            busy = pool.submit(request, "POST", "/synthesize", body(opts | {"steps": 32}), headers)
            try:
                deadline = time.monotonic() + 90
                while status_info()['state'] != 'running':
                    assert not busy.done() and time.monotonic() < deadline
                    time.sleep(.02)
                assert server.poll() is None
                stop_server(server)
                code, _, response = busy.result(timeout=30)
                assert code == 400 and b'Cancelled' in response, (code, response[:200])
            finally:
                if server.poll() is None:
                    stop_server(server)
        print("Ctrl+Break" if console else "SIGTERM", "idle, port reuse and active cancellation passed")
    finally:
        if server.poll() is None:
            stop_server(server)
