"""Optional local stress probe for a server with --model-dir voice=... and native profiles."""
import argparse
import concurrent.futures
import hashlib
import http.client
import io
import json
import time
import urllib.parse
import wave
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('url')
parser.add_argument('reference', type=Path)
parser.add_argument('--dawn', choices=['webgpu', 'vulkan'],
                    help='test explicit model loading and switching instead of CUDA/TensorRT stress')
args = parser.parse_args()
url = urllib.parse.urlparse(args.url)
assert url.hostname in ('127.0.0.1', 'localhost')
raw = args.reference.read_bytes()
headers = {'X-GSV-Client': '1'}
opts = dict(modelId='voice', version='v5turbo', seed=5213, backend='tensorrt', profile='fp16',
            text='你好，今天天气很好。', steps=4, promptLang='en',
            prompt='Hello everyone. It is a beautiful day to go for a walk in the park.')


def request(path, data=None, expected=200):
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=600)
    try:
        c.request('GET' if data is None else 'POST', path, data, headers |
                  {'Content-Type': 'multipart/form-data; boundary=gsv-test'} if path=='/synthesize' else headers)
        response = c.getresponse()
        result = response.read()
        assert response.status == expected, (response.status, result[:250])
        return result
    finally:
        c.close()


def status():
    return json.loads(request('/status'))


def generate(options, expected=200):
    body = ('--gsv-test\r\nContent-Disposition: form-data; name="options"\r\n\r\n' +
            json.dumps(options) + '\r\n--gsv-test\r\nContent-Disposition: form-data; name="reference"; ' +
            'filename="reference.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode() + raw + b'\r\n--gsv-test--\r\n'
    data = request('/synthesize', body, expected)
    if expected != 200:
        return
    assert data[:4] == b'RIFF' and len(data) > 10000 and any(data[44:])
    with wave.open(io.BytesIO(data)) as audio:
        assert audio.getframerate() == (48000 if options['version'] == 'v5turbo' else 32000)
        assert audio.getnchannels() == 1 and audio.getsampwidth() == 2
    s = status()
    for name in ('backend', 'profile'):
        assert s['last'][name] == s['model'][name] == options[name], s
    assert s['model']['version'] == options['version']
    assert s['last']['steps'] == (options['steps'] if options['version'] == 'v5turbo' else None)
    digest = hashlib.sha256(data).hexdigest()
    print(options['backend'], options['version'], len(data), digest, s['sessions'],
          s['last']['latencyMs'], s['device'].get('gpuUsedMiB'), flush=True)
    return digest


if args.dawn:
    try:
        for version, profile in [('v5turbo', 'fp32'), ('v2ProPlus', 'standard')]:
            model = dict(modelId='voice', version=version, profile=profile, backend=args.dawn)
            request('/model/load', json.dumps(model).encode())
            loaded = status()
            assert loaded['sessions'] and all(loaded['model'][k] == v for k, v in model.items())
            job = opts | model | dict(steps=16)
            first = generate(job)
            created = status()['created']
            second = generate(job)
            warm = status()
            assert warm['last']['referenceHit'] and warm['created'] == created
            assert first == second, (version, first, second)
    finally:
        request('/model/unload', b'')
        assert status()['sessions'] == 0
    raise SystemExit(0)


with concurrent.futures.ThreadPoolExecutor() as pool:
    job = pool.submit(generate, opts | dict(backend='cuda', steps=32, cfg=1), 400)
    for _ in range(500):
        if status()['state'] == 'running':
            break
        time.sleep(.05)
    else:
        raise AssertionError("No running request")
    request('/model/unload', b'', 429)
    request('/cancel', b'')
    job.result()
    assert status()['sessions'] == 0

samples = {}
for repeat in range(2):
    for speed in (1, 1.35, 1):
        digest = generate(opts | dict(speed=speed))
        assert digest == samples.setdefault(speed, digest)
    for _ in range(2):
        digest = generate(opts | dict(steps=16, cfg=.25, ditCache='f4', ditThreshold=.05))
        assert digest == samples.setdefault("cfg", digest)
generate(opts | dict(modelId='default', version='v2ProPlus', profile='standard', backend='cuda'))
request('/model/unload', b'')
assert status()['sessions'] == 0
