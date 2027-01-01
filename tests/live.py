"""Optional local stress probe for a server with --model-dir voice=... and native profiles."""
import concurrent.futures
import hashlib
import http.client
import json
import sys
import time
import urllib.parse
from pathlib import Path

url = urllib.parse.urlparse(sys.argv[1])
assert url.hostname in ('127.0.0.1', 'localhost')
raw = Path(sys.argv[2]).read_bytes()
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
    s = status()
    digest = hashlib.sha256(data).hexdigest()[:16]
    print(options['backend'], options.get('cudaGraph'), len(data), digest, s['sessions'],
          s['last']['latencyMs'], s['device'].get('gpuUsedMiB'), flush=True)
    return digest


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
for graph in (False, True):
    for speed in (1, 1.35, 1):
        digest = generate(opts | dict(cudaGraph=graph, speed=speed))
        assert digest == samples.setdefault(speed, digest)
    for _ in range(2):
        digest = generate(opts | dict(cudaGraph=graph, steps=16, cfg=.25, ditCache='f4', ditThreshold=.05))
        assert digest == samples.setdefault("cfg", digest)
generate(opts | dict(modelId='default', version='v2ProPlus', profile='standard', backend='cuda', cudaGraph=False))
request('/model/unload', b'')
assert status()['sessions'] == 0
