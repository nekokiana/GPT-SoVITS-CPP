"""Exercise the release ABI from a host process. See docs/LINUX.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import json
import os
import time
import wave
import io
from pathlib import Path

class Bytes(c.Structure):
    _fields_ = [('data', c.c_void_p), ('size', c.c_size_t)]

class Result(c.Structure):
    _fields_ = [('wav', Bytes)] + [(key, c.c_uint32) for key in ('rate','seed','reused','hits','evaluations')]


parser = argparse.ArgumentParser()
parser.add_argument('library')
parser.add_argument('models')
parser.add_argument('wav', type=Path)
parser.add_argument('transcript')
parser.add_argument('--backend', default='cpu')
parser.add_argument('--profile', default='standard')
parser.add_argument('--steps', type=int, default=4)
parser.add_argument('--version', default='v5turbo')
parser.add_argument('--check-dit', action='store_true', help='exercise the 16-step cache gates on v5turbo')
parser.add_argument('--recovery', action='store_true')
parser.add_argument('--runs', type=int, default=2)
args = parser.parse_args()
lib = c.CDLL(args.library)
handle = c.c_void_p
for name, ret, params in [
    ('create',handle,[c.c_char_p]), ('error',c.c_char_p,[]), ('load',c.c_int,[handle,c.c_char_p]),
    ('register_model',c.c_int,[handle,c.c_char_p,c.c_char_p]),
    ('set_reference',c.c_int,[handle,c.POINTER(Bytes),c.c_size_t]),
    ('status',c.c_char_p,[handle]), ('unload',c.c_int,[handle]), ('destroy',None,[handle]),
    ('cancel',None,[handle]),
    ('release',None,[c.POINTER(Result)]),
    ('synthesize',c.c_int,[handle,c.c_char_p,c.POINTER(Bytes),c.c_size_t,c.POINTER(Result)])]:
    fn = getattr(lib, 'gsv_'+name)
    fn.argtypes, fn.restype = params, ret

engine = lib.gsv_create(args.models.encode())
assert engine, lib.gsv_error()
assert not lib.gsv_register_model(engine, b"test", args.models.encode())
model = json.dumps(dict(modelId="test", steps=args.steps, version=args.version, backend=args.backend, profile=args.profile)).encode()
raw = args.wav.read_bytes()
buf = c.create_string_buffer(raw)
clip = Bytes(c.addressof(buf), len(raw))


def status():
    return json.loads(lib.gsv_status(engine))


def run(**changes):
    result = Result()
    job = dict(prompt=args.transcript, promptLang='en', text='你好，今天天气很好。', seed=5213)
    rc = lib.gsv_synthesize(engine, json.dumps(job | changes).encode(), None, 0, c.byref(result))
    if rc:
        raise RuntimeError(lib.gsv_error().decode())
    try:
        with wave.open(io.BytesIO(c.string_at(result.wav.data, result.wav.size))) as wav:
            assert result.rate == (48000 if args.version == 'v5turbo' else 32000)
            assert wav.getframerate() == result.rate and any(wav.readframes(wav.getnframes()))
    finally:
        lib.gsv_release(c.byref(result))
        lib.gsv_release(c.byref(result))
    s = status()
    print(s['sessions'], s['created'], s['last'], s['device'].get('gpuUsedMiB'), s['device'].get('rssMiB'), flush=True)
    return s


try:
    assert not lib.gsv_set_reference(engine, c.byref(clip), 1)
    if args.recovery:
        bad = Bytes(clip.data, 3)
        assert lib.gsv_set_reference(engine, c.byref(bad), 1) and lib.gsv_error()
        assert lib.gsv_load(engine, b'{"modelId":"missing"}') and b"Unknown modelId" in lib.gsv_error()
        assert not lib.gsv_load(engine, model), lib.gsv_error()
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(run, text='你好，今天天气很好。' * 4)
            deadline = time.monotonic() + 60
            while status()['state'] != 'running':
                assert not job.done() and time.monotonic() < deadline
                time.sleep(.02)
            lib.gsv_cancel(engine)
            try:
                job.result(timeout=60)
            except RuntimeError as error:
                assert str(error) == "Cancelled", error
            else:
                raise AssertionError("Cancellation ignored")
        assert not status()['sessions']
        assert not lib.gsv_set_reference(engine, c.byref(clip), 1)
    del clip, buf, raw
    start = time.perf_counter()
    assert lib.gsv_load(engine, model) == 0, lib.gsv_error()
    loaded = status()
    assert loaded['model']['modelId'] == 'test'
    assert 'cudaGraph' not in loaded['model']
    assert loaded['requested']['backend'] == args.backend
    assert loaded['requested']['profile'] == args.profile
    if args.backend == 'auto':
        assert loaded['model']['backend'] in ('cpu', 'tensorrt')
        if loaded['model']['backend'] == 'tensorrt':
            assert args.version == 'v5turbo'
            assert loaded['model']['profile'] == ('fp16' if args.profile == 'fp16' else 'fp32')
    else:
        assert loaded['model'] == loaded['requested']
    assert lib.gsv_load(engine, b'{"cudaGraph":true}') and b"removed" in lib.gsv_error()
    legacy = json.dumps(json.loads(model) | dict(cudaGraph=False)).encode()
    assert not lib.gsv_load(engine, legacy) and status()['created'] == loaded['created']
    print("loaded", loaded['model'], round(time.perf_counter()-start, 3), loaded['sessions'], flush=True)
    assert not lib.gsv_load(engine, model) and status()['created'] == loaded['created']
    first = run()
    assert first['progress'] == 100
    assert first['requested'] == loaded['requested']
    assert first['last']['backend'] == first['model']['backend']
    assert first['last']['profile'] == first['model']['profile']
    assert first['last']['steps'] == (args.steps if args.version=='v5turbo' else None)
    for _ in range(args.runs-1):
        warm = run()
        assert warm['model'] == first['model'] and warm['requested'] == first['requested']
        assert warm['last']['referenceHit'] and warm['created'] == first['created']
    if args.check_dit:
        assert args.version == 'v5turbo'
        # A zero threshold cannot hit. The first eight steps establish the baseline.
        job = dict(steps=16, ditCache='auto', ditThreshold=0)
        miss = run(**job)['last']
        assert miss['cacheHits'] == 0 and miss['cacheEligible'] * 2 == miss['evaluations'] > 0
        assert miss['cacheMinDrift'] >= 0 and miss['cacheThreshold'] == 0
        hit = run(**(job | dict(ditThreshold=1e6)))['last']
        assert hit['cacheHits'] == hit['cacheEligible'] == miss['cacheEligible']
        for options in [dict(ditWarmup=16), dict(ditCache='off'), dict(steps=8)]:
            idle = run(**(job | options))['last']
            assert idle['cacheHits'] == idle['cacheEligible'] == 0 and idle['cacheMinDrift'] is None
        first = status()
    assert lib.gsv_load(engine, b'{"version":"invalid"}') and status()['sessions'] == first['sessions']
    assert not lib.gsv_load(engine, b'{"version":"v2ProPlus"}')
    assert status()['model']['modelId'] == 'default'
    assert status()['requested']['backend'] == 'auto' and status()['model']['backend'] == 'cpu'
    assert not lib.gsv_unload(engine) and not status()['sessions']
    if os.name == 'posix':
        os.environ['GSV_MAX_RSS_MIB'] = '1'
        assert lib.gsv_load(engine, model) and status()['sessions'] == 0
        del os.environ['GSV_MAX_RSS_MIB']
    assert not lib.gsv_load(engine, b'{"version":"v2ProPlus"}'), lib.gsv_error()
    assert status()['model']['version'] == 'v2ProPlus'
finally:
    lib.gsv_destroy(engine)
