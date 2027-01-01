"""Time v5turbo C ABI requests in one resident engine per invocation (Python 3.10+)."""
import argparse
import csv
import ctypes as c
import hashlib
import io
import json
import math
import os
import statistics
import threading
import time
import wave
from pathlib import Path


class Bytes(c.Structure):
    _fields_ = [('data', c.c_void_p), ('size', c.c_size_t)]


class Result(c.Structure):
    _fields_ = [('wav', Bytes)] + [(k, c.c_uint32) for k in
                                   ('rate', 'seed', 'reused', 'hits', 'evaluations')]


def bind(path):
    lib = c.CDLL(str(path.resolve()))
    handle, string = c.c_void_p, c.c_char_p
    for name, result, params in [
        ('abi_version', c.c_uint, []), ('create', handle, [string]), ('error', string, []),
        ('status', string, [handle]), ('load', c.c_int, [handle, string]),
        ('synthesize', c.c_int, [handle, string, c.POINTER(Bytes), c.c_size_t, c.POINTER(Result)]),
        ('release', None, [c.POINTER(Result)]), ('unload', c.c_int, [handle]),
        ('destroy', None, [handle]),
    ]:
        fn = getattr(lib, 'gsv_' + name)
        fn.restype, fn.argtypes = result, params
    if lib.gsv_abi_version() != 1:
        raise RuntimeError('Expected GSV ABI 1')
    return lib


class DedicatedMemory:
    """Optional Windows PDH counter across all adapters, separate from NVML GPU 0."""
    class Item(c.Structure):
        # PDH_FMT_COUNTERVALUE_ITEM_W with the PDH_FMT_LARGE union member on x64.
        _fields_ = [('name', c.c_wchar_p), ('status', c.c_uint32), ('value', c.c_int64)]

    def __init__(self, enabled):
        self.query = c.c_void_p()
        self.counter = c.c_void_p()
        self.prefix = f'pid_{os.getpid()}_'
        if not enabled or os.name != 'nt' or c.sizeof(c.c_void_p) != 8:
            return
        try:
            self.dll = c.WinDLL('pdh.dll', winmode=0x800)
            if self.dll.PdhOpenQueryW(None, 0, c.byref(self.query)):
                return
            path = r'\GPU Process Memory(*)\Dedicated Usage'
            if self.dll.PdhAddEnglishCounterW(self.query, path, 0, c.byref(self.counter)):
                self.close()
        except (AttributeError, OSError):
            self.close()

    def read(self):
        if not self.query or self.dll.PdhCollectQueryData(self.query):
            return None
        get = self.dll.PdhGetFormattedCounterArrayW
        size, count = c.c_uint32(), c.c_uint32()
        flags = 0x400 | 0x1000 | 0x8000  # LARGE, NOSCALE, NOCAP100
        get(self.counter, flags, c.byref(size), c.byref(count), None)
        if not 0 < size.value <= 16 * 1024 * 1024:
            return None
        buf = c.create_string_buffer(size.value)
        if get(self.counter, flags, c.byref(size), c.byref(count), buf):
            return None
        items = c.cast(buf, c.POINTER(self.Item))
        values = [item.value for item in items[:count.value] if item.status in (0, 1)
                  and item.name and item.name.lower().startswith(self.prefix) and item.value >= 0]
        return round(sum(values) / 1048576, 2) if values else None

    def close(self):
        if self.query:
            self.dll.PdhCloseQuery(self.query)
            self.query = c.c_void_p()


def measure(call, sample):
    # Sampling is outside the timed thread. End the monitor before releasing the handle.
    samples = []
    stop = threading.Event()

    def monitor():
        while not stop.wait(.02):
            samples.append(sample())

    samples.append(sample())
    watcher = threading.Thread(target=monitor)
    watcher.start()
    try:
        start = time.perf_counter()
        call()
        elapsed = (time.perf_counter() - start) * 1000
    finally:
        stop.set()
        watcher.join()
    samples.append(sample())
    stats = {'wallMs': round(elapsed, 3), 'samples': len(samples)}
    for key in samples[-1]:
        valid = [row[key] for row in samples if row[key] is not None]
        stats[key + 'Peak'] = max(valid, default=None)
        stats[key + 'After'] = samples[-1][key]
    return stats


def synth(lib, engine, request, clip, sample):
    out = Result()
    raw = json.dumps(request).encode()

    def call():
        if lib.gsv_synthesize(engine, raw, c.byref(clip), 1, c.byref(out)):
            raise RuntimeError(lib.gsv_error().decode())

    try:
        stats = measure(call, sample)
        if out.reused or out.seed != request['seed'] or out.rate != 48000:
            raise RuntimeError('Unexpected semantic reuse, seed or sample rate')
        data = c.string_at(out.wav.data, out.wav.size)
        with wave.open(io.BytesIO(data)) as wav:
            frames = wav.getnframes()
            pcm = wav.readframes(frames)
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (48000, 1, 2):
                raise RuntimeError('Bad WAV format')
            if not any(pcm) or len(pcm) != frames * 2:
                raise RuntimeError('Truncated or silent WAV')
        return stats, data
    finally:
        lib.gsv_release(c.byref(out))


def summary(rows):
    groups = {}
    for row in rows:
        if row['round']:
            key = tuple(row[k] for k in ('case', 'backend', 'profile', 'ditCache'))
            groups.setdefault(key, []).append(row)
    for (case, backend, profile, cache), group in groups.items():
        times = sorted(r['latencyMs'] for r in group)
        yield dict(case=case, backend=backend, profile=profile, ditCache=cache, runs=len(times),
                   medianMs=statistics.median(times), p95Ms=times[math.ceil(.95 * len(times)) - 1],
                   medianSpeed=statistics.median(r['speed'] for r in group),
                   distinctWav=len({r['sha256'] for r in group}),
                   **{k: max((r[k] for r in group if r[k] is not None), default=None)
                      for k in group[0] if k.endswith('Peak')})


def benchmark(args, lib, engine, memory):
    def status():
        return json.loads(lib.gsv_status(engine))

    def sample():
        d = status()['device']
        return dict(rssMiB=d.get('rssMiB'), gpu0MiB=d.get('gpuUsedMiB'),
                    pidDedicatedMiB=memory.read())

    cases = json.loads(args.cases.read_text(encoding='utf-8-sig'))
    if not isinstance(cases, list) or not cases:
        raise ValueError('Expected a non-empty JSON array of test cases')
    model = dict(version='v5turbo', backend=args.backend, profile=args.profile)
    meta = dict(requested=model, steps=args.steps, runs=args.runs, cache=args.cache,
                librarySha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
                casesSha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(),
                before=status()['device'], pid=os.getpid())

    def save_meta():
        (args.output / 'run.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    def load():
        if lib.gsv_load(engine, json.dumps(model).encode()):
            raise RuntimeError(lib.gsv_error().decode())

    save_meta()
    meta['load'] = measure(load, sample)
    meta['loaded'] = status()['model']
    save_meta()
    print('Loaded', meta['loaded'], meta['load'], flush=True)
    rows = []
    with (args.output / 'requests.csv').open('w', encoding='utf-8-sig', newline='') as f:
        for index, case in enumerate(cases, 1):
            reference = (args.cases.parent / case['reference']).read_bytes()
            buf = c.create_string_buffer(reference)
            clip = Bytes(c.addressof(buf), len(reference))
            request = dict(prompt=case['prompt'], promptLang=case['promptLang'], text=case['text'],
                           targetLang='all_zh', seed=case['seed'], steps=args.steps, freeze=False,
                           speed=1, pause=.3, topK=15, topP=1, temperature=1, repetition=1.35,
                           useG2pw=True, cfg=0, ditFront=-1, ditThreshold=.02, ditWarmup=8,
                           ditDownsample=4)
            for repeat in range(args.runs + 1):
                for mode in (args.cache if repeat else args.cache[:1]):
                    request['ditCache'] = mode
                    timing, data = synth(lib, engine, request, clip, sample)
                    s = status()
                    active, last = s['model'], s['last']
                    if args.backend != 'auto' and active != meta['loaded']:
                        raise RuntimeError('Backend changed during a manual run')
                    if args.backend != 'auto' and (active['backend'], active['profile']) != (
                            args.backend, args.profile):
                        raise RuntimeError('Requested configuration was not applied')
                    if last['steps'] != args.steps or (repeat and not last['referenceHit']):
                        raise RuntimeError('Unexpected step count or reference cache miss')
                    row = dict(case=index, round=repeat, ditCache=mode, backend=active['backend'],
                               profile=active['profile'], sessions=s['sessions'], created=s['created'],
                               **timing, **{k: last[k] for k in (
                                   'latencyMs', 'audioSeconds', 'speed', 'rtf', 'referenceHit', 'seed',
                                   'cacheHits', 'cacheEligible', 'cacheMinDrift', 'evaluations')},
                               referenceSha256=hashlib.sha256(reference).hexdigest(),
                               sha256=hashlib.sha256(data).hexdigest())
                    if not rows:
                        writer = csv.DictWriter(f, fieldnames=row)
                        writer.writeheader()
                    rows.append(row)
                    writer.writerow(row)
                    f.flush()
                    if args.wav and repeat == 1:
                        (args.output / f'{index:02d}-{mode}.wav').write_bytes(data)
                    print(index, repeat, mode, active['backend'], active['profile'],
                          round(last['latencyMs'], 2), 'ms', flush=True)
    if lib.gsv_unload(engine) or status()['sessions']:
        raise RuntimeError('Engine did not unload')
    meta['afterUnload'] = sample()
    meta['hot'] = list(summary(rows))
    save_meta()
    for result in meta['hot']:
        print(result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('library', 'models', 'cases', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--backend', choices=['cpu', 'cuda', 'tensorrt', 'webgpu', 'vulkan', 'auto'],
                   required=True)
    p.add_argument('--profile', choices=['standard', 'fp32', 'fp16'], default='fp32')
    p.add_argument('--steps', type=int, choices=[4, 8, 16, 32], default=16)
    p.add_argument('--runs', type=int, default=3, help='Hot repetitions per mode and case')
    p.add_argument('--cache', choices=['auto', 'off'], nargs='+', default=['auto', 'off'])
    p.add_argument('--wav', action='store_true', help='Save first hot WAV per case and mode locally')
    args = p.parse_args()
    if args.runs < 1 or len(set(args.cache)) != len(args.cache):
        p.error('Use positive runs and distinct cache modes')
    args.output.mkdir(parents=True, exist_ok=False)
    lib = bind(args.library)
    engine = lib.gsv_create(str(args.models.resolve()).encode())
    if not engine:
        raise RuntimeError(lib.gsv_error().decode())
    try:
        memory = DedicatedMemory(args.backend != 'cpu')
        try:
            benchmark(args, lib, engine, memory)
        finally:
            memory.close()
    finally:
        lib.gsv_destroy(engine)


if __name__ == '__main__':
    main()
