"""Measure complete CLI requests, including model initialization and WAV output."""
import argparse
import hashlib
import os
import statistics
import subprocess
import tempfile
import time
import wave
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('cli', type=Path)
parser.add_argument('models', type=Path)
parser.add_argument('reference', type=Path)
parser.add_argument('prompt')
parser.add_argument('--runs', type=int, default=3)
parser.add_argument('--backends', nargs='+', default=['baseline', 'cuda'],
                    choices=['cpu', 'baseline', 'cuda', 'vulkan', 'webgpu'])
parser.add_argument('--steps', type=int, default=4)
args = parser.parse_args()
if args.runs < 1:
    parser.error('runs must be positive')
with tempfile.TemporaryDirectory() as folder:
    dest = Path(folder) / 'result.wav'
    for version, rate in [('v2ProPlus', 32000), ('v5turbo', 48000)]:
        times = {key: [] for key in args.backends}
        for i in range(args.runs):
            for key in args.backends[::(-1 if i % 2 else 1)]:
                env = os.environ.copy()
                env.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')
                env.pop('GSV_CUDA_BASELINE', None)
                if key == 'baseline':
                    env['GSV_CUDA_BASELINE'] = '1'
                start = time.perf_counter()
                subprocess.run([args.cli.resolve(), '--models', args.models, '--version', version,
                                '--reference', args.reference, '--prompt', args.prompt, '--promptLang', 'en',
                                '--text', '你好，今天天气很好。', '--seed', '5213', '--output', dest,
                                '--overwrite', '--backend', 'cuda' if key == 'baseline' else key,
                                '--steps', str(args.steps)], env=env, stdout=subprocess.DEVNULL, check=True)
                elapsed = time.perf_counter() - start
                with wave.open(str(dest), 'rb') as f:
                    data = f.readframes(f.getnframes())
                    assert f.getframerate() == rate and len(data) > 2000 and any(data)
                times[key].append(elapsed)
                print(version, key, round(elapsed, 3), len(data), hashlib.sha256(data).hexdigest()[:16], flush=True)
        for key, values in times.items():
            print(version, key, 'median', round(statistics.median(values), 3), flush=True)
