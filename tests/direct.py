"""Exercise the public C ABI without the CLI or HTTP server."""
import ctypes as c
import io
import json
import sys
import wave
from pathlib import Path

class Bytes(c.Structure):
    _fields_ = [('data', c.c_void_p), ('size', c.c_size_t)]

class Result(c.Structure):
    _fields_ = [('wav', Bytes)] + [(key, c.c_uint32) for key in ('rate','seed','reused','hits','evaluations')]

lib = c.CDLL(sys.argv[1])
lib.gsv_create.argtypes = [c.c_char_p]
lib.gsv_create.restype = c.c_void_p
lib.gsv_error.restype = c.c_char_p
lib.gsv_synthesize.argtypes = [c.c_void_p,c.c_char_p,c.POINTER(Bytes),c.c_size_t,c.POINTER(Result)]
lib.gsv_release.argtypes = [c.POINTER(Result)]
lib.gsv_release.restype = None
lib.gsv_destroy.argtypes = [c.c_void_p]
lib.gsv_destroy.restype = None
engine = lib.gsv_create(sys.argv[2].encode())
assert engine, lib.gsv_error()
raw = Path(sys.argv[3]).read_bytes()
buf = c.create_string_buffer(raw)
clip = Bytes(c.addressof(buf),len(raw))
def synth(**options):
    result = Result()
    request = json.dumps(dict(text='你好，今天天气很好。',seed=5213) | options).encode()
    rc = lib.gsv_synthesize(engine,request,c.byref(clip),1,c.byref(result))
    if rc:
        raise RuntimeError(lib.gsv_error().decode())
    try:
        wav = c.string_at(result.wav.data,result.wav.size)
        with wave.open(io.BytesIO(wav)) as f:
            assert result.rate == (48000 if options.get("version") == "v5turbo" else 32000)
            assert f.getframerate() == result.rate and f.getnframes() > 1000
            assert any(f.readframes(f.getnframes()))
            print(options.get("version", "v2ProPlus"), options.get("targetLang", "all_zh"),
                  result.rate, f.getnframes(), result.reused, result.hits, result.evaluations, flush=True)
        return len(wav),result.reused
    finally:
        lib.gsv_release(c.byref(result))
        assert not result.wav.data
try:
    first,_ = synth()
    faster,reused = synth(freeze=True,speed=1.5)
    assert reused and faster < first
    synth(version='v5turbo',promptLang='en',prompt=sys.argv[4],cfg=0.25,steps=16,ditCache='f4',ditThreshold=0.05)
    for lang,text in [('ja','こんにちは。'),('ko','안녕하세요.'),('yue','你好世界。'),('en','Hello world.')]:
        synth(text=text,targetLang=lang)
finally:
    lib.gsv_destroy(engine)
