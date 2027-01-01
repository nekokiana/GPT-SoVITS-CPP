"""Check explicit Windows backend startup and loader lifetime without a GPU or model download."""
import ctypes as c
import json
import os
from pathlib import Path
import sys
import tempfile


def check(root):
    # Only the first graph path is inspected before provider registration fails.
    for version in ('gpt', 'v2ProPlus'):
        folder = root / version
        folder.mkdir()
        manifest = json.loads((Path(__file__).resolve().parents[1] / 'manifests' /
                               (version + '.json')).read_text(encoding='utf-8'))
        manifest['files'] = {}
        if version == 'gpt':
            (folder / 'stub.onnx').touch()
            manifest['files']['gpt'] = dict(file='stub.onnx', bytes=0)
        (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')

    kernel = c.WinDLL('kernel32')
    module = kernel.GetModuleHandleW
    module.argtypes, module.restype = [c.c_wchar_p], c.c_void_p
    loader = 'vulkan-1.dll'
    system = Path(os.environ['SystemRoot']) / 'System32' / loader
    initial = module(loader)
    os.environ.pop('GSV_WEBGPU_LIBRARY', None)
    lib = c.CDLL(str(Path(sys.argv[1]).resolve()))
    lib.gsv_create.argtypes, lib.gsv_create.restype = [c.c_char_p], c.c_void_p
    lib.gsv_load.argtypes, lib.gsv_load.restype = [c.c_void_p, c.c_char_p], c.c_int
    lib.gsv_error.argtypes, lib.gsv_error.restype = [], c.c_char_p
    lib.gsv_destroy.argtypes, lib.gsv_destroy.restype = [c.c_void_p], None

    def fail_load(engine, backend, expected):
        rc = lib.gsv_load(engine, json.dumps(dict(backend=backend)).encode())
        error = lib.gsv_error().decode()
        assert rc != 0 and expected in error, (backend, rc, error)

    engines = []
    try:
        for _ in range(2):
            engine = lib.gsv_create(str(root).encode())
            assert engine, lib.gsv_error()
            engines.append(engine)
        fail_load(engines[0], 'webgpu', 'GSV_WEBGPU_LIBRARY')
        assert module(loader) == initial
        for engine in engines:
            for _ in range(2):
                if system.is_file():
                    fail_load(engine, 'vulkan', 'GSV_WEBGPU_LIBRARY')
                    assert module(str(system))
                else:
                    fail_load(engine, 'vulkan', 'Cannot load vulkan-1.dll from System32')
        lib.gsv_destroy(engines.pop())
        if system.is_file():
            assert module(str(system))
    finally:
        for engine in engines:
            lib.gsv_destroy(engine)
    assert module(loader) == initial
    print('Windows provider startup passed, system Vulkan loader present:', system.is_file())


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as temp:
        check(Path(temp))
