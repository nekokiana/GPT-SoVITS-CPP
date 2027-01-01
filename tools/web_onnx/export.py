"""Run from the repository root with python -m tools.web_onnx.export."""

import argparse
import gc
import os
import sys
from pathlib import Path

import torch

from .bundle import Bundle
from .semantic import export_bert, export_gpt, export_hubert

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = Path(os.environ.get("GSV_UPSTREAM", ROOT.parent / "GPT-SoVITS")).expanduser().resolve()
SOURCE = UPSTREAM / "GPT_SoVITS"
sys.path.insert(0, str(SOURCE))
sys.path.insert(1, str(SOURCE / "eres2net"))
sys.path.insert(2, str(UPSTREAM))
TARGETS = ("gpt", "v2ProPlus", "v5turbo")
COMPONENTS = {
    "gpt": {"gpt", "hubert", "bert", "frontend"},
    "v2ProPlus": {"acoustic"},
    "v5turbo": {"acoustic", "dit", "vocoder"},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=SOURCE / "pretrained_models")
    parser.add_argument("--out", type=Path, default=ROOT / "models")
    parser.add_argument("--checks", type=Path, help="Write PyTorch test vectors outside the public model folder")
    parser.add_argument("--target", choices=TARGETS, nargs="+", default=TARGETS)
    parser.add_argument("--only", choices=sorted(set.union(*COMPONENTS.values())),
                        nargs="+", help="Refresh selected components of an existing export")
    parser.add_argument("--gpt", type=Path, help="GPT checkpoint with config and weight")
    parser.add_argument("--sovits", type=Path, help="SoVITS checkpoint for one acoustic target")
    args = parser.parse_args()
    if args.sovits and len(set(args.target) - {"gpt"}) != 1:
        parser.error("--sovits requires exactly one acoustic version in --target")
    if args.gpt and "gpt" not in args.target:
        parser.error("Include gpt in --target")
    if not (SOURCE / "module/models_v5.py").is_file():
        parser.error("Set GSV_UPSTREAM to a GPT-SoVITS checkout containing GPT_SoVITS/module/models_v5.py")
    if args.only and set(args.only) - set.union(*(COMPONENTS[name] for name in args.target)):
        parser.error("Selected component does not belong to the requested targets")
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    torch.manual_seed(1234)
    base = args.models
    for name in args.target:
        if args.only and not COMPONENTS[name].intersection(args.only):
            continue
        bundle = Bundle(args.out, name, args.checks, resume=bool(args.only))
        if name == "gpt":
            for key, fn, path in [
                ("gpt", export_gpt, args.gpt or base / "s1v3.ckpt"),
                ("hubert", export_hubert, base / "chinese-hubert-base"),
                ("bert", export_bert, base / "chinese-roberta-wwm-ext-large"),
            ]:
                if not args.only or key in args.only:
                    if key == "gpt":
                        fn(bundle, path, base / "s1v3.ckpt")
                    else:
                        fn(bundle, path)
                    gc.collect()
            if not args.only or "frontend" in args.only:
                from .frontend import export_frontend

                export_frontend(bundle, SOURCE / "text", base)
        else:
            from .acoustic import export_acoustic

            export_acoustic(bundle, name, base, args.only, args.sovits)
        bundle.finish()
        gc.collect()


if __name__ == "__main__":
    main()
