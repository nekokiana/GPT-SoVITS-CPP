"""Package the installed upstream dictionaries. No network or user dictionaries."""

import ast
import gzip
import json
import re
import shutil
import subprocess
import tempfile
from importlib import metadata
from pathlib import Path

import numpy as np

from .bundle import Bundle


def compressed(data):
    return gzip.compress(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0)


def english(folder):
    words = {}
    for name in ("cmudict.rep", "cmudict-fast.rep", "engdict-hot.rep"):
        for line in (folder / name).read_text("utf8").splitlines():
            if not line or line.startswith(";;;"):
                continue
            word, *phones = line.split()
            if name == "engdict-hot.rep" or word.lower() not in words:
                words[word.lower()] = phones
    return words


def cantonese():
    from ToJyutping.Trie import root
    from text.cantonese import jyuping_to_initials_finals_tones

    entries = {}

    def visit(node, path):
        if node.v:
            syllables = node.v[0].jyutping.split()
            phones = jyuping_to_initials_finals_tones(syllables)[0]
            if phones:
                entries[path] = phones
        for char, child in node.items():
            visit(child, path + char)

    visit(root, "")
    return entries


def traditional_phrases(converter):
    """Export OpenCC's longest-match dictionary including boundaries with unchanged text."""
    import opencc

    root = Path(opencc.__file__).parent / "clib"
    executable = shutil.which("opencc_dict", path=str(root / "bin")) or shutil.which("opencc_dict")
    phrases = root / "share/opencc/STPhrases.ocd2"
    if not executable or not phrases.is_file():
        raise FileNotFoundError("Use the opencc Python wheel with STPhrases.ocd2 and opencc_dict")
    with tempfile.TemporaryDirectory() as tmp:
        table = Path(tmp) / "phrases.txt"
        subprocess.run([executable, "-i", str(phrases), "-o", str(table), "-f", "ocd2", "-t", "text"], check=True)
        words = sorted(row.partition("\t")[0] for row in table.read_text("utf8").splitlines() if row)
    return {word: result for word in words if len(word) == len(result := converter.convert(word))}


def mandarin(text):
    from opencc import OpenCC
    from text.tone_sandhi import ToneSandhi

    root = text / "G2PWModel"
    table = dict(row.split("\t") for row in (text / "opencpop-strict.txt").read_text("utf8").splitlines())
    corrections = {}
    for file in ["polyphonic.rep", "polyphonic-fix.rep"]:
        for line in (text / "g2pw" / file).read_text("utf8").splitlines():
            if line.strip():
                word, value = line.split(":", 1)
                corrections[word.strip()] = ast.literal_eval(value.strip())
    convert = json.loads((root / "bopomofo_to_pinyin_wo_tune_dict.json").read_text("utf8"))

    def pinyin(label):
        return convert[label[:-1]] + label[-1] if label[:-1] in convert else ""

    def read(name):
        return [row.split("\t") for row in (root / name).read_text("utf8").strip().splitlines()]

    mapped = {c: pinyin(label) for c, label in read("MONOPHONIC_CHARS.txt") if c not in "似攢"}
    poly = read("POLYPHONIC_CHARS.txt")
    labels = sorted({label for _, label in poly})
    characters = sorted({char for char, _ in poly})
    char_ids = {c: [i] for i, c in enumerate(characters)}
    for char, label in poly:
        char_ids[char].append(labels.index(label))
    for c in "一不和咋嗲剖差攢倒難奔勁拗肖瘙誒泊听噢":
        char_ids.pop(c, None)
    if len(labels) != 1305:
        raise ValueError("Expected the original 1305-label G2PW model")
    converter = OpenCC("s2tw")
    traditional = {char: converted for char in map(chr, range(0x4E00, 0xA000))
                   if (converted := converter.convert(char)) != char and len(converted) == 1}
    tones = ToneSandhi()
    sets = {}
    for node in ast.parse((text / "chinese2.py").read_text("utf8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in {"must_erhua", "not_erhua"}:
            sets[node.targets[0].id] = sorted(ast.literal_eval(node.value))
    phrases = traditional_phrases(converter)
    return {"traditional": traditional, "phrases": phrases, "phraseLimit": max(map(len, phrases)),
            "neutral": sorted(tones.must_neural_tone_words),
            "nonNeutral": sorted(tones.must_not_neural_tone_words),
            "syllables": table, "corrections": corrections, "mono": mapped,
            "poly": char_ids, "labels": list(map(pinyin, labels)), **sets}


def word_frequencies():
    folder = Path(metadata.distribution("jieba-fast").locate_file("jieba_fast"))
    terms = {}
    total = 0
    for row in (folder / "dict.txt").read_text("utf8").splitlines():
        word, frequency, tag = row.split()
        total += int(frequency)
        if all("\u4e00" <= c <= "\u9fff" for c in word):
            terms[word] = [int(frequency), tag]
    return {"terms": terms, "total": total, "limit": max(map(len, terms))}


def korean_rules():
    folder = Path(metadata.distribution("g2pk2").locate_file("g2pk2"))
    rows = (folder / "table.csv").read_text("utf-8-sig").splitlines()
    onsets = rows[0].split(",")[1:]
    pairs = {}
    for row in rows[1:]:
        coda, *entries = row.split(",")
        for onset, entry in zip(onsets, entries, strict=True):
            if entry:
                key = coda + (onset[-1] if onset.startswith("( ?)") else "")
                pairs[key] = entry.partition("(")[0].replace(r"\1", "|")
    phrases = []
    for row in (folder / "idioms.txt").read_text("utf8").splitlines():
        parts = row.partition("#")[0].strip().split("===")
        if len(parts) == 2 and all(re.fullmatch("[가-힣 ]+", item) for item in parts):
            phrases.append(parts)
    return {"pairs": pairs, "phrases": phrases}


def export_frontend(bundle: Bundle, text: Path, base: Path):
    import pyopenjtalk
    from text.symbols2 import symbols
    from text.zh_normalization.char_convert import t2s_dict
    from text.zh_normalization.num import COM_QUANTIFIERS

    vocab = json.loads((base / "chinese-roberta-wwm-ext-large/tokenizer.json").read_text("utf8"))["model"]["vocab"]
    bundle.data("vocabulary", "vocabulary.json", json.dumps(
        {"symbols": symbols, "vocab": vocab, "simplified": {k: v for k, v in t2s_dict.items() if k != v},
         "quantifiers": COM_QUANTIFIERS, "korean": korean_rules()}, ensure_ascii=False, separators=(",", ":")
    ).encode())
    bundle.data("en", "english.json.pack", compressed(english(text)))
    from .english import export_english

    export_english(bundle, text, compressed)
    bundle.data("yue", "cantonese.json.pack", compressed(cantonese()))
    lex = mandarin(text)
    bundle.data("zh", "mandarin.json.pack", compressed(lex))
    bundle.data("zh-words", "mandarin-words.json.pack", compressed(word_frequencies()))

    # The bundled UTF-8 MeCab trie and transition costs can be read directly in the browser.
    japanese = Path(pyopenjtalk.OPEN_JTALK_DICT_DIR.decode("utf8"))
    for key, name in [("ja", "sys.dic"), ("matrix", "matrix.bin")]:
        bundle.data(key, f"{name}.pack", gzip.compress((japanese / name).read_bytes(), compresslevel=5, mtime=0))
    license_text = ["\n".join((text / "cmudict.rep").read_text("utf8").splitlines()[:56]),
                    (japanese / "COPYING").read_text("utf8")]
    license_text.extend([
        "WordSegment, Copyright 2018 Grant Jenks. Apache License 2.0.",
        "Jieba word frequencies from jieba-fast, Sun Junyi and deepcs233 (MIT).",
        "Korean pronunciation rules adapted from g2pk2 and g2pK (Apache License 2.0).",
        "Simplified Chinese to Taiwan traditional phrase data generated with OpenCC (Apache License 2.0).",
        "NLTK averaged perceptron tagger (English).",
        "g2p-en by Kyubyong Park and Jongseok Kim. Original model converted to ONNX.",
    ])
    for package in ("ToJyutping", "g2p-en"):
        for entry in metadata.distribution(package).files or []:
            if "license" in entry.name.lower() and entry.locate().is_file():
                license_text.append(entry.locate().read_text("utf8"))
    bundle.data("licenses", "NOTICE.txt", "\n\n".join(license_text).encode())

    # G2PW already ships in ONNX. Copy it byte for byte, without the Python runtime.
    g2pw = bundle.dir / "g2pw.onnx"
    shutil.copyfile(text / "G2PWModel/g2pW.onnx", g2pw)
    bundle.add("g2pw", g2pw)
    if bundle.checks:
        import onnxruntime as ort

        word = "银行"
        index, *allowed = lex["poly"]["行"]
        mask = np.zeros((1, len(lex["labels"])), dtype=np.float32)
        mask[0, allowed] = 1
        ids = np.array([[vocab["[CLS]"], *[vocab[c] for c in word], vocab["[SEP]"]]], dtype=np.int64)
        feeds = {"input_ids": ids, "token_type_ids": np.zeros_like(ids),
                 "attention_mask": np.ones_like(ids), "phoneme_mask": mask,
                 "char_ids": np.array([index], dtype=np.int64), "position_ids": np.array([2], dtype=np.int64)}
        sess = ort.InferenceSession(str(g2pw), providers=["CPUExecutionProvider"])
        probs = sess.run(None, feeds)[0]
        assert lex["labels"][int(probs.argmax())] == "hang2"
        np.savez(bundle.checks / "g2pw.npz", **feeds, probs=probs)
