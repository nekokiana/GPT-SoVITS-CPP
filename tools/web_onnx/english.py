"""English OOV prediction and dictionary data from the original Python frontend."""

import ast
import json
import pickle
import warnings
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .bundle import Bundle


class PronunciationModel(nn.Module):
    """g2p-en's GRU encoder and 20-step greedy decoder, for a single unknown word."""

    def __init__(self, checkpoint):
        super().__init__()
        with np.load(checkpoint, allow_pickle=False) as data:
            weights = {name: torch.from_numpy(value) for name, value in data.items()}
        self.register_buffer("input", weights["enc_emb"])
        self.register_buffer("output", weights["dec_emb"])
        self.register_buffer("start", torch.tensor([2]))
        hidden = weights["enc_w_hh"].shape[1]
        self.encoder = nn.GRU(self.input.shape[1], hidden)
        self.decoder = nn.GRUCell(self.output.shape[1], hidden)
        self.final = nn.Linear(hidden, self.output.shape[0])
        for module, prefix, suffix in [(self.encoder, "enc_", "_l0"), (self.decoder, "dec_", "")]:
            module.load_state_dict({
                name + "_" + kind + suffix: weights[prefix + name[0] + "_" + kind]
                for name in ["weight", "bias"] for kind in ["ih", "hh"]
            })
        self.final.load_state_dict({"weight": weights["fc_w"], "bias": weights["fc_b"]})

    def forward(self, letters):
        x = torch.index_select(self.input, 0, letters).unsqueeze(1)
        _, state = self.encoder(x)
        hidden = state[0]
        token = self.start
        sequence = []
        for _ in range(20):
            hidden = self.decoder(torch.index_select(self.output, 0, token), hidden)
            token = self.final(hidden).argmax(1)
            sequence.append(token)
        return torch.cat(sequence).int()


class _NameDictionary(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("Only primitive name dictionary data is supported")


def _labels(package: Path):
    # Importing g2p_en can trigger NLTK downloads. Read only its literal label list.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        parsed = ast.parse((package / "g2p.py").read_text("utf8"))
    for node in ast.walk(parsed):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and getattr(node.targets[0], "attr", "") == "phonemes" and isinstance(node.value, ast.BinOp)):
            return ast.literal_eval(node.value.left) + ast.literal_eval(node.value.right)
    raise ValueError("Unsupported g2p-en phoneme table; use g2p-en 2.1.0")


def export_english(bundle: Bundle, source: Path, compressed):
    from wordsegment import Segmenter

    package = Path(metadata.distribution("g2p-en").locate_file("g2p_en"))
    model = PronunciationModel(package / "checkpoint20.npz")
    symbols = _labels(package)
    assert len(symbols) == model.output.size(0)
    with (source / "namedict_cache.pickle").open("rb") as stream:
        names = {name: readings[0] for name, readings in _NameDictionary(stream).load().items() if readings}

    homographs = {}
    for line in (package / "homographs.en").read_text("utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        word, first, second, tag = line.split("|")
        homographs[word.lower()] = [first.split(), second.split(), tag]
    homographs["read"] = [["R", "IY1", "D"], ["R", "EH1", "D"], "VBP"]
    homographs["complex"] = ["K AH0 M P L EH1 K S".split(), "K AA1 M P L EH0 K S".split(), "JJ"]
    bundle.data("en-extra", "english-extra.json.pack", compressed({
        "symbols": symbols, "names": names, "homographs": homographs,
    }))
    counts = {
        "unigrams": Segmenter.parse(Segmenter.UNIGRAMS_FILENAME),
        "bigrams": Segmenter.parse(Segmenter.BIGRAMS_FILENAME),
        "total": Segmenter.TOTAL, "limit": Segmenter.LIMIT,
    }
    bundle.data("en-counts", "english-counts.json.pack", compressed(counts))

    tagger_name = "averaged_perceptron_tagger_eng"
    tagger = source.parents[1] / "runtime/nltk_data/taggers" / tagger_name
    if not tagger.exists():
        import nltk

        try:
            tagger = Path(str(nltk.data.find("taggers/" + tagger_name)))
        except LookupError:
            pass
    if tagger.is_dir():
        data = {key: json.loads((tagger / f"{tagger_name}.{key}.json").read_text("utf8"))
                for key in ["weights", "tagdict", "classes"]}
        bundle.data("en-pos", "english-tagger.json.pack", compressed(data))
    else:
        print("NLTK tagger data not installed; using dictionary defaults for homographs", flush=True)
        bundle.meta["files"].pop("en-pos", None)

    def example(word):
        return (torch.tensor([ord(ch) - 94 for ch in word] + [2], dtype=torch.int32),)

    bundle.graph("en-g2p", model, ["letters"], ["phones"], {"letters": {0: "characters"}},
                 example("sovits"), example("phonemizer"))
