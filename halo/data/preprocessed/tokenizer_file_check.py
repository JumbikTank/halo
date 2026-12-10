"""The bulk bake's check on a ``tokenizer.json``, run as a script in a child process (``python tokenizer_file_check.py
<tokenizer.json>``) so that it overlaps the parent's gigatoken encode; it imports tokenizers alone. It loads the file,
reads a pickled list of probe texts from stdin, and writes back a pickled report: the added tokens (id to their
flags), whether gigatoken encodes the model (:func:`gigatoken_family`), whether the file sets truncation or padding,
and the backend's ids, without special tokens, for the probes and every added token in context."""

import pickle
import sys
from typing import BinaryIO

from tokenizers import Tokenizer
from tokenizers.models import BPE


def gigatoken_family(backend: Tokenizer) -> bool:
    """A BPE model gigatoken encodes: byte-level (a ``ByteLevel`` pre-tokenizer) or with byte fallback."""
    model = backend.model
    if not isinstance(model, BPE):
        return False
    if model.byte_fallback:
        return True
    pre_tokenizer = backend.pre_tokenizer
    return pre_tokenizer is not None and b'"ByteLevel"' in pre_tokenizer.__getstate__()


def report(path: str, probes_in: BinaryIO, report_out: BinaryIO) -> None:
    backend = Tokenizer.from_file(path)
    added = {index: token.__getstate__() for index, token in backend.get_added_tokens_decoder().items()}
    probes = pickle.load(probes_in) + [f"x{token['content']}y {token['content']}\n" for token in added.values()]
    expected = [encoding.ids for encoding in backend.encode_batch(probes, add_special_tokens=False)]
    padded = backend.truncation is not None or backend.padding is not None
    family = gigatoken_family(backend)
    pickle.dump(
        {"added": added, "family": family, "padded": padded, "probes": probes, "expected": expected}, report_out
    )


if __name__ == "__main__":
    report(sys.argv[1], sys.stdin.buffer, sys.stdout.buffer)
