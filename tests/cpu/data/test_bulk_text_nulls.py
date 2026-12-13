"""A null string can occupy a nonempty slot; Arrow does not specify the bytes inside it."""

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from datasets.table import InMemoryTable

from halo.data.preprocessed.bulk_text_bake import _text_column


@pytest.mark.parametrize(("kind", "dtype"), [(pa.string(), np.int32), (pa.large_string(), np.int64)])
@pytest.mark.parametrize("payload", [b"", b"hidden", b"\xff\xfe", b"\x80" * 32769])
@pytest.mark.parametrize("many", [False, True])
def test_null_spans_are_empty_before_encoding(kind, dtype, payload, many):
    # Slice away the prefix and tail. The first retained row holds a two-byte character.
    n = 3 + len(payload)
    offsets = np.array([0, 1, 3, n, n, n + 2, n + 3], dtype=dtype)
    raw = b"#\xc3\xa9" + payload + b"cd!"
    buffers = [pa.py_buffer(b"\x3b"), pa.py_buffer(offsets), pa.py_buffer(raw)]
    chunk = pa.Array.from_buffers(kind, 6, buffers).slice(1, 4)
    chunk.validate(full=True)
    chunks = [pa.array(["x"], kind), chunk, pa.array([], kind), chunk] if many else [chunk]
    data = Dataset(InMemoryTable(pa.table({"text": pa.chunked_array(chunks)})))
    joined, bounds = _text_column(data, "text", 2)
    joined.validate(full=True)
    expected = ["é", "", "", "cd"]
    assert joined.to_pylist() == (["x", *expected, *expected] if many else expected)
    assert bounds.tolist() == ([0, 1, 3, 3, 3, 5, 7, 7, 7, 9] if many else [0, 2, 2, 2, 4])
