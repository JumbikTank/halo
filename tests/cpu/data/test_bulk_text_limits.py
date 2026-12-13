"""Arrow lists can span chunks, but a single row cannot straddle a chunk boundary."""

import numpy as np
import pyarrow as pa
import pytest

from halo.data.preprocessed import bulk_text_bake


def test_full_chunks_keep_empty_rows_and_nonzero_origin(monkeypatch):
    monkeypatch.setattr(bulk_text_bake, "_MAX_CHUNK_VALUES", 3)
    offsets = np.array([1, 4, 4, 6, 7, 7, 8], dtype=np.int64)
    column = bulk_text_bake._list_column(offsets, np.arange(8, dtype=np.int32), pa.int32())
    column.validate(full=True)
    assert column.to_pylist() == [[1, 2, 3], [], [4, 5], [6], [], [7]]


@pytest.mark.parametrize(("bounds", "row"), [([0, 4], 0), ([0, 2, 2, 6, 7], 2)])
def test_oversized_row_has_no_legal_chunk_boundary(monkeypatch, bounds, row):
    monkeypatch.setattr(bulk_text_bake, "_MAX_CHUNK_VALUES", 3)
    with pytest.raises(OverflowError, match=rf"Row {row} .*3 values"):
        bulk_text_bake._list_column(np.array(bounds, dtype=np.int64), np.ones(bounds[-1], dtype=np.int8), pa.int8())
