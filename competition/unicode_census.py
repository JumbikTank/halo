"""python competition/unicode_census.py sample.parquet [local_model_dir]

Use the output of preparation.py fetch. The optional check compares all IDs
of the flagged rows before EOS or packing. No remote code or model weights.
"""
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# Reference preparation.py: first 100,000 texts, length in bytes encoded as a little-endian uint64.
PIN = '387c4828c71b4461d730216b73216f3bd748445a3dada02bd49e5a1d554933c5'
UNASSIGNED = r'[^\p{L}\p{M}\p{N}\p{P}\p{S}\p{Z}\p{C}]'
DRIFT = UNASSIGNED + r'|\x{0295}'


def census(path):
    sha = hashlib.sha256()
    total = n_unassigned = n_changed = 0
    selected = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=['text']):
        text = batch.column(0)
        if text.null_count or text.type not in (pa.string(), pa.large_string()):
            raise ValueError('expected non-null UTF-8 strings')
        _, bounds, data = text.buffers()
        dtype = np.int64 if pa.types.is_large_string(text.type) else np.int32
        offsets = np.frombuffer(bounds, dtype=dtype, count=len(text) + 1, offset=text.offset * np.dtype(dtype).itemsize)
        payload = memoryview(data)
        start = int(offsets[0])
        for end in offsets[1:]:
            stop = int(end)
            sha.update((stop - start).to_bytes(8, 'little'))
            sha.update(payload[start:stop])
            start = stop
        n_changed += pc.sum(pc.match_substring(text, '\u0295')).as_py()
        n_unassigned += pc.sum(pc.match_substring_regex(text, UNASSIGNED)).as_py()
        for i in pc.indices_nonzero(pc.match_substring_regex(text, DRIFT)).to_pylist():
            selected.append((total + i, text[i].as_py()))
        total += len(text)
    if total != 100_000 or sha.hexdigest() != PIN:
        raise ValueError(f'wrong sample: {total} documents, text_sha256={sha.hexdigest()}')
    return {'pyarrow': version('pyarrow'), 'text_sha256': sha.hexdigest(), 'documents': total,
            'with_re2_unassigned': n_unassigned, 'with_u0295': n_changed, 'with_either': len(selected)}, selected


def compare_ids(rows, directory):
    import awkward as ak
    import gigatoken
    from transformers import AutoTokenizer

    model = Path(directory)
    tokenizer = (model / 'tokenizer.json').read_bytes()
    standard = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    fast = gigatoken.Tokenizer.from_json(tokenizer.decode())
    strings = [s for _, s in rows]
    encoded = fast.encode_batch(ak.Array(strings)).to_list()
    sha = hashlib.sha256()
    for (i, s), ids in zip(rows, encoded, strict=True):
        want = standard(s, add_special_tokens=False, truncation=False)['input_ids']
        if ids != want:
            raise ValueError(f'IDs differ at document {i}')
        data = np.asarray(ids, dtype='<i4').tobytes()
        sha.update(len(data).to_bytes(8, 'little'))
        sha.update(data)
    witness = 'ʕˠჀa'
    return {'tokenizer_sha256': hashlib.sha256(tokenizer).hexdigest(), 'matched': len(rows),
            'tokens': sum(map(len, encoded)), 'ids_sha256': sha.hexdigest(),
            'synthetic_witness_differs': fast.encode_batch(ak.Array([witness])).to_list()[0]
            != standard(witness, add_special_tokens=False, truncation=False)['input_ids']}


if __name__ == '__main__':
    result, flagged = census(sys.argv[1])
    if len(sys.argv) > 2:
        result['verify'] = compare_ids(flagged, sys.argv[2])
    print(json.dumps(result, indent=2))
