"""A local parquet file read on several threads. pyarrow decodes a column chunk on one thread, so each large flat string
column chunk is cut into windows of whole pages, each window given a footer of its own over the file's bytes and
decoded by pyarrow's own reader, the windows in parallel. A layout it does not recognize is read by
``pq.read_table``."""

from __future__ import annotations

import struct
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

# A string column smaller than this per row group (decoded) is read whole, with the file's other columns.
_WINDOWED_CHUNK_BYTES = 32 << 20
# Windows per thread, so pages of uneven sizes still spread over the threads.
_WINDOWS_PER_THREAD = 3
# Thrift compact protocol types, then parquet.thrift's page types and enums.
_I32, _I64, _BINARY, _LIST, _STRUCT = 5, 6, 8, 9, 12
_DATA_PAGE, _DICTIONARY_PAGE, _DATA_PAGE_V2 = 0, 2, 3
_BYTE_ARRAY, _UTF8, _REQUIRED, _OPTIONAL = 6, 0, 0, 1
_ENCODINGS = {"PLAIN": 0, "PLAIN_DICTIONARY": 2, "RLE": 3, "BIT_PACKED": 4, "RLE_DICTIONARY": 8}
_DICTIONARY_ENCODINGS = (2, 8)
_CODECS = {"UNCOMPRESSED": 0, "SNAPPY": 1, "GZIP": 2, "BROTLI": 4, "ZSTD": 6, "LZ4_RAW": 7}


def read_table_parallel(path: str, threads: int, while_decoding: Callable[[], object] | None = None) -> pa.Table:
    """``pq.read_table(path)``'s rows, columns and schema, each large flat string column chunk decoded in windows on
    ``threads`` threads. ``while_decoding`` is called once every window's decode has entered pyarrow's reader, which
    holds no GIL, so a call that holds it runs alongside: then the windows are one round on all threads but one."""
    if threads > 1:
        with pa.memory_map(path) as mapped:
            source = mapped.read_buffer()
        try:
            return _read_windowed(source, threads, while_decoding)
        except (ValueError, IndexError, KeyError, pa.ArrowException):
            pass
    return pq.read_table(path)


def _read_windowed(source: pa.Buffer, threads: int, while_decoding: Callable[[], object] | None) -> pa.Table:
    parquet = pq.ParquetFile(pa.BufferReader(source))
    metadata, schema = parquet.metadata, parquet.schema_arrow
    if metadata.num_columns != len(schema.names) or any(
        parquet.schema.column(index).path != name for index, name in enumerate(schema.names)
    ):
        raise ValueError("not a flat schema")
    groups = [metadata.row_group(group) for group in range(metadata.num_row_groups)]
    windowed = [
        index
        for index, field in enumerate(schema)
        if field.type == pa.string()
        and parquet.schema.column(index).max_repetition_level == 0
        and all(group.column(index).total_uncompressed_size >= _WINDOWED_CHUNK_BYTES for group in groups)
    ]
    if not windowed or not groups:
        raise ValueError("no large flat string column")
    view = memoryview(source).cast("B")
    # Under a call holding the GIL, one round of windows (a window decoding after it would wait for it), one thread
    # left to that call and one to the other columns.
    count = max(1, threads - 2) if while_decoding else threads * _WINDOWS_PER_THREAD
    plans = {
        index: [
            (rows, _window_file(source, group.column(index), parquet.schema.column(index), window))
            for group in groups
            for rows, window in ((window[3], window) for window in _windows(view, group.column(index), count))
        ]
        for index in windowed
    }
    rest = [name for index, name in enumerate(schema.names) if index not in plans]
    entered = threading.Semaphore(0)
    workers = threads - 1 if while_decoding else threads
    with ThreadPoolExecutor(workers, thread_name_prefix="parquet-window") as pool:
        others = pool.submit(_read_entered, entered, parquet, rest)
        decoded = {
            index: [pool.submit(_read_window, entered, window, rows) for rows, window in plan]
            for index, plan in plans.items()
        }
        if while_decoding is not None:
            for _ in range(min(workers, 1 + sum(len(plan) for plan in plans.values()))):
                entered.acquire()
            while_decoding()
        arrays = {index: pa.chunked_array([job.result() for job in jobs]) for index, jobs in decoded.items()}
        rest_table = others.result()
    columns = [
        arrays[index] if index in arrays else rest_table.column(name) for index, name in enumerate(schema.names)
    ]
    return pa.Table.from_arrays(columns, schema=schema)


def _read_entered(entered: threading.Semaphore, parquet: pq.ParquetFile, columns: list[str]) -> pa.Table:
    entered.release()
    return parquet.read(columns=columns, use_threads=False)


def _read_window(entered: threading.Semaphore, window: pq.ParquetFile, rows: int) -> pa.Array:
    """One window's pages (:func:`_window_file`), read by pyarrow's reader once ``entered`` is released."""
    entered.release()
    column = window.read(use_threads=False).column(0)
    if len(column) != rows or column.type != pa.string():
        raise ValueError("a window decoded to the wrong shape")
    return column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()


def _windows(view: memoryview, chunk: pq.ColumnChunkMetaData, count: int) -> list[tuple[int, int, int, int, int]]:
    """``chunk``'s pages cut into windows of whole pages, (first byte, first data page, end, rows, decoded bytes)
    each: the dictionary page and every dictionary-encoded page in the first window, a window cut before a page once it
    holds its share (1 / ``count``) of the chunk's bytes."""
    if chunk.file_path or chunk.physical_type != "BYTE_ARRAY" or chunk.compression not in _CODECS:
        raise ValueError("an unsupported column chunk")
    start = chunk.dictionary_page_offset if chunk.has_dictionary_page else chunk.data_page_offset
    end = start + chunk.total_compressed_size
    share = chunk.total_compressed_size // count + 1
    windows, first, data, rows, size, at = [], start, None, 0, 0, start
    while at < end:
        header, payload = _read_struct(view, at)
        kind, stop = header[1], payload + header[3]
        if kind == _DICTIONARY_PAGE and at == start and chunk.has_dictionary_page:
            size, at = payload - at + header[2], stop
            continue
        if kind == _DATA_PAGE:
            values, encoding = header[5][1], header[5][2]
        elif kind == _DATA_PAGE_V2 and header[8][1] == header[8][3]:
            values, encoding = header[8][3], header[8][4]
        else:
            raise ValueError(f"page type {kind} in a flat column chunk")
        if encoding in _DICTIONARY_ENCODINGS:
            if windows:
                raise ValueError("a dictionary-encoded page past the first window")
        elif data is not None and at - first >= share:
            windows.append((first, data, at, rows, size))
            first, data, rows, size = at, None, 0, 0
        data = at if data is None else data
        rows, size, at = rows + values, size + payload - at + header[2], stop
    if at != end or data is None:
        raise ValueError("the pages overrun their column chunk")
    windows.append((first, data, at, rows, size))
    if sum(window[3] for window in windows) != chunk.num_values:
        raise ValueError("the pages disagree with the column chunk's row count")
    return windows


def _window_file(
    source: pa.Buffer, chunk: pq.ColumnChunkMetaData, column: pq.ColumnSchema, window: tuple[int, int, int, int, int]
) -> pq.ParquetFile:
    """One window of ``chunk``'s pages as a one-column parquet file of its own: a footer over ``source``'s bytes."""
    first, data, end, rows, size = window
    name = _binary(column.name.encode())
    meta = [
        (1, _I32, _int(_BYTE_ARRAY)),
        (2, _LIST, _list(_I32, [_int(_ENCODINGS[encoding]) for encoding in chunk.encodings])),
        (3, _LIST, _list(_BINARY, [name])),
        (4, _I32, _int(_CODECS[chunk.compression])),
        (5, _I64, _int(rows)),
        (6, _I64, _int(size)),
        (7, _I64, _int(end - first)),
        (9, _I64, _int(data)),
    ]
    if first < data:  # the window holds the dictionary page
        meta.append((11, _I64, _int(first)))
    columns = _list(_STRUCT, [_struct((2, _I64, _int(first)), (3, _STRUCT, _struct(*meta)))])
    group = _struct((1, _LIST, columns), (2, _I64, _int(size)), (3, _I64, _int(rows)))
    repetition = _OPTIONAL if column.max_definition_level else _REQUIRED
    leaf = [(1, _I32, _int(_BYTE_ARRAY)), (3, _I32, _int(repetition)), (4, _BINARY, name), (6, _I32, _int(_UTF8))]
    root = _struct((4, _BINARY, _binary(b"schema")), (5, _I32, _int(1)))
    schema = _list(_STRUCT, [root, _struct(*leaf)])
    footer = _struct(
        (1, _I32, _int(1)), (2, _LIST, schema), (3, _I64, _int(rows)), (4, _LIST, _list(_STRUCT, [group]))
    )
    metadata = pq.read_metadata(pa.BufferReader(b"PAR1" + footer + struct.pack("<I", len(footer)) + b"PAR1"))
    return pq.ParquetFile(pa.BufferReader(source), metadata=metadata, pre_buffer=False)


def _read_varint(view: memoryview, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = view[at]
        value, at, shift = value | (byte & 0x7F) << shift, at + 1, shift + 7
        if byte < 0x80:
            return value, at


def _read_value(view: memoryview, at: int, kind: int) -> tuple[object, int]:
    """One thrift compact value at ``at``: integers and structs read, anything else skipped (None)."""
    if kind in (1, 2):  # a boolean, held in the type nibble
        return kind == 1, at
    if kind in (4, 5, 6):
        value, at = _read_varint(view, at)
        return value >> 1 ^ -(value & 1), at
    if kind in (3, 7):  # byte, double
        return None, at + (1 if kind == 3 else 8)
    if kind == _BINARY:
        size, at = _read_varint(view, at)
        return None, at + size
    if kind in (_LIST, 10):
        count, element = view[at] >> 4, view[at] & 0x0F
        at += 1
        if count == 15:
            count, at = _read_varint(view, at)
        for _ in range(count):
            _, at = _read_value(view, at, element)
        return None, at
    if kind == _STRUCT:
        return _read_struct(view, at)
    raise ValueError(f"thrift compact type {kind} in a page header")


def _read_struct(view: memoryview, at: int) -> tuple[dict[int, object], int]:
    fields: dict[int, object] = {}
    field = 0
    while header := view[at]:
        at += 1
        if header >> 4:
            field += header >> 4
        else:
            raw, at = _read_varint(view, at)
            field = raw >> 1 ^ -(raw & 1)
        fields[field], at = _read_value(view, at, header & 0x0F)
    return fields, at + 1


def _varint(value: int) -> bytes:
    out = bytearray()
    while value >= 0x80:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _int(value: int) -> bytes:
    return _varint(value << 1 ^ value >> 63)


def _binary(data: bytes) -> bytes:
    return _varint(len(data)) + data


def _list(kind: int, items: list[bytes]) -> bytes:
    head = bytes([min(len(items), 15) << 4 | kind])
    return head + (_varint(len(items)) if len(items) >= 15 else b"") + b"".join(items)


def _struct(*fields: tuple[int, int, bytes]) -> bytes:
    out, last = bytearray(), 0
    for number, kind, payload in fields:
        out += bytes([(number - last) << 4 | kind]) + payload
        last = number
    return bytes(out + b"\0")
