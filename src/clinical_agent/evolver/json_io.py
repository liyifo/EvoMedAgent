from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator


def iter_json_object_array(
    path: str | Path,
    *,
    chunk_size: int = 1024 * 1024,
) -> Iterator[dict[str, Any]]:
    """Decode one top-level JSON object array without retaining the full file."""

    source = Path(path)
    decoder = json.JSONDecoder()
    buffer = ""
    started = False
    eof = False
    with source.open("r", encoding="utf-8") as handle:
        while True:
            if not eof:
                chunk = handle.read(chunk_size)
                eof = not chunk
                buffer += chunk

            position = 0
            length = len(buffer)
            while True:
                while position < length and buffer[position].isspace():
                    position += 1
                if not started:
                    if position >= length:
                        break
                    if buffer[position] != "[":
                        raise ValueError(f"expected a JSON array: {source}")
                    started = True
                    position += 1
                    continue
                while position < length and (
                    buffer[position].isspace() or buffer[position] == ","
                ):
                    position += 1
                if position < length and buffer[position] == "]":
                    return
                if position >= length:
                    break
                try:
                    value, end = decoder.raw_decode(buffer, position)
                except json.JSONDecodeError:
                    if eof:
                        raise
                    break
                if not isinstance(value, dict):
                    raise ValueError(f"expected JSON objects in array: {source}")
                yield value
                position = end

            buffer = buffer[position:]
            if eof:
                if buffer.strip():
                    raise ValueError(f"unterminated JSON array: {source}")
                raise ValueError(f"missing closing bracket in JSON array: {source}")
