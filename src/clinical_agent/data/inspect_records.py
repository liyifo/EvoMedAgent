from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from clinical_agent.data.loaders import load_records, resolve_records_path


MAX_TEXT_PREVIEW_CHARS = 300


@dataclass(frozen=True)
class RecordInspection:
    path: Path | None
    data_type: str
    sample_count: int | None
    top_level_fields: list[str]
    sample_index: int | str
    sample_key: str | None
    first_sample_type: str
    first_sample_fields: list[str]
    first_sample_field_types: dict[str, str]
    first_sample_structure: dict[str, Any]


def inspect_record_file(path: str | Path, index: int | str = 0) -> RecordInspection:
    resolved_path = resolve_records_path(path)
    records = load_records(resolved_path)
    return inspect_records(records, index=index, path=resolved_path)


def inspect_records(
    records: Any,
    *,
    index: int | str = 0,
    path: Path | None = None,
) -> RecordInspection:
    sample, sample_key = get_sample(records, index)

    return RecordInspection(
        path=path,
        data_type=_type_name(records),
        sample_count=_sample_count(records),
        top_level_fields=_top_level_fields(records),
        sample_index=index,
        sample_key=sample_key,
        first_sample_type=_type_name(sample),
        first_sample_fields=_field_names(sample),
        first_sample_field_types=_field_types(sample),
        first_sample_structure=_describe_value(sample, depth=3),
    )


def get_sample(records: Any, index: int | str = 0) -> tuple[Any, str | None]:
    if isinstance(records, pd.DataFrame):
        row = records.iloc[_coerce_int_index(index)]
        return row, str(row.name)

    if isinstance(records, Mapping):
        if index in records:
            return records[index], str(index)
        keys = list(records.keys())
        key = keys[_coerce_int_index(index)]
        return records[key], str(key)

    if _is_sequence(records):
        return records[_coerce_int_index(index)], None

    if _coerce_int_index(index) != 0:
        raise IndexError(f"Cannot index object of type {_type_name(records)} at {index!r}")
    return records, None


def format_inspection(inspection: RecordInspection) -> str:
    lines = []
    if inspection.path is not None:
        lines.append(f"path: {inspection.path}")
    lines.extend(
        [
            f"data_type: {inspection.data_type}",
            f"sample_count: {inspection.sample_count}",
            f"top_level_fields: {_format_list(inspection.top_level_fields)}",
            f"sample_index: {inspection.sample_index}",
            f"sample_key: {inspection.sample_key}",
            f"first_sample_type: {inspection.first_sample_type}",
            f"first_sample_fields: {_format_list(inspection.first_sample_fields)}",
            "first_sample_field_types:",
        ]
    )

    for name, type_name in inspection.first_sample_field_types.items():
        lines.append(f"  {name}: {type_name}")

    lines.append("first_sample_structure:")
    lines.extend(_format_structure(inspection.first_sample_structure, indent=2))
    return "\n".join(lines)


def _sample_count(records: Any) -> int | None:
    if hasattr(records, "__len__"):
        return len(records)
    return None


def _top_level_fields(records: Any) -> list[str]:
    if isinstance(records, pd.DataFrame):
        return [str(column) for column in records.columns]
    if isinstance(records, Mapping):
        return [str(key) for key in records.keys()]
    return []


def _field_names(value: Any) -> list[str]:
    if isinstance(value, pd.Series):
        return [str(name) for name in value.index]
    if isinstance(value, Mapping):
        return [str(key) for key in value.keys()]
    if _is_sequence(value):
        return [f"[{index}]" for index in range(len(value))]
    if hasattr(value, "__dict__"):
        return [str(key) for key in vars(value).keys()]
    return []


def _field_types(value: Any) -> dict[str, str]:
    if isinstance(value, pd.Series):
        return {str(name): _type_name(field_value) for name, field_value in value.items()}
    if isinstance(value, Mapping):
        return {str(key): _type_name(field_value) for key, field_value in value.items()}
    if _is_sequence(value):
        return {f"[{index}]": _type_name(field_value) for index, field_value in enumerate(value)}
    if hasattr(value, "__dict__"):
        return {str(key): _type_name(field_value) for key, field_value in vars(value).items()}
    return {}


def _describe_value(value: Any, *, depth: int) -> dict[str, Any]:
    description: dict[str, Any] = {"type": _type_name(value)}

    if isinstance(value, str):
        description["length"] = len(value)
        description["preview"] = _truncate_text(value)
        return description

    if isinstance(value, pd.Series):
        description["length"] = len(value)
        description["fields"] = {
            str(name): _describe_value(field_value, depth=depth - 1)
            if depth > 0
            else {"type": _type_name(field_value)}
            for name, field_value in value.items()
        }
        return description

    if isinstance(value, pd.DataFrame):
        description["shape"] = list(value.shape)
        description["columns"] = [str(column) for column in value.columns]
        return description

    if isinstance(value, Mapping):
        description["length"] = len(value)
        description["fields"] = {
            str(key): _describe_value(field_value, depth=depth - 1)
            if depth > 0
            else {"type": _type_name(field_value)}
            for key, field_value in value.items()
        }
        return description

    if _is_sequence(value):
        description["length"] = len(value)
        if depth > 0:
            description["items"] = {
                f"[{index}]": _describe_value(item, depth=depth - 1)
                for index, item in enumerate(value)
            }
        return description

    description["preview"] = repr(value)
    return description


def _format_structure(value: Any, *, indent: int) -> list[str]:
    prefix = " " * indent
    if isinstance(value, Mapping):
        lines = []
        for key, child in value.items():
            if isinstance(child, Mapping):
                summary = _inline_summary(child)
                lines.append(f"{prefix}{key}: {summary}")
                nested = {
                    nested_key: nested_value
                    for nested_key, nested_value in child.items()
                    if isinstance(nested_value, Mapping)
                }
                for nested_key, nested_value in nested.items():
                    lines.append(f"{prefix}  {nested_key}:")
                    lines.extend(_format_structure(nested_value, indent=indent + 4))
            else:
                lines.append(f"{prefix}{key}: {child}")
        return lines
    return [f"{prefix}{value}"]


def _inline_summary(value: Mapping[str, Any]) -> str:
    scalar_parts = [
        f"{key}={item!r}"
        for key, item in value.items()
        if not isinstance(item, Mapping)
    ]
    return ", ".join(scalar_parts)


def _format_list(values: list[str]) -> str:
    if not values:
        return "[]"
    return "[" + ", ".join(repr(value) for value in values) + "]"


def _truncate_text(value: str) -> str:
    compact = value.replace("\n", "\\n")
    if len(compact) <= MAX_TEXT_PREVIEW_CHARS:
        return compact
    return compact[:MAX_TEXT_PREVIEW_CHARS] + "..."


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _coerce_int_index(index: int | str) -> int:
    if isinstance(index, int):
        return index
    return int(index)


def _type_name(value: Any) -> str:
    return type(value).__name__
