"""The one JSON reader and writer.

Every JSON document the code reads or writes goes through here, so all of it is
standard JSON: duplicate fields and NaN/Infinity are refused on the way in and
on the way out. `scripts/compare_refactor.py` alone uses the standard library,
because it runs on older trees that predate this module.
"""

import json
from math import isfinite
from pathlib import Path
from typing import Any

_NON_FINITE = "JSON has no NaN or Infinity"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key!r}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Nonstandard JSON constant {value}; {_NON_FINITE}")


def _finite_float(text: str) -> float:
    value = float(text)
    if not isfinite(value):
        raise ValueError(f"Number {text} is out of range; {_NON_FINITE}")
    return value


def loads(text: str | bytes) -> Any:
    """Parse one JSON document. Bytes must be UTF-8; a leading byte-order mark is ignored."""
    if isinstance(text, bytes):
        text = text.decode("utf-8-sig")
    try:
        return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant,
                          parse_float=_finite_float)
    except RecursionError:
        raise ValueError("JSON is nested too deeply to parse") from None


def load(path: str | Path) -> Any:
    """Read and parse one JSON file; errors name the file."""
    try:
        return loads(Path(path).read_bytes())
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_lines(path: str | Path) -> list[Any]:
    """Read a JSON-lines file, one document per non-blank line; errors name the file and line."""
    try:
        text = Path(path).read_bytes().decode("utf-8-sig")
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    documents = []
    for number, line in enumerate(text.splitlines(), 1):
        if line.strip():
            try:
                documents.append(loads(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    return documents


def _non_finite(value: Any, where: str) -> str | None:
    if isinstance(value, float):
        return None if isfinite(value) else f"{where or 'the value'} is {value}"
    if isinstance(value, dict):
        items = ((f"{where}.{key}" if where else str(key), item) for key, item in value.items())
    elif isinstance(value, (list, tuple)):
        items = ((f"{where}[{index}]", item) for index, item in enumerate(value))
    else:
        return None
    return next((found for path, item in items if (found := _non_finite(item, path))), None)


def dumps(value: Any, **options: Any) -> str:
    """Serialize to standard JSON; NaN or Infinity is refused with the path to it.

    Different keys that become the same string (1 and "1") are refused too, so
    everything written here can be read back by `loads`.
    """
    try:
        text = json.dumps(value, allow_nan=False, **options)
    except ValueError as exc:
        found = _non_finite(value, "") if str(exc).startswith("Out of range float values") else None
        if found is None:
            raise
        raise ValueError(f"{found}; {_NON_FINITE}") from exc
    try:
        loads(text)
    except ValueError as exc:
        raise ValueError(f"Refusing to write JSON that cannot be read back: {exc}") from exc
    return text
