from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path


@dataclass
class GgufInfo:
    architecture: str = ""
    block_count: int = 0
    layers: int = 0
    name: str = ""
    params: str = ""


GGUF_VALUE_TYPES = {
    0: "uint8",
    1: "int8",
    2: "uint16",
    3: "int16",
    4: "uint32",
    5: "int32",
    6: "float32",
    7: "bool",
    8: "string",
    9: "array",
    10: "uint64",
    11: "int64",
    12: "float64",
}


def _read_bytes(f, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValueError("Unexpected end of GGUF file")
    return data


def _read_string(f) -> str:
    (length,) = struct.unpack("<Q", _read_bytes(f, 8))
    raw = _read_bytes(f, length)
    return raw.decode("utf-8", errors="replace")


def _read_value(f, value_type: int):
    if value_type == 0:
        return struct.unpack("<B", _read_bytes(f, 1))[0]
    if value_type == 1:
        return struct.unpack("<b", _read_bytes(f, 1))[0]
    if value_type == 2:
        return struct.unpack("<H", _read_bytes(f, 2))[0]
    if value_type == 3:
        return struct.unpack("<h", _read_bytes(f, 2))[0]
    if value_type == 4:
        return struct.unpack("<I", _read_bytes(f, 4))[0]
    if value_type == 5:
        return struct.unpack("<i", _read_bytes(f, 4))[0]
    if value_type == 6:
        return struct.unpack("<f", _read_bytes(f, 4))[0]
    if value_type == 7:
        return bool(struct.unpack("<B", _read_bytes(f, 1))[0])
    if value_type == 8:
        return _read_string(f)
    if value_type == 10:
        return struct.unpack("<Q", _read_bytes(f, 8))[0]
    if value_type == 11:
        return struct.unpack("<q", _read_bytes(f, 8))[0]
    if value_type == 12:
        return struct.unpack("<d", _read_bytes(f, 8))[0]
    if value_type == 9:
        (elem_type,) = struct.unpack("<I", _read_bytes(f, 4))
        (count,) = struct.unpack("<Q", _read_bytes(f, 8))
        return [_read_value(f, elem_type) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF value type: {value_type}")


def read_gguf_info(path: str | Path) -> GgufInfo:
    """Parse GGUF header metadata (architecture, block count, name, params)."""
    info = GgufInfo()
    with open(path, "rb") as f:
        magic = _read_bytes(f, 4)
        if magic != b"GGUF":
            return info  # Not a GGUF file; leave defaults.
        (version,) = struct.unpack("<I", _read_bytes(f, 4))
        (_,) = struct.unpack("<Q", _read_bytes(f, 8))  # tensor_count
        (kv_count,) = struct.unpack("<Q", _read_bytes(f, 8))
        metadata: dict[str, tuple[str, object]] = {}
        for _ in range(kv_count):
            key = _read_string(f)
            (value_type,) = struct.unpack("<I", _read_bytes(f, 4))
            try:
                metadata[key] = (
                    GGUF_VALUE_TYPES.get(value_type, "?"),
                    _read_value(f, value_type),
                )
            except (ValueError, struct.error):
                return info
        architecture = metadata.get("general.architecture", ("", ""))[1]
        if isinstance(architecture, str):
            info.architecture = architecture
        block_count = metadata.get(f"{architecture}.block_count", (0, 0))[1]
        if isinstance(block_count, int):
            info.block_count = block_count
        info.layers = info.block_count
        name = metadata.get("general.name", ("", ""))[1]
        if isinstance(name, str) and name:
            info.name = name
        param_value = metadata.get("general.parameter_count")
        if param_value and isinstance(param_value[1], int):
            info.params = f"{param_value[1]:,}"
    return info
