import struct

from src.gguf_meta import read_gguf_info


def _string(data: str) -> bytes:
    raw = data.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv(key: str, value_type: int, value: bytes) -> bytes:
    return _string(key) + struct.pack("<I", value_type) + value


def _uint32(v: int) -> bytes:
    return struct.pack("<I", v)


def _u64(v: int) -> bytes:
    return struct.pack("<Q", v)


def write_gguf(path, architecture="qwen2", block_count=28) -> None:
    kvs = b"".join(
        [
            _kv("general.architecture", 8, _string(architecture)),
            _kv("general.name", 8, _string("Test Model")),
            _kv("general.parameter_count", 10, _u64(7_000_000_000)),
            _kv(f"{architecture}.block_count", 4, _uint32(block_count)),
        ]
    )
    header = b"GGUF" + _uint32(3) + _u64(0) + _u64(4)
    path.write_bytes(header + kvs)


def test_gguf_metadata(tmp_path):
    model_path = tmp_path / "test.gguf"
    write_gguf(model_path, "qwen2", block_count=28)
    info = read_gguf_info(model_path)
    assert info.architecture == "qwen2"
    assert info.layers == 28
    assert info.block_count == 28
    assert info.name == "Test Model"
    assert info.params == "7,000,000,000"


def test_gguf_other_arch(tmp_path):
    model_path = tmp_path / "llama.gguf"
    write_gguf(model_path, "llama", block_count=32)
    info = read_gguf_info(model_path)
    assert info.architecture == "llama"
    assert info.layers == 32


def test_non_gguf_returns_defaults(tmp_path):
    model_path = tmp_path / "fake.gguf"
    model_path.write_bytes(b"JKLSnot a gguf at all")
    info = read_gguf_info(model_path)
    assert info.architecture == ""
    assert info.layers == 0
