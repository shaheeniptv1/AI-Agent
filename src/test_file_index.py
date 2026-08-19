import threading
from pathlib import Path

import pytest

from src.file_index import FileIndex


def make_workspace(root: Path) -> None:
    (root / "a.txt").write_text("hello world", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "main.py").write_text("def main():\n    pass\n", encoding="utf-8")
    (root / "src" / "util.py").write_text("def helper():\n    return 1\n")
    (root / "blob.bin").write_bytes(b"\x00\x01\x02")
    (root / ".venv").mkdir()
    (root / ".venv" / "lib.py").write_text("skipped", encoding="utf-8")


def test_build_indexes_files_and_dirs(tmp_path: Path):
    make_workspace(tmp_path)
    index = FileIndex(tmp_path)
    count = index.build()
    assert count == 4  # a.txt, src/main.py, src/util.py, blob.bin
    stats = index.stats()
    assert stats["files"] == 4
    assert stats["dirs"] == 1  # src (the .venv dir is excluded)
    assert index.is_built


def test_excludes_skip_dirs(tmp_path: Path):
    make_workspace(tmp_path)
    index = FileIndex(tmp_path)
    index.build()
    assert index.search_files("lib.py") == []


def test_refresh_picks_up_additions_and_removals(tmp_path: Path):
    make_workspace(tmp_path)
    index = FileIndex(tmp_path)
    assert index.build() == 4

    (tmp_path / "a.txt").unlink()
    (tmp_path / "new.txt").write_text("fresh", encoding="utf-8")
    (tmp_path / "src" / "extra.py").write_text("x = 1", encoding="utf-8")

    changed = index.refresh()
    assert changed >= 3
    names = {e.rel_path for e in index.search_files(".")}
    assert "a.txt" not in names
    assert "new.txt" in names
    assert "src/extra.py" in names


def test_search_files_substring_and_glob(tmp_path: Path):
    make_workspace(tmp_path)
    index = FileIndex(tmp_path)
    index.build()

    by_substring = index.search_files("main")
    assert [e.rel_path for e in by_substring] == ["src/main.py"]

    by_glob = index.search_files("src/*.py")
    assert {e.rel_path for e in by_glob} == {"src/main.py", "src/util.py"}

    case_insensitive = index.search_files("MAIN")
    assert [e.rel_path for e in case_insensitive] == ["src/main.py"]

    assert index.search_files("") == []
    assert index.search_files("nonexistent") == []


def test_search_files_respects_limit_and_depth_order(tmp_path: Path):
    for rel in ("a.py", "nested/deep/b.py", "z.py"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    index = FileIndex(tmp_path)
    index.build()

    hits = index.search_files(".py", limit=2)
    assert [e.rel_path for e in hits] == ["a.py", "z.py"]  # shallowest first

    limited = index.search_files(".py", limit=1)
    assert len(limited) == 1


def test_grep_files_finds_content_and_skips_binary(tmp_path: Path):
    make_workspace(tmp_path)
    index = FileIndex(tmp_path)
    index.build()

    matches = index.grep_files("def main")
    assert [m.rel_path for m in matches] == ["src/main.py"]
    assert matches[0].line == 1

    # Binary files are skipped without raising.
    assert index.grep_files("data") == []


def test_grep_files_skips_oversized_files(tmp_path: Path):
    big = tmp_path / "big.txt"
    big.write_text("needle " * 300_000, encoding="utf-8")  # ~1.8 MB
    index = FileIndex(tmp_path)
    index.build()
    assert index.grep_files("needle", max_file_size=512_000) == []


def test_grep_files_invalid_regex_raises(tmp_path: Path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    index = FileIndex(tmp_path)
    index.build()
    with pytest.raises(Exception):
        index.grep_files("[")


def test_list_dir_format(tmp_path: Path):
    make_workspace(tmp_path)
    index = FileIndex(tmp_path)
    index.build()

    lines = index.list_dir("")
    assert "src/" in lines
    assert "a.txt" in lines
    assert "blob.bin [binary]" in lines
    assert not any(part in {".venv"} for part in lines)

    nested = index.list_dir("src")
    assert "src/" not in nested  # target dir itself is not repeated
    assert "src/main.py" in nested


def test_list_dir_truncation(tmp_path: Path):
    for i in range(30):
        (tmp_path / f"f{i:03}.txt").write_text("x", encoding="utf-8")
    index = FileIndex(tmp_path)
    index.build()
    lines = index.list_dir("", limit=10)
    assert len(lines) == 11  # 10 entries + truncation note
    assert "truncated at 10" in lines[-1]


def test_index_is_thread_safe(tmp_path: Path):
    make_workspace(tmp_path)
    index = FileIndex(tmp_path)
    errors: list[Exception] = []

    def build_loop():
        try:
            for _ in range(5):
                index.build()
                index.search_files("main")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=build_loop) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert index.stats()["files"] == 4
