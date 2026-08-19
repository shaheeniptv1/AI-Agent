"""Tests for type-aware import management and the pyright typecheck tool."""

import shutil

from pathlib import Path

from src.coding_agent import WorkspaceTools
from src.import_management import (
    collect_imports,
    insert_import,
    missing_names,
    stdlib_import,
    unused_imports,
)


def test_collect_imports_variants():
    content = (
        '"""doc"""\n'
        "import os\n"
        "import os.path as osp\n"
        "from collections import defaultdict, Counter as C\n"
        "from pkg import *\n"
    )
    imports = collect_imports(content)
    statements = [i.statement for i in imports]
    assert statements == [
        "import os",
        "import os.path as osp",
        "from collections import defaultdict",
        "from collections import Counter as C",
        "from pkg import *",
    ]
    assert imports[0].bound_names == ("os",)
    assert imports[1].bound_names == ("osp",)


def test_unused_imports_detects_only_unused():
    content = (
        "import os\n"
        "import json\n"
        "import collections\n"
        "def main():\n"
        "    return os.name\n"
    )
    unused = unused_imports(content)
    statements = [i.statement for i in unused]
    assert statements == ["import json", "import collections"]


def test_unused_respects_reexport_via_all():
    content = 'from pkg import helper\n__all__ = ["helper"]\n'
    assert unused_imports(content) == []


def test_missing_names_finds_undefined():
    content = (
        "import os\n"
        "def main():\n"
        "    return os.name\n"
        "print(missing_name)\n"
    )
    assert missing_names(content) == {"missing_name"}


def test_missing_names_ignores_builtins_and_dunders():
    content = "def main():\n    return len(__name__)\n"
    assert missing_names(content) == set()


def test_stdlib_import_resolves_standard_modules():
    assert stdlib_import("os") == "import os"
    assert stdlib_import("collections") == "import collections"
    assert stdlib_import("DefinitelyNotAModuleXYZ") is None


def test_insert_import_appends_after_import_block():
    content = '"""mod docstring."""\nimport os\n\nprint("hi")\n'
    updated = insert_import(content, "import json")
    lines = updated.splitlines()
    assert lines == [
        '"""mod docstring."""',
        "import os",
        "import json",
        "",
        'print("hi")',
    ]
    assert updated.endswith("\n")


def test_insert_import_is_idempotent():
    content = "import os\n"
    assert insert_import(content, "import os") == content


def test_insert_import_adds_first_import_after_docstring():
    content = '"""only a docstring"""\nvalue = 1\n'
    updated = insert_import(content, "import os")
    assert updated.splitlines() == ['"""only a docstring"""', "import os", "value = 1"]


def _write(workspace: Path, rel: str, text: str) -> None:
    path = workspace / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_add_import_resolves_workspace_symbol(tmp_path: Path):
    _write(
        tmp_path,
        "pkg/utils.py",
        "def greet(name: str) -> str:\n    return f'hi {name}'\n",
    )
    _write(tmp_path, "main.py", "print(greet('world'))\n")
    tools = WorkspaceTools(tmp_path)
    result = tools.add_import("main.py", "greet")
    assert result.ok
    assert "from pkg.utils import greet" in (tmp_path / "main.py").read_text(
        encoding="utf-8"
    )


def test_add_import_explicit_module(tmp_path: Path):
    _write(tmp_path, "main.py", "x = defaultdict(list)\n")
    tools = WorkspaceTools(tmp_path)
    result = tools.add_import("main.py", "defaultdict", module="collections")
    assert result.ok
    assert (tmp_path / "main.py").read_text(encoding="utf-8").startswith(
        "from collections import defaultdict"
    )


def test_add_import_is_idempotent(tmp_path: Path):
    _write(tmp_path, "main.py", "import os\n")
    tools = WorkspaceTools(tmp_path)
    first = tools.add_import("main.py", "os")
    second = tools.add_import("main.py", "os")
    assert first.ok
    assert second.ok
    assert "already imported" in second.output
    assert (tmp_path / "main.py").read_text(encoding="utf-8") == "import os\n"


def test_add_import_unknown_symbol_requires_module(tmp_path: Path):
    _write(tmp_path, "main.py", "print(totally_unknown_thing)\n")
    tools = WorkspaceTools(tmp_path)
    result = tools.add_import("main.py", "totally_unknown_thing")
    assert not result.ok
    assert "pass 'module' explicitly" in result.output


def test_detect_missing_imports_reports_missing_and_unused(tmp_path: Path):
    _write(
        tmp_path,
        "pkg/helper.py",
        "def compute() -> int:\n    return 42\n",
    )
    _write(
        tmp_path,
        "main.py",
        "import os\nimport json\nprint(compute())\n",
    )
    tools = WorkspaceTools(tmp_path)
    result = tools.detect_missing_imports("main.py")
    assert result.ok
    assert "compute -> from pkg.helper import compute" in result.output
    assert "unused import(s)" in result.output
    assert "import json" in result.output


def test_detect_missing_imports_clean_file(tmp_path: Path):
    _write(tmp_path, "main.py", "import os\nprint(os.name)\n")
    tools = WorkspaceTools(tmp_path)
    result = tools.detect_missing_imports("main.py")
    assert result.ok
    assert "No missing imports detected." in result.output
    assert "No unused imports detected." in result.output


def test_typecheck_reports_pyright_errors(tmp_path: Path):
    if shutil.which("pyright") is None:
        import pytest

        pytest.skip("pyright not installed")
    _write(
        tmp_path,
        "bug.py",
        "def add(a: int, b: int) -> int:\n    return 'wrong'\n",
    )
    tools = WorkspaceTools(tmp_path)
    result = tools.typecheck("bug.py")
    assert "error" in result.output.lower()
    assert "bug.py" in result.output


def test_typecheck_clean_file_passes(tmp_path: Path):
    if shutil.which("pyright") is None:
        import pytest

        pytest.skip("pyright not installed")
    _write(
        tmp_path,
        "ok.py",
        "def add(a: int, b: int) -> int:\n    return a + b\n",
    )
    tools = WorkspaceTools(tmp_path)
    result = tools.typecheck("ok.py")
    assert result.ok
    assert "no type errors" in result.output.lower()
