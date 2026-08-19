"""Type-aware import management helpers built on the stdlib ``ast`` module.

These complement the tree-sitter based ``ASTTools`` with import-focused
analysis: finding missing and unused imports, resolving where a name is
defined, and generating the import statement to insert. ``typecheck`` in the
agent shells out to pyright for full type diagnostics when it is installed.
"""

from __future__ import annotations

import ast
import builtins
import sys
from dataclasses import dataclass
from typing import Callable, Optional

BUILTIN_NAMES = frozenset(dir(builtins))

# Module-level dunder names the interpreter injects; never report as missing.
MODULE_DUNDERS = frozenset(
    {
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__spec__",
        "__loader__",
        "__builtins__",
        "__cached__",
        "__annotations__",
        "__all__",
    }
)

STDLIB_MODULES = frozenset(
    set(getattr(sys, "stdlib_module_names", ())) | set(sys.builtin_module_names)
)


@dataclass(frozen=True)
class ImportInfo:
    """One bound import statement (per imported name for ``from`` imports)."""

    statement: str
    module: str
    bound_names: tuple[str, ...]
    line: int


def collect_imports(content: str) -> list[ImportInfo]:
    """Parse the top-level import statements of a module."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []
    imports: list[ImportInfo] = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                statement = f"import {alias.name}"
                if alias.asname:
                    statement += f" as {alias.asname}"
                imports.append(
                    ImportInfo(statement, alias.name, (bound,), node.lineno)
                )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if any(alias.name == "*" for alias in node.names):
                imports.append(
                    ImportInfo(f"from {module} import *", module, ("*",), node.lineno)
                )
                continue
            for alias in node.names:
                bound = alias.asname or alias.name
                statement = f"from {module} import {alias.name}"
                if alias.asname:
                    statement += f" as {alias.asname}"
                imports.append(
                    ImportInfo(statement, module, (bound,), node.lineno)
                )
    return imports


def unused_imports(content: str) -> list[ImportInfo]:
    """Return imports whose bound names are never referenced."""
    imports = collect_imports(content)
    if not imports:
        return []
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in node.targets
        ):
            elts = getattr(node.value, "elts", ())
            for elt in elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    used.add(elt.value)
    return [
        info
        for info in imports
        if "*" not in info.bound_names
        and not any(name in used for name in info.bound_names)
    ]


def missing_names(content: str) -> set[str]:
    """Return names that are loaded but neither defined nor imported."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return set()
    defined: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            defined.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if not any(alias.name == "*" for alias in node.names):
                for alias in node.names:
                    defined.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defined.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.add(node.target.id)
        elif isinstance(node, (ast.For, ast.AsyncFor)) and isinstance(
            node.target, ast.Name
        ):
            defined.add(node.target.id)
        elif isinstance(node, ast.With):
            for item in node.items:
                if isinstance(item.optional_vars, ast.Name):
                    defined.add(item.optional_vars.id)
        elif isinstance(node, ast.ExceptHandler) and isinstance(node.name, str):
            defined.add(node.name)

    missing: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if (
                node.id not in defined
                and node.id not in BUILTIN_NAMES
                and node.id not in MODULE_DUNDERS
            ):
                missing.add(node.id)
    return missing


def stdlib_import(name: str) -> str | None:
    """Return the ``import`` statement for a standard-library module, if any."""
    if name in STDLIB_MODULES:
        return f"import {name}"
    return None


def insert_import(content: str, statement: str) -> str:
    """Insert an import statement after the import block, if not already present.

    Idempotent: when ``statement`` already exists, the content is returned
    unchanged. A leading module docstring and encoding/shebang header are
    preserved.
    """
    lines = content.splitlines()
    if any(line.strip() == statement for line in lines):
        return content

    i = 0
    marker: Optional[str] = None
    while i < len(lines):
        line = lines[i]
        if i == 0 and (line.startswith("#!") or line.startswith("# -*-") or line.startswith("# coding:")):
            i += 1
            continue
        if i == 0 and (line.strip().startswith('"""') or line.strip().startswith("'''")):
            marker = '"""' if line.strip().startswith('"""') else "'''"
            if line.count(marker) >= 2:
                i += 1
            else:
                i += 1
                while i < len(lines) and marker not in lines[i]:
                    i += 1
                i += 1
            break
        break

    last_import = -1
    for idx in range(i, len(lines)):
        stripped = lines[idx].strip()
        if stripped.startswith(("import ", "from ")):
            last_import = idx
        elif stripped and last_import >= 0:
            break

    insert_at = last_import + 1 if last_import >= 0 else i
    lines.insert(insert_at, statement)
    result = "\n".join(lines)
    if content.endswith("\n"):
        result += "\n"
    return result


def suggestions_for(
    content: str,
    resolve: Callable[[str], str | None],
) -> list[tuple[str, str | None]]:
    """Return ``(name, import_statement_or_None)`` for each missing name."""
    return sorted(
        (name, resolve(name)) for name in missing_names(content)
    )
