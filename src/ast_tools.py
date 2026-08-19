from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from tree_sitter import Language, Parser
from tree_sitter_python import language as python_language

PY_LANGUAGE = Language(python_language())


def norm_rel(path: str | Path) -> str:
    """Normalize a relative path to use forward slashes (portable keys)."""
    return str(path).replace(os.sep, "/")


@dataclass
class Symbol:
    name: str
    kind: str  # "function", "class", "method", "variable"
    file_path: str
    line: int
    column: int
    end_line: int
    end_column: int
    parent: str | None = None


class ASTIndex:
    """Indexes Python files in a workspace for symbol lookup."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.parser = Parser()
        self.parser.language = PY_LANGUAGE
        self._symbols: dict[str, list[Symbol]] = {}  # file_path -> symbols
        self._name_index: dict[str, list[Symbol]] = {}  # name -> symbols

    def index_file(self, rel_path: str) -> list[Symbol]:
        """Parse and index a single file, returning its symbols."""
        rel_path = norm_rel(rel_path)
        full_path = (self.root / rel_path).resolve()
        if not full_path.is_file() or full_path.suffix != ".py":
            return []

        try:
            content = full_path.read_text(encoding="utf-8")
        except Exception:
            return []

        tree = self.parser.parse(bytes(content, "utf-8"))
        symbols = self._extract_symbols(tree.root_node, content, rel_path)
        self._symbols[rel_path] = symbols
        for sym in symbols:
            self._name_index.setdefault(sym.name, []).append(sym)
        return symbols

    def index_workspace(self) -> int:
        """Index all Python files in the workspace."""
        self._symbols.clear()
        self._name_index.clear()
        count = 0
        for py_file in self.root.rglob("*.py"):
            if any(
                part in {".git", ".venv", "venv", "__pycache__", "node_modules"}
                for part in py_file.parts
            ):
                continue
            rel = py_file.relative_to(self.root)
            self.index_file(str(rel))
            count += 1
        return count

    def _extract_symbols(self, node, source: str, file_path: str) -> list[Symbol]:
        symbols = []
        for child in node.children:
            if child.type == "function_definition":
                name_node = child.child_by_field_name("name")
                if name_node:
                    name = source[name_node.start_byte : name_node.end_byte]
                    # tree-sitter-python has no "method_definition" node type;
                    # methods are function_definitions nested in a class body.
                    parent = None
                    kind = "function"
                    p = child.parent
                    while p:
                        if p.type == "class_definition":
                            kind = "method"
                            n = p.child_by_field_name("name")
                            if n:
                                parent = source[n.start_byte : n.end_byte]
                            break
                        if p.type in {"module", "function_definition"}:
                            break
                        p = p.parent
                    symbols.append(
                        Symbol(
                            name=name,
                            kind=kind,
                            file_path=file_path,
                            line=child.start_point[0] + 1,
                            column=child.start_point[1],
                            end_line=child.end_point[0] + 1,
                            end_column=child.end_point[1],
                            parent=parent,
                        )
                    )
            elif child.type == "class_definition":
                name_node = child.child_by_field_name("name")
                if name_node:
                    name = source[name_node.start_byte : name_node.end_byte]
                    symbols.append(
                        Symbol(
                            name=name,
                            kind="class",
                            file_path=file_path,
                            line=child.start_point[0] + 1,
                            column=child.start_point[1],
                            end_line=child.end_point[0] + 1,
                            end_column=child.end_point[1],
                        )
                    )
            # Recurse
            symbols.extend(self._extract_symbols(child, source, file_path))
        return symbols

    def find_symbol(self, name: str) -> list[Symbol]:
        """Find all symbols with the given name."""
        return self._name_index.get(name, [])

    def find_symbols_by_pattern(self, pattern: str) -> list[Symbol]:
        """Find symbols matching a pattern (substring match)."""
        results = []
        for name, symbols in self._name_index.items():
            if pattern.lower() in name.lower():
                results.extend(symbols)
        return results

    def get_definition(self, name: str, file_path: str | None = None) -> list[Symbol]:
        """Get the definition of a symbol, optionally filtered by file."""
        symbols = self._name_index.get(name, [])
        if file_path:
            symbols = [s for s in symbols if s.file_path == file_path]
        return symbols

    def find_references(self, name: str) -> list[Symbol]:
        """Find all references to a symbol (same name, different locations)."""
        return self._name_index.get(name, [])

    def get_file_symbols(self, file_path: str) -> list[Symbol]:
        """Get all symbols in a specific file."""
        return self._symbols.get(norm_rel(file_path), [])


class ASTTools:
    """Workspace tools for AST-based code navigation."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.index = ASTIndex(self.root)
        self.graph = ProjectGraph(self.root)

    def ensure_indexed(self):
        """Ensure the workspace is indexed."""
        if not self.index._symbols:
            self.index.index_workspace()

    def find_symbol(self, name: str) -> str:
        """Find a symbol by name across the workspace."""
        self.ensure_indexed()
        results = self.index.find_symbol(name)
        if not results:
            return f"No symbol found with name: {name}"
        lines = [f"Found {len(results)} symbol(s) named '{name}':"]
        for s in results:
            parent_info = f" (method of {s.parent})" if s.parent else ""
            lines.append(f"  {s.file_path}:{s.line} - {s.kind}{parent_info}")
        return "\n".join(lines)

    def find_symbols(self, pattern: str) -> str:
        """Find symbols matching a pattern."""
        self.ensure_indexed()
        results = self.index.find_symbols_by_pattern(pattern)
        if not results:
            return f"No symbols matching pattern: {pattern}"
        lines = [f"Found {len(results)} symbol(s) matching '{pattern}':"]
        for s in results:
            parent_info = f" (method of {s.parent})" if s.parent else ""
            lines.append(f"  {s.file_path}:{s.line} - {s.kind} {s.name}{parent_info}")
        return "\n".join(lines)

    def get_definition(self, name: str, file_path: str = "") -> str:
        """Get the definition of a symbol."""
        self.ensure_indexed()
        results = self.index.get_definition(name, file_path or None)
        if not results:
            return f"No definition found for: {name}"
        lines = [f"Definition(s) for '{name}':"]
        for s in results:
            parent_info = f" (method of {s.parent})" if s.parent else ""
            lines.append(
                f"  {s.file_path}:{s.line}-{s.end_line} - {s.kind}{parent_info}"
            )
        return "\n".join(lines)

    def find_references(self, name: str) -> str:
        """Find all references to a symbol."""
        self.ensure_indexed()
        results = self.index.find_references(name)
        if not results:
            return f"No references found for: {name}"
        lines = [f"References to '{name}' ({len(results)}):"]
        for s in results:
            parent_info = f" (method of {s.parent})" if s.parent else ""
            lines.append(f"  {s.file_path}:{s.line} - {s.kind} {s.name}{parent_info}")
        return "\n".join(lines)

    def get_file_symbols(self, file_path: str) -> str:
        """List all symbols in a file."""
        self.ensure_indexed()
        results = self.index.get_file_symbols(file_path)
        if not results:
            return f"No symbols in file: {file_path}"
        lines = [f"Symbols in {file_path}:"]
        for s in results:
            parent_info = f" (method of {s.parent})" if s.parent else ""
            lines.append(f"  {s.line}:{s.column} - {s.kind} {s.name}{parent_info}")
        return "\n".join(lines)

    def index_workspace(self) -> str:
        """Manually trigger workspace indexing."""
        count = self.index.index_workspace()
        total_symbols = sum(len(s) for s in self.index._symbols.values())
        return f"Indexed {count} Python files, {total_symbols} symbols total."

    def ensure_graph_indexed(self) -> None:
        """Ensure the project graph is populated for the workspace."""
        if not self.graph._imports:
            self.graph.index_workspace()

    def get_imports(self, file_path: str) -> str:
        """Get top-level import modules for a file."""
        self.ensure_graph_indexed()
        imports = self.graph.get_imports(norm_rel(file_path))
        if not imports:
            return f"No imports found for: {file_path}"
        return f"Imports in {file_path}: {', '.join(sorted(imports))}"

    def get_importers(self, file_path: str) -> str:
        """Get files that import from this file."""
        self.ensure_graph_indexed()
        importers = self.graph.get_importers(norm_rel(file_path))
        if not importers:
            return f"No importers found for: {file_path}"
        return f"Files importing from {file_path}: {', '.join(sorted(importers))}"

    def get_callers(self, file_path: str) -> str:
        """Get files that call functions in this file."""
        self.ensure_graph_indexed()
        callers = self.graph.get_callers(norm_rel(file_path))
        if not callers:
            return f"No callers found for: {file_path}"
        return f"Files calling functions in {file_path}: {', '.join(sorted(callers))}"

    def get_callees(self, file_path: str) -> str:
        """Get functions called in this file."""
        self.ensure_graph_indexed()
        callees = self.graph.get_callees(norm_rel(file_path))
        if not callees:
            return f"No callees found for: {file_path}"
        return f"Functions called in {file_path}: {', '.join(sorted(callees))}"

    def get_dependency_graph(self) -> str:
        """Return the full dependency graph for the workspace."""
        self.ensure_graph_indexed()
        graph = self.graph.get_dependency_graph()
        if not graph:
            return "No dependency graph available - workspace may not be indexed."
        lines = [f"Dependency graph ({len(graph)} files):"]
        for file_path, data in sorted(graph.items()):
            imports = ", ".join(sorted(data["imports"])) or "none"
            callees = ", ".join(sorted(data["callees"])) or "none"
            callers = ", ".join(sorted(data["callers"])) or "none"
            lines.append(f"  {file_path}:")
            lines.append(f"    imports: [{imports}]")
            lines.append(f"    calls: [{callees}]")
            lines.append(f"    called by: [{callers}]")
        return "\n".join(lines)


class ProjectGraph:
    """Tracks import and call relationships between Python files in a workspace."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self._imports: dict[
            str, set[str]
        ] = {}  # file_path -> set of imported module names
        self._called_by: dict[
            str, set[str]
        ] = {}  # file_path -> set of callers (function names)
        self._calls: dict[
            str, set[str]
        ] = {}  # file_path -> set of called function names
        self._import_tree: dict[
            str, set[str]
        ] = {}  # file_path -> set of submodule names
        self._file_hashes: dict[
            str, int
        ] = {}  # file_path -> hash for incremental indexing

    def _get_file_hash(self, rel_path: str) -> int:
        """Get a hash for a file to detect changes."""
        import hashlib

        full_path = (self.root / rel_path).resolve()
        try:
            return int(hashlib.md5(full_path.read_bytes()).hexdigest(), 16)
        except Exception:
            return 0

    def analyze_file(self, rel_path: str, force: bool = False) -> None:
        """Analyze a single Python file for imports and top-level calls.

        If force is False and the file hasn't changed since last analysis,
        the existing data is preserved (incremental indexing).
        """
        rel_path = norm_rel(rel_path)
        full_path = (self.root / rel_path).resolve()
        if not full_path.is_file() or full_path.suffix != ".py":
            return

        current_hash = self._get_file_hash(rel_path)

        # Skip if file hasn't changed and not forcing re-analysis
        if (
            not force
            and rel_path in self._file_hashes
            and self._file_hashes[rel_path] == current_hash
        ):
            return

        try:
            content = full_path.read_text(encoding="utf-8")
        except Exception:
            # If we can't read it, remove from tracking
            if rel_path in self._file_hashes:
                del self._file_hashes[rel_path]
                if rel_path in self._imports:
                    del self._imports[rel_path]
                if rel_path in self._calls:
                    del self._calls[rel_path]
                if rel_path in self._called_by:
                    del self._called_by[rel_path]
                if rel_path in self._import_tree:
                    del self._import_tree[rel_path]
            return

        self._file_hashes[rel_path] = current_hash
        self._analyze_imports(content, rel_path)
        self._analyze_calls(content, rel_path)

    def clear_file(self, rel_path: str) -> None:
        """Clear cached data for a specific file (e.g., after deletion)."""
        if rel_path in self._file_hashes:
            del self._file_hashes[rel_path]
        if rel_path in self._imports:
            del self._imports[rel_path]
        if rel_path in self._calls:
            del self._calls[rel_path]
        if rel_path in self._called_by:
            del self._called_by[rel_path]
        if rel_path in self._import_tree:
            del self._import_tree[rel_path]

    def _analyze_imports(self, content: str, rel_path: str) -> None:
        """Parse import statements from file content."""
        imports: set[str] = set()

        for line in content.splitlines():
            stripped = line.strip()

            # Handle "import X"
            if stripped.startswith("import "):
                # "import X" or "import X as Y" or "import X.Y.Z"
                mod_part = stripped[len("import ") :]
                # Split at "as" for aliasing
                mod_name = mod_part.split(" as ")[0].strip()
                # Get the top-level module name
                top_level = mod_name.split(".")[0]
                imports.add(top_level)
                if top_level not in self._import_tree:
                    self._import_tree[top_level] = set()
                self._import_tree[top_level].add(rel_path)

            # Handle "from X import Y"
            elif stripped.startswith("from "):
                # "from X import Y" or "from X.Y import Z"
                # Remove "from " and split at " import "
                rest = stripped[len("from ") :]
                if " import " in rest:
                    mod_name = rest.split(" import ")[0].strip()
                    top_level = mod_name.split(".")[0]
                    imports.add(top_level)
                    if top_level not in self._import_tree:
                        self._import_tree[top_level] = set()
                    self._import_tree[top_level].add(rel_path)

        self._imports[rel_path] = self._imports.get(rel_path, set()) | imports

    def _analyze_calls(self, content: str, rel_path: str) -> None:
        """Parse function calls from file content (simple detection)."""
        calls: set[str] = set()

        # Look for simple attribute-free function calls like foo()
        # This is a heuristic - matches word characters followed by (
        import re

        for match in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", content):
            func_name = match.group(1)
            # Filter out Python builtins and common keywords to reduce noise
            if func_name in {
                "if",
                "else",
                "elif",
                "for",
                "while",
                "try",
                "except",
                "with",
                "def",
                "class",
                "return",
                "yield",
                "raise",
                "import",
                "from",
                "as",
                "in",
                "is",
                "not",
                "and",
                "or",
                "lambda",
                "global",
                "nonlocal",
            }:
                continue
            # Filter out names that look like they're part of other constructs
            # (e.g., variable assignments, type hints, etc.)
            calls.add(func_name)

        self._calls[rel_path] = self._calls.get(rel_path, set()) | calls

        # Update reverse mapping: who calls this file's functions
        for call in calls:
            if call not in self._called_by:
                self._called_by[call] = set()
            self._called_by[call].add(rel_path)

    def get_imports(self, file_path: str) -> set[str]:
        """Get top-level import modules for a file."""
        return self._imports.get(norm_rel(file_path), set())

    def _defined_names(self, file_path: str) -> set[str]:
        """Extract function/class names defined in a file (simple regex)."""
        full_path = (self.root / norm_rel(file_path)).resolve()
        try:
            content = full_path.read_text(encoding="utf-8")
        except Exception:
            return set()
        import re

        names = set(re.findall(r"\b(?:def|class)\s+([a-zA-Z_][a-zA-Z0-9_]*)", content))
        return names

    def _find_defined_file(self, name: str) -> str | None:
        """Find the file that defines a function/class name, if any."""
        for f in set(self._imports.keys()) | set(self._calls.keys()):
            if name in self._defined_names(f):
                return f
        return None

    def get_importers(self, file_path: str) -> set[str]:
        """Get files that import from this file (if it exposes symbols)."""
        file_path = norm_rel(file_path)
        # This is a simplistic - files that have this as an import target
        importers: set[str] = set()
        for f, mods in self._imports.items():
            if file_path in mods or self._is_symbol_imported(file_path, f):
                importers.add(f)
        return importers

    def _is_symbol_imported(self, symbol: str, file_path: str) -> bool:
        """Check if a symbol is imported from a specific file."""
        # Simplistic check - look for "from X import Y" patterns
        imports = self._imports.get(norm_rel(file_path), set())
        return symbol in imports

    def get_callers(self, file_path: str) -> set[str]:
        """Get files that call functions defined in this file."""
        file_path = norm_rel(file_path)
        callers: set[str] = set()
        for name in self._defined_names(file_path):
            callers |= self._called_by.get(name, set())
        return callers

    def get_callees(self, file_path: str) -> set[str]:
        """Get functions called in this file."""
        return self._calls.get(norm_rel(file_path), set())

    def get_function_callers(
        self, func_name: str, file_path: str | None = None
    ) -> set[str]:
        """Get files that call a specific function."""
        callers = self._called_by.get(func_name, set())
        if file_path:
            fp = norm_rel(file_path)
            callers = {f for f in callers if f == fp}
        return callers

    def get_function_callees(
        self, func_name: str, file_path: str | None = None
    ) -> set[str]:
        """Get functions called inside the file that defines a function."""
        if file_path:
            defined_file: str | None = norm_rel(file_path)
        else:
            defined_file = self._find_defined_file(func_name)
        if not defined_file:
            return set()
        return self._calls.get(defined_file, set())

    def get_dependency_graph(self) -> dict[str, dict[str, set[str]]]:
        """Return full dependency graph: file -> {imports, calls}."""
        graph: dict[str, dict[str, set[str]]] = {}
        all_files = set(self._imports.keys()) | set(self._calls.keys())
        for f in all_files:
            graph[f] = {
                "imports": self.get_imports(f),
                "callers": self.get_callers(f),
                "callees": self.get_callees(f),
            }
        return graph

    def index_workspace(self) -> int:
        """Analyze all Python files in the workspace."""
        self._imports.clear()
        self._calls.clear()
        self._called_by.clear()
        self._import_tree.clear()
        self._file_hashes.clear()
        count = 0
        for py_file in self.root.rglob("*.py"):
            if any(
                part in {".git", ".venv", "venv", "__pycache__", "node_modules"}
                for part in py_file.parts
            ):
                continue
            self.analyze_file(str(py_file.relative_to(self.root)))
            count += 1
        return count
