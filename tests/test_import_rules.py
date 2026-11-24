"""Enforce the import rules by scanning imports with ``ast``.

The rules:

* ``core`` imports only ``core``.
* ``storage`` imports only ``core`` and ``storage``.
* A step module (in ``integration``, ``linking``) imports
  only ``core`` and ``storage``; steps never import each other.
* The package never imports a script, and no script imports a tool.
  Scripts (``stages/*.py``) and tools (``tools/*.py``) may import any
  module of the package.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).parents[1]
SRC = ROOT / "module" / "citematch"
# The tools live in one folder per job below tools/, so they are found
# recursively; the stages are all directly in stages/.
SCRIPTS = [*(ROOT / "stages").glob("[A-Z]*.py"), *(ROOT / "tools").rglob("[A-Z]*.py")]
SCRIPT_NAMES = {p.stem for p in SCRIPTS}


def _imports(path: Path) -> set[str]:
    """All absolute module names that a file imports."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.level == 0, f"relative import in {path}"
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
    return found


def test_module_import_rules() -> None:
    assert SCRIPT_NAMES
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).parts
        if path.name == "__init__.py":
            continue
        allowed = {"core"} if rel[0] == "core" else {"core", "storage"}
        for name in _imports(path):
            top = name.split(".")[0]
            if top == "citematch":
                parts = name.split(".")
                if len(parts) > 1 and parts[1] not in allowed:
                    violations.append(f"{'/'.join(rel)} imports {name}")
            elif top in SCRIPT_NAMES:
                violations.append(f"{'/'.join(rel)} imports script {name}")
    assert not violations, violations


def test_nothing_imports_a_tool() -> None:
    tools = {p.stem for p in (ROOT / "tools").rglob("[A-Z]*.py")}
    assert tools
    for path in sorted(SCRIPTS):
        for name in _imports(path):
            assert name.split(".")[0] not in tools - {path.stem}, (path.name, name)


def test_no_script_loads_another_script_by_path() -> None:
    """A tool or stage never loads a file by path (``spec_from_file_location``)."""
    violations = [
        path.name
        for path in sorted(SCRIPTS)
        if any(
            isinstance(node, (ast.Attribute, ast.Name))
            and getattr(node, "attr", getattr(node, "id", ""))
            == "spec_from_file_location"
            for node in ast.walk(ast.parse(path.read_text()))
        )
    ]
    assert not violations, violations
