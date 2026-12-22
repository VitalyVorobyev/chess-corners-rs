"""Parity guard: the shipped ``__init__.pyi`` stub declares the same public names
as the runtime package, class by class, with the same parameter names. It needs
no third-party dependency.
"""

import ast
import inspect
from pathlib import Path

import chess_corners
import pytest

CLASSES = [
    name
    for name in chess_corners.__all__
    if inspect.isclass(getattr(chess_corners, name))
]
FUNCTIONS = sorted(set(chess_corners.__all__) - set(CLASSES))


def _locate_pyi() -> Path:
    """Return the path to chess_corners/__init__.pyi.

    Tries the installed location first (sibling of the .py/__init__), then
    falls back to the in-tree source path.
    """
    # Installed location: same directory as __init__.py / __init__.pyi
    pkg_file = Path(chess_corners.__file__)
    candidate = pkg_file.with_name("__init__.pyi")
    if candidate.exists():
        return candidate

    # Source tree fallback: crates/chess-corners-py/python/chess_corners/__init__.pyi
    # Walk up from this test file to find the repo root.
    here = Path(__file__).resolve()
    for ancestor in here.parents:
        source = (
            ancestor
            / "crates"
            / "chess-corners-py"
            / "python"
            / "chess_corners"
            / "__init__.pyi"
        )
        if source.exists():
            return source

    raise FileNotFoundError(
        "__init__.pyi not found next to the installed package or in the "
        "source tree. Run `maturin develop` to install the package first."
    )


STUB = ast.parse(_locate_pyi().read_text(encoding="utf-8"))


def _stub_node(kind: type, name: str) -> ast.AST:
    nodes = [n for n in STUB.body if isinstance(n, kind) and n.name == name]
    assert len(nodes) == 1, f"{name}: {len(nodes)} stub entries, expected one"
    return nodes[0]


def _stub_members(name: str) -> dict[str, ast.AST]:
    """Public members of a stub class: methods, properties, annotated
    attributes and enum members."""
    members: dict[str, ast.AST] = {}
    for node in _stub_node(ast.ClassDef, name).body:
        if isinstance(node, ast.FunctionDef):
            members[node.name] = node
        elif isinstance(node, ast.AnnAssign):
            members[node.target.id] = node
        elif isinstance(node, ast.Assign):
            members.update((target.id, node) for target in node.targets)
    return {n: node for n, node in members.items() if not n.startswith("_")}


def _runtime_members(name: str) -> set[str]:
    cls = getattr(chess_corners, name)
    return {n for n in vars(cls) if not n.startswith("_")}


def _stub_parameters(node: ast.FunctionDef) -> list[str]:
    a = node.args
    rest = [p for p in (a.vararg, a.kwarg) if p is not None]
    names = [p.arg for p in [*a.posonlyargs, *a.args, *a.kwonlyargs, *rest]]
    return [n for n in names if n not in ("self", "cls")]


def _runtime_parameters(function: object) -> list[str]:
    names = inspect.signature(function).parameters
    return [n for n in names if n not in ("self", "cls")]


@pytest.mark.parametrize("name", CLASSES)
def test_stub_class_has_the_runtime_members(name: str) -> None:
    stub, runtime = set(_stub_members(name)), _runtime_members(name)
    assert not runtime - stub, f"{name}: missing from the stub"
    assert not stub - runtime, f"{name}: in the stub but not at runtime"


@pytest.mark.parametrize("name", CLASSES)
def test_stub_methods_have_the_runtime_parameters(name: str) -> None:
    cls = getattr(chess_corners, name)
    for member, node in _stub_members(name).items():
        if isinstance(node, ast.FunctionDef) and callable(getattr(cls, member)):
            assert _stub_parameters(node) == _runtime_parameters(
                getattr(cls, member)
            ), f"{name}.{member}"


@pytest.mark.parametrize("name", CLASSES)
def test_stub_constructors_have_the_runtime_parameters(name: str) -> None:
    for node in _stub_node(ast.ClassDef, name).body:
        if isinstance(node, ast.FunctionDef) and node.name == "__init__":
            assert _stub_parameters(node) == _runtime_parameters(
                getattr(chess_corners, name)
            )


@pytest.mark.parametrize("name", FUNCTIONS)
def test_stub_functions_have_the_runtime_parameters(name: str) -> None:
    node = _stub_node(ast.FunctionDef, name)
    assert _stub_parameters(node) == _runtime_parameters(getattr(chess_corners, name))


def test_stub_declares_nothing_else() -> None:
    declared = {
        n.name for n in STUB.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
    }
    assert declared == set(chess_corners.__all__)
