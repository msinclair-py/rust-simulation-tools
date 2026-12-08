"""Parity tests between the compiled `rust_simulation_tools` extension and its PEP 561 `.pyi` stubs."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

import rust_simulation_tools


def _package_dir() -> Path:
    module_file = getattr(rust_simulation_tools, "__file__", None)
    assert module_file is not None, "rust_simulation_tools.__file__ is not set"
    return Path(module_file).resolve().parent


def _stub_path() -> Path:
    return _package_dir() / "__init__.pyi"


def _parse_stub() -> ast.Module:
    stub = _stub_path()
    assert stub.is_file(), f"Missing PEP 561 stub file at {stub}"
    return ast.parse(stub.read_text(encoding="utf-8"), filename=str(stub))


def _runtime_public_symbols() -> tuple[dict[str, type], set[str]]:
    classes: dict[str, type] = {}
    functions: set[str] = set()
    for name in dir(rust_simulation_tools):
        if name.startswith("_"):
            continue
        obj = getattr(rust_simulation_tools, name)
        if inspect.ismodule(obj):
            continue
        if inspect.isclass(obj):
            classes[name] = obj
        elif callable(obj):
            functions.add(name)
    return classes, functions


def _stub_top_level_symbols(
    tree: ast.Module,
) -> tuple[dict[str, ast.ClassDef], dict[str, list[ast.FunctionDef]]]:
    classes: dict[str, ast.ClassDef] = {}
    functions: dict[str, list[ast.FunctionDef]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            classes[node.name] = node
        elif isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            functions.setdefault(node.name, []).append(node)
    return classes, functions


def _is_property_setter(node: ast.FunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Attribute) and dec.attr == "setter":
            return True
    return False


def _stub_class_members(cls_node: ast.ClassDef) -> tuple[set[str], dict[str, list[ast.FunctionDef]]]:
    all_members: set[str] = set()
    callables_and_props: dict[str, list[ast.FunctionDef]] = {}
    for node in cls_node.body:
        if isinstance(node, ast.FunctionDef):
            if node.name.startswith("_"):
                continue
            all_members.add(node.name)
            if not _is_property_setter(node):
                callables_and_props.setdefault(node.name, []).append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if not node.target.id.startswith("_"):
                all_members.add(node.target.id)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and not target.id.startswith("_"):
                    all_members.add(target.id)
    return all_members, callables_and_props


def test_py_typed_marker_present() -> None:
    """PEP 561 py.typed marker must be packaged inside rust_simulation_tools."""
    marker = _package_dir() / "py.typed"
    assert marker.is_file(), f"Missing PEP 561 marker file: {marker}"


def test_stub_file_present_and_valid_syntax() -> None:
    """Packaged __init__.pyi stub must exist and parse as valid Python syntax."""
    tree = _parse_stub()
    assert isinstance(tree, ast.Module)


def test_module_level_symbol_parity() -> None:
    """Every public compiled class and function must match __init__.pyi with no gaps or phantoms."""
    tree = _parse_stub()
    runtime_classes, runtime_functions = _runtime_public_symbols()
    stub_classes, stub_functions = _stub_top_level_symbols(tree)

    missing_classes = set(runtime_classes) - set(stub_classes)
    phantom_classes = set(stub_classes) - set(runtime_classes)
    assert not missing_classes, f"Classes missing from __init__.pyi: {sorted(missing_classes)}"
    assert not phantom_classes, f"Stale/phantom classes in __init__.pyi: {sorted(phantom_classes)}"

    missing_functions = runtime_functions - set(stub_functions)
    phantom_functions = set(stub_functions) - runtime_functions
    assert not missing_functions, f"Functions missing from __init__.pyi: {sorted(missing_functions)}"
    assert not phantom_functions, (
        f"Stale/phantom functions in __init__.pyi: {sorted(phantom_functions)}"
    )


def test_class_member_parity() -> None:
    """Every public method, property, and attribute on each compiled class must match __init__.pyi."""
    tree = _parse_stub()
    runtime_classes, _ = _runtime_public_symbols()
    stub_classes, _ = _stub_top_level_symbols(tree)

    missing_by_class: dict[str, list[str]] = {}
    phantom_by_class: dict[str, list[str]] = {}

    for cls_name, cls_obj in sorted(runtime_classes.items()):
        if cls_name not in stub_classes:
            continue
        runtime_members = {m for m in dir(cls_obj) if not m.startswith("_")}
        stub_members, _ = _stub_class_members(stub_classes[cls_name])

        missing = sorted(runtime_members - stub_members)
        phantom = sorted(stub_members - runtime_members)
        if missing:
            missing_by_class[cls_name] = missing
        if phantom:
            phantom_by_class[cls_name] = phantom

    assert not missing_by_class, f"Class members missing from __init__.pyi: {missing_by_class}"
    assert not phantom_by_class, f"Stale/phantom class members in __init__.pyi: {phantom_by_class}"


def _stub_class_ann_assign_docstrings(cls_node: ast.ClassDef) -> dict[str, str | None]:
    """Map each public ``AnnAssign`` class member name to its following attribute docstring."""
    result: dict[str, str | None] = {}
    body = cls_node.body
    for idx, node in enumerate(body):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            if name.startswith("_"):
                continue
            doc: str | None = None
            if idx + 1 < len(body):
                next_node = body[idx + 1]
                if (
                    isinstance(next_node, ast.Expr)
                    and isinstance(next_node.value, ast.Constant)
                    and isinstance(next_node.value.value, str)
                ):
                    doc = next_node.value.value
            result[name] = doc
    return result


def test_every_public_symbol_has_docstring() -> None:
    """Every public class, method, property, attribute, and function in __init__.pyi must have a docstring."""
    tree = _parse_stub()
    stub_classes, stub_functions = _stub_top_level_symbols(tree)

    missing_docs: list[str] = []

    for func_name, overloads in sorted(stub_functions.items()):
        if not any((ast.get_docstring(fn) or "").strip() for fn in overloads):
            missing_docs.append(f"function {func_name}")

    for cls_name, cls_node in sorted(stub_classes.items()):
        if not (ast.get_docstring(cls_node) or "").strip():
            missing_docs.append(f"class {cls_name}")
        _, members = _stub_class_members(cls_node)
        for member_name, defs in sorted(members.items()):
            if not any((ast.get_docstring(fn) or "").strip() for fn in defs):
                missing_docs.append(f"{cls_name}.{member_name}")
        for attr_name, doc in sorted(_stub_class_ann_assign_docstrings(cls_node).items()):
            if not (doc or "").strip():
                missing_docs.append(f"{cls_name}.{attr_name}")

    if missing_docs:
        pytest.fail("Missing docstrings in __init__.pyi:\n  - " + "\n  - ".join(missing_docs))
