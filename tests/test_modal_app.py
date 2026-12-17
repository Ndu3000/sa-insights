"""Static guards on ``modal_app.py``.

Modal re-imports the module inside every container and compares the objects it
builds (secrets, image, volumes) with the ones recorded at deploy time, by count.
Anything that makes that list depend on where the code runs - a workspace query,
the network, the environment - crashes every container on start with "Function
has N dependencies but container got M object ids".

That already happened once: secrets were attached only if ``Secret.objects.list()``
said they existed. Containers are not allowed to list secrets, so they built a
shorter list than the deploy did and all four functions using it crash-looped.

These tests read the source rather than importing it, because the ``modal``
package lives in an optional extra and importing would start a Modal client.
"""

from __future__ import annotations

import ast
from pathlib import Path

SOURCE = (Path(__file__).resolve().parent.parent / "modal_app.py").read_text()
TREE = ast.parse(SOURCE)


def _function(name: str) -> ast.FunctionDef:
    for node in ast.walk(TREE):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in modal_app.py")


def test_no_workspace_queries_at_import():
    # Look at code, not prose: the docstrings are allowed to explain the bug.
    used = {ast.unparse(n) for n in ast.walk(TREE) if isinstance(n, ast.Attribute)}
    assert not any("Secret.objects" in u for u in used)
    assert "modal.is_local" not in used


def _is_plain_secret_ref(node: ast.AST) -> bool:
    """``modal.Secret.from_name("literal")`` and nothing cleverer."""
    return (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "modal.Secret.from_name"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and not node.keywords
    )


def test_module_level_secrets_are_plain_references():
    names = {}
    for node in TREE.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(n, ast.Call) and "Secret" in ast.unparse(n.func)
            for n in ast.walk(node.value)
        ):
            assert _is_plain_secret_ref(node.value), (
                f"{ast.unparse(node.targets[0])} must be modal.Secret.from_name('literal'), "
                "so it cannot differ between deploy and container"
            )
            names[node.targets[0].id] = node.value
    assert names, "expected module-level secret constants"


def test_every_function_secret_list_is_static():
    """``@app.function(secrets=...)`` may only name constants or from_name(literal)."""
    seen = 0
    for node in ast.walk(TREE):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg != "secrets":
                continue
            seen += 1
            items = kw.value.elts if isinstance(kw.value, (ast.List, ast.Tuple)) else [kw.value]
            for item in items:
                assert isinstance(item, ast.Name) or _is_plain_secret_ref(item), (
                    f"secrets= may only hold names or from_name('literal'), got: {ast.unparse(item)}"
                )
    assert seen >= 4, "expected the four functions that take secrets"
