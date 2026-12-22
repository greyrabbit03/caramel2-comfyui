"""Pytest 8+ collection compatibility for a ComfyUI custom-node root.

Pytest otherwise treats the checkout's ``__init__.py`` as a top-level test
package.  That import cannot resolve its relative ComfyUI imports when the
checkout directory is not a valid Python package name.  Returning a plain
``Dir`` for only the project root avoids that package setup while leaving the
ComfyUI entrypoint and all test modules unchanged.
"""

from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent


@pytest.hookimpl(tryfirst=True)
def pytest_collect_directory(path, parent):
    """Collect the project root as a directory, not a Python package."""
    if path.resolve() == _ROOT:
        return pytest.Dir.from_parent(parent, path=path)
    return None
