"""All package modules and stable root exports import without side effects."""

import subprocess
import sys


def test_all_macropy_modules_and_root_exports_import():
    script = """
import importlib
import pkgutil
import macropy

for module in pkgutil.walk_packages(macropy.__path__, 'macropy.'):
    importlib.import_module(module.name)
for name in macropy.__all__:
    getattr(macropy, name)
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stderr
