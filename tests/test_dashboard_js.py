"""Runs the dashboard's JavaScript unit tests (tests/js) when Node.js is installed."""
import glob
import os
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.skipif(shutil.which('node') is None, reason='Node.js is not installed')
def test_alert_logic_js():
    files = sorted(glob.glob(os.path.join(ROOT, 'tests', 'js', '*.test.js')))
    assert files, 'no JavaScript tests found'
    result = subprocess.run(['node', '--test', *files], cwd=ROOT,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
