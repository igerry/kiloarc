"""The fixed 65-token request against the reference output of the same weights (kiloarc-check)."""
import subprocess
import sys

from conftest import ROOT, library_path


def test_reference_output(weights):
    check = "import sys; sys.path.insert(0, sys.argv[1]); import cli; cli.check(sys.argv[2:])"
    result = subprocess.run([sys.executable, "-c", check, str(ROOT / "python"), weights, str(library_path())],
                            capture_output=True, text=True, timeout=1800)
    last = (result.stdout.strip().splitlines() or [""])[-1]
    assert result.returncode == 0, result.stderr[-2000:]
    assert last.startswith(("PASS", "NOTE")), last
