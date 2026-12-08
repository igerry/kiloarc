"""Test tiers, chosen by directory:

  tests/unit   CPU only; runs anywhere, including CI
  tests/gpu    kernel checks; need the kernel library and, for most, an Intel Arc Pro B70
  tests/model  end to end; need the GPU and the weights named by KILOARC_MODEL

Tests that cannot run here are skipped, not failed. Options come from the environment:
  KILOARC_LIBRARY  the kernel library (default build/b70/libkiloarc.so)
  KILOARC_MODEL    weights for tests/model: a local directory or a Hugging Face name
"""
import ctypes
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "python", ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def pytest_collection_modifyitems(config, items):
    for item in items:
        tier = Path(str(item.fspath)).relative_to(ROOT / "tests").parts[0]
        if tier in ("gpu", "model"):
            item.add_marker(getattr(pytest.mark, tier))
    # Tests that start their own engine run before the shared server takes the GPU memory.
    items.sort(key=lambda item: "server" in getattr(item, "fixturenames", ()))


def library_path():
    return Path(os.environ.get("KILOARC_LIBRARY") or ROOT / "build" / "b70" / "libkiloarc.so")


@pytest.fixture(scope="session")
def library():
    """The kernel library, loaded; skips when it has not been built."""
    path = library_path()
    if not path.is_file():
        pytest.skip(f"no kernel library at {path} (run make, or set KILOARC_LIBRARY)")
    import torch  # noqa: F401  (loads the SYCL runtime libraries the kernel library links against)
    return ctypes.CDLL(str(path.resolve()))


@pytest.fixture(scope="session")
def xpu(library):
    """An Intel GPU through PyTorch, with the kernel library loaded."""
    import torch
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("no Intel GPU (torch.xpu is not available)")
    return library


@pytest.fixture(scope="session")
def weights(xpu):
    """The weights for end-to-end tests, from KILOARC_MODEL."""
    name = os.environ.get("KILOARC_MODEL")
    if not name:
        pytest.skip("KILOARC_MODEL is not set")
    return name


def weights_root(name):
    """The local folder of weights given as a folder or a downloaded Hugging Face name."""
    if Path(name).is_dir():
        return Path(name)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(name, local_files_only=True))


def engine_command(*args):
    """The engine with the test's Python, as ./kiloarc runs it."""
    return [sys.executable, str(ROOT / "python" / "qwen4_w4_decode.py"), *map(str, args)]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, weights, *extra):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self.log = open(ROOT / "build" / f"test-server-{self.port}.log", "w+") \
            if (ROOT / "build").is_dir() else open(os.devnull, "w")
        self.process = subprocess.Popen(
            engine_command(weights, library_path(), "--serve", f"127.0.0.1:{self.port}", *extra),
            stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"the server exited with status {self.process.returncode}")
            try:
                with urlopen(self.url + "/models", timeout=2):
                    return
            except OSError:
                time.sleep(1)
        self.close()
        raise RuntimeError("the server did not start within 15 minutes")

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(60)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.log.close()


@pytest.fixture(scope="session")
def server(weights):
    """One HTTP server for the session: 32K context, the default queue of 8."""
    running = Server(weights, "--context", "32768")
    yield running
    running.close()
