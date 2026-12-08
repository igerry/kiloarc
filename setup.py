"""Wheel build: add the B70 kernel library (built by make) and the reference output.

Metadata is in pyproject.toml. Build with scripts/build_wheel.sh.
"""
import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:  # setuptools before 70.1
    from wheel.bdist_wheel import bdist_wheel

ROOT = Path(__file__).resolve().parent
FILES = {"libkiloarc.so": ROOT / "build" / "b70" / "libkiloarc.so",
         "smoke-speed.json": ROOT / "tests" / "smoke-speed.json"}
# glibc 2.32 is the newest symbol version libkiloarc.so needs (scripts/build_wheel.sh checks it).
PLATFORM = "manylinux_2_32_x86_64"


class BuildWithLibrary(build_py):
    def run(self):
        super().run()
        target = Path(self.build_lib) / "kiloarc"
        for name, source in FILES.items():
            if not source.is_file():
                raise SystemExit(f"{source} is missing; run make first")
            shutil.copy2(source, target / name)


class PlatformWheel(bdist_wheel):
    # The wheel holds a native library loaded with ctypes: any Python 3, one platform.
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        return "py3", "none", PLATFORM


setup(cmdclass={"build_py": BuildWithLibrary, "bdist_wheel": PlatformWheel})
