"""Bundles the native sources into wheels, which build the engine where they are installed.

``MANIFEST.in`` puts the same sources into source distributions, from which wheels are built too.
Importing this module needs only the standard library.
"""

import shutil
from fnmatch import fnmatchcase
from pathlib import Path

NATIVE_RELATIVE_DIR = Path("native") / "rootba_cuda"
PACKAGED_NATIVE_PARTS = ("gpu_rootba", "_native", "rootba_cuda")
NATIVE_SUFFIXES = (".h", ".hpp", ".cuh", ".cu", ".cpp")
NATIVE_EXACT_NAMES = ("CMakeLists.txt",)


def collect_native_sources(repo_root: Path) -> tuple[Path, ...]:
    directory = Path(repo_root) / NATIVE_RELATIVE_DIR
    found = sorted(
        path
        for path in directory.glob("*")
        if path.is_file() and (path.suffix in NATIVE_SUFFIXES or path.name in NATIVE_EXACT_NAMES)
    )
    if not found:
        raise FileNotFoundError(f"no native sources in {directory}")
    return tuple(found)


def manifest_includes_all_native_sources(repo_root: Path) -> tuple[str, ...]:
    """Returns the native sources, relative to the root; ValueError if MANIFEST.in misses one.

    Reads ``include`` and ``recursive-include`` lines and rejects all others, as those could
    remove files again.
    """
    root, included = Path(repo_root), set()
    names = [path.relative_to(root).as_posix() for path in collect_native_sources(root)]
    for line in (root / "MANIFEST.in").read_text(encoding="utf-8").splitlines():
        match line.partition("#")[0].split():
            case []:
                continue
            case ["include", *paths]:
                included.update(paths)
            case ["recursive-include", directory, *patterns]:
                included.update(
                    name
                    for name in names
                    if name.startswith(f"{directory}/")
                    and any(fnmatchcase(name.rpartition("/")[2], item) for item in patterns)
                )
            case _:
                raise ValueError(f"MANIFEST.in: unsupported line {line!r}")
    missing = [name for name in names if name not in included]
    if missing:
        raise ValueError(f"MANIFEST.in misses {', '.join(missing)}")
    return tuple(names)


def copy_native_sources(repo_root: Path, dest_dir: Path) -> list[str]:
    """Returns the paths of the copies."""
    sources = collect_native_sources(repo_root)
    Path(dest_dir).mkdir(parents=True, exist_ok=True)
    return [str(shutil.copy2(source, Path(dest_dir) / source.name)) for source in sources]


def make_build_py_class(base_cmd: type) -> type:
    """Extends a ``build_py`` command."""
    repo_root = Path(__file__).resolve().parent

    class BuildPyWithNative(base_cmd):
        def _native_directory(self) -> Path:
            return Path(self.build_lib).joinpath(*PACKAGED_NATIVE_PARTS)

        def run(self) -> None:
            super().run()
            copy_native_sources(repo_root, self._native_directory())

        def get_outputs(self, include_bytecode: int = 1) -> list[str]:
            names = [source.name for source in collect_native_sources(repo_root)]
            copies = [str(self._native_directory() / name) for name in names]
            return [*super().get_outputs(include_bytecode), *copies]

    return BuildPyWithNative


if __name__ == "__main__":
    from setuptools import setup
    from setuptools.command.build_py import build_py

    manifest_includes_all_native_sources(Path(__file__).resolve().parent)
    BuildPyWithNative = make_build_py_class(build_py)
    setup(cmdclass={"build_py": BuildPyWithNative})
