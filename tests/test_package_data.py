"""Runtime data files are declared as package data, not found through git (#275).

``[tool.setuptools.package-data]`` keyed every glob under ``"*"``, which
setuptools resolves relative to each package directory, so
``conf/cli_clients/*.json`` meant ``conf/conf/cli_clients/`` and matched
nothing. The clink configs reached the wheel only through setuptools_scm's
git file finder, and a wheel built from a tree without ``.git`` crashed at
import with ``RegistryLoadError: No CLI clients configured``.

This resolves each declared glob the way setuptools does and requires it to
cover every data file the server loads at runtime.
"""

from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - 3.10
    import tomli as tomllib  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parent.parent

# Data files the server reads at runtime, relative to the repository root.
RUNTIME_DATA_GLOBS = ["conf/*.json", "conf/cli_clients/*.json", "systemprompts/clink/*.txt"]


def _declared_package_data() -> set[Path]:
    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = config["tool"]["setuptools"]["package-data"]
    covered: set[Path] = set()
    for package, patterns in package_data.items():
        assert package != "*", "a '*' key resolves globs inside every package dir; key them per package"
        package_dir = REPO_ROOT / package.replace(".", "/")
        assert (package_dir / "__init__.py").is_file(), f"{package} is not a package"
        for pattern in patterns:
            covered.update(path.relative_to(REPO_ROOT) for path in package_dir.glob(pattern))
    return covered


def test_runtime_data_files_are_declared_package_data():
    required = {path.relative_to(REPO_ROOT) for glob in RUNTIME_DATA_GLOBS for path in REPO_ROOT.glob(glob)}
    assert required, "no runtime data files found; RUNTIME_DATA_GLOBS is stale"

    missing = sorted(str(path) for path in required - _declared_package_data())
    assert missing == []
