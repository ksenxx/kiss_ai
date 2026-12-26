# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for redundancy_analyzer that verify branch coverage preservation.

Creates real coverage databases with dynamic contexts and verifies the
analyzer correctly identifies redundant tests at the method level.
"""

import os
import subprocess
import sys
from pathlib import Path

import coverage

from kiss.scripts.redundancy_analyzer import _method_name, analyze_redundancy

# What the pytest running this module is told through its environment, which the nested
# pytest must not inherit: options that deselect its tests, or no plugin autoload (no
# pytest-cov).
_PYTEST_CONTROLS = ("PYTEST_ADDOPTS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD", "PYTEST_PLUGINS")


def _create_coverage_db(folder: Path, test_code: str, source_code: str) -> str:
    """Run *test_code* in *folder* under pytest-cov with dynamic contexts.

    Returns the path to the .coverage file.
    """
    (folder / "source_mod.py").write_text(source_code)
    (folder / "test_source.py").write_text(test_code)
    cov_file = folder / ".coverage"
    env = {name: value for name, value in os.environ.items() if name not in _PYTEST_CONTROLS}
    # The sys.monitoring core, coverage's default on this Python, records a line only the
    # first time any test runs it, so every later context would come out empty.
    env["COVERAGE_CORE"] = "ctrace"
    result = subprocess.run(
        [
            sys.executable,  # the venv interpreter; a bare "python" has no pytest on Windows
            "-m",
            "pytest",
            "test_source.py",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            "--cov=source_mod",
            "--cov-branch",
            "--cov-context=test",
            "--no-header",
            "-q",
        ],
        capture_output=True,
        text=True,
        cwd=folder,
        env={**env, "COVERAGE_FILE": str(cov_file)},
        timeout=60,
    )
    assert result.returncode == 0, f"Tests failed:\n{result.stdout}\n{result.stderr}"
    assert cov_file.exists(), f"Coverage file not created at {cov_file}"
    return str(cov_file)


def _empty_coverage_db(folder: Path) -> str:
    """Write a coverage database that measured nothing, for the LCOV-only cases."""
    cov_file = str(folder / ".coverage")
    coverage.CoverageData(basename=cov_file).write()
    return cov_file


def test_lcov_typescript_and_javascript_coverage_redundancy(tmp_path: Path) -> None:
    """LCOV records for *.ts/*.js files participate in redundancy.

    ``test_subset`` covers a strict subset of the lines and branches
    that ``test_superset`` covers (across one TypeScript and one
    JavaScript source file), so the analyzer must mark ``test_subset``
    as redundant even though no Python source file is involved beyond
    the empty .coverage database.
    """
    cov_file = _empty_coverage_db(tmp_path)
    lcov_path = tmp_path / "browser.info"
    with open(lcov_path, "w") as f:
        f.write(
            "TN:test_superset\n"
            "SF:/proj/src/handler.ts\n"
            "DA:1,3\n"
            "DA:2,3\n"
            "DA:3,1\n"
            "BRDA:2,0,0,2\n"
            "BRDA:2,0,1,1\n"
            "FNDA:3,handle\n"
            "end_of_record\n"
            "TN:test_superset\n"
            "SF:/proj/src/util.js\n"
            "DA:10,1\n"
            "end_of_record\n"
            "TN:test_subset\n"
            "SF:/proj/src/handler.ts\n"
            "DA:1,1\n"
            "DA:2,1\n"
            "BRDA:2,0,0,1\n"
            "FNDA:1,handle\n"
            "end_of_record\n"
            "TN:test_unique\n"
            "SF:/proj/src/util.js\n"
            "DA:99,1\n"
            "end_of_record\n"
        )

    redundant = analyze_redundancy(cov_file, lcov_files=[str(lcov_path)])
    assert "test_subset" in redundant
    assert "test_superset" not in redundant
    assert "test_unique" not in redundant


def test_lcov_not_taken_branches_and_unhit_lines_ignored(tmp_path: Path) -> None:
    """``DA:line,0``, ``BRDA:...,-`` and ``FNDA:0,name`` are not items.

    A test whose LCOV record contains only zero-hit / not-taken
    entries has no items, so it is not a method of the analysis at
    all and is never reported.
    """
    cov_file = _empty_coverage_db(tmp_path)
    lcov_path = tmp_path / "browser.info"
    with open(lcov_path, "w") as f:
        f.write(
            "TN:test_real\n"
            "SF:/proj/src/handler.ts\n"
            "DA:1,1\n"
            "BRDA:1,0,0,1\n"
            "FNDA:1,handle\n"
            "end_of_record\n"
            "TN:test_empty\n"
            "SF:/proj/src/handler.ts\n"
            "DA:1,0\n"
            "BRDA:1,0,0,-\n"
            "FNDA:0,handle\n"
            "end_of_record\n"
        )

    redundant = analyze_redundancy(cov_file, lcov_files=[str(lcov_path)])
    assert "test_empty" not in redundant
    assert "test_real" not in redundant


def test_lcov_default_test_name_from_filename(tmp_path: Path) -> None:
    """Records without a ``TN:`` use the LCOV file's stem as the name."""
    cov_file = _empty_coverage_db(tmp_path)
    lcov_path = tmp_path / "playwright_run.info"
    with open(lcov_path, "w") as f:
        f.write(
            "SF:/proj/src/handler.ts\n"
            "DA:1,1\n"
            "end_of_record\n"
            "TN:other\n"
            "SF:/proj/src/handler.ts\n"
            "DA:1,1\n"
            "DA:2,1\n"
            "end_of_record\n"
        )

    redundant = analyze_redundancy(cov_file, lcov_files=[str(lcov_path)])
    assert "playwright_run" in redundant
    assert "other" not in redundant


def test_the_smallest_method_goes_first_and_a_removal_keeps_the_next_one(
    tmp_path: Path,
) -> None:
    """Equal-sized methods are taken by name; what they covered alone with a third keeps it."""
    cov_file = _empty_coverage_db(tmp_path)
    lcov_path = tmp_path / "browser.info"
    covered = {"t_d": (2, 3), "t_c": (1, 2), "t_b": (1,), "t_a": (1,)}
    with open(lcov_path, "w") as f:
        for test, lines in covered.items():
            f.write(f"TN:{test}\nSF:/proj/src/handler.ts\n")
            f.writelines(f"DA:{line},1\n" for line in lines)
            f.write("end_of_record\n")

    redundant = analyze_redundancy(cov_file, lcov_files=[str(lcov_path)])
    # Line 1 is covered three times: t_a and t_b go, which leaves it to t_c alone.
    assert [test for test in redundant if test in covered] == ["t_a", "t_b"]


def test_setup_teardown_arcs_grouped_with_method(tmp_path: Path) -> None:
    """Setup/teardown arcs are merged into the method's arc set.

    A method is only redundant if ALL its arcs (from run + setup +
    teardown) are covered by other methods.  ``test_run`` shares its
    run with ``test_add`` and its setup with ``test_positive``, and its
    teardown alone takes the negative branch: grouped, it covers both
    others and stays.  Phases analyzed apart would report ``|run`` or
    ``|setup`` contexts; setup and teardown left out would keep
    ``test_positive``.
    """
    source = """\
def add(a, b):
    return a + b

def sign(x):
    if x > 0:
        return 1
    return -1
"""
    tests = """\
from source_mod import add, sign

class TestGrouped:
    def setup_method(self):
        sign(1)

    def test_run(self):
        assert add(1, 2) == 3

    def teardown_method(self):
        sign(-1)

def test_add():
    assert add(1, 2) == 3

def test_positive():
    assert sign(1) == 1
"""
    cov_file = _create_coverage_db(tmp_path, tests, source)
    redundant = analyze_redundancy(cov_file)
    assert redundant == ["test_source.py::test_add", "test_source.py::test_positive"]
    _verify_coverage_preserved(cov_file, redundant)


def _verify_coverage_preserved(cov_file: str, redundant: list[str]):
    """Verify that removing redundant methods preserves all arcs."""
    import coverage

    cov = coverage.Coverage(data_file=cov_file)
    cov.load()
    data = cov.get_data()

    all_arcs: set[tuple[str, int, int]] = set()
    contexts = sorted(c for c in data.measured_contexts() if c)
    for ctx in contexts:
        data.set_query_context(ctx)
        for src_file in data.measured_files():
            file_arcs = data.arcs(src_file)
            if file_arcs:
                for f, t in file_arcs:
                    all_arcs.add((src_file, f, t))

    redundant_methods = set(_method_name(r) for r in redundant)
    kept_arcs: set[tuple[str, int, int]] = set()
    for ctx in contexts:
        if _method_name(ctx) not in redundant_methods:
            data.set_query_context(ctx)
            for src_file in data.measured_files():
                file_arcs = data.arcs(src_file)
                if file_arcs:
                    for f, t in file_arcs:
                        kept_arcs.add((src_file, f, t))

    assert kept_arcs == all_arcs, f"Lost arcs: {all_arcs - kept_arcs}"
