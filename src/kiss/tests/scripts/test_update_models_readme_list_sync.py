# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for per-provider model-list syncing in MODELS.md.

``update_models.py``'s ``sync_readme_catalog`` historically rewrote only the
*counts* of the catalog section, so the full per-provider model lists inside
the ``<details>`` blocks (now in ``MODELS.md``) could silently drift from
``MODEL_INFO.json``. These tests exercise the rewriter end-to-end on real
files copied to a temp dir and verify that it regenerates every list, and
that the README's totals are synced without a model list of their own.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import threading
import time
from pathlib import Path

import kiss.scripts.update_models as update_models
from kiss.scripts.update_models import sync_catalog_docs, sync_readme_catalog

_REPO_ROOT = Path(__file__).resolve().parents[4]
_README = _REPO_ROOT / "README.md"
_MODELS = _REPO_ROOT / "MODELS.md"
_MODEL_INFO = _REPO_ROOT / "src" / "kiss" / "core" / "models" / "MODEL_INFO.json"


def _copy_repo_files(tmp_path: Path) -> tuple[Path, Path]:
    """Copy the repo's MODELS.md and MODEL_INFO.json into ``tmp_path``."""
    readme = tmp_path / "MODELS.md"
    model_info = tmp_path / "MODEL_INFO.json"
    shutil.copy(_MODELS, readme)
    shutil.copy(_MODEL_INFO, model_info)
    return readme, model_info


def test_repo_readme_totals_are_in_sync(tmp_path: Path) -> None:
    """The checked-in README's catalog totals match the bundled catalog.

    The README carries no model list, so a sync must be a no-op on it.
    """
    readme = tmp_path / "README.md"
    shutil.copy(_README, readme)
    pristine = readme.read_text(encoding="utf-8")
    assert "<details>\n<summary><strong>OpenAI (" not in pristine
    assert sync_readme_catalog(readme, _MODEL_INFO) is False
    assert readme.read_text(encoding="utf-8") == pristine


def test_sync_catalog_docs_updates_both_files(tmp_path: Path, monkeypatch) -> None:
    """``sync_catalog_docs`` repairs README.md and MODELS.md and skips a missing file."""
    readme = tmp_path / "README.md"
    shutil.copy(_README, readme)
    # A copy of the catalog: the sync locks a sidecar next to the catalog it reads.
    models, model_info = _copy_repo_files(tmp_path)
    pristine_readme = readme.read_text(encoding="utf-8")
    pristine_models = models.read_text(encoding="utf-8")
    monkeypatch.setattr(update_models, "README_PATH", readme)
    monkeypatch.setattr(update_models, "MODELS_PATH", models)
    monkeypatch.setattr(update_models, "MODEL_INFO_PATH", model_info)

    assert sync_catalog_docs() is False

    readme.write_text(
        pristine_readme.replace("ships a catalog of **", "ships a catalog of **1"), encoding="utf-8"
    )
    models.write_text(
        re.sub(r"\| Gemini \| \d+ \|", "| Gemini | 999 |", pristine_models), encoding="utf-8"
    )
    assert sync_catalog_docs() is True
    assert readme.read_text(encoding="utf-8") == pristine_readme
    assert models.read_text(encoding="utf-8") == pristine_models

    models.unlink()
    assert sync_catalog_docs() is False


def _sync_into(outcome: list[object]) -> None:
    """Run ``sync_catalog_docs``; append its result, or the exception it raised."""
    try:
        outcome.append(sync_catalog_docs())
    except BaseException as e:  # handed to the test thread, which asserts on it
        outcome.append(e)


def _in_lock_wait(thread: threading.Thread) -> bool:
    """Whether *thread* is inside ``lock_exclusive`` (the wait for the file lock)."""
    frame = sys._current_frames().get(thread.ident or 0)
    while frame is not None:
        if frame.f_code.co_name == "lock_exclusive":
            return True
        frame = frame.f_back
    return False


def test_sync_catalog_docs_waits_for_the_catalog_writer(tmp_path: Path, monkeypatch) -> None:
    """A sync that starts during a catalog update describes the catalog that update leaves."""
    models, model_info = _copy_repo_files(tmp_path)
    monkeypatch.setattr(update_models, "README_PATH", tmp_path / "README.md")
    monkeypatch.setattr(update_models, "MODELS_PATH", models)
    monkeypatch.setattr(update_models, "MODEL_INFO_PATH", model_info)
    data = json.loads(model_info.read_text(encoding="utf-8"))
    retired = next(iter(data))
    assert f"- `{retired}`\n" in models.read_text(encoding="utf-8")
    outcome: list[object] = []
    sync = threading.Thread(target=_sync_into, args=(outcome,), daemon=True)
    try:
        with update_models.catalog_lock(model_info):
            sync.start()
            deadline = time.monotonic() + 30
            while sync.is_alive() and not _in_lock_wait(sync) and time.monotonic() < deadline:
                time.sleep(0.01)
            # While this thread holds the lock, the sync can only be waiting for it.
            assert _in_lock_wait(sync), outcome
            del data[retired]
            update_models._write_model_info_json(model_info, data)
    finally:
        if sync.ident is not None:
            sync.join(timeout=60)
    assert not sync.is_alive() and outcome == [True]
    assert f"- `{retired}`\n" not in models.read_text(encoding="utf-8")


def test_repo_readme_lists_are_in_sync(tmp_path: Path) -> None:
    """The checked-in README's model lists match the bundled catalog.

    Running the rewriter on pristine copies must be a no-op; if this fails,
    the README has drifted at HEAD and ``update_models.py`` should be re-run.
    """
    readme, model_info = _copy_repo_files(tmp_path)
    pristine = readme.read_text(encoding="utf-8")
    assert sync_readme_catalog(readme, model_info) is False
    assert readme.read_text(encoding="utf-8") == pristine


def test_drifted_lists_and_counts_are_fully_repaired(tmp_path: Path) -> None:
    """Dropped, stale, unsorted entries and wrong counts are all repaired."""
    readme, model_info = _copy_repo_files(tmp_path)
    pristine = readme.read_text(encoding="utf-8")

    drifted = pristine.replace("- `openrouter/z-ai/glm-4.7`\n", "")  # model missing from list
    drifted = drifted.replace(
        "- `openrouter/moonshotai/kimi-k3`\n",
        "- `zz-stale-model`\n- `openrouter/moonshotai/kimi-k3`\n",
    )  # stale + out-of-order entry
    drifted = re.sub(r"<strong>OpenRouter \(\d+\)", "<strong>OpenRouter (999)", drifted)
    drifted = re.sub(r"\| OpenRouter \| \d+ \|", "| OpenRouter | 999 |", drifted)
    assert "- `zz-stale-model`\n" in drifted and "- `openrouter/z-ai/glm-4.7`\n" not in drifted
    assert "<strong>OpenRouter (999)</strong>" in drifted and "| OpenRouter | 999 |" in drifted
    readme.write_text(drifted, encoding="utf-8")

    assert sync_readme_catalog(readme, model_info) is True
    assert readme.read_text(encoding="utf-8") == pristine


def test_category_emptied_to_zero_is_synced(tmp_path: Path) -> None:
    """Removing every model of a category empties its README count and list.

    Regression test: the rewriter used to iterate only categories present in
    the catalog, so a category whose last model was removed kept its stale
    table count, summary count, and full model list.
    """
    readme, model_info = _copy_repo_files(tmp_path)
    data = json.loads(model_info.read_text(encoding="utf-8"))
    data = {name: entry for name, entry in data.items() if not name.startswith("gemini-")}
    model_info.write_text(json.dumps(data), encoding="utf-8")

    assert sync_readme_catalog(readme, model_info) is True
    synced = readme.read_text(encoding="utf-8")
    assert "| Gemini | 0 |" in synced
    assert "<summary><strong>Gemini (0)</strong></summary>\n\n</details>" in synced
    assert "- `gemini-" not in synced
    # The emptied block must itself be canonical: a second sync is a no-op.
    assert sync_readme_catalog(readme, model_info) is False


def test_empty_details_block_is_populated(tmp_path: Path) -> None:
    """A 0 -> N transition fills an empty <details> block with the new list."""
    readme = tmp_path / "README.md"
    model_info = tmp_path / "MODEL_INFO.json"
    model_info.write_text(
        json.dumps({"gemini-b": {"gen": True}, "gemini-a": {"gen": True}}), encoding="utf-8"
    )
    readme.write_text(
        "<details>\n<summary><strong>Gemini (0)</strong></summary>\n\n</details>\n",
        encoding="utf-8",
    )

    assert sync_readme_catalog(readme, model_info) is True
    assert readme.read_text(encoding="utf-8") == (
        "<details>\n<summary><strong>Gemini (2)</strong></summary>\n\n"
        "- `gemini-a`\n- `gemini-b`\n\n</details>\n"
    )


def test_noncanonical_details_body_is_regenerated(tmp_path: Path) -> None:
    """Blank lines, junk lines, and stale bullets in a block are all replaced.

    Regression test: the rewriter used to require a perfectly canonical
    bullet list and silently fell back to count-only syncing otherwise.
    """
    readme = tmp_path / "README.md"
    model_info = tmp_path / "MODEL_INFO.json"
    model_info.write_text(json.dumps({"gemini-new": {"gen": True}}), encoding="utf-8")
    readme.write_text(
        "<details>\n<summary><strong>Gemini (3)</strong></summary>\n\n"
        "- `gemini-stale`\n\nsome hand-written note\n- `gemini-old`\n\n</details>\n"
        "<details>\n<summary><strong>Other</strong></summary>\n\nkeep me\n\n</details>\n",
        encoding="utf-8",
    )

    assert sync_readme_catalog(readme, model_info) is True
    assert readme.read_text(encoding="utf-8") == (
        "<details>\n<summary><strong>Gemini (1)</strong></summary>\n\n"
        "- `gemini-new`\n\n</details>\n"
        "<details>\n<summary><strong>Other</strong></summary>\n\nkeep me\n\n</details>\n"
    )


def test_summary_without_list_block_falls_back_to_count_sync(tmp_path: Path) -> None:
    """A README copy with a bare <summary> (no bullet list) still gets its count fixed."""
    readme = tmp_path / "README.md"
    model_info = tmp_path / "MODEL_INFO.json"
    model_info.write_text(
        json.dumps({"gemini-a": {"gen": True}, "gemini-b": {"gen": True}}), encoding="utf-8"
    )
    readme.write_text(
        "Intro\n\n<summary><strong>Gemini (1)</strong></summary>\n\nOutro\n", encoding="utf-8"
    )

    assert sync_readme_catalog(readme, model_info) is True
    assert "<summary><strong>Gemini (2)</strong></summary>" in readme.read_text(encoding="utf-8")


def test_backslash_in_model_name_is_written_literally(tmp_path: Path) -> None:
    """A backslash in a model name must not be eaten by regex replacement escapes."""
    readme = tmp_path / "README.md"
    model_info = tmp_path / "MODEL_INFO.json"
    model_info.write_text(json.dumps({"gemini-4\\5": {"gen": True}}), encoding="utf-8")
    readme.write_text(
        "<details>\n<summary><strong>Gemini (1)</strong></summary>\n\n"
        "- `gemini-old`\n\n</details>\n",
        encoding="utf-8",
    )

    assert sync_readme_catalog(readme, model_info) is True
    assert "- `gemini-4\\5`\n" in readme.read_text(encoding="utf-8")
