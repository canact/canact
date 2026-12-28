#!/usr/bin/env python3
"""Tests for scripts/check-release-notes.py."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "check-release-notes.py"

FACTS = """A rate limit stops the rest of the suite.
The streaming probe stops after 180 seconds.
A named local model is one POST /api/show.
"""

CURATED = """A rate limit stops the rest of the suite. The runner returns that error.
A stream that keeps sending bytes stops after 180 seconds.
A named model on the built-in Ollama URL is one POST /api/show.
"""


def run(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def write_notes(directory: Path, text: str) -> Path:
    path = directory / "notes.md"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def test_absent_file_skips() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        result = run([], Path(tmp))
    assert result.returncode == 0, result.stderr
    assert "OK: no RELEASE_NOTES.md" in result.stdout, result.stdout


def test_facts_pass() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        notes = write_notes(directory, FACTS)
        result = run([str(notes)], directory)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK: release notes state the suite stops" in result.stdout


def test_curated_wording_passes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        notes = write_notes(directory, CURATED)
        result = run([str(notes)], directory)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK: release notes state the suite stops" in result.stdout


def test_same_requests_without_facts_fails() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        notes = write_notes(
            directory,
            "A suite host sends the same requests as 0.13.1.\n",
        )
        result = run([str(notes)], directory)
    assert result.returncode == 1, result.stdout
    assert "same requests as 0.13.1" in result.stdout
    assert "rate limit stops the rest of the suite" in result.stdout
    assert "180 seconds" in result.stdout
    assert "POST /api/show" in result.stdout


def test_same_requests_with_facts_passes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        notes = write_notes(
            directory,
            "A suite host sends the same requests as 0.13.1.\n" + FACTS,
        )
        result = run([str(notes)], directory)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK: release notes state the suite stops" in result.stdout


def test_negated_same_requests_passes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        notes = write_notes(
            directory,
            "A suite host does not send the same requests as 0.13.1.\n",
        )
        result = run([str(notes)], directory)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "do not claim the same requests" in result.stdout


def test_partial_facts_still_fail() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        notes = write_notes(
            directory,
            "A suite host sends the same requests as 0.13.1.\n"
            "A rate limit stops the rest of the suite.\n",
        )
        result = run([str(notes)], directory)
    assert result.returncode == 1, result.stdout
    assert "180 seconds" in result.stdout
    assert "POST /api/show" in result.stdout
    assert "rate limit stops the rest of the suite" not in result.stdout


def test_loose_stream_and_show_do_not_count() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        notes = write_notes(
            directory,
            "A suite host sends the same requests as 0.13.1.\n"
            "A rate limit stops the rest of the suite.\n"
            "The streaming catalog lists 180 seconds.\n"
            "A named preview uses POST /api/show.\n",
        )
        result = run([str(notes)], directory)
    assert result.returncode == 1, result.stdout
    assert "stops after 180 seconds" in result.stdout
    assert "one POST /api/show" in result.stdout
    assert "rate limit stops the rest of the suite" not in result.stdout


def test_unnamed_does_not_count_as_named_model() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        notes = write_notes(
            directory,
            "A suite host sends the same requests as 0.13.1.\n"
            "A rate limit stops the rest of the suite.\n"
            "The streaming probe stops after 180 seconds.\n"
            "An unnamed local model is one POST /api/show.\n",
        )
        result = run([str(notes)], directory)
    assert result.returncode == 1, result.stdout
    assert "named local model" in result.stdout


def test_missing_explicit_path_fails() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        missing = Path(tmp) / "nope.md"
        result = run([str(missing)], Path(tmp))
    assert result.returncode == 1, result.stdout
    assert "not found" in result.stderr


def main() -> int:
    tests = [
        test_absent_file_skips,
        test_facts_pass,
        test_curated_wording_passes,
        test_same_requests_without_facts_fails,
        test_same_requests_with_facts_passes,
        test_negated_same_requests_passes,
        test_partial_facts_still_fail,
        test_loose_stream_and_show_do_not_count,
        test_unnamed_does_not_count_as_named_model,
        test_missing_explicit_path_fails,
    ]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"ok  {test.__name__}")
        except AssertionError as err:
            failed += 1
            print(f"FAIL {test.__name__}: {err}")
    if failed:
        print(f"{failed} failed")
        return 1
    print(f"{len(tests)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
