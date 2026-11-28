"""The code identity stamped on every report."""

from __future__ import annotations

from pathlib import Path

import pytest

from evals.report import source_hash


def test_source_hash_changes_with_any_matched_file_and_ignores_the_rest(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("a = 1\n")
    (tmp_path / "pkg" / "b.py").write_text("b = 2\n")
    (tmp_path / "notes.txt").write_text("not code\n")
    first = source_hash(["pkg/*.py"], root=tmp_path)
    assert first.startswith("sha256:")
    assert first.endswith(" over pkg/*.py")
    assert len(first.split()[0]) == len("sha256:") + 12
    assert source_hash(["pkg/*.py"], root=tmp_path) == first  # stable
    (tmp_path / "notes.txt").write_text("changed\n")
    assert source_hash(["pkg/*.py"], root=tmp_path) == first  # not matched
    (tmp_path / "pkg" / "b.py").write_text("b = 3\n")
    assert source_hash(["pkg/*.py"], root=tmp_path) != first
    (tmp_path / "pkg" / "b.py").write_text("b = 2\n")
    (tmp_path / "pkg" / "b.py").rename(tmp_path / "pkg" / "c.py")  # same bytes, new name
    assert source_hash(["pkg/*.py"], root=tmp_path) != first


def test_source_hash_needs_files() -> None:
    with pytest.raises(ValueError, match="no files match"):
        source_hash(["no/such/*.py"])


def test_the_evals_stamp_hashes_of_real_stage_code() -> None:
    from evals.interview import STAGE_CODE as INTERVIEW
    from evals.retrieval import STAGE_CODE as RETRIEVAL
    from evals.script import STAGE_CODE as SCRIPT

    for patterns in (INTERVIEW, RETRIEVAL, SCRIPT):
        assert source_hash(patterns).startswith("sha256:")
