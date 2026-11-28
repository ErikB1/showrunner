"""The bundled corpus (manifest complete and consistent) and user reference files."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from studio.rag import CORPUS_DIR, chunk_text, load_corpus, load_reference_file

MANIFEST = yaml.safe_load((CORPUS_DIR / "manifest.yaml").read_text(encoding="utf-8"))
REQUIRED = {"source_id", "file", "title", "author", "year", "url", "excerpt", "rights"}


def test_every_corpus_file_is_in_the_manifest_and_vice_versa() -> None:
    listed = {entry["file"] for entry in MANIFEST["documents"]}
    on_disk = {p.name for p in CORPUS_DIR.iterdir() if p.suffix == ".md"}
    assert listed == on_disk


@pytest.mark.parametrize("entry", MANIFEST["documents"], ids=lambda e: e["source_id"])
def test_manifest_entries_record_source_and_rights(entry: dict[str, object]) -> None:
    assert set(entry) >= REQUIRED
    assert isinstance(entry["year"], int)
    rights = str(entry["rights"])
    if entry["url"] is None:  # an original note
        assert entry["author"] == "Showrunner project"
        assert "Original" in rights
    else:
        assert str(entry["url"]).startswith("https://www.gutenberg.org/ebooks/")
        assert int(str(entry["year"])) < 1929
        assert "public domain" in rights
        assert str(entry["downloaded_from"]).startswith("https://")


def test_corpus_is_small() -> None:
    total = sum(p.stat().st_size for p in CORPUS_DIR.glob("*.md"))
    assert total < 300_000


def test_load_corpus_reads_manifest_metadata() -> None:
    documents = load_corpus()
    assert [d.source_id for d in documents] == [e["source_id"] for e in MANIFEST["documents"]]
    poetics = next(d for d in documents if d.source_id == "aristotle-poetics")
    assert poetics.title == "Poetics"
    assert poetics.year == 1895
    assert poetics.url == "https://www.gutenberg.org/ebooks/1974"
    assert "reversal" in poetics.text.lower()
    assert not any(d.user_supplied for d in documents)
    assert len({d.source_id for d in documents}) == len(documents)


def test_reference_file_is_user_supplied_with_prefixed_id_and_heading_title(
    tmp_path: Path,
) -> None:
    path = tmp_path / "moodboard.md"
    path.write_text("Intro line.\n\n## Neon Rain ##\n\nWet streets.\n", encoding="utf-8")
    document = load_reference_file(path)
    assert document.source_id == "user:moodboard.md"
    assert document.title == "Neon Rain"
    assert document.user_supplied
    assert document.text.startswith("Intro line.")

    plain = tmp_path / "notes.txt"
    plain.write_text("#nottitle\nJust text.", encoding="utf-8")
    assert load_reference_file(plain).title == "notes"
    named = load_reference_file(plain, source_id="brief-7", title="Brief notes")
    assert (named.source_id, named.title) == ("user:brief-7", "Brief notes")


def test_reference_file_with_a_byte_order_mark_keeps_its_first_heading(tmp_path: Path) -> None:
    path = tmp_path / "win.md"
    path.write_bytes("# Windows notes\r\n\r\nText.\r\n\r\n## Part\r\n\r\nMore.".encode("utf-8-sig"))
    document = load_reference_file(path)
    assert document.title == "Windows notes"
    assert document.text.startswith("# Windows notes\n\nText.")  # no BOM, newlines normalised
    assert chunk_text(document.text)[0].section == "Windows notes"


def test_reference_file_must_be_text_or_markdown(tmp_path: Path) -> None:
    path = tmp_path / "deck.pdf"
    path.write_bytes(b"%PDF")
    with pytest.raises(ValueError, match="reference files"):
        load_reference_file(path)
