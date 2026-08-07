from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

from cinemood.config import DatasetConfig
from cinemood.download import archive_is_valid, extract_raw


def test_archive_verification_and_extraction_are_idempotent(tmp_path: Path) -> None:
    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("fixture/movies.csv", "movieId,title,genres\n1,One (2000),Drama\n")
    checksum = hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest()
    config = DatasetConfig("fixture", "unused", checksum, "fixture", ("movies.csv",))

    assert archive_is_valid(archive, checksum)
    raw = extract_raw(config, archive, tmp_path / "raw")
    target = raw / "movies.csv"
    target.write_text("preserved", encoding="utf-8")
    extract_raw(config, archive, tmp_path / "raw")

    assert target.read_text(encoding="utf-8") == "preserved"


def test_invalid_checksum_is_rejected(tmp_path: Path) -> None:
    archive = tmp_path / "bad.zip"
    archive.write_bytes(b"not a zip")
    assert not archive_is_valid(archive, "0" * 32)
