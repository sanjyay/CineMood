"""Reproducible download and immutable raw-file extraction."""

from __future__ import annotations

import hashlib
import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path

from cinemood.config import DatasetConfig

LOGGER = logging.getLogger(__name__)


def file_md5(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5(usedforsecurity=False)  # noqa: S324 - upstream integrity checksum
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def archive_is_valid(path: Path, expected_md5: str) -> bool:
    if not path.is_file() or file_md5(path) != expected_md5:
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None
    except zipfile.BadZipFile:
        return False


def download_archive(config: DatasetConfig, raw_root: Path) -> Path:
    """Download atomically, skipping an existing archive only when it validates."""
    raw_root.mkdir(parents=True, exist_ok=True)
    destination = raw_root / f"{config.name}.zip"
    if archive_is_valid(destination, config.archive_md5):
        LOGGER.info("Using verified existing archive %s", destination)
        return destination

    temporary = destination.with_suffix(".zip.part")
    temporary.unlink(missing_ok=True)
    LOGGER.info("Downloading %s", config.url)
    try:
        with urllib.request.urlopen(config.url) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        if not archive_is_valid(temporary, config.archive_md5):
            raise ValueError(f"Downloaded archive failed MD5/ZIP verification: {temporary}")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def extract_raw(config: DatasetConfig, archive_path: Path, raw_root: Path) -> Path:
    """Extract required files once; never modify existing raw source files."""
    destination = raw_root / config.name
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        members = {f"{config.archive_root}/{name}": name for name in config.required_files}
        missing_members = set(members) - set(archive.namelist())
        if missing_members:
            raise ValueError(f"Archive is missing required members: {sorted(missing_members)}")
        for member, filename in members.items():
            target = destination / filename
            if target.exists():
                if not target.is_file():
                    raise ValueError(f"Raw target is not a regular file: {target}")
                LOGGER.info("Preserving existing raw file %s", target)
                continue
            temporary = target.with_suffix(target.suffix + ".part")
            with archive.open(member) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output)
            temporary.replace(target)
    return destination


def prepare_raw(config: DatasetConfig, raw_root: Path) -> Path:
    return extract_raw(config, download_archive(config, raw_root), raw_root)
