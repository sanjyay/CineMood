from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def raw_fixture(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    files = {
        "movies.csv": (
            "movieId,title,genres\n"
            "1,Toy Story (1995),Adventure|Animation\n"
            "2,Film Without Year,Drama\n"
            "3,Unrated (2001),Comedy\n"
        ),
        "ratings.csv": "userId,movieId,rating,timestamp\n1,1,4.0,100\n1,2,3.5,101\n2,1,5.0,102\n",
        "tags.csv": ("userId,movieId,tag,timestamp\n1,1,NA,103\n2,1,animated,104\n3,2,   ,105\n"),
        "genome-scores.csv": "movieId,tagId,relevance\n1,1,0.95\n1,2,0.2\n",
        "genome-tags.csv": "tagId,tag\n1,animation\n2,dark\n",
        "links.csv": "movieId,imdbId,tmdbId\n1,0114709,862\n2,1234567,\n3,7654321,99\n",
    }
    for name, content in files.items():
        (raw / name).write_text(content, encoding="utf-8")
    return raw
