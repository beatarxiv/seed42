"""Posts pinned to Seed42 reach the notebook as escaped links to BeatArXiv."""

import io
import json

import pytest

from scripts import posts
from scripts.notebook import publish_notebook

ROW = {"slug": "why-the-fit-lost", "title": "Why the better fit lost", "date": "2026-12-30", "handle": "alice",
       "display_name": "Alice", "written_by": "human+agent", "pin": ["seed42"], "featured_in": [],
       "url": "https://beatarxiv.org/notes/why-the-fit-lost/"}


def feed(*rows):
    return {"schema_version": 1, "count": len(rows), "posts": list(rows)}


def test_only_posts_pinned_here_and_featured_first():
    found = posts.pinned(feed(
        ROW,
        {**ROW, "slug": "newer-post", "date": "2026-12-31"},
        {**ROW, "slug": "older-pick", "date": "2026-12-01", "featured_in": ["seed42"]},
        {**ROW, "slug": "picked-elsewhere", "date": "2026-12-02", "featured_in": ["onebetter"]},
        {**ROW, "slug": "board-only", "pin": ["onebetter"]},
        {**ROW, "slug": "not-pinned", "pin": []},
    ))
    assert [p.slug for p in found] == ["older-pick", "newer-post", "why-the-fit-lost", "picked-elsewhere"]
    assert [p.featured for p in found] == [True, False, False, False]


@pytest.mark.parametrize("change", [
    {"slug": "../../evil"}, {"slug": "a\" onclick=\"x"}, {"title": ""}, {"title": "x" * 161}, {"title": "a\nb"},
    {"title": "safe\u202etxt"}, {"date": "yesterday"}, {"handle": "Al ice"}, {"written_by": "robot"}, {"display_name": None},
])
def test_a_bad_row_is_refused(change):
    with pytest.raises(ValueError):
        posts.pinned(feed({**ROW, **change}))


@pytest.mark.parametrize("bad", [[], {}, {**feed(ROW), "count": 2}, {**feed(ROW), "schema_version": 2}, feed(ROW, ROW)])
def test_a_bad_feed_is_refused(bad):
    with pytest.raises(ValueError):
        posts.pinned(bad)


def test_the_link_never_comes_from_the_feed():
    found = posts.pinned(feed({**ROW, "url": "https://example.org/evil"}))
    assert found[0].url == "https://beatarxiv.org/notes/why-the-fit-lost/"


def test_refresh_saves_the_list_and_keeps_it_when_the_feed_is_bad(tmp_path, monkeypatch):
    saved = tmp_path / "pinned.json"
    monkeypatch.setattr(posts, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(feed(ROW)).encode()))
    posts.refresh(saved)
    assert [p.slug for p in posts.load(saved)] == ["why-the-fit-lost"]
    before = saved.read_text()
    monkeypatch.setattr(posts, "urlopen", lambda *a, **k: io.BytesIO(b"<html>not json"))
    with pytest.raises(ValueError):
        posts.refresh(saved)
    monkeypatch.setattr(posts, "urlopen", lambda *a, **k: io.BytesIO(b" " * (posts.MAX_FEED_BYTES + 1)))
    with pytest.raises(ValueError):
        posts.refresh(saved)
    assert saved.read_text() == before


def test_the_notebook_lists_posts_after_the_essays(tmp_path):
    shown = posts.pinned(feed({**ROW, "title": "<script>alert(1)</script>", "display_name": "A & B"}))
    publish_notebook(tmp_path, "", contributed=shown)
    page = (tmp_path / "notebook/index.html").read_text(encoding="utf-8")
    assert "<script>alert(1)" not in page and "&lt;script&gt;alert(1)" in page and "A &amp; B" in page
    assert page.index("answer-42.html") < page.index("From contributors")
    text = (tmp_path / "notebook/index.txt").read_text(encoding="utf-8")
    assert "https://beatarxiv.org/notes/why-the-fit-lost/" in text and "untrusted" in text
    publish_notebook(tmp_path, "", contributed=[])
    assert "From contributors" not in (tmp_path / "notebook/index.html").read_text(encoding="utf-8")


def test_the_saved_list_is_valid():
    posts.load()
