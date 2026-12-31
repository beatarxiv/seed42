"""Read the minimal public names used on Seed42 from the shared BeatArXiv card."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Collection
from dataclasses import asdict, dataclass
from pathlib import Path
from unicodedata import category
from urllib.request import urlopen

from seed42.dgp import DGPError

FEED = "https://beatarxiv.org/profiles.json"
SNAPSHOT = Path(__file__).resolve().parents[1] / "docs" / "profile-names.json"
JOIN_CONTROLS = "\N{ZERO WIDTH NON-JOINER}\N{ZERO WIDTH JOINER}"


@dataclass(frozen=True)
class Profile:
    handle: str
    display_name: str
    aliases: tuple[str, ...] = ()

    @classmethod
    def parse(cls, data: object) -> Profile:
        if not isinstance(data, dict):
            raise DGPError("invalid shared profile")
        handle = data.get("handle")
        name = data.get("display_name")
        aliases = data.get("aliases", [])
        if not isinstance(handle, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,38}", handle):
            raise DGPError("invalid profile handle")
        if not isinstance(aliases, list) or len(aliases) > 3 or ("aliases" in data and not aliases):
            raise DGPError("invalid public aliases")
        for value in [name, *aliases]:
            if not isinstance(value, str) or len(value.strip()) < 2 or len(value) > 80:
                raise DGPError("invalid public name")
            # Names can need join controls and nonbreaking spaces to render correctly.
            if not all(c.isprintable() or c in JOIN_CONTROLS or category(c) == "Zs" for c in value):
                raise DGPError("invalid public name")
        if len({" ".join(a.split()).casefold() for a in aliases}) != len(aliases):
            raise DGPError("duplicate public alias")
        return cls(handle.lower(), name, tuple(aliases))


def profiles(feed: object, handles: Collection[str]) -> dict[str, Profile]:
    if not isinstance(feed, dict) or type(feed.get("schema_version")) is not int or feed["schema_version"] != 1:
        raise DGPError("unsupported profile feed")
    rows = feed.get("profiles")
    if not isinstance(rows, list) or type(feed.get("count")) is not int or len(rows) != feed["count"]:
        raise DGPError("incomplete profile feed")
    result: dict[str, Profile] = {}
    for row in rows:
        profile = Profile.parse(row)
        if profile.handle in handles:
            if profile.handle in result:
                raise DGPError("ambiguous profile handle")
            result[profile.handle] = profile
    return result


def refresh() -> None:
    """Refresh only the names of reviewed contributors, never full profiles."""
    from scripts.credits import Review

    review = Review.load(SNAPSHOT.with_name("credit-review.json"))
    with urlopen(FEED, timeout=10) as response:
        names = profiles(json.load(response), set(review.handles.values()))
    rows = [{k: v for k, v in asdict(names[h]).items() if v} for h in sorted(names)]
    feed = {"schema_version": 1, "count": len(rows), "profiles": rows}
    text = json.dumps(feed, ensure_ascii=False, indent=2) + "\n"
    SNAPSHOT.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    try:
        refresh()
    except (OSError, ValueError, RecursionError) as exc:
        if not SNAPSHOT.is_file():
            raise
        print(f"Keeping saved public names. Profile refresh failed ({type(exc).__name__}).", file=sys.stderr)
