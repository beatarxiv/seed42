"""Seed42 Observatory: 3-specimen hero showcase, dataset frontier mosaic, momentum tabs, and Lab data."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import Enum
from html import escape
from typing import Any

from scripts.credits import Kind, is_beats_baseline, is_leading_model
from scripts.layout import BEATARXIV_URL, ONEBETTER_URL
from scripts.models import Board, stacked_mdl_bar, waiting_first_model_pages
from scripts.one_line import REFERENCE as ONE_LINE_REFERENCE
from scripts.publish_datasets import Page
from scripts.results import Result
from scripts.standings import standings
from scripts.storage import bits
from seed42.challenges import BoardEntry, SolvedRow
from seed42.dgp import PROGRAM_SCHEMA
from seed42.program import run_program
from seed42.target import RoundingRule


class DatasetStatus(str, Enum):
    """Canonical frontier status for every dataset on Seed42."""

    MODEL_LEADS = "model_leads"
    CHALLENGE_SOLVED = "challenge_solved"
    BASELINE_LEADS = "baseline_leads"
    NEEDS_MODEL = "needs_model"
    CHALLENGE_OPEN = "challenge_open"
    RECIPE_ONLY = "recipe_only"

    @property
    def badge_label(self) -> str:
        return {
            DatasetStatus.MODEL_LEADS: "Model #1",
            DatasetStatus.CHALLENGE_SOLVED: "Solved",
            DatasetStatus.BASELINE_LEADS: "Baseline #1",
            DatasetStatus.NEEDS_MODEL: "Needs Model",
            DatasetStatus.CHALLENGE_OPEN: "Open Challenge",
            DatasetStatus.RECIPE_ONLY: "Recipe Only",
        }[self]

    @property
    def sort_order(self) -> int:
        return {
            DatasetStatus.MODEL_LEADS: 0,
            DatasetStatus.CHALLENGE_SOLVED: 1,
            DatasetStatus.BASELINE_LEADS: 2,
            DatasetStatus.NEEDS_MODEL: 3,
            DatasetStatus.CHALLENGE_OPEN: 4,
            DatasetStatus.RECIPE_ONLY: 5,
        }[self]


@dataclass(frozen=True)
class DatasetTile:
    slug: str
    digest: str
    title: str
    origin: str  # "measured" | "synthetic"
    status: DatasetStatus
    count_label: str
    direct_bits: int
    baseline_bits: int
    baseline_id: str
    best_bits: int
    program_bits: int
    residual_bits: int
    speed_bits: int
    savings_bits: int
    savings_pct: float
    leader_name: str | None
    leader_handle: str | None
    leader_anchor: str | None
    model_count: int
    withheld_verified: int
    href: str
    latest_date: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "title": self.title,
            "origin": self.origin,
            "status": self.status.value,
            "status_label": self.status.badge_label,
            "count": self.count_label,
            "direct_bits": self.direct_bits,
            "baseline_bits": self.baseline_bits,
            "baseline_id": self.baseline_id,
            "best_bits": self.best_bits,
            "program_bits": self.program_bits,
            "residual_bits": self.residual_bits,
            "speed_bits": self.speed_bits,
            "savings_bits": self.savings_bits,
            "savings_pct": self.savings_pct,
            "leader_name": self.leader_name,
            "leader_handle": self.leader_handle,
            "leader_anchor": self.leader_anchor,
            "model_count": self.model_count,
            "withheld_verified": self.withheld_verified,
            "href": self.href,
            "latest_date": self.latest_date,
        }


@dataclass(frozen=True)
class SavingsRow:
    dataset_slug: str
    dataset_title: str
    origin: str
    model_title: str
    result_link: str
    author_name: str
    author_handle: str | None
    author_anchor: str
    baseline_bits: int
    direct_bits: int
    total_bits: int
    program_bits: int
    residual_bits: int
    speed_bits: int
    saved_vs_baseline: int
    pct_vs_baseline: float
    saved_vs_direct: int
    is_leader: bool
    day: str


@dataclass(frozen=True)
class OutrankedItem:
    slug: str
    title: str
    your_bits: int
    leader_bits: int
    leader_label: str
    href: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "title": self.title,
            "your_bits": self.your_bits,
            "leader_bits": self.leader_bits,
            "leader_label": self.leader_label,
            "href": self.href,
        }


@dataclass(frozen=True)
class LabContributor:
    handle: str
    name: str
    anchor: str
    profile_url: str
    datasets_led: int
    models_scored: int
    challenges_solved: int
    datasets_added: int
    notes: int
    cited_by: int
    led_slugs: tuple[str, ...]
    solved_slugs: tuple[str, ...]
    outranked: tuple[OutrankedItem, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "handle": self.handle,
            "name": self.name,
            "anchor": self.anchor,
            "profile_url": self.profile_url,
            "datasets_led": self.datasets_led,
            "models_scored": self.models_scored,
            "challenges_solved": self.challenges_solved,
            "datasets_added": self.datasets_added,
            "notes": self.notes,
            "cited_by": self.cited_by,
            "led_slugs": list(self.led_slugs),
            "solved_slugs": list(self.solved_slugs),
            "outranked": [item.to_dict() for item in self.outranked],
        }


@dataclass(frozen=True)
class Seed42Observatory:
    tiles: tuple[DatasetTile, ...]
    collective: dict[str, Any]
    savings_rows: tuple[SavingsRow, ...]
    next_targets: dict[str, tuple[DatasetTile, ...]]
    labs: tuple[LabContributor, ...]

    def to_client_json(self) -> dict[str, Any]:
        return {
            "collective": self.collective,
            "datasets": [tile.to_dict() for tile in self.tiles],
            "labs": [lab.to_dict() for lab in self.labs],
        }


def _clean_title(title: str) -> str:
    return title.replace("CO2", "CO₂")


def _fill_height_pct(savings_pct: float) -> int:
    """Monotonic, legible vertical fill height for tiles that beat the baseline."""
    clamped = max(0.0, min(100.0, savings_pct))
    if clamped <= 0.0:
        return 0
    return max(18, min(100, round(math.sqrt(clamped / 100.0) * 100.0)))


def build_observatory(
    pages: Sequence[Page],
    records: Mapping[str, Result],
    boards: Sequence[Board],
    challenge_board: Mapping[str, BoardEntry],
    solved_challenges: Mapping[str, SolvedRow],
) -> Seed42Observatory:
    """Build reconciled Observatory state from canonical Seed42 pages, records, and boards."""
    boards_by_digest = {b.page.data.digest: b for b in boards}
    waiting_digests = {p.data.digest for p in waiting_first_model_pages(pages, boards)}

    # Index active verified challenge solutions per target digest.
    solutions_by_digest: dict[str, list[Result]] = defaultdict(list)
    for res in records.values():
        if (
            not res.row.withdrawal
            and res.row.credit.kind is Kind.SOLUTION
            and res.entry is not None
            and res.entry.withheld_verified > 0
        ):
            solutions_by_digest[res.row.credit.target_id].append(res)
    for sol_list in solutions_by_digest.values():
        sol_list.sort(key=lambda r: (r.entry.score.program_bits if r.entry else 0, r.row.credit.id))

    tiles: list[DatasetTile] = []
    for page in pages:
        digest = page.data.digest
        title = _clean_title(page.title)
        origin = "measured" if page.empirical_file is not None else "synthetic"
        sv2 = page.data.storage_v2
        direct_bits = sv2.direct.bits
        baseline_bits = sv2.best.bits
        baseline_id = sv2.best.id
        is_withheld = len(page.data.visible) < math.prod(page.data.shape)
        board = boards_by_digest.get(digest)

        if page.data.target.rounding is RoundingRule.INTERVAL:
            tiles.append(
                DatasetTile(
                    slug=page.slug,
                    digest=digest,
                    title=title,
                    origin=origin,
                    status=DatasetStatus.RECIPE_ONLY,
                    count_label=page.count,
                    direct_bits=direct_bits,
                    baseline_bits=baseline_bits,
                    baseline_id=baseline_id,
                    best_bits=baseline_bits,
                    program_bits=0,
                    residual_bits=baseline_bits,
                    speed_bits=0,
                    savings_bits=0,
                    savings_pct=0.0,
                    leader_name=None,
                    leader_handle=None,
                    leader_anchor=None,
                    model_count=0,
                    withheld_verified=0,
                    href=f"datasets/{page.slug}/",
                    latest_date=None,
                )
            )
            continue

        if is_withheld:
            sol_list = solutions_by_digest.get(digest, [])
            if sol_list and sol_list[0].entry is not None:
                best_sol = sol_list[0]
                score = best_sol.entry.score
                saved = max(0, baseline_bits - score.total_bits)
                pct = round(100.0 * saved / max(1, baseline_bits), 1)
                pub_day = (
                    best_sol.row.publication.day.isoformat()
                    if best_sol.row.publication
                    else None
                )
                tiles.append(
                    DatasetTile(
                        slug=page.slug,
                        digest=digest,
                        title=title,
                        origin=origin,
                        status=DatasetStatus.CHALLENGE_SOLVED,
                        count_label=page.count,
                        direct_bits=direct_bits,
                        baseline_bits=baseline_bits,
                        baseline_id=baseline_id,
                        best_bits=score.total_bits,
                        program_bits=score.program_bits,
                        residual_bits=score.residual_bits,
                        speed_bits=score.speed_bits,
                        savings_bits=saved,
                        savings_pct=pct,
                        leader_name=best_sol.row.name,
                        leader_handle=best_sol.row.handle,
                        leader_anchor=best_sol.anchor,
                        model_count=len(sol_list),
                        withheld_verified=best_sol.entry.withheld_verified,
                        href=best_sol.row.link,
                        latest_date=pub_day,
                    )
                )
            else:
                tiles.append(
                    DatasetTile(
                        slug=page.slug,
                        digest=digest,
                        title=title,
                        origin=origin,
                        status=DatasetStatus.CHALLENGE_OPEN,
                        count_label=page.count,
                        direct_bits=direct_bits,
                        baseline_bits=baseline_bits,
                        baseline_id=baseline_id,
                        best_bits=baseline_bits,
                        program_bits=0,
                        residual_bits=baseline_bits,
                        speed_bits=0,
                        savings_bits=0,
                        savings_pct=0.0,
                        leader_name=None,
                        leader_handle=None,
                        leader_anchor=None,
                        model_count=0,
                        withheld_verified=0,
                        href=f"datasets/{page.slug}/",
                        latest_date=None,
                    )
                )
            continue

        if board is not None and board.models:
            best_model = board.models[0]
            score = best_model.entry.score
            first_credit = best_model.credits[0]
            latest_day = (
                board.last_submission.isoformat()
                if board.last_submission != date.min
                else None
            )
            if board.submitted_leaders:
                saved = baseline_bits - score.total_bits
                pct = round(100.0 * saved / max(1, baseline_bits), 1)
                tiles.append(
                    DatasetTile(
                        slug=page.slug,
                        digest=digest,
                        title=title,
                        origin=origin,
                        status=DatasetStatus.MODEL_LEADS,
                        count_label=page.count,
                        direct_bits=direct_bits,
                        baseline_bits=baseline_bits,
                        baseline_id=baseline_id,
                        best_bits=score.total_bits,
                        program_bits=score.program_bits,
                        residual_bits=score.residual_bits,
                        speed_bits=score.speed_bits,
                        savings_bits=saved,
                        savings_pct=pct,
                        leader_name=first_credit.row.name,
                        leader_handle=first_credit.row.handle,
                        leader_anchor=first_credit.anchor,
                        model_count=len(board.models),
                        withheld_verified=0,
                        href=f"models.html#{page.slug}",
                        latest_date=latest_day,
                    )
                )
            else:
                tiles.append(
                    DatasetTile(
                        slug=page.slug,
                        digest=digest,
                        title=title,
                        origin=origin,
                        status=DatasetStatus.BASELINE_LEADS,
                        count_label=page.count,
                        direct_bits=direct_bits,
                        baseline_bits=baseline_bits,
                        baseline_id=baseline_id,
                        best_bits=score.total_bits,
                        program_bits=score.program_bits,
                        residual_bits=score.residual_bits,
                        speed_bits=score.speed_bits,
                        savings_bits=baseline_bits - score.total_bits,
                        savings_pct=round(
                            100.0 * (baseline_bits - score.total_bits) / max(1, baseline_bits),
                            1,
                        ),
                        leader_name=baseline_id,
                        leader_handle=None,
                        leader_anchor=None,
                        model_count=len(board.models),
                        withheld_verified=0,
                        href=f"models.html#{page.slug}",
                        latest_date=latest_day,
                    )
                )
            continue

        tiles.append(
            DatasetTile(
                slug=page.slug,
                digest=digest,
                title=title,
                origin=origin,
                status=DatasetStatus.NEEDS_MODEL,
                count_label=page.count,
                direct_bits=direct_bits,
                baseline_bits=baseline_bits,
                baseline_id=baseline_id,
                best_bits=baseline_bits,
                program_bits=0,
                residual_bits=baseline_bits,
                speed_bits=0,
                savings_bits=0,
                savings_pct=0.0,
                leader_name=baseline_id,
                leader_handle=None,
                leader_anchor=None,
                model_count=0,
                withheld_verified=0,
                href=f"datasets/{page.slug}/",
                latest_date=None,
            )
        )

    tiles.sort(
        key=lambda t: (
            t.status.sort_order,
            0 if t.origin == "measured" else 1,
            -t.savings_pct,
            t.title.casefold(),
            t.slug,
        )
    )

    # Biggest Savings leaderboard: active distinct models that beat automatic storage baselines.
    savings_list: list[SavingsRow] = []
    for board in boards:
        sv2 = board.page.data.storage_v2
        base_bits = sv2.best.bits
        direct_bits = sv2.direct.bits
        origin = "measured" if board.page.empirical_file is not None else "synthetic"
        title = _clean_title(board.page.title)
        for model in board.models:
            score = model.entry.score
            if not is_beats_baseline(score.total_bits, base_bits):
                continue
            saved_base = base_bits - score.total_bits
            pct_base = round(100.0 * saved_base / max(1, base_bits), 1)
            first = model.credits[0]
            day_str = first.row.publication.day.isoformat() if first.row.publication else ""
            savings_list.append(
                SavingsRow(
                    dataset_slug=board.page.slug,
                    dataset_title=title,
                    origin=origin,
                    model_title=first.title,
                    result_link=first.row.link,
                    author_name=first.row.name,
                    author_handle=first.row.handle,
                    author_anchor=first.anchor,
                    baseline_bits=base_bits,
                    direct_bits=direct_bits,
                    total_bits=score.total_bits,
                    program_bits=score.program_bits,
                    residual_bits=score.residual_bits,
                    speed_bits=score.speed_bits,
                    saved_vs_baseline=saved_base,
                    pct_vs_baseline=pct_base,
                    saved_vs_direct=direct_bits - score.total_bits,
                    is_leader=is_leading_model(model.rank),
                    day=day_str,
                )
            )
    savings_list.sort(
        key=lambda row: (
            -row.saved_vs_baseline,
            -row.pct_vs_baseline,
            row.total_bits,
            row.dataset_slug,
        )
    )

    # Next Targets 3 columns: Baselines Still Leading / Ready for First Model / Open Challenges.
    baselines_leading = sorted(
        (t for t in tiles if t.status is DatasetStatus.BASELINE_LEADS),
        key=lambda t: (0 if t.origin == "measured" else 1, abs(t.savings_bits), t.title.casefold()),
    )
    ready_first_model = sorted(
        (t for t in tiles if t.digest in waiting_digests),
        key=lambda t: (t.title.casefold(), t.slug),
    )
    open_challenges = sorted(
        (t for t in tiles if t.status is DatasetStatus.CHALLENGE_OPEN),
        key=lambda t: (t.title.casefold(), t.slug),
    )

    # Daily cumulative velocity timeline for active dated models + verified challenge solutions.
    result_earliest_day: dict[str, str] = {}
    for res in records.values():
        if res.row.withdrawal or not res.row.publication:
            continue
        if res.row.credit.kind not in (Kind.PROGRAM, Kind.SOLUTION):
            continue
        rid = res.row.credit.result_id or res.row.credit.id
        day_iso = res.row.publication.day.isoformat()
        if rid not in result_earliest_day or day_iso < result_earliest_day[rid]:
            result_earliest_day[rid] = day_iso
    daily_counts = Counter(result_earliest_day.values())
    timeline: list[dict[str, Any]] = []
    running = 0
    for day_iso in sorted(daily_counts):
        n_day = daily_counts[day_iso]
        running += n_day
        timeline.append({"d": day_iso, "n": n_day, "cum": running})

    # Reconciled Lab contributor summaries for reviewed @handles.
    all_standings = standings(records)
    labs_list: list[LabContributor] = []
    for standing in all_standings:
        row = standing.credits[0].row
        if not row.handle:
            continue
        handle = row.handle
        led_slugs = sorted(
            {
                r.page.slug
                for r in standing.credits
                if r.row.credit.kind is Kind.PROGRAM and r.leading
            }
        )
        solved_slugs = sorted(
            {
                r.page.slug
                for r in standing.credits
                if r.row.credit.kind is Kind.SOLUTION and r.entry and r.entry.withheld_verified > 0
            }
        )
        # Find datasets where this contributor submitted an active model but is NOT currently #1.
        outranked: list[OutrankedItem] = []
        for board in boards:
            mine = [
                m
                for m in board.models
                if any(c.row.handle == handle for c in m.credits)
            ]
            if not mine:
                continue
            best_mine = min(mine, key=lambda m: m.total_bits)
            if is_leading_model(best_mine.rank):
                continue
            if board.submitted_leaders:
                leader = board.submitted_leaders[0].credits[0].row
                leader_label = f"@{leader.handle}" if leader.handle else leader.name
            else:
                leader_label = board.page.data.storage_v2.best.id
            outranked.append(
                OutrankedItem(
                    slug=board.page.slug,
                    title=_clean_title(board.page.title),
                    your_bits=best_mine.total_bits,
                    leader_bits=board.best_bits,
                    leader_label=leader_label,
                    href=f"models.html#{board.page.slug}",
                )
            )
        outranked.sort(key=lambda item: (item.your_bits - item.leader_bits, item.slug))
        labs_list.append(
            LabContributor(
                handle=handle,
                name=row.name,
                anchor=standing.anchor,
                profile_url=row.profile_url or f"{BEATARXIV_URL}contributors/{handle}/",
                datasets_led=standing.leading,
                models_scored=standing.programs,
                challenges_solved=standing.solved,
                datasets_added=standing.datasets,
                notes=standing.notes,
                cited_by=standing.cited_by,
                led_slugs=tuple(led_slugs),
                solved_slugs=tuple(solved_slugs),
                outranked=tuple(outranked),
            )
        )

    measured_count = sum(1 for p in pages if p.empirical_file is not None)
    model_leads_count = sum(1 for t in tiles if t.status is DatasetStatus.MODEL_LEADS)
    solved_count = sum(1 for t in tiles if t.status is DatasetStatus.CHALLENGE_SOLVED)
    hidden_recovered = sum(t.withheld_verified for t in tiles if t.status is DatasetStatus.CHALLENGE_SOLVED)
    models_scored_count = len(
        {
            r.row.credit.result_id
            for r in records.values()
            if r.row.credit.kind is Kind.PROGRAM and not r.row.withdrawal
        }
    )

    collective: dict[str, Any] = {
        "total_datasets": len(pages),
        "measured": measured_count,
        "synthetic": len(pages) - measured_count,
        "model_leads": model_leads_count,
        "challenges_total": len(challenge_board),
        "challenges_solved": solved_count,
        "hidden_recovered": hidden_recovered,
        "models_scored": models_scored_count,
        "datasets_with_models": len(boards),
        "contributors": len(all_standings),
        "timeline": timeline,
    }

    return Seed42Observatory(
        tiles=tuple(tiles),
        collective=collective,
        savings_rows=tuple(savings_list),
        next_targets={
            "baselines_leading": tuple(baselines_leading),
            "ready_first_model": tuple(ready_first_model),
            "open_challenges": tuple(open_challenges),
        },
        labs=tuple(labs_list),
    )


def _mini_series_svg(
    values: Sequence[float],
    *,
    aria_label: str,
    left_label: str,
    right_label: str,
    accent_class: str = "spec-line",
    show_dots: bool = False,
) -> str:
    """Compact inline SVG plot for hero specimens."""
    w, h = 430, 106
    pad_l, pad_r, pad_t, pad_b = 12, 12, 12, 22
    uw = w - pad_l - pad_r
    uh = h - pad_t - pad_b
    low, high = min(values), max(values)
    span = high - low if high > low else 1.0
    n = len(values)
    coords = [
        (
            pad_l + (uw / 2 if n <= 1 else i * uw / (n - 1)),
            pad_t + uh - (v - low) / span * uh,
        )
        for i, v in enumerate(values)
    ]
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
    area = (
        f"M{coords[0][0]:.2f},{pad_t + uh:.2f} "
        + " ".join(f"L{x:.2f},{y:.2f}" for x, y in coords)
        + f" L{coords[-1][0]:.2f},{pad_t + uh:.2f} Z"
    )
    dots = ""
    if show_dots:
        dots = "".join(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.3" class="spec-dot"/>'
            for x, y in coords
        )
    mid_y = pad_t + uh / 2
    return (
        f'<svg class="specimen-chart" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(aria_label)}">'
        f'<path d="M{pad_l} {pad_t}H{w - pad_r}M{pad_l} {mid_y:.1f}H{w - pad_r}M{pad_l} {pad_t + uh}H{w - pad_r}" '
        f'stroke="var(--line)" stroke-dasharray="3 5" fill="none"/>'
        f'<path class="spec-area {accent_class}-area" d="{area}"/>'
        f'<polyline class="{accent_class}" points="{pts}" fill="none"/>'
        f'{dots}'
        f'<text x="{pad_l}" y="{h - 5}" class="spec-axis" text-anchor="start">{escape(left_label)}</text>'
        f'<text x="{w - pad_r}" y="{h - 5}" class="spec-axis" text-anchor="end">{escape(right_label)}</text>'
        f'</svg>'
    )


def _specimen_python_leader(boards: Sequence[Board]) -> tuple[str, str, str] | None:
    """Specimen 1: South Pole CO2 (or best Python v2 leader) beating baseline with 3-segment MDL bar."""
    board = next(
        (
            b
            for b in boards
            if b.page.empirical_file == "south-pole-co2-1984-2025.v1.json"
            and b.submitted_leaders
        ),
        None,
    )
    if board is None:
        board = next(
            (
                b
                for b in boards
                if b.submitted_leaders
                and b.submitted_leaders[0].entry.score.program_schema == PROGRAM_SCHEMA
            ),
            None,
        )
    if board is None:
        board = next((b for b in boards if b.submitted_leaders), None)
    if board is None:
        return None

    leader = board.submitted_leaders[0]
    score = leader.entry.score
    sv2 = board.page.data.storage_v2
    saved = sv2.best.bits - score.total_bits
    scale = max(sv2.direct.bits, sv2.best.bits, score.total_bits)
    first_credit = leader.credits[0]
    title = _clean_title(board.page.title)
    values = [v.number for v in board.page.data.target.values]
    if board.page.empirical_file == "south-pole-co2-1984-2025.v1.json":
        left_lbl, right_lbl = f"Jan 1984 ({values[0]:.2f} ppm)", f"Dec 2025 ({values[-1]:.2f} ppm)"
    else:
        left_lbl, right_lbl = f"Start ({values[0]:g})", f"End ({values[-1]:g})"
    chart = _mini_series_svg(
        values,
        aria_label=f"{title}: {len(values)} observed values from {min(values):g} to {max(values):g}",
        left_label=left_lbl,
        right_label=right_lbl,
        accent_class="spec-line",
    )
    code_lines = [
        line
        for line in leader.entry.dgp.program.strip().splitlines()
        if line.strip() and not line.lstrip().startswith(('"""', "'''", "#"))
    ]
    display_code = "\n".join(code_lines[:6])
    n_logic = len(code_lines)
    bars_html = (
        '<dl class="model-bars specimen-bars">'
        f'<div class="bar-row"><dt>Values stored directly</dt><dd>{bits(sv2.direct.bits)}'
        f'<span aria-hidden="true" style="width:{100 * sv2.direct.bits / scale:.4f}%"></span></dd></div>'
        f'<div class="bar-row"><dt>{escape(sv2.best.id)}</dt><dd>{bits(sv2.best.bits)}'
        f'<span aria-hidden="true" style="width:{100 * sv2.best.bits / scale:.4f}%"></span></dd></div>'
        f'<div class="bar-row bar-model shortest"><dt>Python model + corrections</dt>'
        f'<dd>{bits(score.total_bits)}</dd>{stacked_mdl_bar(score, scale)}</div>'
        '</dl>'
    )
    html = f"""
<figcaption><a href="{first_credit.row.link}">{escape(first_credit.row.signature)}</a>
<span class="specimen-delta">-{saved:,} bits vs baseline</span></figcaption>
<h2>{escape(title)} · {n_logic}-line Python model leads</h2>
<p>A sequential <code>seed42-program/2</code> model predicts each month from last year’s change,
beating <code>{escape(sv2.best.id)}</code> ({sv2.best.bits:,} bits) at <strong>{score.total_bits:,} bits</strong>.</p>
{chart}
{bars_html}
<pre class="specimen-code"><code>{escape(display_code)}</code></pre>
<div class="spotlight-links">
<a class="more-link" href="{first_credit.row.link}">Inspect breakdown →</a>
<a href="models.html#{board.page.slug}">Compare models</a></div>"""
    pill = "South Pole CO₂" if "South Pole" in title else title
    return ("Python Model · #1", pill, html)


def _specimen_baseline_leads(
    pages: Sequence[Page],
    boards: Sequence[Board],
) -> tuple[str, str, str] | None:
    """Specimen 2: Measured dataset where an automatic storage baseline still holds #1."""
    boards_by_digest = {b.page.data.digest: b for b in boards}
    preferred = (
        "arctic-september-extent-1979-2026.v1.json",
        "michelson-speed-of-light-1879.v1.json",
    )
    chosen: Page | None = None
    for fname in preferred:
        candidate = next((p for p in pages if p.empirical_file == fname), None)
        if candidate is None:
            continue
        b = boards_by_digest.get(candidate.data.digest)
        if b is None or not b.submitted_leaders:
            chosen = candidate
            break
    if chosen is None:
        for p in pages:
            if p.empirical_file and p.data.target.rounding is not RoundingRule.INTERVAL:
                b = boards_by_digest.get(p.data.digest)
                if b is None or not b.submitted_leaders:
                    chosen = p
                    break
    if chosen is None:
        for b in boards:
            if not b.submitted_leaders:
                chosen = b.page
                break
    if chosen is None:
        return None

    sv2 = chosen.data.storage_v2
    title = _clean_title(chosen.title)
    values = [v.number for v in chosen.data.target.values]
    if chosen.empirical_file == "arctic-september-extent-1979-2026.v1.json":
        left_lbl = f"1979 ({values[0]:.2f} M km²)"
        right_lbl = f"2026 ({values[-1]:.2f} M km²)"
    elif chosen.empirical_file == "michelson-speed-of-light-1879.v1.json":
        left_lbl = f"Exp 1, run 1 ({values[0]:g})"
        right_lbl = f"Exp 5, run 20 ({values[-1]:g})"
    else:
        left_lbl, right_lbl = f"1 ({values[0]:g})", f"{len(values)} ({values[-1]:g})"

    chart = _mini_series_svg(
        values,
        aria_label=f"{title}: {len(values)} readings from {min(values):g} to {max(values):g}",
        left_label=left_lbl,
        right_label=right_lbl,
        accent_class="spec-line-warn",
        show_dots=len(values) <= 120,
    )
    scale = max(sv2.direct.bits, sv2.best.bits)
    saved_by_base = sv2.direct.bits - sv2.best.bits
    board = boards_by_digest.get(chosen.data.digest)
    model_row = ""
    if board and board.models:
        top_m = board.models[0]
        scale = max(scale, top_m.total_bits)
        model_row = (
            f'<div class="bar-row bar-model"><dt>Shortest submission</dt>'
            f'<dd>{bits(top_m.total_bits)}</dd>{stacked_mdl_bar(top_m.entry.score, scale)}</div>'
        )
        status_copy = (
            f"<code>{escape(sv2.best.id)}</code> still leads the shortest submission "
            f"by <strong>{bits(top_m.total_bits - sv2.best.bits)}</strong>."
        )
    else:
        status_copy = (
            f"<code>{escape(sv2.best.id)}</code> saves <strong>{bits(saved_by_base)}</strong> over direct storage "
            "and holds Rank #1 unchallenged. A winning Python model must beat it including code, corrections, and speed."
        )
    bars_html = (
        '<dl class="model-bars specimen-bars">'
        f'<div class="bar-row"><dt>Values stored directly</dt><dd>{bits(sv2.direct.bits)}'
        f'<span aria-hidden="true" style="width:{100 * sv2.direct.bits / scale:.4f}%"></span></dd></div>'
        f'<div class="bar-row shortest"><dt>{escape(sv2.best.id)} (Rank #1)</dt><dd>{bits(sv2.best.bits)}'
        f'<span aria-hidden="true" style="width:{100 * sv2.best.bits / scale:.4f}%"></span></dd></div>'
        f'{model_row}'
        '</dl>'
    )
    html = f"""
<figcaption><span>Automatic storage baseline</span>
<span class="specimen-delta is-baseline">Target &lt; {sv2.best.bits:,} bits</span></figcaption>
<h2>{escape(title)} · baseline still leads</h2>
<p>{status_copy}</p>
{chart}
{bars_html}
<div class="spotlight-links">
<a class="more-link" href="datasets/{chosen.slug}/">Inspect {chosen.count} →</a>
<a href="datasets/{chosen.slug}/join.txt">Dataset join.txt</a></div>"""
    return ("Baseline Leads · #1", "Baseline Leads", html)


def _specimen_exact_recovery(records: Mapping[str, Result]) -> tuple[str, str, str] | None:
    """Specimen 3: 72-number synthetic exact recovery with interactive Show answers toggle."""
    example = records.get(ONE_LINE_REFERENCE)
    if not example or example.row.withdrawal or not example.entry:
        return None
    row, entry = example.row, example.entry
    program = entry.dgp.program
    values = run_program(program).values
    visible = set(example.page.data.visible)
    low, high = min(values), max(values)
    dots = []
    for index, value in enumerate(values):
        x = 12 + index * 406 / (len(values) - 1)
        y = 112 - 100 * (value - low) / (high - low)
        category = "given" if index in visible else "recovered"
        dots.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.55" class="{category}"/>')
    agent = f" with AI agent {escape(row.agent)}" if row.agent else ""
    html = f"""
<figcaption><a href="{row.link}">{escape(row.name)}</a>{agent}
<span class="specimen-delta is-exact">{entry.withheld_verified}/{entry.withheld_verified} exact</span></figcaption>
<h2>All {entry.withheld_verified} missing numbers recovered</h2>
<p>We generated {len(values)} sorted random numbers in R and showed an agent {len(visible)}.
It found a {len(program)}-character program that reproduced all {len(values)} to every digit.</p>
<div class="point-key">
<span>{len(visible)} given</span><span>{entry.withheld_verified} recovered</span>
<label><input type="checkbox" checked> Show answers</label>
</div>
<svg class="recovery-plot" viewBox="0 0 430 124" role="img" aria-label="The numbers in ascending order. The agent filled both gaps in the list.">
<path d="M7 18H423M7 62H423M7 106H423" stroke="var(--line)" stroke-dasharray="3 5"/>
{''.join(dots)}</svg>
<code class="specimen-oneline">{escape(program)}</code>
<div class="spotlight-links"><a class="more-link" href="one-line.html">How the agent found the program →</a>
<a href="{row.link}#cite">Cite this result</a></div>"""
    return ("Exact Replay · Verified", "72-Number Replay", html)


def render_hero_showcase(
    pages: Sequence[Page],
    records: Mapping[str, Result],
    boards: Sequence[Board],
) -> str:
    """User-stepped 3-specimen hero showcase (no auto-rotate)."""
    raw_slides = [
        item
        for item in (
            _specimen_python_leader(boards),
            _specimen_baseline_leads(pages, boards),
            _specimen_exact_recovery(records),
        )
        if item is not None
    ]
    if not raw_slides:
        return ""

    slides_html = []
    pills_html = []
    for idx, (kicker, pill_label, content) in enumerate(raw_slides):
        hidden = "" if idx == 0 else " hidden"
        selected = "true" if idx == 0 else "false"
        active = " active" if idx == 0 else ""
        slides_html.append(
            f'<figure class="spotlight specimen-slide" id="specimen-panel-{idx}" '
            f'role="tabpanel" aria-labelledby="specimen-tab-{idx}" '
            f'data-specimen-index="{idx}" data-specimen-kicker="{escape(kicker)}"{hidden}>'
            f'{content}</figure>'
        )
        pills_html.append(
            f'<button type="button" class="spec-pill{active}" id="specimen-tab-{idx}" '
            f'role="tab" aria-selected="{selected}" aria-controls="specimen-panel-{idx}" '
            f'data-specimen-tab="{idx}">{escape(pill_label)}</button>'
        )

    nav_controls = ""
    pills_bar = ""
    if len(raw_slides) > 1:
        nav_controls = (
            '<div class="specimen-nav">'
            '<button type="button" class="specimen-step" id="specimen-prev" aria-label="Previous specimen">&larr;</button>'
            f'<span class="specimen-counter" id="specimen-counter">1 / {len(raw_slides)}</span>'
            '<button type="button" class="specimen-step" id="specimen-next" aria-label="Next specimen">&rarr;</button>'
            '</div>'
        )
        pills_bar = (
            '<div class="specimen-pills" id="specimen-pills" role="tablist" aria-label="Choose specimen">'
            f'{"".join(pills_html)}</div>'
        )

    return f"""
<aside class="specimen-showcase" id="specimen-showcase" aria-label="Seed42 verified specimens">
<div class="specimen-top">
<span class="specimen-kicker" id="specimen-kicker">{escape(raw_slides[0][0])}</span>
{nav_controls}
</div>
<div class="specimen-panels">{''.join(slides_html)}</div>
{pills_bar}
</aside>"""


def _render_velocity_svg(timeline: Sequence[Mapping[str, Any]]) -> str:
    """Server-render velocity sparkline ONLY when >= 2 distinct dates exist."""
    if len(timeline) < 2:
        return ""
    w, h = 320, 72
    pad_l, pad_r, pad_t, pad_b = 10, 10, 10, 18
    uw = w - pad_l - pad_r
    uh = h - pad_t - pad_b
    max_cum = max(1, int(timeline[-1]["cum"]))
    n = len(timeline)
    pts: list[tuple[float, float, Mapping[str, Any]]] = []
    for i, item in enumerate(timeline):
        x = pad_l + (i / (n - 1)) * uw
        y = pad_t + uh - (int(item["cum"]) / max_cum) * uh
        pts.append((x, y, item))
    line_d = " ".join(f"{'M' if i == 0 else 'L'} {x:.1f} {y:.1f}" for i, (x, y, _) in enumerate(pts))
    base_y = pad_t + uh
    area_d = f"{line_d} L {pts[-1][0]:.1f} {base_y} L {pts[0][0]:.1f} {base_y} Z"
    dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" class="vel-dot" '
        f'data-vel-date="{escape(str(item["d"]))}" data-vel-cum="{item["cum"]}" data-vel-day="{item["n"]}">'
        f'<title>{escape(str(item["d"]))}: {item["cum"]} cumulative (+{item["n"]})</title></circle>'
        for x, y, item in pts
    )
    total_cum = int(timeline[-1]["cum"])
    return f"""
<div class="frontier-velocity">
<div class="velocity-head">
<span>Scored velocity</span>
<span class="velocity-readout" id="velocity-readout">{total_cum} cumulative results</span>
</div>
<svg id="velocity-svg" viewBox="0 0 {w} {h}" role="img" aria-label="Cumulative models and verified solutions over time">
<line x1="{pad_l}" y1="{base_y}" x2="{w - pad_r}" y2="{base_y}" stroke="var(--line-strong)" stroke-width="1"/>
<path class="vel-area" d="{area_d}"/>
<path class="vel-line" d="{line_d}" fill="none"/>
{dots}
<text x="{pad_l}" y="{h - 4}" class="vel-axis" text-anchor="start">{escape(str(timeline[0]["d"]))}</text>
<text x="{w - pad_r}" y="{h - 4}" class="vel-axis" text-anchor="end">{escape(str(timeline[-1]["d"]))}</text>
</svg>
</div>"""


def _render_tile_html(tile: DatasetTile) -> str:
    cls = f"ftile ftile-{tile.status.value}"
    if tile.origin == "measured":
        cls += " ftile-measured"
    fill = ""
    if tile.status in (DatasetStatus.MODEL_LEADS, DatasetStatus.CHALLENGE_SOLVED) and tile.savings_pct > 0:
        height_pct = _fill_height_pct(tile.savings_pct)
        fill = f'<span class="ftile-fill" style="height:{height_pct}%"></span>'
    if tile.status is DatasetStatus.MODEL_LEADS:
        detail = f"{tile.best_bits:,} vs {tile.baseline_bits:,} bits (-{tile.savings_pct:.1f}%)"
    elif tile.status is DatasetStatus.CHALLENGE_SOLVED:
        detail = f"{tile.withheld_verified} withheld recovered (-{tile.savings_pct:.1f}% vs baseline)"
    elif tile.status is DatasetStatus.BASELINE_LEADS:
        detail = f"{tile.baseline_id} leads at {tile.baseline_bits:,} bits"
    else:
        detail = f"{tile.baseline_id} at {tile.baseline_bits:,} bits"
    aria = f"{tile.title}, {tile.status.badge_label}, {detail}"
    return (
        f'<a class="{cls}" href="{escape(tile.href)}" data-slug="{escape(tile.slug)}" '
        f'aria-label="{escape(aria)}" title="{escape(tile.title)} · {escape(detail)}">{fill}</a>'
    )


def render_frontier_wall(obs: Seed42Observatory) -> str:
    """Unified Dataset Frontier Mosaic absorbing the old .totals bar into ONE reconciled header."""
    c = obs.collective
    velocity = _render_velocity_svg(c["timeline"])
    head_cls = "frontier-head" if velocity else "frontier-head frontier-head-solo"
    tiles_html = "".join(_render_tile_html(tile) for tile in obs.tiles)
    return f"""
<section class="frontier-wall" id="frontier" aria-labelledby="frontier-heading">
<div class="{head_cls}">
<div class="frontier-title-block">
<p class="frontier-eyebrow">Dataset Frontier · {c["measured"]} measured · {c["synthetic"]} synthetic</p>
<h2 id="frontier-heading">The Frontier</h2>
<nav class="frontier-kpis" aria-label="Collective totals">
<a class="fkpi" href="datasets/"><span class="fkpi-v">{c["total_datasets"]}</span>
<span class="fkpi-l">Datasets</span>
<span class="fkpi-sub">{c["measured"]} measured · {c["synthetic"]} synthetic</span></a>
<a class="fkpi fkpi-lead" href="models.html"><span class="fkpi-v">{c["model_leads"]}</span>
<span class="fkpi-l">Model Leads</span>
<span class="fkpi-sub">Beat automatic baselines</span></a>
<a class="fkpi fkpi-solved" href="challenges.html"><span class="fkpi-v">{c["challenges_solved"]} <small>of {c["challenges_total"]}</small></span>
<span class="fkpi-l">Challenges Solved</span>
<span class="fkpi-sub">{c["hidden_recovered"]:,} hidden recovered</span></a>
<a class="fkpi" href="activity.html"><span class="fkpi-v">{c["models_scored"]}</span>
<span class="fkpi-l">Models Scored</span>
<span class="fkpi-sub">{c["contributors"]} contributor{"s" if c["contributors"] != 1 else ""}</span></a>
</nav>
</div>
{velocity}
</div>
<div class="frontier-controls">
<div class="frontier-group-tabs" role="group" aria-label="Group frontier datasets">
<button type="button" class="fgroup-btn active" data-fgroup="all" aria-pressed="true">All</button>
<button type="button" class="fgroup-btn" data-fgroup="origin" aria-pressed="false">Measured vs. Synthetic</button>
<button type="button" class="fgroup-btn" data-fgroup="status" aria-pressed="false">By Status</button>
</div>
<div class="frontier-legend" aria-label="Tile key">
<span class="fleg"><i class="fleg-swatch fleg-model"></i>Model #1 (% saved)</span>
<span class="fleg"><i class="fleg-swatch fleg-solved"></i>Solved exact</span>
<span class="fleg"><i class="fleg-swatch fleg-baseline"></i>Baseline #1</span>
<span class="fleg"><i class="fleg-swatch fleg-needs"></i>Needs model</span>
<span class="fleg"><i class="fleg-swatch fleg-open"></i>Open challenge</span>
<label class="fleg-lab-toggle" id="lab-highlight-wrap" hidden>
<input type="checkbox" id="lab-highlight-toggle" checked> Highlight my Lab
</label>
</div>
</div>
<div class="frontier-mosaic" id="frontier-mosaic" role="region" aria-label="All datasets frontier mosaic">
<div class="ftile-grid">{tiles_html}</div>
</div>
<div class="frontier-inspector" id="frontier-inspector" aria-live="polite">
<span class="insp-placeholder">Hover or focus any of the <strong>{c["total_datasets"]}</strong> dataset tiles to inspect bit savings and leaders. Click a tile to open it.</span>
</div>
</section>"""


def render_savings_panel(obs: Seed42Observatory) -> str:
    """Biggest Savings tab: scored models strictly beating automatic baselines."""
    rows = obs.savings_rows
    if not rows:
        return (
            '<div class="lb-panel" id="lb-savings" role="tabpanel" aria-labelledby="tab-savings" hidden>'
            '<p class="board-guide">No submitted model currently beats the automatic storage baselines yet.</p>'
            '</div>'
        )
    tr_parts: list[str] = []
    for idx, row in enumerate(rows, 1):
        who_handle = (
            f' <a class="account" href="{BEATARXIV_URL}contributors/{escape(row.author_handle)}/">@{escape(row.author_handle)} ↗</a>'
            if row.author_handle
            else ""
        )
        lead_badge = ' <span class="badge b-exact">#1</span>' if row.is_leader else ""
        speed_txt = f" + {row.speed_bits:,} speed" if row.speed_bits else ""
        tr_parts.append(
            "<tr>"
            f'<td data-label="Rank">#{idx}</td>'
            f'<th scope="row"><a href="models.html#{escape(row.dataset_slug)}">{escape(row.dataset_title)}</a>{lead_badge}'
            f'<small><a href="{escape(row.result_link)}">{escape(row.model_title)}</a> · '
            f'<a href="activity.html#{escape(row.author_anchor)}">{escape(row.author_name)}</a>{who_handle}</small></th>'
            f'<td data-label="Baseline → Model" class="mono-cell">{row.baseline_bits:,} → <strong>{row.total_bits:,}</strong></td>'
            f'<td data-label="Saved vs baseline" class="mono-cell savings-pos"><strong>-{row.saved_vs_baseline:,} bits</strong> '
            f'<span class="savings-pct">(-{row.pct_vs_baseline:.1f}%)</span></td>'
            f'<td data-label="Breakdown" class="mono-cell">{row.program_bits:,} code + {row.residual_bits:,} res{speed_txt}</td>'
            f'<td data-label="Date" class="mono-cell">{escape(row.day) or "—"}</td>'
            "</tr>"
        )
    return f"""
<div class="lb-panel" id="lb-savings" role="tabpanel" aria-labelledby="tab-savings" hidden>
<p class="board-guide">Scored Python models ranked by bits saved below each dataset’s best automatic storage baseline
(total = code + corrections/settings + speed prior).</p>
<table class="savings-table" aria-label="Models ranked by bits saved against automatic baselines">
<thead><tr>
<th scope="col">Rank</th>
<th scope="col">Dataset &amp; model</th>
<th scope="col">Baseline → Model</th>
<th scope="col">Saved vs baseline</th>
<th scope="col">Bit breakdown</th>
<th scope="col">Date</th>
</tr></thead>
<tbody>{"".join(tr_parts)}</tbody>
</table>
</div>"""


def render_targets_panel(obs: Seed42Observatory) -> str:
    """3-column Next Targets tab absorbing standalone #first-models."""
    def render_col(
        title: str,
        subtitle: str,
        items: Sequence[DatasetTile],
        mode: str,
        footer_link: tuple[str, str] | None = None,
    ) -> str:
        li_parts: list[str] = []
        for tile in items:
            if mode == "baseline":
                gap = tile.best_bits - tile.baseline_bits
                pill = '<span class="target-pill target-warn">Baseline #1</span>'
                meta = (
                    f'<code>{escape(tile.baseline_id)}</code> {tile.baseline_bits:,} bits vs '
                    f'best model {tile.best_bits:,} bits (+{gap:,} behind)'
                )
                primary_href = f"models.html#{tile.slug}"
                action = f'<a href="datasets/{escape(tile.slug)}/">Observations</a>'
            elif mode == "first":
                pill = '<span class="target-pill target-info">First model</span>'
                meta = (
                    f'{escape(tile.count_label)} · <code>{escape(tile.baseline_id)}</code> '
                    f'leads at <strong>{tile.baseline_bits:,} bits</strong>'
                )
                primary_href = f"datasets/{tile.slug}/"
                action = f'<a href="datasets/{escape(tile.slug)}/join.txt">join.txt</a>'
            else:
                pill = '<span class="target-pill target-open">Open</span>'
                meta = (
                    f'{escape(tile.count_label)} · baseline {tile.baseline_bits:,} bits on visible cells'
                )
                primary_href = f"datasets/{tile.slug}/"
                action = f'<a href="datasets/{escape(tile.slug)}/join.txt">join.txt</a>'
            li_parts.append(
                '<li class="target-item">'
                f'<div class="target-top"><a href="{escape(primary_href)}">{escape(tile.title)}</a>{pill}</div>'
                f'<div class="target-meta">{meta} · {action}</div>'
                '</li>'
            )
        body = (
            f'<ul class="target-list" role="list">{"".join(li_parts)}</ul>'
            if li_parts
            else '<p class="target-empty">All current targets in this column have been beaten.</p>'
        )
        foot = (
            f'<a class="target-foot-link" href="{escape(footer_link[0])}">{escape(footer_link[1])} →</a>'
            if footer_link
            else ""
        )
        return (
            '<div class="target-col">'
            f'<h3>{escape(title)}</h3>'
            f'<p class="target-sub">{escape(subtitle)}</p>'
            f'{body}{foot}</div>'
        )

    cols = "".join(
        [
            render_col(
                "Baselines Still Leading",
                "Datasets with submitted models where automatic storage still holds Rank #1.",
                obs.next_targets["baselines_leading"],
                "baseline",
                ("models.html", "Compare all models"),
            ),
            render_col(
                "Ready for First Model",
                "Measured datasets waiting for their first scored Python program.",
                obs.next_targets["ready_first_model"],
                "first",
                ("models.html#first-models", "All first-model prompts"),
            ),
            render_col(
                "Open Challenges",
                "Synthetic series with withheld values ready for offline verification.",
                obs.next_targets["open_challenges"],
                "open",
                ("challenges.html#open-challenges", "Full challenge board"),
            ),
        ]
    )
    return f"""
<div class="lb-panel" id="lb-targets" role="tabpanel" aria-labelledby="tab-targets" hidden>
<div class="targets-grid">{cols}</div>
</div>"""


def render_lab_shells() -> tuple[str, str]:
    """Return (lab_strip_html, lab_modal_html) for zero-backend Your Lab mode."""
    strip = '<section class="lab-strip" id="lab-strip" aria-label="Your pinned Lab" hidden></section>'
    modal = f"""
<dialog id="lab-modal" class="lab-dialog" aria-labelledby="lab-modal-title">
<div class="lab-dialog-head">
<div><strong id="lab-modal-title">Your Lab</strong>
<p class="lab-dialog-sub">Pin a contributor handle locally in this browser (zero backend, no sign-in).</p></div>
<button type="button" class="btn btn-sm" id="lab-modal-close">Close</button>
</div>
<form id="lab-handle-form" class="lab-handle-form">
<label class="sr-only" for="lab-handle-input">Contributor handle</label>
<input type="text" id="lab-handle-input" placeholder="Enter or filter @handle (e.g. queelius)…" autocomplete="off" spellcheck="false">
<button type="submit" class="btn btn-primary btn-sm">Pin Lab</button>
</form>
<p class="lab-form-error" id="lab-handle-error" role="alert" hidden></p>
<div class="lab-picker-list" id="lab-picker-list" role="list"></div>
<div class="lab-dialog-foot">
<div class="lab-dialog-links">
<a href="{BEATARXIV_URL}contributors/" data-preserve-lab="true">BeatArXiv directory ↗</a>
<a href="{ONEBETTER_URL}" data-preserve-lab="true">OneBetter ↗</a>
</div>
<button type="button" class="btn btn-sm" id="lab-unpin-btn" hidden>Unpin Lab</button>
</div>
</dialog>"""
    return strip, modal
