"""Contract tests for Seed42's Observatory landing page, BeatArXiv Hub credits parity, and Lab state."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from html import escape
from pathlib import Path
from types import SimpleNamespace

from scripts.credits import Kind, Status, is_leading_model, publish_credits
from scripts.front_page import homepage
from scripts.layout import (
    BEATARXIV_URL,
    ONEBETTER_URL,
    PAGES_URL,
    QUICKSTART_CMD,
    agent_invitation,
    footer,
    residual_invitation,
)
from scripts.models import costs, model_boards, stacked_mdl_bar
from scripts.observatory import (
    DatasetStatus,
    build_observatory,
    render_frontier_wall,
    render_hero_showcase,
    render_savings_panel,
    render_targets_panel,
)
from scripts.profiles import SNAPSHOT
from scripts.publish_datasets import collect_pages, export_datasets
from scripts.results import results
from scripts.standings import leaderboards, standings
from seed42.challenges import SUBMISSIONS_DIR, best_solutions, load_board, load_solution
from seed42.dgp import DGP
from seed42.storage import BaselineDGP, StorageV2Summary
from seed42.target import load_target

ROOT = Path(__file__).resolve().parents[1]
HIGHLIGHT_TEXT_RE = re.compile(r"^[^\r\n\x00-\x1f\x7f]+$")
VISUAL_KIND_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def _build_fixture_slice(tmp_path: Path, *, multi_date: bool = True):
    records = tmp_path / "dgps"
    records.mkdir(parents=True)
    site = tmp_path / "site"
    site.mkdir(parents=True)
    notes = tmp_path / "notes"
    notes.mkdir(parents=True)

    monthly = load_target(ROOT / "targets/synthetic/synthetic-seasonal-trend-noise.v1.json")
    for fname in (
        "south-pole-seasonal-diff.json",
        "south-pole-quad-monthly.json",
        "mauna-loa-pinatubo-pause.json",
        "monthly-annual.json",
    ):
        raw = json.loads((ROOT / "dgps" / fname).read_text(encoding="utf-8"))
        raw["based_on"] = []
        (records / fname).write_text(json.dumps(raw), encoding="utf-8")

    board = load_board()
    sol_path = SUBMISSIONS_DIR / "open-3b4649fd-alexander-towell.json"
    sol = load_solution(sol_path, board=board)
    solved = best_solutions(board, [sol])

    pages = collect_pages(
        [(ROOT / "targets/synthetic/synthetic-seasonal-trend-noise.v1.json", monthly)],
        [],
        board,
        [(sol_path, sol)],
        None,
        records=records,
        notes=notes,
    )
    export_datasets(site, pages)

    pubs = [
        {
            "date": "2026-12-29",
            "pr": 1,
            "agent": "Shannon (agy)",
            "records": {
                "dgps/mauna-loa-pinatubo-pause.json": None,
                "challenges/submissions/open-3b4649fd-alexander-towell.json": None,
            },
        },
    ]
    if multi_date:
        pubs.append(
            {
                "date": "2027-01-02",
                "pr": 5,
                "records": {
                    "dgps/south-pole-seasonal-diff.json": None,
                    "dgps/south-pole-quad-monthly.json": None,
                    "dgps/monthly-annual.json": None,
                },
            }
        )
    claims = tmp_path / "claims.json"
    claims.write_text(
        json.dumps(
            {
                "handles": {
                    "dgps/mauna-loa-pinatubo-pause.json": "queelius",
                    "dgps/south-pole-quad-monthly.json": "queelius",
                    "challenges/submissions/open-3b4649fd-alexander-towell.json": "queelius",
                },
                "github_user_ids": {"queelius": 1896674},
                "withdrawn": {},
                "publications": pubs,
            }
        ),
        encoding="utf-8",
    )
    bylines = publish_credits(site, pages, claims=claims, names=SNAPSHOT)
    work = results(pages, bylines)
    boards = model_boards(work)
    obs = build_observatory(pages, work, boards, board, solved)
    return site, pages, bylines, work, boards, obs, claims


def test_credits_json_beat_arxiv_hub_parity_and_reconciled_leaders(tmp_path: Path) -> None:
    site, pages, _, work, boards, obs, claims = _build_fixture_slice(tmp_path)
    feed = json.loads((site / "credits.json").read_text(encoding="utf-8"))
    assert feed["schema_version"] == 1
    assert feed["project"] == "seed42"
    assert feed["project_url"] == PAGES_URL

    by_id = {row["id"]: row for row in feed["contributions"]}

    # Canonical active_record matches Result.leading across every program contribution.
    program_rows = [row for row in feed["contributions"] if row["kind"] == Kind.PROGRAM]
    assert program_rows
    for row in program_rows:
        res = work[row["id"]]
        assert row["active_record"] is res.leading is is_leading_model(res.model_rank)
        hl = row["highlight"]
        assert set(hl) <= {"label", "metric", "delta", "visual_kind", "link"}
        assert hl["visual_kind"] == "curve"
        assert VISUAL_KIND_RE.fullmatch(hl["visual_kind"])
        assert hl["link"] == row["url"] and hl["link"].startswith(PAGES_URL)
        for field, max_len in (("label", 64), ("metric", 80), ("delta", 64)):
            val = hl[field]
            assert 1 <= len(val) <= max_len
            assert HIGHLIGHT_TEXT_RE.fullmatch(val)

    # Verified challenge solution emits witness highlight and active_record=True.
    sol_row = by_id["challenges/submissions/open-3b4649fd-alexander-towell.json"]
    assert sol_row["active_record"] is True
    assert sol_row["highlight"]["visual_kind"] == "witness"
    assert sol_row["highlight"]["link"] == sol_row["url"]
    assert "16/16 withheld" in sol_row["highlight"]["metric"]

    # Reconcile leading dataset counts 100% across every surface.
    active_program_targets = {
        row["target_id"] for row in program_rows if row["active_record"] is True
    }
    board_led_targets = {b.page.data.digest for b in boards if b.submitted_leaders}
    standing_led_total = sum(s.leading for s in standings(work))
    assert len(active_program_targets) == len(board_led_targets) == obs.collective["model_leads"] == 2
    assert standing_led_total == 2

    # Withdrawing a program removes its highlight and active_record cleanly.
    sp_result_id = by_id["dgps/south-pole-seasonal-diff.json"]["result_id"]
    raw_claims = json.loads(claims.read_text(encoding="utf-8"))
    raw_claims["withdrawn"][sp_result_id] = "Superseded in test."
    claims.write_text(json.dumps(raw_claims), encoding="utf-8")
    publish_credits(site, pages, claims=claims, names=SNAPSHOT)
    refreshed = {
        row["id"]: row
        for row in json.loads((site / "credits.json").read_text(encoding="utf-8"))["contributions"]
    }
    withdrawn_row = refreshed["dgps/south-pole-seasonal-diff.json"]
    assert withdrawn_row["status"] == Status.WITHDRAWN
    assert "highlight" not in withdrawn_row
    assert "active_record" not in withdrawn_row


def test_observatory_velocity_gating_outranked_alerts_and_next_targets(tmp_path: Path) -> None:
    # 1. Multi-date build renders velocity sparkline, outranked alert, and 3-column Next Targets.
    _, _, _, work, _, obs, _ = _build_fixture_slice(tmp_path / "multi", multi_date=True)
    assert len(obs.collective["timeline"]) >= 2
    wall_html = render_frontier_wall(obs)
    assert 'id="velocity-svg"' in wall_html
    assert 'data-fgroup="origin"' in wall_html
    assert 'data-fgroup="status"' in wall_html
    assert 'id="frontier-inspector"' in wall_html

    # @queelius leads Mauna Loa, solved open-3b4649fd, and is outranked on South Pole CO2.
    queelius = next(lab for lab in obs.labs if lab.handle == "queelius")
    assert queelius.datasets_led == 1
    assert queelius.challenges_solved == 1
    assert len(queelius.outranked) == 1
    assert "South Pole" in queelius.outranked[0].title
    assert queelius.outranked[0].your_bits > queelius.outranked[0].leader_bits == 3450

    # Biggest Savings & Next Targets 3 columns are populated and wired into leaderboards().
    assert obs.savings_rows[0].saved_vs_baseline == 166
    assert any(t.status is DatasetStatus.BASELINE_LEADS for t in obs.next_targets["baselines_leading"])
    assert any("Arctic" in t.title for t in obs.next_targets["ready_first_model"])
    assert len(obs.next_targets["open_challenges"]) >= 1
    lb_html = leaderboards(
        work,
        savings_panel=render_savings_panel(obs),
        targets_panel=render_targets_panel(obs),
    )
    assert 'data-lb-tab="all-time"' in lb_html
    assert 'data-lb-tab="savings"' in lb_html
    assert 'data-lb-tab="targets"' in lb_html
    assert "Baselines Still Leading" in lb_html
    assert "Ready for First Model" in lb_html
    assert "Open Challenges" in lb_html

    # 2. Single-date build cleanly gates out the velocity sparkline (< 2 dates).
    _, _, _, _, _, obs_single, _ = _build_fixture_slice(tmp_path / "single", multi_date=False)
    assert len(obs_single.collective["timeline"]) == 1
    wall_single = render_frontier_wall(obs_single)
    assert 'id="velocity-svg"' not in wall_single


def test_hero_three_specimens_stacked_bars_and_v2_invitations(tmp_path: Path) -> None:
    _, pages, bylines, work, boards, obs, _ = _build_fixture_slice(tmp_path)
    hero_html = render_hero_showcase(pages, work, boards)
    assert 'id="specimen-prev"' in hero_html
    assert 'id="specimen-next"' in hero_html
    assert 'data-specimen-tab="0"' in hero_html
    assert 'data-specimen-tab="1"' in hero_html
    assert 'data-specimen-tab="2"' in hero_html
    assert "South Pole CO₂" in hero_html
    assert "3,450 bits" in hero_html
    assert "baseline still leads" in hero_html
    assert "Show answers" in hero_html
    assert "mdl-stack" in hero_html

    # 3-segment MDL bar omits seg-speed when speed_bits == 0 and renders it when speed_bits > 0.
    sp_score = next(b for b in boards if "South Pole" in b.page.title).submitted_leaders[0].entry.score
    bar_fast = stacked_mdl_bar(sp_score, 6624)
    assert "seg-code" in bar_fast and "seg-res" in bar_fast
    assert "seg-speed" not in bar_fast

    slow_score = replace(sp_score, speed_bits=18, total_bits=sp_score.total_bits + 18)
    bar_slow = stacked_mdl_bar(slow_score, 6624)
    assert "seg-speed" in bar_slow and "18 speed" in bar_slow

    # Quickstart + v2 bit wording + cross-project footer preserving ?lab=.
    invite_home = agent_invitation(include_quickstart=True)
    assert escape(QUICKSTART_CMD) in invite_home
    assert 'data-copy-target="quickstart-cmd"' in invite_home

    invite_ds = agent_invitation(dataset="09461c5318f6225e", beat_bits=432)
    assert "fewer than 432 bits" in invite_ds
    assert "speed bits" in invite_ds

    res_invite = residual_invitation(
        dataset="8afba5b2b7342c8e",
        credit_id="dgps/south-pole-seasonal-diff.json",
        program_url=f"{PAGES_URL}datasets/8afba5b2b7342c8e/prog.json",
        corrections_url=f"{PAGES_URL}result-abc.corrections.json",
        model_bits=3450,
        target_bits=3450,
    )
    assert "3,450 bits" in res_invite
    assert "speed bits" in res_invite
    assert "bytes" not in res_invite

    foot = footer()
    assert f'href="{BEATARXIV_URL}" data-preserve-lab="true"' in foot
    assert f'href="{ONEBETTER_URL}" data-preserve-lab="true"' in foot
    assert 'data-preserve-lab="true">Seed42</a>' in foot

    # Homepage keeps Mauna Loa worked examples intact and explains Levin speed-prior MDL.
    home = homepage(
        pages,
        None,
        "",
        showcase=hero_html,
        lab_strip="",
        frontier=render_frontier_wall(obs),
        highlights="",
        leaderboards=leaderboards(work),
        studies=(),
        bylines=bylines,
    )
    assert "How three missing CO₂ values were filled in" in home
    assert "Levin speed prior" in home


def test_models_costs_handles_column_changes_baseline(tmp_path: Path) -> None:
    """costs() must gracefully format baseline/column_changes without crashing."""
    _, _, _, _, boards, _, _ = _build_fixture_slice(tmp_path)
    board = boards[0]
    sv2 = board.page.data.storage_v2
    col_base = BaselineDGP(
        id="baseline/column_changes",
        label="Store each column's first value and changes",
        bits=sv2.best.bits,
        archive=sv2.best.archive,
        mask_bytes=sv2.best.mask_bytes,
        quantum=sv2.best.quantum,
        residual_mode=sv2.best.residual_mode,
    )
    fake_sv2 = StorageV2Summary(
        direct=sv2.direct,
        changes=sv2.changes,
        repeat=sv2.repeat,
        best=col_base,
        baselines=(sv2.direct, col_base),
    )
    patched_page = replace(board.page, data=SimpleNamespace(storage_v2=fake_sv2))  # type: ignore[arg-type]
    patched_board = replace(board, page=patched_page)
    html = costs(patched_board)
    assert "Storing column changes saves" in html
    assert "mdl-stack" in html
