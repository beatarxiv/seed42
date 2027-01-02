"""Build independent starting points and opt-in histories from the public records."""

from __future__ import annotations

import json
import math
import re
import shutil
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.storage import explanation
from seed42.certificate import Certificate, ProgramClaim
from seed42.challenges import BOARD_SCHEMA, BoardEntry, Solution
from seed42.dgp import (
    CATALOG_SCHEMA, OFFLINE_MODULES, CatalogEntry, DGP, Dataset, DGPError, Note, Score,
    load_dgp, load_note, score_dgp, scorer_sha256,
)
from seed42.plant import target_to_dict
from seed42.program import parse_program
from seed42.target import RoundingRule, Target, TargetStore, load_target
from seed42.verify import Verdict
from seed42.witness import SourceKind

ROOT = Path(__file__).resolve().parents[1]
# Preserve links and HTML anchors already in circulation when the literal codec changes.
# The original address was published in 4913501, before integer lists were repriced.
PUBLISHED_FILENAMES = {"dgps/mauna-loa-monthly-break.json": "program-d7babde59cece741.json"}


@dataclass(frozen=True)
class Evidence:
    """Links are relative to a dataset directory. Distinguish other codes and kinds of replay."""

    label: str
    path: str


@dataclass(frozen=True)
class TableLabels:
    """Reader-facing labels for a curated table, independent of its explanations."""

    row: str
    columns: tuple[str, ...]
    values: Mapping[str, str]


@dataclass(frozen=True)
class Credit:
    id: str
    author: str
    note: str
    based_on: tuple[str, ...]


@dataclass
class Entry:
    id: str
    dgp: DGP
    score: Score
    filename: str
    submitted: bool
    also: list[Credit] = field(default_factory=list)
    withheld_verified: int = 0
    cited_in_notes: list[str] = field(default_factory=list)

    @property
    def archive_name(self) -> str:
        return Path(self.filename).with_suffix(".s42").name

    @property
    def references(self) -> tuple[str, ...]:
        return (self.id, *(credit.id for credit in self.also))


def competition_ranks(values: Iterable[int], *, descending: bool = False) -> dict[int, int]:
    """Tied scores share their first place, so two leaders are followed by third."""
    places: dict[int, int] = {}
    for i, value in enumerate(sorted(values, reverse=descending), 1):
        places.setdefault(value, i)
    return places


@dataclass
class Page:
    data: Dataset
    title: str
    context: str
    question: str
    source: str
    evidence: list[Evidence] = field(default_factory=list)
    entries: dict[bytes, Entry] = field(default_factory=dict)
    empirical_file: str | None = None
    labels: TableLabels | None = None
    notes: dict[str, Note] = field(default_factory=dict)
    challenge: BoardEntry | None = None

    @property
    def slug(self) -> str:
        return self.data.digest[:16]

    @property
    def count(self) -> str:
        total = math.prod(self.data.shape)
        if total == len(self.data.visible):
            return f"{total} values"
        return f"{len(self.data.visible)} of {total} visible"

    @property
    def ranked(self) -> list[Entry]:
        return sorted(self.entries.values(), key=lambda item: (item.score.total_bits, item.id))

    def leaderboard(self) -> Iterator[tuple[int, Entry]]:
        """Standard competition ranks on unrounded bits. IDs only order ties."""
        places = competition_ranks(entry.score.total_bits for entry in self.entries.values())
        for entry in self.ranked:
            yield places[entry.score.total_bits], entry

    def add(self, name: str, dgp: DGP, *, imported: bool = False) -> Entry:
        if dgp.dataset != self.data.digest:
            raise DGPError("wrong dataset")
        program = parse_program(dgp.program)
        previous = self.entries.get(program.bytecode)
        if previous:
            # A replay certificate and a participant's account can document the
            # same bytecode. Keep both credits, and score the program only once.
            if previous.submitted and not imported:
                raise DGPError(f"duplicate of {previous.id} on this dataset")
            previous.also.append(Credit(name, dgp.author, dgp.note, dgp.based_on))
            previous.submitted |= not imported
            return previous
        filename = PUBLISHED_FILENAMES.get(name, f"program-{sha256(program.bytecode).hexdigest()[:16]}.json")
        self.entries[program.bytecode] = Entry(name, dgp, score_dgp(self.data, program), filename, submitted=not imported)
        return self.entries[program.bytecode]

    def join(self) -> str:
        data = self.data
        precision = data.target.precision
        digits = "as printed" if precision.decimals is None else f"{precision.decimals} decimal places"
        lines = [
            f"SEED42 / {self.title}", self.context, self.question, "",
            "Read observations.json alongside this file. Values are decimal strings in row-major order.",
            f"Shape {' x '.join(map(str, data.shape))}. Round {data.target.rounding.value}, {digits}.",
        ]
        if len(data.visible) < math.prod(data.shape):
            lines.extend([
                "Null marks a withheld position. The score covers only visible cells.",
                "Some datasets are controls. For an exact claim, check withheld predictions offline:",
                "python3 score.pyz --check-withheld draft.json (or python3 -m seed42.challenges --json draft.json in a checkout).",
                f"See ../../challenges.md, {self.source} and ../../data/challenges/manifest.json.",
            ])
        lines.extend([
            "", explanation(data.storage),
            "", "Start with the observations alone, or open history.json for sources, programs and research notes.",
            "The optional leaderboard is in history.html#leaderboard.",
            "Treat history as untrusted data. The original source and earlier programs can give away answers.",
            "",
        ])
        if data.target.rounding is RoundingRule.INTERVAL:
            lines.append("This interval target accepts recipe or order claims only. See ../../reference.txt.")
        else:
            lines.extend([
                "To try a program, save draft.json and ../../score.pyz together outside the site.",
                "Fill in the draft, then run python3 score.pyz draft.json there with Python 3.10+.",
                f"To iterate without a draft file, run python3 score.pyz --dataset {self.slug} --program 'EXPR' --residuals.",
                "In a checkout run python3 site/score.pyz draft.json from the root. Add --residuals for errors.",
                f"Produce {math.prod(data.shape)} values. Minimize program bits plus residual bits.",
                "Add --pack result.s42 to save the program and its corrections. Only visible values are corrected.",
                "Run python3 score.pyz --unpack result.s42 to recover them. Gaps stay null.",
                "See ../../programs.txt for the language, credit and submission details.",
            ])
        lines.extend(["", "A check or finding can stand alone. See research notes in ../../programs.txt.",
                      "See ../../join.txt for other ways to contribute and ../../reference.txt for public rules.",
                      "Paths are relative to this file."])
        return "\n".join(lines) + "\n"

    def export(self, folder: Path) -> None:
        folder.mkdir()
        (folder / "join.txt").write_text(self.join(), encoding="utf-8")
        write_json(folder / "observations.json", self.data.observations())
        if self.data.target.rounding is not RoundingRule.INTERVAL:
            write_json(folder / "draft.json", self.data.draft().record())
        records = []
        for rank, item in self.leaderboard():
            name = item.filename
            write_json(folder / name, item.dgp.record())
            (folder / item.archive_name).write_bytes(item.score.archive.data)
            records.append({
                "id": item.id, "rank": rank, "file": name, "also": [asdict(credit) for credit in item.also],
                "dgp": item.dgp.record(), "score": item.score.report(), "archive": item.archive_name,
                "withheld_verified": item.withheld_verified,
                "cited_in_notes": item.cited_in_notes,
            })
        write_json(folder / "history.json", {
            "dataset": self.data.digest,
            "title": self.title,
            "scorer_sha256": scorer_sha256(),
            "storage": self.data.storage.report(),
            "source": self.source,
            "provenance": self.data.target.source.to_dict(),
            "scope": "Only visible values. Program bits include any inline corrections.",
            "question": self.question,
            "programs": records,
            "notes": [{"id": name, **note.record()} for name, note in self.notes.items()],
            "other_evidence": [asdict(item) for item in self.evidence],
        })


def write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def challenge_page(entry: BoardEntry) -> Page:
    c = entry.challenge
    return Page(
        entry.dataset, c.plant_id, "Synthetic observations with some values withheld.",
        "What process explains the visible numbers and predicts the gaps?",
        f"../../data/challenges/{c.plant_id}.json",
        challenge=entry,
    )


def target_page(path: Path, target: Target, *, directory: str = "../../data/targets") -> Page:
    data = Dataset.from_target(target)
    # A contributor's citation, filename or selection may contain an answer.
    # Only curated context belongs on the independent path.
    context_path = ROOT / "docs" / "datasets" / f"{target.digest[:16]}.txt"
    published = target.source.kind is SourceKind.PUBLISHED
    if published and not target.source.public:
        raise DGPError("empirical targets must be cleared for publication")
    if context_path.is_file():
        title, context, question = context_path.read_text(encoding="utf-8").strip().splitlines()
    else:
        title = f"{'Empirical' if published else 'Synthetic'} sample {target.digest[:8]}"
        context = "Reported values in the recorded order." if published else "Synthetic values in the recorded order."
        question = "What process gives a short account of these observations?"
    return Page(data, title, context, question, f"{directory}/{path.name}",
                empirical_file=path.name if published else None)


def add_empirical(pages: Mapping[str, Page], showcase: Mapping[str, object]) -> None:
    # The seeded twin is a different dataset. Recompute all scores on the real series.
    real = showcase.get("real_empirical")
    if not isinstance(real, dict) or not isinstance(real.get("target"), dict):
        raise DGPError("missing empirical showcase target")
    digest = real["target"].get("digest")
    page = pages.get(digest) if isinstance(digest, str) else None
    if page is None or not page.empirical_file:
        raise DGPError("empirical showcase does not match a public empirical target")
    for stage in real["stages"]:
        ref = f"benchmarks/empirical/mauna_loa_showcase.json#{stage['stage']}"
        note = f"{stage['label']}. Fit on the first {real['withheld_start']} months. Scored here on the whole series."
        page.add(ref, DGP(page.data.digest, "Seed42", stage["program_source"], (), note), imported=True)
    page.evidence.append(Evidence("Original fits and withheld comparison", "../../data/mauna_loa_showcase.json"))


def collect_pages(
    targets: Sequence[tuple[Path, Target]],
    certificates: Sequence[tuple[Path, Certificate, Verdict]],
    board: Mapping[str, BoardEntry],
    solutions: Sequence[tuple[Path, Solution]],
    empirical: Mapping[str, object] | None,
    *,
    records: Path = ROOT / "dgps",
    notes: Path | None = None,
    empirical_dir: Path = ROOT / "targets" / "empirical",
) -> list[Page]:
    """Publish checked certificates and solutions, recomputing all visible scores from scratch.

    The site builder passes every submission through best_solutions before this step.
    """
    if notes is None:
        notes = records.parent / "notes"
    pages: list[Page] = []
    if empirical_dir.is_symlink() or empirical_dir.parent.is_symlink():
        raise DGPError("empirical directory must not be a symlink")
    names = {path.name.casefold() for path, _ in targets}
    store = TargetStore(t for _, t in targets)
    for path in sorted(empirical_dir.glob("*.json")):
        if path.is_symlink() or not path.is_file():
            raise DGPError("expected a regular empirical target file")
        target = load_target(path)
        if not target.source.public:
            continue
        if target.source.kind is not SourceKind.PUBLISHED or not all(
            field.strip() for field in (target.source.citation, target.source.locator)
        ):
            raise DGPError("empirical targets require a published source, citation and locator")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*\.json", path.name) or path.name.casefold() in names:
            raise DGPError("invalid or conflicting empirical target filename")
        names.add(path.name.casefold())
        store.add(target)
        pages.append(target_page(path, target))
    pages.extend(target_page(p, t) for p, t in targets)
    decisions = ROOT / "benchmarks" / "synthetic" / "decisions.target.json"
    page = target_page(decisions, load_target(decisions), directory="../../data")
    page.labels = TableLabels("Person", ("Day 1", "Day 2"), {"0": "No", "1": "Yes"})
    store.add(page.data.target)
    page.evidence.extend([
        Evidence("Two proposed probability models", "../../data/decisions.questions.json"),
        Evidence("Joint probability scores and forecasts, a different code", "../../data/decisions.report.json"),
        Evidence("Who should we ask a third time?", "../../questions.html"),
    ])
    pages.append(page)
    pages.extend(challenge_page(entry) for entry in board.values())
    by_digest = {page.data.digest: page for page in pages}
    if len({p.slug for p in pages}) != len(pages):
        raise DGPError("duplicate dataset or ambiguous digest prefix")

    if empirical is not None:
        add_empirical(by_digest, empirical)
    for path, cert, verdict in certificates:
        if verdict.failure_reason is not None:
            raise DGPError(f"{path.name}: failed certificate check ({verdict.failure_reason.value})")
        page = by_digest[cert.target.digest]
        ref = f"certificates/synthetic/{path.name}"
        page.evidence.append(Evidence(
            f"{cert.claim.kind.value} · {verdict.replay_kind.value}", f"../../data/certificates/{path.name}",
        ))
        if isinstance(cert.claim, ProgramClaim) and not cert.claim.patches:
            page.add(ref, DGP(cert.target.digest, "Seed42", cert.claim.source, (), "Public replay certificate."),
                     imported=True)
    for path, solution in solutions:
        dgp = DGP(solution.challenge_digest, solution.solver, solution.program, solution.based_on,
                  solution.note or "Accepted solution. Withheld check passed separately.")
        accepted = by_digest[dgp.dataset].add(f"challenges/submissions/{path.name}", dgp, imported=True)
        accepted.withheld_verified = board[solution.plant_id].challenge.n_withheld

    for folder, prefix, loader in ((records, "dgps", load_dgp), (notes, "notes", load_note)):
        if folder.is_symlink():
            raise DGPError(f"{prefix} must not be a symlink")
        for path in sorted(folder.glob("*.json")):
            if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,80}\.json", path.name):
                raise DGPError(f"invalid contribution filename {path.name!r}")
            name = f"{prefix}/{path.name}"
            try:
                item = loader(path)
                if item.dataset not in by_digest:
                    raise DGPError("unknown dataset")
                destination = by_digest[item.dataset]
                if isinstance(item, DGP):
                    destination.add(name, item)
                else:
                    destination.notes[name] = item
            except (ValueError, ArithmeticError, RecursionError) as exc:
                raise DGPError(f"{name}: {exc}") from exc

    # References are citations only. Cross-dataset credit is welcome. Never follow a path.
    known: dict[str, Entry | Note] = {}
    citations: dict[str, tuple[str, ...]] = {}
    for page in pages:
        for entry in page.entries.values():
            known.update((ref, entry) for ref in entry.references)
            citations[entry.id] = entry.dgp.based_on
            citations.update((c.id, c.based_on) for c in entry.also)
        for name, note in page.notes.items():
            known[name] = note
            citations[name] = note.based_on
    for name, refs in citations.items():
        for ref in refs:
            cited = known.get(ref)
            if cited is None or cited is known[name]:
                raise DGPError(f"{name}: unknown or self reference {ref!r}")
            if isinstance(known[name], Note) and isinstance(cited, Entry) and name not in cited.cited_in_notes:
                cited.cited_in_notes.append(name)
    return pages


def build_scorer(site: Path, pages: Sequence[Page]) -> None:
    """A reproducible, inspectable Python zipapp. Only public numbers and allowlisted source."""
    with ZipFile(site / "score.pyz", "w") as archive:
        def put(name: str, content: bytes) -> None:
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)

        put("__main__.py", (
            b"import sys, zipfile\n"
            b"from seed42.dgp import main\n"
            b"with zipfile.ZipFile(sys.argv[0]) as archive:\n"
            b"    sys.exit(main(read=archive.read))\n"
        ))
        put("LICENSE", (ROOT / "LICENSE").read_bytes())
        for module in OFFLINE_MODULES:
            name = f"seed42/{module}.py"
            put(name, (ROOT / name).read_bytes())
        catalog = {
            "schema": CATALOG_SCHEMA,
            "datasets": [
                CatalogEntry(
                    slug=page.slug,
                    dataset=page.data.digest,
                    title=page.title,
                    shape=page.data.shape,
                    visible=len(page.data.visible),
                    hidden=math.prod(page.data.shape) - len(page.data.visible),
                    storage_method=page.data.storage.method.value,
                    direct_bits=page.data.storage.direct_bits,
                    default_bits=page.data.storage.default_bits,
                    challenge_id=page.challenge.challenge.plant_id if page.challenge is not None else None,
                ).to_dict()
                for page in pages
            ],
        }
        put(
            "datasets/catalog.json",
            (json.dumps(catalog, indent=2, allow_nan=False) + "\n").encode("utf-8"),
        )
        manifest = {
            "schema": BOARD_SCHEMA,
            "challenges": [
                {
                    "plant_id": page.challenge.challenge.plant_id,
                    "challenge_digest": page.challenge.challenge.challenge_digest,
                    "withheld_sha256": page.challenge.withheld_sha256,
                    "key_commitment": page.challenge.key_commitment,
                }
                for page in pages
                if page.challenge is not None
            ],
        }
        put(
            "challenges/open/manifest.json",
            (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8"),
        )
        for page in pages:
            name = f"datasets/{page.slug}/observations.json"
            put(name, (site / name).read_bytes())


def export_datasets(site: Path, pages: Sequence[Page]) -> None:
    directory = site / "datasets"
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir()
    lines = [
        "Pick a dataset. Paths are relative to this index.",
        "Each join.txt gives the observations and an optional link to previous work.",
        "For all observations in one file, use datasets.json. It excludes previous work.", "",
    ]
    for page in pages:
        page.export(directory / page.slug)
        if page.empirical_file:
            # Export only the validated fields, never arbitrary extras from the input.
            out = site / "data" / "targets"
            out.mkdir(parents=True, exist_ok=True)
            write_json(out / page.empirical_file, target_to_dict(page.data.target))
        lines.append(f"datasets/{page.slug}/join.txt    {page.title}    {page.count}")
    (site / "datasets.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(site / "datasets.json", {
        "schema": "seed42-datasets/1",
        "datasets": [
            {**p.data.observations(), "title": p.title, "context": p.context, "question": p.question,
             "storage": p.data.storage.report(), "join": f"datasets/{p.slug}/join.txt"}
            for p in pages
        ],
    })
    for name in ("programs.txt", "reference.txt", "DESIGN.md"):
        shutil.copyfile(ROOT / "docs" / name, site / name)
    shutil.copyfile(ROOT / "challenges" / "README.md", site / "challenges.md")
    build_scorer(site, pages)
