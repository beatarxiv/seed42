"""Run next to Seed42's score.pyz or use python3 -m docs.examples.compare_order in a checkout."""

import sys
from pathlib import Path

# Use the downloaded scorer directly. No installation or data files are needed.
scorer = Path(__file__).with_name("score.pyz")
if scorer.is_file():
    sys.path.insert(0, str(scorer))

from seed42.program import run_program  # noqa: E402
from seed42.storage import recover, store  # noqa: E402
from seed42.target import TARGET_SCHEMA, parse_target  # noqa: E402


def compare(order: str, values: tuple[float, ...]) -> None:
    printed = tuple(format(value, ".2f") for value in values)
    target = parse_target({
        "schema": TARGET_SCHEMA, "id": order, "version": 1,
        "source": {"kind": "synthetic", "citation": "Seed42", "locator": "one-line.R"},
        "selection": "all draws", "shape": [len(printed)], "values": list(printed),
        "precision": {"kind": "fixed_decimals", "decimals": 2}, "rounding": "half_even",
    })
    storage = store(target)
    for stream in (storage.direct, storage.default):
        if recover(stream, len(printed)) != printed:
            raise ValueError(f"Could not recover {order} exactly")
    print(order, *printed[:4], "…")
    print(f"  Direct storage uses {storage.direct_bits:,} bits")
    print(f"  The shortest method ({storage.method.value}) uses {storage.default_bits:,} bits")


if __name__ == "__main__":
    # Replay the submitted program up to the step that sorts the numbers.
    draws = run_program("98 + 22.8 * r_rnorm(23212383, 72, 7)").values
    compare("as-drawn", draws)
    compare("sorted", tuple(sorted(draws)))
