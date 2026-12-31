"""Reader-facing comparisons against automatic storage, including datasets with no fits."""

from __future__ import annotations

from typing import NamedTuple

from seed42.dgp import Score
from seed42.storage import Method, Storage

LABEL = {
    Method.DIRECT: "Store the values directly",
    Method.CHANGES: "Store the first value and the changes",
    Method.REPEAT: "Store the repeating pattern once",
}


def bits(value: float) -> str:
    if value == 1:
        return "1 bit"
    if 0 < value < 0.005:
        return "less than 0.01 bits"
    return f"{value:,.2f}".rstrip("0").rstrip(".") + " bits"


class FileSize(NamedTuple):
    label: str
    bits: int


def comparison(storage: Storage, score: Score) -> tuple[FileSize, ...]:
    """Use the same rows for the compact site charts and the share images."""
    rows = [FileSize("Values stored directly", storage.direct_bits)]
    if storage.method is Method.CHANGES:
        rows.append(FileSize("First value + changes", storage.default_bits))
    elif storage.method is Method.REPEAT:
        rows.append(FileSize("One repeating block", storage.default_bits))
    rows.append(FileSize("Model + corrections", score.total_bits))
    return tuple(rows)


def explanation(storage: Storage) -> str:
    direct = f"Storing the visible values directly takes {bits(storage.direct_bits)}."
    if storage.method is Method.DIRECT:
        return direct + " This is the shortest automatic option."
    if storage.method is Method.CHANGES:
        method = "Storing the first value and each change"
    else:
        method = "Storing the repeating pattern once"
    return direct + f" {method} takes {bits(storage.default_bits)}."


def difference(score: Score, storage: Storage) -> str:
    saved = storage.default_bits - score.total_bits
    if saved == 0:
        return "The program ties the automatic default."
    if saved > 0:
        return f"The program saves {bits(saved)} compared with the automatic default."
    return f"The automatic default takes {bits(-saved)} less than the program with corrections."


def storage_bars(storage: Storage, scale: float) -> str:
    def bar(method: Method, amount: int) -> str:
        width = 100 * amount / scale
        return f"""
<div class="cost-row">
<div>{LABEL[method]}<strong>{bits(amount)}</strong></div>
<div class="cost-bar direct" aria-hidden="true" style="width:{width:.4f}%"></div>
</div>"""

    direct = bar(Method.DIRECT, storage.direct_bits)
    if storage.method is Method.DIRECT:
        return direct
    return direct + bar(storage.method, storage.default_bits)
