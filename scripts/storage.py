"""Reader-facing comparisons against automatic storage baselines, including datasets with no fits."""

from __future__ import annotations

from typing import NamedTuple

from seed42.dgp import Score
from seed42.storage import Method, Storage, StorageV2Summary

LABEL = {
    Method.DIRECT: "Store the values directly",
    Method.CHANGES: "Store the first value and the changes",
    Method.COLUMN_CHANGES: "Store the first row and column changes",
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


def _unpack_storage(storage: StorageV2Summary | Storage) -> tuple[Method, int, int]:
    if isinstance(storage, StorageV2Summary):
        method = Method(storage.best.id.removeprefix("baseline/"))
        return method, storage.direct.bits, storage.best.bits
    return storage.method, storage.direct_bits, storage.default_bits


def comparison(storage: StorageV2Summary | Storage, score: Score) -> tuple[FileSize, ...]:
    """Use the same rows for the compact site charts and the share images."""
    method, direct_bits, default_bits = _unpack_storage(storage)
    rows = [FileSize("Values stored directly", direct_bits)]
    if method is Method.CHANGES:
        rows.append(FileSize("First value + changes", default_bits))
    elif method is Method.COLUMN_CHANGES:
        rows.append(FileSize("First row + column changes", default_bits))
    elif method is Method.REPEAT:
        rows.append(FileSize("One repeating block", default_bits))
    model_label = "Model + corrections + speed" if score.speed_bits else "Model + corrections"
    rows.append(FileSize(model_label, score.total_bits))
    return tuple(rows)


def explanation(storage: StorageV2Summary | Storage) -> str:
    method, direct_bits, default_bits = _unpack_storage(storage)
    direct = f"Storing the visible values directly takes {bits(direct_bits)}."
    if method is Method.DIRECT:
        return direct + " This is the shortest automatic baseline."
    if method is Method.CHANGES:
        name = "Storing the first value and each change"
    elif method is Method.COLUMN_CHANGES:
        name = "Storing the first value and each column change"
    else:
        name = "Storing the repeating pattern once"
    return direct + f" {name} takes {bits(default_bits)}."


def difference(score: Score, storage: StorageV2Summary | Storage) -> str:
    _, _, default_bits = _unpack_storage(storage)
    saved = default_bits - score.total_bits
    if saved == 0:
        return "The program ties the best automatic baseline."
    if saved > 0:
        return f"The program saves {bits(saved)} compared with the best automatic baseline."
    return f"The best automatic baseline takes {bits(-saved)} less than the program with corrections."


def storage_bars(storage: StorageV2Summary | Storage, scale: float) -> str:
    method, direct_bits, default_bits = _unpack_storage(storage)

    def bar(kind: Method, amount: int) -> str:
        width = 100 * amount / scale
        return f"""
<div class="cost-row">
<div>{LABEL[kind]}<strong>{bits(amount)}</strong></div>
<div class="cost-bar direct" aria-hidden="true" style="width:{width:.4f}%"></div>
</div>"""

    direct = bar(Method.DIRECT, direct_bits)
    if method is Method.DIRECT:
        return direct
    return direct + bar(method, default_bits)
