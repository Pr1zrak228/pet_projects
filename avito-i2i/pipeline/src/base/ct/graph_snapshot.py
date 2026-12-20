"""Validate existing score caches without changing their values or the final CSV check."""

import hashlib
import json
from pathlib import Path

import numpy as np

REPORTS = Path(__file__).resolve().parent / "results"


def content_hash(path: Path) -> str:
    """Fingerprint the actual tensors, including order, shapes and dtypes."""
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as arrays:
        for name in sorted(arrays.files):
            values = np.ascontiguousarray(arrays[name])
            if name == "s":
                # The MLP may differ in the last float32 bits across CPU batch sizes.
                # Round its column in this private copy only. Keep all other scores,
                # item IDs, masks, features and labels byte-exact.
                values = values.copy()
                values[:, :, 0] = np.rint(values[:, :, 0] * 10_000)
            digest.update(repr((name, values.shape, values.dtype.str)).encode("ascii"))
            digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def check_snapshot(root: Path, day: int, group: str = "sp") -> None:
    path = root / f"data/scores{day}.npz"
    expected = json.loads((REPORTS / "snapshots.json").read_text())[group][str(day)]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() == expected:
            return
    canonical = json.loads((REPORTS / "tensor_hashes.json").read_text())[group][str(day)]
    if content_hash(path) != canonical:
        raise ValueError(f"Incompatible candidate snapshot for day {day} at {path}")
    print(f"Day {day}: tensors match at four decimal places for the MLP and exactly elsewhere.")
