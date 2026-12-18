"""Download and verify only the three files used in the experiments."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
BASE_URL = "https://www.kaggle.com/api/v1/datasets/download/nikitakuznetsof/avito-ml-cup-2026/"
FILES = {
    "contact_eids.csv": (
        "contact_eids.csv",
        37,
        "c05bf50edab92076bfa4f2ad88c3a07abe324453c68487f20f9530e1cd6a0ec9",
    ),
    "eval_user_events.pq": (
        "eval_user_events/eval_user_events.pq",
        705713049,
        "dd3a91849d1edfb2647e399b2191e9190aaaa0b81cf92674739aa2fd0ad5d872",
    ),
    "item_features.parquet": (
        "item_features.parquet",
        1941832743,
        "2cf20dfa3489eec6278d8bfcd5cfa991ae82b01121b1e8894859103d02358ed8",
    ),
}


def matches(path, size, digest):
    if path.stat().st_size != size:
        return False
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == digest


def download(directory, name, remote, size, digest):
    target = directory / name
    if target.exists():
        if not matches(target, size, digest):
            raise ValueError(f"Existing file differs from Kaggle version 4: {target}")
        print(f"Verified {target}", flush=True)
        return

    url = f"{BASE_URL}{quote(remote, safe='')}?datasetVersionNumber=4"
    with NamedTemporaryFile(dir=directory, prefix=f".{name}.", suffix=".part", delete=False) as handle:
        temporary = Path(handle.name)
        print(f"Downloading {name} ({size / 10**6:.1f} MB)", flush=True)
        try:
            digest_read = hashlib.sha256()
            received = 0
            with urlopen(url, timeout=60) as response:
                while chunk := response.read(2**20):
                    received += len(chunk)
                    if received > size:
                        raise ValueError(f"Unexpected size for {name}")
                    handle.write(chunk)
                    digest_read.update(chunk)
            if received != size or digest_read.hexdigest() != digest:
                raise ValueError(f"Size or SHA-256 did not match for {name}")
            handle.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Verified {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    for name, metadata in FILES.items():
        download(args.data, name, *metadata)
