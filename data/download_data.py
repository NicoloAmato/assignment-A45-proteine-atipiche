"""Scarica e verifica il dataset originale UCI Ecoli in `data/raw/`."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/ecoli"
FILES = {
    "ecoli.data": "008bd8fbb1d8b34040c3c8c4e987cac2a7ebf116e008b140cc6441be5261ba1d",
    "ecoli.names": None,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download e verifica dataset UCI Ecoli.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Riscarica i file anche se già presenti in data/raw/.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verifica solo i file locali senza effettuare richieste di rete.",
    )
    args = parser.parse_args()

    raw_dir = Path(__file__).resolve().parent / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for fname, expected_sha in FILES.items():
        dest = raw_dir / fname
        if not args.verify_only and (args.force or not dest.exists()):
            url = f"{BASE_URL}/{fname}"
            print(f"Download {url} -> {dest}")
            urllib.request.urlretrieve(url, dest)
        elif not dest.exists():
            raise FileNotFoundError(f"File mancante: {dest}")

        digest = sha256_file(dest)
        if expected_sha is not None and digest != expected_sha:
            raise ValueError(
                f"Checksum SHA-256 non valido per {fname}: "
                f"atteso {expected_sha}, trovato {digest}"
            )
        print(f"OK {fname} ({dest.stat().st_size} byte, SHA-256: {digest[:16]}...)")


if __name__ == "__main__":
    main()
