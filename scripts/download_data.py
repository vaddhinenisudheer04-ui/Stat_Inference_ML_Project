"""Download the raw data into data/motor.csv (the raw file is never committed).

Usage:  python scripts/download_data.py [--force]
"""
import hashlib
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mcproject import data as D  # noqa: E402

if __name__ == "__main__":
    path = D.download_raw(force="--force" in sys.argv)
    content = path.read_bytes()
    raw = D.load_raw(path)
    print(f"source : {D.URL}")
    print(f"DOI    : {D.DOI}   licence: {D.LICENCE}")
    print(f"file   : {path}  ({len(content) / 1e6:.1f} MB, sha256 {hashlib.sha256(content).hexdigest()[:16]}...)")
    print(f"rows x columns: {raw.shape}   checked on {date.today()}")
