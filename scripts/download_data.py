"""Download the Microsoft Azure Predictive Maintenance dataset (5 CSVs) into data/raw.

Source: Microsoft's Predictive Maintenance Modelling Guide data, mirrored on GitHub.
Note: Microsoft generated this data by simulation; it is not from a real factory.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from factorypulse.config import DATA_RAW, RAW_FILES  # noqa: E402

MIRROR = ("https://raw.githubusercontent.com/ashishpatel26/"
          "predictive_maintenance_using_machine-learning_microsoft_casestudy/master/data/")


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for fname in RAW_FILES.values():
        dest = DATA_RAW / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"exists  {fname}")
            continue
        print(f"download {fname} ...")
        urllib.request.urlretrieve(MIRROR + fname, dest)
    print("done ->", DATA_RAW)


if __name__ == "__main__":
    main()
