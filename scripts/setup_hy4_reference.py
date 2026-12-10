# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Fetch the immutable, bounded AngelSpec CPU-method oracles used by Hy4 tests."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    revision = "9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee"
    hashes = {
        "dflash": "82db944db20b1be5427f869ae53acdfb240f14d7008e9606f397dbd6bc044f5b",
        "dspark": "e815726dab720e07565e87618ba9ee4cf17fd845b00b6a8fea2a8434d3ced9f0",
        "hy4_mla": "caf427e2c6e1814231e597e40e60c1a98ca526c50dc541711c331014d321bd85",
        "mtp": "2ead737eab2496eec937f1d532c061f0f538c0852c20bf7cdd687b1f916d1da6",
    }
    directory.mkdir(parents=True, exist_ok=True)
    for stem, digest in hashes.items():
        url = (
            f"https://raw.githubusercontent.com/Tencent/AngelSpec/{revision}/"
            f"angelspec/models/draft/{stem}.py"
        )
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read(1_000_001)
        if len(content) > 1_000_000 or hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Immutable AngelSpec oracle mismatch: {url}")
        (directory / f"angelspec-{stem}.py").write_bytes(content)


if __name__ == "__main__":
    main()
