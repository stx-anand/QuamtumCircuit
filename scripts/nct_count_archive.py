"""Count TUM/NORM entries in a downloaded NCT-CRC archive.

Reads only the zip central directory, so it is fast and needs no extraction.
Used to verify `nct_crc.EXPECTED` against the archive before spending GPU time
on a run that `ingest_set(strict=True)` would reject.

    python scripts/nct_count_archive.py NCT-CRC-HE-100K
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

from qml_colon.data.nct_crc import CLASSES, DEFAULT_ROOT, EXPECTED, IMAGE_SUFFIXES


def count(archive: Path, set_name: str) -> dict[str, int]:
    counts = {}
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
    for class_dir in CLASSES:
        prefix = f"{set_name}/{class_dir}/"
        counts[class_dir] = sum(
            1
            for i in infos
            if i.filename.startswith(prefix)
            and not i.is_dir()
            and Path(i.filename).suffix.lower() in IMAGE_SUFFIXES
        )
    return counts


def main(argv: list[str]) -> int:
    set_name = argv[0] if argv else "NCT-CRC-HE-100K"
    archive = Path(DEFAULT_ROOT) / f"{set_name}.zip"
    if not archive.is_file():
        print(f"not present: {archive}", file=sys.stderr)
        return 1

    observed = count(archive, set_name)
    expected = EXPECTED.get(set_name, {})
    print(f"{set_name}  ({archive.stat().st_size / 1e9:.2f} GB)")
    ok = True
    for class_dir, n in sorted(observed.items()):
        want = expected.get(class_dir)
        if want is None:
            print(f"  {class_dir:<6} {n:>7}  (no expectation recorded)")
        elif want == n:
            print(f"  {class_dir:<6} {n:>7}  matches EXPECTED")
        else:
            ok = False
            print(f"  {class_dir:<6} {n:>7}  MISMATCH -- EXPECTED says {want}")
    print(f"  total  {sum(observed.values()):>7}")
    if not ok:
        print(
            "\nUpdate EXPECTED in src/qml_colon/data/nct_crc.py to the counted "
            "values before running the pipeline."
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
