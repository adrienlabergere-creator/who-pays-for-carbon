"""Compare the outputs of two pipeline runs: CSV values, LaTeX rows, summary.json keys and PNG pixels.

Used to check that a refactoring does not change any result. Procedure (works without the real Bloomberg file):

    # 1. two copies of the repository: before and after the change
    git worktree add ../before <commit-before>          # e.g. 789d745
    # 2. the same market data in both: the real export, or a synthetic one with the same layout
    .venv/bin/python scripts/compare_outputs.py --synthetic-bloomberg /tmp/bbg.xlsx
    cp /tmp/bbg.xlsx ../before/data/raw/bloomberg_export_2026-12-04.xlsx
    cp /tmp/bbg.xlsx data/raw/bloomberg_export_2026-12-04.xlsx     # remove it afterwards if synthetic!
    # 3. run both (`--quick` too: then compare results/quick/... with the old results/ folders)
    (cd ../before && ../who-pays-for-carbon/.venv/bin/python main.py) && .venv/bin/python main.py
    # 4. compare each output folder
    .venv/bin/python scripts/compare_outputs.py ../before/results/tables results/tables
    .venv/bin/python scripts/compare_outputs.py ../before/results/figures results/figures
    .venv/bin/python scripts/compare_outputs.py ../before/paper/tables paper/tables
    .venv/bin/python scripts/compare_outputs.py ../before/data/processed data/processed

A synthetic Bloomberg file holds random market data: it only serves to compare two versions of the code, and
must never be left in data/raw/ for a real run. Exit code 0 if identical, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def compare_csv(a: Path, b: Path) -> str | None:
    x, y = pd.read_csv(a), pd.read_csv(b)
    if list(x.columns) != list(y.columns) or x.shape != y.shape:
        return f"shape/columns differ {x.shape} vs {y.shape}"
    num = x.select_dtypes("number").columns
    xn, yn = x[num].to_numpy(float), y[num].to_numpy(float)
    if not (np.isnan(xn) == np.isnan(yn)).all():
        return "missing values differ"
    diff = np.nanmax(np.abs(xn - yn)) if xn.size else 0.0
    if diff != 0:
        return f"max abs difference {diff:.3g}"
    if not x.drop(columns=num).fillna("").equals(y.drop(columns=num).fillna("")):
        return "text columns differ"
    return None


def compare_json(a: Path, b: Path) -> str | None:
    x, y = json.loads(a.read_text()), json.loads(b.read_text())
    changed = [k for k in x if k in y and x[k] != y[k]]
    removed = [k for k in x if k not in y]
    if changed or removed:
        return f"changed keys {changed}, removed keys {removed}"
    added = sorted(set(y) - set(x))
    return f"identical (new keys: {added})" if added else None


def compare_png(a: Path, b: Path) -> str | None:
    import matplotlib.image as mpimg

    x, y = mpimg.imread(a), mpimg.imread(b)
    if x.shape != y.shape:
        return f"size differs {x.shape} vs {y.shape}"
    diff = float(np.abs(x - y).max())
    return f"max pixel difference {diff:.3g}" if diff else None


def compare_dirs(before: Path, after: Path) -> int:
    n_diff = 0
    for f in sorted(p for p in before.iterdir() if p.is_file()):
        g = after / f.name
        if not g.exists():
            print(f"MISSING  {f.name}")
            n_diff += 1
            continue
        if f.suffix == ".csv":
            msg = compare_csv(f, g)
        elif f.suffix == ".json":
            msg = compare_json(f, g)
        elif f.suffix == ".png":
            msg = compare_png(f, g)
        else:
            msg = None if f.read_bytes() == g.read_bytes() else "bytes differ"
        real_diff = msg is not None and not msg.startswith("identical")
        n_diff += real_diff
        print(f"{'DIFF' if real_diff else 'ok':8} {f.name}" + (f"  ({msg})" if msg else ""))
    print(f"{n_diff} file(s) differ")
    return 1 if n_diff else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before", nargs="?", type=Path)
    ap.add_argument("after", nargs="?", type=Path)
    ap.add_argument(
        "--synthetic-bloomberg",
        type=Path,
        metavar="OUT.xlsx",
        help="write a synthetic Bloomberg export (random data, same layout) and exit",
    )
    args = ap.parse_args()
    if args.synthetic_bloomberg:
        sys.path.insert(0, str(ROOT))
        from tests.synthetic import write_bloomberg

        write_bloomberg(pd.read_csv(ROOT / "data" / "processed" / "companies.csv"), args.synthetic_bloomberg)
        print(f"synthetic Bloomberg export written to {args.synthetic_bloomberg}")
        return 0
    if not (args.before and args.after):
        ap.error("give two folders to compare, or --synthetic-bloomberg OUT.xlsx")
    return compare_dirs(args.before, args.after)


if __name__ == "__main__":
    sys.exit(main())
