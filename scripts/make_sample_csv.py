"""Generate small pixel CSVs for local experiments.

Usage:
    python3 scripts/make_sample_csv.py samples/mnist_tiny.csv --n 200 --seed 1

By default the output is *labelled*: label 0..9 in the first column, pixel
values 0..255 in the remaining columns.  Pass ``--no-labels`` to write an
unlabelled inference CSV (pixels only, one column per pixel).
"""

from __future__ import annotations

import argparse
import os

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", help="output CSV path")
    parser.add_argument("--n", type=int, default=200, help="sample count")
    parser.add_argument("--pixels", type=int, default=64,
                        help="pixel column count")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-labels", action="store_true",
                        help="write an unlabelled inference CSV (pixels only)")
    parser.add_argument("--duplicate", type=int, default=0, metavar="K",
                        help="repeat row 0 as K extra rows to exercise "
                             "image de-duplication")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    labels = rng.integers(0, 10, size=args.n)
    # Give each class a slightly different mean so the data is learnable.
    base = (labels[:, None] * 7 + rng.normal(0, 18,
            size=(args.n, args.pixels)))
    pixels = np.clip(128 + base, 0, 255).round().astype(np.int64)
    if args.duplicate:
        pixels = np.concatenate(
            [pixels, np.repeat(pixels[:1], args.duplicate, axis=0)], axis=0)
        labels = np.concatenate(
            [labels, np.repeat(labels[:1], args.duplicate)], axis=0)
    table = pixels if args.no_labels else np.column_stack([labels, pixels])

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savetxt(args.out, table, delimiter=",", fmt="%d")
    kind = "unlabelled" if args.no_labels else "labelled"
    print(f"wrote {table.shape[0]} {kind} rows x {table.shape[1]} cols "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
