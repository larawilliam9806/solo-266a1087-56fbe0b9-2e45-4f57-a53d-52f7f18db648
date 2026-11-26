"""Script-level check: the sample generator's unlabelled mode round-trips
through the inference loader with the training normalisation."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "make_sample_csv.py")
sys.path.insert(0, os.path.join(ROOT, "app"))

from inference import load_pixel_csv  # noqa: E402


def _run(tmp_path, *args):
    # Run from the (empty) temp dir so no data directory is importable, with
    # the third-party package path explicit.  The script itself is trusted
    # first-party code passed by absolute path.
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(
        os.path.expanduser("~"), ".local", "lib", "python3.11",
        "site-packages")
    env.pop("PYTHONNOUSERSITE", None)
    proc = subprocess.run(
        [sys.executable, SCRIPT, *args],
        cwd=str(tmp_path), capture_output=True, text=True, timeout=120,
        env=env)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_no_labels_output_is_pixels_only(tmp_path):
    out = str(tmp_path / "infer.csv")
    _run(tmp_path, out, "--n", "10", "--pixels", "6", "--seed", "3",
         "--no-labels", "--duplicate", "2")
    pixels = load_pixel_csv(out)
    assert pixels.shape[1] == 6
    assert pixels.shape[0] == 12  # 10 originals + 2 repeated rows
    np.testing.assert_array_equal(pixels[0], pixels[10])
    np.testing.assert_array_equal(pixels[0], pixels[11])


def test_labelled_output_keeps_label_column(tmp_path):
    out = str(tmp_path / "train.csv")
    _run(tmp_path, out, "--n", "8", "--pixels", "5", "--seed", "2")
    table = np.loadtxt(out, delimiter=",", ndmin=2)
    assert table.shape == (8, 6)
    assert set(table[:, 0].astype(int)) <= set(range(10))
