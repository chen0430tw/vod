"""Tests for scripts/split_hvbd_subanchors.py: cells must not contain grid lines."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "split_hvbd_subanchors", _ROOT / "scripts" / "split_hvbd_subanchors.py")
split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(split)

_MASTER = _ROOT / "data" / "hvbd_static" / "raw" / "HVBD_anchor_core_v1.png"


def _run(tmp_path, image, x_lines, y_lines, size=None):
    src = tmp_path / "hvbd_static" / "raw" / "sheet.png"
    src.parent.mkdir(parents=True)
    image.save(src)
    out = tmp_path / "hvbd_static" / "cells" / "sheet"
    return out, split.split_grid(
        src, out, x_lines=x_lines, y_lines=y_lines, level_id="anchor_core",
        cell_id_prefix="sheet", expected_size=size or image.size)


def test_uneven_cells_with_margins_contain_only_their_own_content(tmp_path):
    xs, ys = [5, 45, 95], [30, 70, 125, 160]      # header above, margin below
    sheet = np.full((200, 110, 3), 255, dtype=np.uint8)
    for r in range(3):
        for c in range(2):
            sheet[ys[r]:ys[r + 1], xs[c]:xs[c + 1]] = 40 * (r * 2 + c)
    for x in xs:
        sheet[ys[0]:ys[-1] + 1, x - 1:x + 2] = (255, 0, 0)
    for y in ys:
        sheet[y - 1:y + 2, xs[0]:xs[-1] + 1] = (255, 0, 0)

    out, records = _run(tmp_path, Image.fromarray(sheet), xs, ys)

    assert len(records) == len(list(out.glob("*.png"))) == 6
    for rec in records:
        cell = np.asarray(Image.open(out / f"{rec['cell_id']}.png"))
        x0, y0, x1, y1 = rec["cell_pixel_bbox"]
        assert cell.shape == (y1 - y0, x1 - x0, 3)
        assert (cell == 40 * (rec["row"] * 2 + rec["col"])).all()


def test_wrong_master_size_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="re-measure"):
        _run(tmp_path, Image.new("RGB", (100, 100)), [0, 50], [0, 50], size=(200, 200))


@pytest.mark.parametrize("axis", ["x", "y"])
def test_anchor_core_lines_match_the_master(axis):
    """Every full-span edge near a listed line must fall in the dropped band."""
    grey = np.asarray(Image.open(_MASTER).convert("L"), dtype=np.float32)
    xs, ys = split.ANCHOR_CORE_X_LINES, split.ANCHOR_CORE_Y_LINES
    assert (len(ys) - 1, len(xs) - 1) == (14, 16)
    assert grey.shape[::-1] == split.ANCHOR_CORE_SIZE
    body = grey[:, xs[0]:xs[-1]] if axis == "y" else grey[ys[0]:ys[-1]].T
    edge = (np.abs(np.diff(body, axis=0)) > 12).mean(axis=1)   # i: pixel i -> i+1
    for line in (ys if axis == "y" else xs):
        assert edge[line - 3:line + 3].max() > 0.85, f"no line at {axis}={line}"
        for lo, hi in ((max(0, line - 10), line - split.LINE_INSET - 1),
                       (line + split.LINE_INSET, line + 10)):
            assert edge[lo:hi].max() < 0.6, f"border leaks into cell at {axis}={line}"
