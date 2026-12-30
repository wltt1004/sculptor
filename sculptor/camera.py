"""Find the camera direction from which the current model looks most like the photo, and line the two pictures up.

The model is rendered small from many directions. Each view is moved and scaled to where it covers
the photo's object best without covering its background, then silhouettes and coarse colours are
compared. Nothing is applied to the model: the result only decides how the comparison pictures are
taken and cropped.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from renderer_client import RenderOptions

from .images import WHITE, Box, Cutout, bounds, cut, plate, render_mask, square

CELL = 128
SIDE = 48
BLOCK = 4
COARSE_YAWS, COARSE_PITCHES = (-72, -48, -24, 0, 24, 48, 72), (-6, -26)  # a preview has 30 s, so few views at a time


@dataclass(frozen=True)
class Shot:
    yaw: int
    pitch: int
    score: int = 0  # 0..1000
    extent: int = 0  # longer side of the object in a 128 px cell
    lean: int = 0  # degrees by which the wrapper leans the model towards the front; yaw and pitch refer to the leaned model

    @property
    def fov(self) -> float:
        """A narrower view of the same picture, so the object fills the frame."""
        for fov, reach in ((26.0, 60), (32.0, 74), (40.0, 95)):
            if 0 < self.extent <= reach:
                return fov
        return 49.1


class Target:
    """The photo's object in a square frame, at any resolution."""

    def __init__(self, cutout: Cutout) -> None:
        self.cutout = cutout
        self.frame = square(cutout.box, 1, 1)
        self._object = plate(cutout.solid) if cutout.solid.any() else plate(cutout.faint)
        weight = cutout.solid * np.uint8(255) + (cutout.faint & ~cutout.solid) * np.uint8(90)
        self._weight = Image.fromarray(weight)
        self._ground = plate(cutout.ground)
        colours = np.asarray(cut(cutout.small, self.frame, SIDE, 0)).astype(np.int64)
        solid = np.asarray(cut(self._object, self.frame, SIDE, 0)).astype(np.int64)
        self.colour, self.cover = blocks(colours, solid)

    def at(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """How much each cell should be covered, and how surely it is background; 0..255."""
        return tuple(np.asarray(cut(p, self.frame, n, fill)).astype(np.int64) for p, fill in ((self._weight, 0), (self._ground, 255)))


def blocks(colour: np.ndarray, cover: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = SIDE // BLOCK
    return ((colour * cover[..., None]).reshape(n, BLOCK, n, BLOCK, 3).sum(axis=(1, 3)), cover.reshape(n, BLOCK, n, BLOCK).sum(axis=(1, 3)))


def align(target: Target, mask: np.ndarray, frame: Box, n: int, percents: tuple[int, ...], reach: int) -> tuple[int, Box]:
    """The square of our picture that matches the photo's frame best, and how well (0..1000)."""
    want, ground = target.at(n)
    total, picture = int(want.sum()) * 255, plate(mask)
    best, found = -1, frame
    centre = [(reach, reach)]
    for percent in percents:
        side = max(n, (frame[2] - frame[0]) * 100 // percent)
        x, y = (frame[0] + frame[2] - side) // 2, (frame[1] + frame[3] - side) // 2
        pad = reach * side // n
        cells = np.asarray(cut(picture, (x - pad, y - pad, x + side + pad, y + side + pad), n + 2 * reach, 0)).astype(np.int64)
        windows = np.lib.stride_tricks.sliding_window_view(cells, (n, n))
        score = np.einsum("abij,ij->ab", windows, want) * 1000 // np.maximum(1, total + np.einsum("abij,ij->ab", windows, ground))
        order = centre + [(int(i), int(j)) for i, j in (np.unravel_index(int(score.argmax()), score.shape),)]
        for i, j in order:  # stay in the middle unless moving is really better
            if int(score[i, j]) > best:
                best, dx, dy = int(score[i, j]), (j - reach) * side // n, (i - reach) * side // n
                found = (x + dx, y + dy, x + dx + side, y + dy + side)
    return best, found


def register(target: Target, view: Image.Image) -> Box | None:
    """Line a large render up with the photo."""
    mask = render_mask(view)
    box = bounds(mask)
    if box is None:
        return None
    _, frame = align(target, mask, square(box, 1, 1), 96, (100, 98, 102, 96, 104, 93, 107, 90, 110, 86, 114), 7)
    return align(target, mask, frame, 192, (100, 99, 101), 2)[1]


def options(shots: list[Shot]) -> RenderOptions:
    return RenderOptions(thetas=tuple(s.yaw % 360 for s in shots), phis=tuple(s.pitch for s in shots), img_size=CELL, gap=0, bg_color="ffffff", lighting="neutral")


def coarse(lean: int = 0) -> list[Shot]:
    return [Shot(yaw, pitch, lean=lean) for pitch in COARSE_PITCHES for yaw in COARSE_YAWS]


def heights(lean: int = 0) -> list[Shot]:
    """Straight from the front, from slightly below to steeply above. The first of equals wins, so the usual heights come first."""
    return [Shot(0, pitch, lean=lean) for pitch in (0, -5, -10, -15, -20, -25, -30, -35, -40, -45, -50, -55, -60, 5, 10)]


def around(best: Shot, turn: int, tip: int) -> list[Shot]:
    return [Shot(best.yaw + dy, max(-60, min(10, best.pitch + dp)), lean=best.lean) for dp in (-tip, 0, tip) for dy in (-turn, 0, turn)]


def likeness(target: Target, view: Image.Image) -> tuple[int, Box | None]:
    """0..1000: overlap of the silhouettes, less the colour difference where both are solid."""
    mask = render_mask(view)
    box = bounds(mask)
    if box is None:
        return 0, None
    overlap, frame = align(target, mask, square(box, 1, 1), SIDE, (100, 94, 106, 88, 112), 4)
    cover = np.asarray(cut(plate(mask), frame, SIDE, 0)).astype(np.int64)
    colour, weight = blocks(np.asarray(cut(view, frame, SIDE, WHITE)).astype(np.int64), cover)
    both = np.minimum(weight, target.cover) >= BLOCK * BLOCK * 160
    if not both.any():
        return overlap * 7 // 10, box
    ours, theirs = colour[both] // weight[both][:, None], target.colour[both] // target.cover[both][:, None]
    difference = int(np.abs(ours - theirs).sum()) // (3 * int(both.sum()))
    return (overlap * 7 + max(0, 1000 - difference * 10) * 3) // 10, box


def pick(target: Target, grid: Image.Image, shots: list[Shot]) -> Shot | None:
    columns, best = grid.width // CELL, None
    for i, shot in enumerate(shots):
        view = grid.crop((i % columns * CELL, i // columns * CELL, (i % columns + 1) * CELL, (i // columns + 1) * CELL))
        score, box = likeness(target, view)
        score -= abs(shot.yaw)  # the modeller was asked to face the photo's camera; round objects look alike from everywhere
        if box is not None and (best is None or score > best.score):
            best = Shot(shot.yaw, shot.pitch, score, extent(box), shot.lean)
    return best


def extent(box: Box) -> int:
    half = CELL // 2
    return 2 * max(half - box[0], box[2] - half, half - box[1], box[3] - half)
