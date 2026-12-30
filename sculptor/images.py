"""Picture work for the prompts: cut-outs, comparison sheets and colour tables.

Every byte sent to a model must come out identical at replay on another machine. So: integer
arithmetic only, Pillow's integer resamplers (never LANCZOS, whose weights use sin()), and JPEG
output, because PNG compression depends on the zlib build.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .calls import Picture

BICUBIC, BOX = Image.Resampling.BICUBIC, Image.Resampling.BOX
WHITE = (255, 255, 255)


def load(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def encode(image: Image.Image, quality: int = 93) -> Picture:
    out = io.BytesIO()
    image.save(out, "JPEG", quality=quality, subsampling=0, optimize=False, progressive=False)
    return Picture(out.getvalue(), image.width, image.height)


def cells(grid: Image.Image, count: int, size: int) -> list[Image.Image]:
    """Split a gapless renderer grid; views run left to right, then down."""
    columns = grid.width // size
    return [grid.crop((i % columns * size, i // columns * size, (i % columns + 1) * size, (i // columns + 1) * size)) for i in range(count)]


Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Cutout:
    """What a photo shows for certain, at about 256 px. Pixels in no mask are unsure: soft shadows of the object itself, noise."""

    small: Image.Image
    solid: np.ndarray  # surely the object
    ground: np.ndarray  # surely background
    faint: np.ndarray  # inside the object's outline but coloured like the background: glass, white on white, openings
    box: Box  # the object without its shadow


def cutout(photo: Image.Image) -> Cutout:
    """Flood the plain background from the border, then set aside what may be shadow, glass or white on white."""
    small = photo.reduce(max(1, photo.width // 256))
    a = np.asarray(small).astype(np.int32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    tone = np.sort(border, axis=0)[len(border) // 2]
    light, base = (a @ LUMA) >> 8, max(1, int(tone @ LUMA) >> 8)
    tint = a - tone * light[..., None] // base  # what is left after darkening the background to this pixel's brightness
    warm, cool = tint[..., 0] - tint[..., 1], tint[..., 2] - tint[..., 1]
    off = np.abs(a - tone).max(axis=2)
    plain = (np.abs(warm) <= 10) & (np.abs(cool) <= 14) & (light >= base - 70) & (light <= base + 30)
    rim = np.zeros(plain.shape, dtype=bool)
    rim[0] = rim[-1] = rim[:, 0] = rim[:, -1] = True
    across, along = np.abs(a[:, 1:] - a[:, :-1]).max(axis=2), np.abs(a[1:] - a[:-1]).max(axis=2)
    for step in (2, 3, 5):  # the gentlest slope that lets the flood reach most of the border
        rough = np.zeros(plain.shape, dtype=bool)
        rough[:, 1:] |= across > step
        rough[:, :-1] |= across > step
        rough[1:] |= along > step
        rough[:-1] |= along > step
        calm = plain & ~rough
        wide = (neighbours(~calm) == 0) | (calm & rim)  # a one-pixel gap in an outline must not let the flood in
        ground = flood(rim & (off <= 24) & wide, wide[:, 1:] & wide[:, :-1], wide[1:] & wide[:-1])
        ground = (neighbours(ground) >= 1) & plain
        if int((ground & rim).sum()) * 100 >= int(rim.sum()) * 80:
            break
    rest = despeckle(~ground)
    dim = (warm >= -34) & (warm <= 16) & (cool >= -10) & (cool <= 40) & (light <= base + 4) & (light >= base - 165)  # shadows are grey or bluish
    rows = np.flatnonzero(rest.any(axis=1))
    foot = int(rows[0]) + int(rows[-1] - rows[0]) * 45 // 100 if len(rows) else 0
    dim[:foot] = False  # shadows lie at the object's foot
    shade = spread(~rest | (rim & dim), dim, ~rest, across, along, 11, 10)  # a hard-edged shadow is entered where it leaves the picture
    glow = (np.abs(warm) <= 45) & (cool >= -80) & (cool <= 40) & (light >= base - 70)  # light that the object throws around itself
    shade |= spread(~rest | shade, glow, ~rest | shade, across, along, 5, 3)
    shade &= rest
    faint = rest & ~shade & (off <= 18)
    solid = despeckle(rest & ~shade & ~faint)
    firm = solid | thick(faint)
    firm[:foot] |= faint[:foot]
    box = bounds(firm) or (0, 0, small.width, small.height)
    return Cutout(small, solid, ~rest, faint, box)


LUMA = np.array([77, 150, 29])  # of 256


def flood(seen: np.ndarray, right: np.ndarray, down: np.ndarray, reach: int = 9999) -> np.ndarray:
    """Spread from the seen pixels to their neighbours where `right` and `down` allow it, at most `reach` pixels far."""
    seen, count = seen.copy(), -1
    while reach > 0 and (now := int(seen.sum())) != count:
        count = now
        for _ in range(min(8, reach)):
            before = seen.copy()
            seen[:, 1:] |= before[:, :-1] & right
            seen[:, :-1] |= before[:, 1:] & right
            seen[1:] |= before[:-1] & down
            seen[:-1] |= before[1:] & down
        reach -= 8
    return seen


def spread(seeds: np.ndarray, soft: np.ndarray, ground: np.ndarray, across: np.ndarray, along: np.ndarray, step: int, reach: int) -> np.ndarray:
    """Flood soft shadow or light from the background over gentle slopes. One-pixel gaps in an outline would let it into a grey object,
    so it first takes only open areas, then goes at most `reach` pixels further."""
    soft = soft | ground
    right, down = soft[:, 1:] & soft[:, :-1] & (across <= step), soft[1:] & soft[:-1] & (along <= step)
    steep = np.zeros(soft.shape, dtype=bool)
    steep[:, 1:] |= across > step
    steep[1:] |= along > step
    wide = (neighbours(~soft | (steep & ~ground)) == 0) | seeds
    return flood(flood(seeds, wide[:, 1:] & wide[:, :-1], wide[1:] & wide[:-1]), right, down, reach)


def render_mask(view: Image.Image, ground: tuple[int, int, int] = WHITE) -> np.ndarray:
    """The model in one of our own renders. On white that is all of it, because the renderer's tone curve keeps every lit surface below
    pure white."""
    pixels, mask = np.asarray(view), np.zeros((view.height, view.width), dtype=bool)
    for channel, level in enumerate(ground):  # one after the other takes a tenth of the time of all at once
        mask |= np.abs(pixels[..., channel].astype(np.int16) - level) > 4
    return mask


def neighbours(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask.astype(np.int32), 1)
    rows = p[:-2] + p[1:-1] + p[2:]
    return rows[:, :-2] + rows[:, 1:-1] + rows[:, 2:]


def despeckle(mask: np.ndarray) -> np.ndarray:
    core = neighbours(mask) >= 7
    for _ in range(3):
        core = (neighbours(core) >= 1) & mask
    return core if core.any() else mask


def thick(mask: np.ndarray, depth: int = 3) -> np.ndarray:
    """The parts of a mask that are more than 2 * depth pixels wide: a strip of leftover shadow is not."""
    core = mask
    for _ in range(depth):
        core = neighbours(core) == 9
    for _ in range(depth + 1):
        core = (neighbours(core) >= 1) & mask
    return core


def bounds(mask: np.ndarray) -> Box | None:
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return (int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1) if len(rows) else None


def square(box: Box, scale_num: int, scale_den: int, margin_percent: int = 6) -> Box:
    """The box as a centred square in another resolution, with a margin."""
    x0, y0, x1, y1 = (v * scale_num // scale_den for v in box)
    side = max(x1 - x0, y1 - y0, 8)
    side += side * margin_percent * 2 // 100
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    return cx - side // 2, cy - side // 2, cx - side // 2 + side, cy - side // 2 + side


def cut(image: Image.Image, box: Box, size: int, fill: tuple[int, int, int] | int) -> Image.Image:
    """Crop that may reach past the edges, resized to `size`."""
    x0, y0, x1, y1 = box
    canvas = Image.new(image.mode, (x1 - x0, y1 - y0), fill)
    canvas.paste(image.crop((max(0, x0), max(0, y0), min(image.width, x1), min(image.height, y1))), (max(0, -x0), max(0, -y0)))
    return canvas.resize((size, size), BICUBIC)


def plate(mask: np.ndarray, value: int = 255) -> Image.Image:
    return Image.fromarray(mask.astype(np.uint8) * np.uint8(value))


def fine_contrast(light: np.ndarray) -> np.ndarray:
    """How far each pixel's brightness is from that of its four neighbours, times 1024."""
    around = np.pad(light, 1, mode="edge")
    return np.abs(4 * light - around[:-2, 1:-1] - around[2:, 1:-1] - around[1:-1, :-2] - around[1:-1, 2:])


def levels(image: Image.Image, solid: np.ndarray) -> tuple[int, int, int]:
    """Mean brightness of the object's darkest tenth and its median, from 0 to 255, and its mean fine contrast: the difference from the
    neighbouring pixels in tenths of a brightness step."""
    light = np.asarray(image).astype(np.int64) @ LUMA
    order = np.sort(light[solid])
    tenth = max(1, len(order) // 10)
    return int(order[:tenth].sum()) // tenth // 256, int(order[len(order) // 2]) // 256, int(fine_contrast(light)[solid].sum()) // len(order) * 10 // 1024


def differences(photo: Image.Image, model: Image.Image, both: np.ndarray, cell: int = 56, most: int = 10) -> list[tuple]:
    """The places inside both objects where mean colour or fine contrast differ most: x and y in percent, then colour and contrast of
    the photo and of the model."""
    n = both.shape[0] // cell
    weight = both[: n * cell, : n * cell].reshape(n, cell, n, cell).sum(axis=(1, 3))

    def measure(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        a = np.asarray(image).astype(np.int64)
        full = np.concatenate([a, fine_contrast(a @ LUMA)[..., None]], axis=2) * both[..., None]
        sums = full[: n * cell, : n * cell].reshape(n, cell, n, cell, 4).sum(axis=(1, 3)) // np.maximum(1, weight)[..., None]
        return sums[..., :3], sums[..., 3] * 10 // 1024

    (colour, fine), (our_colour, our_fine) = measure(photo), measure(model)
    apart = np.abs(colour - our_colour).max(axis=2) + 6 * np.abs(np.minimum(fine, 60) - np.minimum(our_fine, 60)) // 10
    apart[weight * 10 < cell * cell * 8] = 0
    rows = []
    while len(rows) < most and int(apart.max()) >= 14:
        y, x = (int(v) for v in np.unravel_index(int(apart.argmax()), apart.shape))
        rows.append(((2 * x + 1) * 50 // n, (2 * y + 1) * 50 // n, tuple(map(int, colour[y, x])), int(fine[y, x]), tuple(map(int, our_colour[y, x])), int(our_fine[y, x])))
        apart[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] = 0
    return rows


def row(images: list[Image.Image], gap: int = 8, fill: tuple[int, int, int] = (90, 90, 90)) -> Image.Image:
    sheet = Image.new("RGB", (sum(i.width for i in images) + gap * (len(images) - 1), max(i.height for i in images)), fill)
    x = 0
    for image in images:
        sheet.paste(image, (x, 0))
        x += image.width + gap
    return sheet


def union(boxes: list[Box | None]) -> Box | None:
    known = [b for b in boxes if b]
    if not known:
        return None
    return min(b[0] for b in known), min(b[1] for b in known), max(b[2] for b in known), max(b[3] for b in known)
