"""Our own small copy of the judge's eye: a neural network that rates one of the judge's four views of a model against the photo.

The network reads the photo and the view separately. Then every patch of the view looks for its counterpart in the photo, and the other way round; what
counts is how much content, colours, fineness and place differ. It only chooses between versions of a model that the language models wrote and between
a few leans of the same version; nothing else of it ends up in a model. It also tells which parts of the photo the views show worst, so that the language models know where to look.
It started from DINOv2 ViT-B/14 with registers (Meta, Apache-2.0) and was trained by us to foresee the verdicts of the open judge model, on photos
of earlier rounds. The weights are committed in the folder critic_weights/. Everything runs in plain NumPy.

There are two such networks, taught apart, and the mean of both counts: when one network makes many choices in a row, they also add up what it gets
wrong itself, and the other one gets other things wrong. Very large objects, which take longest, are rated by the second one alone, and so is a small
change that the second one finds clearly worse than the model as it was.
"""
from __future__ import annotations

import json
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
from PIL import Image

from . import images

HERE = Path(__file__).with_name("critic_weights")
PATCH, REGISTERS = 14, 4
GRID, FRAME = 36, 1024  # the middle of a render is read in 36 x 36 patches of 28 pixels, each at half size and in four quarters at full size
PHOTO_GRID = 37  # and the photo in 37 x 37
MEAN, SPREAD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
NOTHING = 10.0  # the penalty of an empty picture
ROWS = 96
CLOSE = 0.00005  # scores this close are computed once more in double precision: single precision is off by about a millionth, but differently on every processor
LARGE = 7_250_000  # pictures that take a network longer than this (the sum of n x (4608 + n) over the views, with n patches each) are shown to one only: a replay has half an hour
HOPELESS = 0.01  # a small change that the second network finds worse by more than this is not shown to the first one: that has hardly ever saved one
SAME = 1e-9  # a difference below this is none: pictures that are equal must not differ by the last digits of a processor
MIDDLES = 48  # possible middles of a place, down and across the photo
DOUBT = 0.0002  # places are found again in double precision if a choice between two was closer than this share

Array = np.ndarray


@dataclass
class Patches:
    """The patches of a picture that show something: at half size (None: the mean of their quarters), their four quarters at full size, and their places."""

    pixels: Array | None
    quarters: Array
    places: Array


def quarters(picture: Array, grid: int) -> Array:
    return picture.reshape(grid, 2, PATCH, grid, 2, PATCH, 3).transpose(0, 3, 1, 4, 2, 5, 6).reshape(grid * grid, 4, PATCH * PATCH * 3)


def view_patches(view: Image.Image) -> Patches:
    """The middle of a render; a patch counts unless it is white at half size."""
    edge = (FRAME - GRID * PATCH * 2) // 2
    small = np.asarray(view.resize((FRAME // 2, FRAME // 2), Image.Resampling.BOX))[edge // 2 : (FRAME - edge) // 2, edge // 2 : (FRAME - edge) // 2]
    places = np.flatnonzero(small.reshape(GRID, PATCH, GRID, PATCH, 3).min(axis=(1, 3, 4)).reshape(-1) < 250)
    return Patches(None, quarters(np.asarray(view)[edge : FRAME - edge, edge : FRAME - edge], GRID)[places], places)


def photo_patches(photo: Image.Image, cutout: images.Cutout) -> Patches:
    """The object in the photo."""
    mask = images.plate(images.neighbours(cutout.solid | cutout.faint) >= 1).resize((PHOTO_GRID * 4, PHOTO_GRID * 4), images.BICUBIC)
    shows = (np.asarray(mask) >= 128).reshape(PHOTO_GRID, 4, PHOTO_GRID, 4).any(axis=(1, 3))
    places = np.flatnonzero(images.neighbours(shows) >= 1)
    if len(places) < 20:
        places = np.arange(PHOTO_GRID**2)
    small, large = (np.asarray(photo.resize((side, side), images.BICUBIC)) for side in (PHOTO_GRID * PATCH, 2 * PHOTO_GRID * PATCH))
    pixels = small.reshape(PHOTO_GRID, PATCH, PHOTO_GRID, PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(PHOTO_GRID**2, PATCH * PATCH * 3)
    return Patches(pixels[places], quarters(large, PHOTO_GRID)[places], places)


@dataclass
class Reading:
    """What a network makes of a picture: a summary, and for every patch what it shows, the key by which its counterpart is found, the content that is
    compared, its plain colours and fineness, and where its middle lies."""

    summary: Array
    patches: Array
    keys: Array
    contents: Array
    looks: Array
    middles: Array


@dataclass
class Trace:
    """What every patch of a view and of the photo adds to the penalty, more than the best one, and where in the photo and in the view that is:
    down and across, as shares of the picture's side."""

    adds: Array
    photo: Array
    view: Array


@dataclass(frozen=True)
class Place:
    """A part of the photo that the views show badly, and where it is in the two views that show it worst: middles, across and down, in thousandths."""

    photo: tuple[int, int]
    views: tuple[tuple[int, int, int], ...]  # which view, across, down


def widened(stored: Array, kind: type[np.floating], room: Array | None = None) -> Array:
    """Numbers stored in half precision, exactly the same in single or double precision. To single precision the bits are moved, four times as fast as
    NumPy converts them: the sign stays in front, the others move by 13 places, and the factor makes up for the larger exponents."""
    wide = np.empty(stored.shape, kind) if room is None else room
    if kind is not np.float32 or stored.ndim < 2:
        np.copyto(wide, stored)
        return wide
    source, bits = stored.view(np.int16), wide.view(np.int32)
    for i in range(0, len(stored), ROWS):
        part = bits[i : i + ROWS]
        np.copyto(part, source[i : i + ROWS])
        np.left_shift(part, 13, out=part)
        np.bitwise_and(part, np.int32(~0x70001FFF), out=part)
        np.multiply(wide[i : i + ROWS], np.float32(2.0**112), out=wide[i : i + ROWS])
    return wide


class Weights:
    """The weights of a network. They stay on disk, in half precision, and each is turned into single or double precision only while it is used: the
    validators repeat several prompts at once on a small machine, and for each of them all weights at once would take most of a gigabyte."""

    def __init__(self, parts: list[dict[str, Any]], kind: type[np.floating]) -> None:
        self.kind, self.stored, self.layer = kind, dict[str, Array](), dict[str, Array]()
        for part in parts:
            whole = np.asarray(np.load(HERE / part["file"], mmap_mode="r"))
            self.stored |= {name: whole[start : start + math.prod(shape)].reshape(shape) for name, (start, *shape) in part["arrays"].items()}

    def __getitem__(self, name: str) -> Array:
        return self.layer[name] if name in self.layer else widened(self.stored[name], self.kind)

    def hold(self, layer: str) -> None:
        """Keep the weights of this layer, without its name in front, in the place of the ones of the last layer."""
        for name, stored in self.stored.items():
            if name.startswith(layer):
                own = name.removeprefix(layer)
                self.layer[own] = widened(stored, self.kind, self.layer.get(own))


class Network:
    def __init__(self, plan: dict[str, Any], kind: type[np.floating]) -> None:
        self.w = Weights(plan["parts"], kind)
        self.heads, self.depth, self.middle, self.kind = plan["heads"], plan["depth"], plan["mid"], kind
        self.mean, self.spread = (np.tile(np.array(v, kind), PATCH * PATCH) for v in (MEAN, SPREAD))
        self.sharp = np.exp(self.w["warm"])

    def linear(self, x: Array, name: str) -> Array:
        return x @ self.w[f"{name}.weight"].T + self.w[f"{name}.bias"]

    def norm(self, x: Array, name: str, least: float = 1e-6) -> Array:
        x = x - x.mean(axis=-1, keepdims=True)
        x /= np.sqrt((x * x).mean(axis=-1, keepdims=True) + self.kind(least))
        return x * self.w[f"{name}.weight"] + self.w[f"{name}.bias"]

    def answer(self, x: Array, name: str) -> Array:
        """A small head: norm, two layers; the first of its numbers is the penalty."""
        return self.linear(gelu(self.linear(self.norm(x, f"{name}.0", 1e-5), f"{name}.1")), f"{name}.3")[:, 0]

    def block(self, x: Array) -> Array:
        """One transformer layer, the one that is held."""
        (count, width), heads = x.shape, self.heads
        q, k, v = (np.ascontiguousarray(part) for part in self.linear(self.norm(x, "norm1"), "qkv").reshape(count, 3, heads, width // heads).transpose(1, 2, 0, 3))
        seen = np.empty((count, heads, width // heads), self.kind)
        for head in range(heads):
            for i in range(0, count, ROWS):  # small blocks stay in the processor's cache
                a = softmax((q[head, i : i + ROWS] * self.kind(1 / math.sqrt(width // heads))) @ k[head].T)
                seen[i : i + ROWS, head] = a @ v[head]
        x = x + self.linear(seen.reshape(count, width), "proj") * self.w["g1"]
        return x + self.linear(gelu(self.linear(self.norm(x, "norm2"), "fc1")), "fc2") * self.w["g2"]

    def looks(self, pixels: Array) -> Array:
        """Mean colour, contrast and fineness of patches."""
        x = pixels.reshape(-1, PATCH * PATCH, 3)
        mean, square = x.mean(axis=1), x.reshape(-1, PATCH, PATCH, 3)
        rough = [np.abs(square[:, 1:] - square[:, :-1]).mean(axis=(1, 2, 3)), np.abs(square[:, :, 1:] - square[:, :, :-1]).mean(axis=(1, 2, 3)), x.max(axis=(1, 2)) - x.min(axis=(1, 2))]
        return np.concatenate([mean, 2 * np.sqrt(((x - mean[:, None]) ** 2).mean(axis=1) + self.kind(1e-5)), 3 * np.stack(rough, axis=-1)], axis=-1)

    def read(self, pictures: Sequence[tuple[Patches, int | None]]) -> list[Reading]:
        """Views from the judge's four sides, or the photo (None). They go through the layers together, so that the weights are fetched only once."""
        begun = [self.begin(*picture) for picture in pictures]
        ends = [tokens for tokens, *_ in begun]
        middles = ends
        for i in range(self.depth):
            self.w.hold(f"blocks.{i}.")
            ends = [self.block(x) for x in ends]
            if i + 1 == self.middle:
                middles = ends
        return [self.finish(*picture, *rest, middle, end) for picture, (_, *rest), middle, end in zip(pictures, begun, middles, ends)]

    def begin(self, seen: Patches, angle: int | None) -> tuple[Array, Array, Array, Array]:
        """What enters the first layer, and the pixels of the patches: at half size, at full size, and what the network makes of the latter."""
        count = len(seen.places)
        large = seen.quarters.astype(self.kind) / self.kind(255)
        if seen.pixels is None:
            pixels = large.reshape(count, 2, 2, PATCH, PATCH, 3).transpose(0, 1, 3, 2, 4, 5).reshape(count, PATCH, 2, PATCH, 2, 3).mean(axis=(2, 4)).reshape(count, -1)
        else:
            pixels = seen.pixels.astype(self.kind) / self.kind(255)
        detail = self.linear((large.reshape(-1, PATCH * PATCH * 3) - self.mean) / self.spread, "sub").reshape(count, -1)
        spots, extra = (self.w["spot"], self.w["kind"]) if angle is None else (self.w["place"], self.w["angle"][angle])
        patches = self.linear((pixels - self.mean) / self.spread, "patch") + spots[seen.places] + self.linear(detail, "mix")
        return np.concatenate([self.w["cls"] + self.w["pos0"] + extra, self.w["reg"], patches]), pixels, large, detail

    def finish(self, seen: Patches, angle: int | None, pixels: Array, large: Array, detail: Array, middle: Array, end: Array) -> Reading:
        """What is read from the middle layer and from the last one."""
        places, count = seen.places, len(seen.places)
        x, patch, grid = self.norm(end, "norm"), 1 + REGISTERS, PHOTO_GRID if angle is None else GRID
        rows, columns = places // grid, places % grid
        turn = np.stack([(rows + 0.5) / grid, (columns + 0.5) / grid], axis=-1)[..., None] * (math.pi * 2.0 ** np.arange(8) / 2)
        where = np.concatenate([np.sin(turn), np.cos(turn)], axis=-1).reshape(count, -1).astype(self.kind)
        look = self.looks(pixels)
        patches = self.norm(
            self.linear(x[patch:], "top") + self.linear(self.norm(middle[patch:], "lnm"), "low") + self.linear(look, "raw") + self.linear(where, "where")
            + self.w["side"][4 if angle is None else angle] + self.linear(detail, "fmix"), "lnt",
        )
        keys = self.linear(patches, "key")
        middles = np.stack([(rows + 0.5) / grid, (columns + 0.5) / grid], axis=-1) if angle is None else np.stack([rows * PATCH + 11, columns * PATCH + 11], axis=-1) / (FRAME // 2)
        fine = self.looks(large.reshape(-1, PATCH * PATCH * 3)).reshape(count, 4, -1).mean(axis=1)
        return Reading(x[0], patches, keys / np.sqrt((keys * keys).sum(axis=1, keepdims=True)), self.linear(patches, "val"), np.concatenate([look, fine], axis=-1), middles.astype(self.kind))

    def differences(self, own: Reading, other: Reading, alike: Array, angle: int, name: str) -> tuple[Array, Array]:
        """What every patch adds to the penalty, by how it differs from its counterpart in the other picture, where that lies and what it shows."""
        share = softmax(alike.copy())
        content, look, middle = share @ other.contents, share @ other.looks, share @ other.middles
        spread = np.sqrt(np.maximum(share @ (other.middles**2).sum(axis=1, keepdims=True) - (middle**2).sum(axis=1, keepdims=True), 0) + self.kind(1e-6))
        look, far = own.looks - look, own.middles - middle
        size = np.sqrt((far * far).sum(axis=1, keepdims=True) + self.kind(1e-6))
        best = alike.max(axis=1, keepdims=True) / self.sharp
        view = np.repeat(self.w["view"][angle][None], len(look), axis=0)
        return self.answer(np.concatenate([np.abs(own.contents - content), 3 * look, 3 * np.abs(look), 8 * far, 8 * np.abs(far), 4 * size, 4 * best, 4 * spread, view], axis=1), name), middle

    def rate(self, photo: Reading, views: list[Patches]) -> tuple[float, list[Trace]]:
        """The mean penalty of the four views, and where it comes from."""
        shown = [(view, angle) for angle, view in enumerate(views) if len(view.places)]
        found = {angle: self.penalty(photo, ours, angle) for (_, angle), ours in zip(shown, self.read(shown))}
        empty = NOTHING, Trace(np.zeros(0, self.kind), np.zeros((0, 2), self.kind), np.zeros((0, 2), self.kind))
        each = [found.get(angle, empty) for angle in range(len(views))]
        return sum(penalty for penalty, _ in each) / len(views), [trace for _, trace in each]

    def penalty(self, photo: Reading, ours: Reading, angle: int) -> tuple[float, Trace]:
        alike = ours.keys @ photo.keys.T * self.sharp
        weigh, weigh_photo = (softmax(self.linear(one.patches, name).T)[0] for one, name in ((ours, "wseen"), (photo, "wmiss")))
        whole = np.concatenate([ours.summary, ours.summary * photo.summary, weigh @ ours.patches])[None]
        (shown, there), (lacking, here) = self.differences(ours, photo, alike, angle, "seen"), self.differences(photo, ours, alike.T, angle, "miss")
        trace = Trace(np.concatenate([weigh * (shown - shown.min()), weigh_photo * (lacking - lacking.min())]), np.concatenate([there, photo.middles]), np.concatenate([ours.middles, here]))
        return float(self.w["bias"] + weigh @ shown + weigh_photo @ lacking + self.answer(whole, "whole")[0]), trace


def softmax(x: Array) -> Array:
    """By rows, in place."""
    x -= x.max(axis=1, keepdims=True)
    np.exp(x, out=x)
    x /= x.sum(axis=1, keepdims=True)
    return x


def gelu(x: Array) -> Array:
    """The tanh form, 0.5 x (1 + tanh z), written with a single exponential."""
    kind = x.dtype.type
    z = x * x
    z *= kind(0.044715)
    z += 1
    z *= x
    z *= kind(-2 * math.sqrt(2 / math.pi))
    np.minimum(z, kind(80), out=z)
    np.exp(z, out=z)
    z += 1
    return x / z


PLANS = json.loads((HERE / "critic.json").read_text())["networks"]


class Own(threading.local):
    """Every thread that rates has networks of its own, because a network holds the layer that it is working on."""

    def __init__(self) -> None:
        self.networks = [Network(plan, np.float32) for plan in PLANS]


OWN = Own()


@dataclass
class Rating:
    """The mean penalty of a version's four views, 0 good to 10 bad, for both networks or for the last one alone: quickly in single precision, exactly when it matters."""

    singles: list[float]  # what every network says that was asked
    views: list[Patches] = field(repr=False)
    traces: list[list[Trace]] = field(repr=False, default_factory=list)  # of each of them, for the four views
    exact: list[tuple[float, list[Trace]]] = field(repr=False, default_factory=list)  # the same in double precision, of the last ones, once it was needed
    effort: int = 0  # how long the views take one network: the sum of n x (4608 + n) over them, with n patches each

    @property
    def quick(self) -> float:
        return sum(self.singles) / len(self.singles)


class Critic:
    """The networks with one photo in mind."""

    def __init__(self, photo: Image.Image, cutout: images.Cutout) -> None:
        self.photo = photo_patches(photo, cutout)
        self.readings = [network.read([(self.photo, None)])[0] for network in OWN.networks]
        self.exact_readings = dict[int, Reading]()
        self.exactly = Lock()
        self.work = 0  # effort so far, of every network that was asked

    def rate(self, views: tuple[Image.Image, ...], other: Rating | None = None) -> Rating:
        """The second network looks first. The first one is asked as well unless the views are too large or, if there is another version to compare
        with, this one already looks hopeless beside it."""
        seen = [view_patches(view) for view in views]
        rating = Rating([], seen, effort=sum(len(view.places) * (4608 + len(view.places)) for view in seen))
        for network, photo in reversed(list(zip(OWN.networks, self.readings))):
            if rating.singles and (rating.effort > LARGE or other and not self.ahead(rating, other, -HOPELESS)):
                break
            penalty, traces = network.rate(photo, seen)
            rating.singles.insert(0, penalty)
            rating.traces.insert(0, traces)
        return rating

    def exact(self, rating: Rating, asked: int) -> float:
        """The mean of the last networks, as many as asked, in double precision. One network is in memory at a time. A round compares many versions
        with the same one, two at once, so a second thread waits here until the first has all of it."""
        with self.exactly:
            while len(rating.exact) < asked:
                i = len(PLANS) - 1 - len(rating.exact)
                network = Network(PLANS[i], np.float64)
                if i not in self.exact_readings:
                    self.exact_readings[i] = network.read([(self.photo, None)])[0]
                rating.exact.insert(0, network.rate(self.exact_readings[i], rating.views))
        return sum(penalty / asked for penalty, _ in rating.exact[-asked:])

    def places(self, rating: Rating, reach: float, count: int) -> list[Place]:
        """The parts of the photo that the views show worst. A part reaches so far from its middle, as a share of the photo's side."""
        found = worst(rating.traces, reach, count, DOUBT)
        if found is None:
            self.exact(rating, len(rating.singles))
            found = worst([traces for _, traces in rating.exact], reach, count, 0.0)
        return found or []

    def ahead(self, one: Rating, other: Rating, margin: float = 0.0) -> bool:
        """Whether the first is closer to the photo by more than the margin, for the networks that rated both."""
        asked = min(len(one.singles), len(other.singles))
        gap = (sum(other.singles[-asked:]) - sum(one.singles[-asked:])) / asked - margin
        if abs(gap) <= CLOSE:
            gap = self.exact(other, asked) - self.exact(one, asked) - margin
        return gap > SAME


def worst(traces: list[list[Trace]], reach: float, count: int, doubt: float) -> list[Place] | None:
    """Every patch counts where its counterpart in the photo lies; the parts of the photo in which the patches of all views together add most to
    the penalty come first. None if a choice was too close for single precision. All weights fade out, so that tiny differences between
    processors cannot move anything by a step."""
    parts = [(angle, trace) for network in traces for angle, trace in enumerate(network)]
    adds, spots, seen = (np.concatenate([getattr(trace, name) for _, trace in parts]).astype(np.float64) for name in ("adds", "photo", "view"))
    angles = np.concatenate([np.full(len(trace.adds), angle) for angle, trace in parts])
    if not adds.sum() > 0:
        return []
    middles, found = (np.arange(MIDDLES) + 0.5) / MIDDLES, list[Place]()
    down, across = (np.maximum(0, 1 - np.abs(spots[:, axis, None] - middles) / reach) for axis in (0, 1))
    for _ in range(count):
        scores = down.T @ (adds[:, None] * across)
        best = int(scores.argmax())
        (row, column), (second, first) = divmod(best, MIDDLES), np.partition(scores, -2, axis=None)[-2:]
        inside = down[:, row] * across[:, column]
        shares = np.array([(adds * inside)[angles == angle].sum() for angle in range(len(traces[0]))])
        order = np.argsort(-shares, kind="stable")
        sides, views = shares[order], list[tuple[int, int, int]]()
        if first - second < doubt * first or (sides[:2] - sides[1:3] < doubt * sides[0]).any():
            return None
        for angle in order[:2]:
            weights = (adds * inside)[angles == angle]
            places = 125 * (weights @ seen[angles == angle]) / max(weights.sum(), 1e-9)  # in steps of eight thousandths
            if (np.abs(places % 1 - 0.5) < doubt).any():
                return None
            views.append((int(angle), 8 * round(places[1]), 8 * round(places[0])))
        found.append(Place((round(1000 * middles[column]), round(1000 * middles[row])), tuple(views)))
        adds = adds * (1 - np.minimum(1, 2 * inside))
    return found
