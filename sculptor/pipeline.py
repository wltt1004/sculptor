"""One photo in, one Three.js module out.

A draft, then big edits by a strong model, then rounds of separate changes: several models each name the differences between the current model and the
photo that count most and give a separate change for each, later a cheap model gives measures of the shape both ways, and every change is tried by
itself. Whether an edit or a change brings the model closer to the photo is decided by our own small copy of the judge's eye (see critic.py), from
renders with the judge's own cameras. All choices follow from recorded answers and renders, so replay repeats them.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from loguru import logger
from PIL import Image
from renderer_client import RenderOptions

from . import camera, images, prompts
from .budget import BudgetExhausted, cost
from .calls import CutOff, ModuleRejected, Order, Part, Picture, Session, StepFailed, input_estimate
from .critic import Critic, Rating
from .js import BadAnswer, apply_edits, assemble, changes, extract, finished, has_edits, numbered, quoted

PLAN: dict[str, Any] = json.loads(Path(__file__).with_name("plan.json").read_text())
VIEW = 1024
NEAR = 1344  # the enlarged photo and the matching render
JUDGE_VIEWS = (("front_left", 30, 0), ("front_right", 330, 0), ("front_below", 0, 15), ("front_above", 0, -30))
SIDES = ("from the left", "from the right", "from below", "from above")
VIEWS_BEHIND = ((120, -15), (216, -15))
SIDE = 768  # of the views by which versions are compared: the operator renders one preview at a time for all prompts together
SHEET = RenderOptions(
    thetas=tuple(float(v[1]) for v in JUDGE_VIEWS), phis=tuple(float(v[2]) for v in JUDGE_VIEWS),
    img_size=SIDE, gap=0, bg_color="ffffff", lighting="neutral",
)
GLANCE = replace(SHEET, thetas=(0.0,), phis=(0.0,), img_size=256)  # one small picture, when only the running time matters
PAIRED = 704  # side of each half when a judge view stands beside the photo
CLOSEUP, PORTION = 336, 30  # side of the close-ups of the parts that the views show worst, and what they show in hundredths of the object's frame
STANDARD_SHOT = camera.Shot(0, -15)
CLOSER, FINE = (12, 10), (5, 5)  # steps in degrees of the search for the direction from which a photo shows a flat face
LOW = 60  # an object is low up to this height in hundredths of its width
FROM_ABOVE = 5  # degrees; what is photographed from lower down is not leaned
LOW_LEAN, STEEP, STEEPER = (15, 38), 25, 10  # least and most lean of low objects, which from STEEP on lean more than the photo looks down
HIGH_LEAN, LESS = (8, 30), 10  # least and most lean of the others, which lean less than that
STATED = re.compile(r"from (\d{1,2}) degrees above")  # in the first line of a module, see drafting.md
LEAST_LEAN, MOST_LEAN = 4, 38  # the range in which the finished model's lean is searched
ROUND = 8  # percent by which width and height of a ball may differ in any view
SLIM = 160  # from this height on, in hundredths of its width, an object stays upright, because every slant shows
UNEVEN, DEEP = 15, 100  # percent of the photo's width: by how much the two turned views differ, and what both of them reach
ALTOGETHER = 4  # previews kept for the good changes of a round together
ONE_BY_ONE = 3  # so many of the good changes that were left out are tried again beside the others
LEAST_VIEWS = 6  # previews that a further round needs to be worth its call
LATER = 7  # previews kept for what follows the rounds: the test of the running time, the correction of faults and the search for the lean
TRIED = 16  # so many rejected changes are named to the next edit
MISTAKES = (StepFailed, BadAnswer, ModuleRejected)
WORK = 700_000_000  # so much effort (see Rating) may go into the ratings of one prompt; what fills much of the pictures then gets fewer previews. A replay has half an hour
RATERS = ThreadPoolExecutor(1)  # one rating at a time: at replay several prompts share a few processors, each in a process of its own. A live run sets its own number
CHANGES_AT_ONCE = asyncio.Semaphore(8)  # so many changed versions at once over all prompts: after a restart the recorded previews all come together, and their pictures wait in memory for a rater
T = TypeVar("T")


async def aside(work: Callable[..., T], *args: Any) -> T:
    """Let the networks look at pictures while other prompts go on."""
    return await asyncio.get_running_loop().run_in_executor(RATERS, work, *args)


class Photo:
    def __init__(self, data: bytes) -> None:
        self.image = images.load(data)
        self.cutout = images.cutout(self.image)
        self.target = camera.Target(self.cutout)
        small = self.cutout.small
        self.frame = tuple(v * self.image.width // small.width for v in self.target.frame)
        self.ground = tuple(int(v) for v in np.sort(np.concatenate([np.asarray(small)[0], np.asarray(small)[-1]]), axis=0)[small.width])
        self.whole = images.encode(self.image.resize((768, 768 * self.image.height // self.image.width), images.BICUBIC))
        self.near = images.cut(self.image, self.frame, NEAR, self.ground)
        self.closeup = images.encode(self.near)


@dataclass(frozen=True)
class Notes:
    text: str = ""
    flat: bool = False  # mainly one flat face, which is to point straight to the front
    loose: bool = False  # no fixed way up, so what the photo shows is to point to the front


@dataclass(frozen=True)
class Model:
    code: str  # what the models read and edit
    source: str  # the complete module
    sheet: bytes  # the judge's first four views, on white, in one picture as the renderer sent it
    shot: camera.Shot = STANDARD_SHOT  # its lean, and the direction from which it looks most like the photo
    toned: tuple[Image.Image, ...] = ()  # the same four, then two from behind, on the photo's own background colour
    near: Image.Image | None = None  # from the photo's direction, lined up with Photo.near
    rating: Rating | None = None

    @property
    def views(self) -> tuple[Image.Image, ...]:
        """The four views, enlarged to VIEW. They are unpacked only while they are used: a round keeps many versions, in many prompts at once."""
        return tuple(view.resize((VIEW, VIEW), images.BICUBIC) for view in images.cells(images.load(self.sheet), len(JUDGE_VIEWS), SIDE))


@dataclass
class Told:
    """What the next call is told about earlier changes, by their names."""

    vain: list[str] = field(default_factory=list)  # they did not help
    helped: list[str] = field(default_factory=list)  # the last round made them
    left: list[str] = field(default_factory=list)  # they helped as well, but not together with those


@dataclass(frozen=True)
class Change:
    """One of the separate changes that an answer proposes."""

    name: str
    edits: str
    alone: Model | None = None  # the current model with nothing but this change; None if the validator refuses that


# ---------------------------------------------------------------- renders


async def show(session: Session, code: str, shot: camera.Shot, twice: bool = False) -> Model:
    source = assemble(code, shot.lean)
    return Model(code, source, await session.render(assemble(code, shot.lean, twice=True) if twice else source, SHEET), shot)


async def rated(critic: Critic, model: Model, other: Rating | None = None) -> Model:
    """The model with its rating. If it is only a small change of another one, whose rating is given, a hopeless one is not looked at by both networks."""
    if model.rating:
        return model
    rating = await aside(lambda: critic.rate(model.views, other))
    critic.work += rating.effort * len(rating.singles)
    return replace(model, rating=rating)


def views_left(session: Session, critic: Critic, best: Model) -> int:
    """How many more previews the rounds may use: those left of the prompt's own, and no more than can still be rated in the time of a replay."""
    each = best.rating.effort * len(best.rating.singles)
    return min(session.budget.renders_left(), max(0, WORK - critic.work) // max(1, each))


async def seen(session: Session, photo: Photo, model: Model, flat: bool) -> Model:
    """A version that is kept, with the pictures that the next edit is shown of it."""
    # On white, pale parts and tones cannot be compared with the photo.
    thetas, phis = zip(*VIEWS_BEHIND)
    options = replace(SHEET, thetas=(*SHEET.thetas, *map(float, thetas)), phis=(*SHEET.phis, *map(float, phis)), img_size=VIEW, bg_color="".join(f"{v:02x}" for v in photo.ground))
    try:
        model = replace(model, toned=tuple(images.cells(images.load(await session.render(model.source, options)), len(options.thetas), VIEW)))
    except ModuleRejected:
        pass
    shot = await direction(session, photo, model, flat)
    model = replace(model, shot=shot)
    options = RenderOptions(thetas=(shot.yaw % 360,), phis=(shot.pitch,), img_size=VIEW, cam_fov_deg=shot.fov, gap=0, bg_color="ffffff", lighting="neutral")
    try:
        view = images.load(await session.render(model.source, options))
    except ModuleRejected:
        return model
    frame = camera.register(photo.target, view)
    return replace(model, near=images.cut(view, frame, NEAR, images.WHITE)) if frame else model


async def nearest(session: Session, photo: Photo, model: Model, shots: list[camera.Shot]) -> camera.Shot | None:
    """The best of these directions."""
    return camera.pick(photo.target, images.load(await session.render(model.source, camera.options(shots))), shots)


async def direction(session: Session, photo: Photo, model: Model, flat: bool) -> camera.Shot:
    """Where a camera sees the model most like the photo shows the object. The modeller keeps the turn that the photo shows, so only the
    height is searched: if the turn is wrong, the pictures from there show it. A flat face always points to the front, whatever its
    turn in the photo, so for it the search also goes to the sides, in rounds that look ever closer around the best direction so far."""
    shot = model.shot
    for steps in (None, CLOSER, FINE) if flat else (None,):
        shots = camera.around(shot, *steps) if steps else camera.coarse(shot.lean) if flat else camera.heights(shot.lean)
        try:
            shot = await nearest(session, photo, model, shots) or shot
        except ModuleRejected:  # so many views of a heavy model can take the renderer too long
            try:
                halves = [await nearest(session, photo, model, shots[first::2]) for first in (0, 1)]
                shot = max((s for s in halves if s), key=lambda s: s.score, default=shot)
            except ModuleRejected:
                logger.warning("{} | direction search failed; staying at {}", session.label, shot)
    return shot


async def leaned(session: Session, photo: Photo, notes: Notes, model: Model) -> Model:
    """The same model, leaned towards the front by about the angle from which the photo looks down on the object. The judge's cameras stand
    level with it, so of a tray, a boat or a car photographed from above they would mostly see the rim. The angle is measured. A low object,
    or one without a fixed way up, leans by all of it; a higher one, which shows its sides anyway, by less. What is flat, slim or as round
    as a ball stays upright: a slant of a face or a bottle shows at once, and a ball looks the same from every height. If the angle cannot be
    measured, the model keeps the lean that it has, and a draft leans by the angle that its own first line names."""
    before = model
    if model.shot.lean:
        model = await show(session, model.code, STANDARD_SHOT)
    sizes = [(b[2] - b[0], b[3] - b[1]) for b in (images.bounds(images.render_mask(v)) for v in model.views) if b]
    if notes.flat or len(sizes) < len(JUDGE_VIEWS):
        return model
    width, height = (max(size[k] for size in sizes[:2]) for k in (0, 1))
    ball = notes.loose and all(abs(w - h) * 100 <= ROUND * h for w, h in sizes)
    if ball or height * 100 >= SLIM * width:
        return model
    low = notes.loose or height * 100 <= LOW * width
    shot = await direction(session, photo, model, notes.flat)
    if not shot.score and before.shot.lean:
        return before
    stated = STATED.search(model.code[:600])
    above = -shot.pitch if shot.score else int(stated[1]) if stated and not notes.loose else 0  # what has no fixed way up is built as seen from level height
    (least, most), wanted = (LOW_LEAN, above + STEEPER * (above >= STEEP)) if low else (HIGH_LEAN, above - LESS)
    lean = min(most, max(least, wanted)) if above >= FROM_ABOVE else 0
    logger.info("{} | {} object seen from {} degrees above: leans {}", session.label, "low" if low else "high", above, lean)
    return await show(session, model.code, replace(STANDARD_SHOT, lean=lean)) if lean else model


async def steadied(session: Session, critic: Critic, best: Model) -> Model:
    """The same model at the lean with which the critic finds it closest to the photo, a few degrees around the measured one. The plan names the
    steps. What stands upright stays upright."""
    for step in PLAN["leans"]["steps"]:
        middle = best.shot.lean
        for lean in (middle - step, middle + step):
            if not middle or not LEAST_LEAN <= lean <= MOST_LEAN or not session.budget.renders_left():
                continue
            try:
                other = await rated(critic, await show(session, best.code, replace(best.shot, lean=lean)))
            except ModuleRejected:
                continue
            best = await rated(critic, best)
            if await aside(critic.ahead, other.rating, best.rating, PLAN["leans"]["margin"]):
                logger.info("{} | leans {} instead of {}: {:.2f} after {:.2f}", session.label, lean, best.shot.lean, other.rating.quick, best.rating.quick)
                best = other
    return best


async def settled(session: Session, photo: Photo, notes: Notes, model: Model) -> Model:
    """The model with its lean, or as it was if a preview fails."""
    try:
        return await leaned(session, photo, notes, model)
    except (ModuleRejected, BudgetExhausted) as error:
        logger.warning("{} | lean not changed: {}", session.label, error)
        return model


async def lightened(session: Session, critic: Critic, best: Model) -> Model:
    """The validator stops a module that works for too long, and its machine is not equally fast at all times. So the model has to pass a preview in
    which it does all of its work twice. If it does not, a model makes it lighter, and the result has to look as close to the photo."""
    if not session.budget.renders_left():
        return best
    try:
        await session.render(assemble(best.code, best.shot.lean, twice=True), GLANCE)
        return best
    except ModuleRejected as error:
        logger.info("{} | the model is too slow for comfort: {}", session.label, error.detail.replace("\n", " | ")[:200])
    step = PLAN["lighter"]
    for _ in range(step["tries"]):
        try:
            parts = [prompts.REPAIR.format(report=prompts.SLOW, code=numbered(best.code))]
            answer = await session.ask("lighter", instructions=prompts.EDIT, parts=parts, least=step["least"], spare=PLAN["kept_for_inspection"], **step_args(step))
            other = await rated(critic, await show(session, apply_edits(best.code, answer)[0] if has_edits(answer) else extract(answer), best.shot, twice=True))
        except MISTAKES as error:
            logger.warning("{} | lighter version not usable: {}", session.label, str(error).replace("\n", " | ")[:300])
            continue
        except BudgetExhausted as error:
            logger.warning("{} | no lighter version: budget used up at {}", session.label, error)
            break
        best = await rated(critic, best)
        logger.info("{} | lighter version: {:.2f} after {:.2f}", session.label, other.rating.quick, best.rating.quick)
        if not await aside(critic.ahead, best.rating, other.rating, step["margin"]):
            return other
    return best


async def inspected(session: Session, photo: Photo, critic: Critic, best: Model) -> Model:
    """The same model without round things that are oval, without slanted axes or one factor over the whole object, without large surfaces that the
    renderer cannot light or that shine without reason, and without loose surfaces that only carry light or shadow. The networks do not see such faults, because a flatter ball looks as
    close to the photo as a round one or closer. So a model reads the code beside the photo, and what it finds is put right even if that costs likeness; only a correction that goes badly
    wrong is not taken. Then the result is inspected once more."""
    look, mend = PLAN["inspection"], PLAN["correction"]
    for _ in range(mend["tries"]):
        try:
            parts: list[Part] = [photo.closeup, prompts.INSPECTED.format(code=numbered(best.code))]
            answer = await session.ask("inspection", instructions=prompts.INSPECTION, parts=parts, schema=prompts.INSPECTION_SCHEMA, least=look["least"], **step_args(look))
            found = json.loads(answer)["faults"]
            faults, simple = [f"- {f['kind']}: {f['part']}, lines {f['lines']}: {f['now']}" for f in found], all(f["kind"] in ("unlit", "loose light") for f in found)
            if not faults:
                break
            logger.info("{} | inspection: {}", session.label, " ".join(faults)[:600])
            parts = [photo.closeup, prompts.FAULTY.format(faults="\n".join(faults), code=numbered(best.code))]
            strong = not simple and cost(mend["model"], input_estimate(prompts.EDIT, parts), mend["least"]) <= session.budget.left()
            step = mend if strong else PLAN["cheap_correction"]
            answer = await session.ask("correction", instructions=prompts.EDIT, parts=parts, least=step["least"], **step_args(step))
            if not has_edits(answer):  # none of them is a fault
                break
            other = await edited(session, best.code, best.shot, answer)
        except (*MISTAKES, ValueError, KeyError, TypeError) as error:
            logger.warning("{} | inspection without result: {}", session.label, str(error).replace("\n", " | ")[:300])
            continue
        except BudgetExhausted as error:
            logger.warning("{} | no inspection: budget used up at {}", session.label, error)
            break
        if not other:
            continue
        best, other = await rated(critic, best), await rated(critic, other)
        logger.info("{} | corrected: {:.2f} after {:.2f}", session.label, other.rating.quick, best.rating.quick)
        if not await aside(critic.ahead, best.rating, other.rating, mend["margin"]):
            best = other
    return best


# ---------------------------------------------------------------- what the models see


def subject(photo: Photo, notes: Notes) -> list[Part]:
    """The same opening for every modelling call."""
    return ["The photo to recreate, and its object enlarged:", photo.whole, photo.closeup, *([notes.text] if notes.text else [])]


def shown(photo: Photo, notes: Notes, model: Model) -> list[Part]:
    """What an edit is shown: the photo, then the photo beside each of the judge's four views, the model from behind, both once more from
    the photo's own direction, and what was measured there."""
    parts: list[Part] = [
        *subject(photo, notes),
        prompts.COMPARED.format(prompts.TONED if model.toned else prompts.ON_WHITE),
        *judge_pairs(photo, model),
        *outlines(photo, notes, model),
    ]
    behind = model.toned[len(JUDGE_VIEWS) :]
    frame = images.union([images.bounds(images.render_mask(v, photo.ground)) for v in behind])
    if frame:
        square = images.square(frame, 1, 1, 3)
        parts += ["The model from behind, camera on the +X side and on the -X side:", images.encode(images.row([images.cut(v, square, 448, photo.ground) for v in behind]))]
    if model.shot.lean:
        parts.append(
            f"The photo looks down on this object, so after your code has run the finished model is leaned {model.shot.lean} degrees towards the "
            "front, and all these renders show it that way. Your code itself keeps it level: neither add nor undo the lean."
        )
    return parts + enlarged(photo, notes, model) + measurements(photo, model)


def compared(photo: Photo, notes: Notes, model: Model) -> list[Part]:
    """What a cheap call is shown that only fits measures: the photo, and the photo beside each of the judge's four views. It needs no further previews."""
    return [*subject(photo, notes), prompts.COMPARED.format(prompts.TONED if model.toned else prompts.ON_WHITE), *judge_pairs(photo, model)]


def judge_pairs(photo: Photo, model: Model) -> list[Picture]:
    """The photo beside each of the judge's views, all at one scale."""
    views = model.views
    boxes = [images.bounds(images.render_mask(v)) for v in views]
    side = max((max(b[2] - b[0], b[3] - b[1]) for b in boxes if b), default=VIEW)
    photo_half = images.cut(photo.image, photo.frame, PAIRED, photo.ground)
    return [
        images.encode(images.row([photo_half, images.cut(view, around(box, side), PAIRED, photo.ground if model.toned else images.WHITE)]))
        for view, box in zip(model.toned or views, boxes)
    ]


def outlines(photo: Photo, notes: Notes, model: Model) -> list[Part]:
    """How far the outline of each of the judge's views is from the photo's. From the photo's own direction a wrong depth or turn does not show,
    but these views are all compared with the photo."""
    masks = [images.render_mask(v) for v in model.views]
    boxes = [images.bounds(m) for m in masks]
    if notes.flat or not all(boxes):
        return []  # a flat face cannot help getting narrower from the side
    want = alone(photo.cutout.solid | photo.cutout.faint, photo.cutout.box)
    shares = [int((want & ours).sum()) * 100 // max(1, int((want | ours).sum())) for ours in map(alone, masks, boxes)]
    wide, *widths = [(x1 - x0) * 100 // (y1 - y0) for x0, y0, x1, y1 in (photo.cutout.box, *boxes)]
    text, (left, right, *_) = prompts.OUTLINES.format(wide, *(f"{w} wide, {share} percent" for w, share in zip(widths, shares))), widths
    if abs(left - right) * 100 >= UNEVEN * wide:  # from the left, what lies further back moves to the right
        text += prompts.UNEVEN.format(*(("right", "left") if left > right else ("left", "right")))
    if min(left, right) * 100 >= DEEP * wide:
        text += prompts.DEEP
    return [text]


def alone(mask: np.ndarray, box: images.Box) -> np.ndarray:
    """An outline by itself, centred and at one size, whatever the picture it comes from."""
    return np.asarray(images.cut(images.plate(mask), images.square(box, 1, 1), 128, 0)) >= 128


def enlarged(photo: Photo, notes: Notes, model: Model) -> list[Part]:
    """The photo beside the model seen from the photo's own direction: whole, then region by region."""
    if not model.near:
        return []
    solid = images.render_mask(model.near)
    ours = np.asarray(model.near).copy()
    ours[~solid] = photo.ground
    theirs, ours = photo.near, Image.fromarray(ours)
    known = np.asarray(images.cut(images.plate(photo.cutout.ground), photo.target.frame, NEAR, 255)) < 128  # all but the photo's background
    x0, y0, x1, y1 = images.union([images.bounds(known), images.bounds(solid)]) or (0, 0, NEAR, NEAR)
    wide, tall = (x1 - x0) * 5 > (y1 - y0) * 8, (y1 - y0) * 5 > (x1 - x0) * 8  # such an object is cut in two, others in four
    xs, ys = ([x0, x1] if tall else [x0, (x0 + x1) // 2, x1]), ([y0, y1] if wide else [y0, (y0 + y1) // 2, y1])
    regions = [(left, top, right, bottom) for top, bottom in zip(ys, ys[1:]) for left, right in zip(xs, xs[1:])]
    names = "left half, right half" if wide else "upper half, lower half" if tall else "upper left, upper right, lower left, lower right"
    return [
        "The photo (left) and the model (right) once more, now from about the photo's own direction and at one scale, so proportions, sizes and places can be compared "
        "directly." + (prompts.FROM_THE_SIDE if notes.flat and abs(model.shot.yaw) >= 6 else ""),
        images.encode(images.row([theirs.reduce(2), ours.reduce(2)])),
        f"The same two pictures enlarged, photo left and model right: {names}. Here the fine details can be compared.",
        *(images.encode(images.row([theirs.crop(r), ours.crop(r)])) for r in regions),
    ]


def measurements(photo: Photo, model: Model) -> list[Part]:
    """What is hard to see but easy to measure from the photo's direction: how light, dark and rough both objects are and, if the two
    pictures are close enough to line up, the places where colour or fine contrast differ most."""
    if not model.near:
        return []
    half = NEAR // 2
    certain, whole = (np.asarray(images.cut(images.plate(m), photo.target.frame, half, 0)) >= 128 for m in (photo.cutout.solid, photo.cutout.solid | photo.cutout.faint))
    ours = np.asarray(images.plate(images.render_mask(model.near)).resize((half, half), images.BICUBIC)) >= 128
    if not certain.any() or not ours.any():
        return []
    left, right, both = photo.near.reduce(2), model.near.reduce(2), whole & ours
    # The photo's own outline is uncertain where the object is as pale as the background or clear, so only what both pictures surely show counts.
    shared, parts = certain & ours, list[Part]()
    if int(shared.sum()) * 2 >= int(ours.sum()):
        parts.append(prompts.LEVELS.format(images.levels(left, shared), images.levels(right, shared)))
    if int(both.sum()) * 100 >= 65 * int((whole | ours).sum()):
        rows = [f"- {x}% from the left, {y}% from the top: photo {a} contrast {c}, model {b} contrast {d}" for x, y, a, c, b, d in images.differences(left, right, both)]
        parts += [prompts.COLOURS.format(rows="\n".join(rows))] * bool(rows)
    return parts


def marked(photo: Photo, model: Model, critic: Critic) -> list[Part]:
    """The parts of the photo that the judge's views show worst, each beside the same part in the two views that show it worst."""
    if not model.rating or not PLAN["places"]:
        return []
    views = model.views
    boxes = [images.bounds(images.render_mask(v)) for v in views]
    side = max((max(b[2] - b[0], b[3] - b[1]) for b in boxes if b), default=VIEW)
    views = model.toned or views
    wide, seen = ((box[2] - box[0]) * PORTION // 100 for box in (photo.frame, around(None, side)))

    def closeup(picture: Image.Image, across: int, down: int, size: int) -> Image.Image:
        x, y = across * picture.width // 1000 - size // 2, down * picture.height // 1000 - size // 2
        return images.cut(picture, (x, y, x + size, y + size), CLOSEUP, photo.ground)

    parts: list[Part] = []
    for number, place in enumerate(critic.places(model.rating, wide / 2 / photo.image.width, PLAN["places"]), 1):
        names = " and ".join(SIDES[view] for view, _, _ in place.views)
        parts += [f"{number}. photo, then the views {names}:", images.encode(images.row([closeup(photo.image, *place.photo, wide), *(closeup(views[view], x, y, seen) for view, x, y in place.views)]))]
    return [prompts.PLACES, *parts] if parts else []


def around(box: images.Box | None, side: int) -> images.Box:
    """A square with this side and a margin around the middle of the box."""
    x, y = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2) if box else (VIEW // 2, VIEW // 2)
    return images.square((x - side // 2, y - side // 2, x - side // 2 + side, y - side // 2 + side), 1, 1)


# ---------------------------------------------------------------- steps


def step_args(step: dict[str, Any]) -> dict[str, Any]:
    return {"model": step["model"], "effort": step["effort"], "output": step["output"]}


async def read_photo(session: Session, photo: Photo) -> Notes:
    """What is easily misread later on: lettering, and whether the object is one flat face or has no fixed way up."""
    try:
        answer = json.loads(await session.ask("reading", instructions=prompts.READING, parts=[photo.whole, photo.closeup], schema=prompts.READING_SCHEMA, **step_args(PLAN["reading"])))
        texts = [f'- "{t["text"]}": {t["look"]}' for t in answer["lettering"][:12]]
        flat, loose = answer["flat_face"] is True, answer["any_way_up"] is True
        notes = [prompts.LETTERING + "\n".join(texts)] * bool(texts) + [prompts.FLAT] * flat + [prompts.ANY_WAY_UP] * (loose and not flat)
        return Notes("\n\n".join(notes), flat, loose)
    except (StepFailed, ValueError, KeyError, TypeError) as error:
        logger.warning("{} | reading failed: {}", session.label, error)
        return Notes()


async def repaired(session: Session, code: str, shot: camera.Shot) -> Model | None:
    """Render a draft. What the validator refuses goes to the repair model; None if that does not help."""
    step = PLAN["repair"]
    for attempt in range(step["tries"] + 1):
        try:
            return await show(session, code, shot)
        except (ModuleRejected, BadAnswer) as error:
            report = quoted(error.detail, assemble(code)) if isinstance(error, ModuleRejected) else str(error)
            logger.warning("{} | refused: {}", session.label, report.replace("\n", " | ")[:400])
        if attempt < step["tries"]:
            try:
                answer = await session.ask("repair", instructions=prompts.EDIT, parts=[prompts.REPAIR.format(report=report, code=numbered(code))], least=3000, **step_args(step))
                code = apply_edits(code, answer)[0] if has_edits(answer) else extract(answer)
            except MISTAKES as error:  # the next attempt starts from the same code
                logger.warning("{} | repair not usable: {}", session.label, error)
    return None


async def first_model(session: Session, photo: Photo, notes: Notes, critic: Critic) -> Model:
    """The draft, repaired if the validator refuses it. If it cannot be used, shorter ones follow, because no model at all loses the prompt."""
    step = PLAN["draft"]
    while True:
        try:
            answer = await session.ask("draft", instructions=prompts.DRAFT, parts=subject(photo, notes), least=step.get("least", 0), **step_args(step))
            if model := await repaired(session, extract(answer), STANDARD_SHOT):
                return await rated(critic, await settled(session, photo, notes, model))
        except MISTAKES as error:
            logger.warning("{} | draft failed: {}", session.label, str(error).replace("\n", " | ")[:300])
        step = PLAN["fallback_draft"]


async def proposed(
    session: Session, photo: Photo, notes: Notes, critic: Critic, best: Model, steps: Sequence[dict[str, Any]], told: Told, name: str
) -> list[Change]:
    """Separate changes to the current model, from one call of each kind that the round names. They run side by side and do not know of each other."""
    code, texts = numbered(best.code), ((prompts.VAIN, told.vain), (prompts.HELPED, told.helped), (prompts.LEFT, told.left))
    vain, helped, left = (text.format(names="\n".join(names)) if names else "" for text, names in texts)
    full = [] if all(step.get("fit") for step in steps) else [*shown(photo, notes, best), *await aside(marked, photo, best, critic)]
    spots = await aside(marked, photo, best, critic) if any(step.get("fit") == "spots" for step in steps) else []
    calls = [
        (step, [*compared(photo, notes, best), *(spots if step["fit"] == "spots" else []), prompts.FITS.format(tried=vain + helped + left, count=prompts.PAIRS[step["changes"]], about=prompts.ABOUT[step["fit"]], code=code)] if step.get("fit")
         else [*full, prompts.CHANGES.format(tried=vain, count=prompts.COUNTS[step["changes"]], code=code)])
        for step in steps
    ]
    task = [prompts.FIT if step.get("fit") else prompts.CHANGE for step in steps]
    needs = [cost(step["model"], input_estimate(text, given), step["least"]) for text, (step, given) in zip(task, calls)]
    # The last one counts most, so the others are asked only if it still fits beside them. The strong calls leave the later steps their credits, and fewer if
    # the strongest could not be asked otherwise. The small ones leave enough for the last inspection.
    left, kept = session.budget.left(), PLAN["kept"]
    if all(step.get("fit") for step in steps):
        kept = PLAN["kept_for_inspection"]
    elif left - kept < needs[-1] <= left - PLAN["kept_at_least"]:
        kept = PLAN["kept_at_least"]
    wanted, room = list[int](), left - kept
    for i in reversed(range(len(calls))):
        if needs[i] <= room:
            wanted, room = [i, *wanted], room - needs[i]
        else:
            logger.info("{} | {} by {} is too dear by now", session.label, name, steps[i]["model"])
    orders = list[tuple[int, Order]]()
    for i in wanted:
        step, given = calls[i]
        spare = kept + sum(needs[k] for k in wanted if k > i)
        orders.append((step["changes"], session.order(name, instructions=task[i], parts=given, least=step["least"], spare=spare, **step_args(step))))
    if not orders:
        raise BudgetExhausted(name)

    async def answered(count: int, order: Order) -> list[Change]:
        try:
            answer = await session.answer(order)
        except CutOff as error:
            logger.warning("{} | {}; the edits that were finished are used", session.label, error)
            answer = finished(error.text)
        except StepFailed as error:
            logger.warning("{} | {}", session.label, error)
            return []
        return [Change(title, edits) for title, edits in changes(answer)][:count]

    return [change for found in await asyncio.gather(*(answered(*order) for order in orders)) for change in found]


def compatible(code: str, chosen: Sequence[Change]) -> bool:
    """Whether changes, which may come from different answers, leave each other's lines alone."""
    try:
        return len(apply_edits(code, "\n@@\n".join(c.edits for c in chosen))[1]) <= sum(len(apply_edits(code, c.edits)[1]) for c in chosen)
    except BadAnswer:
        return False


async def changed(session: Session, critic: Critic, best: Model, chosen: Sequence[Change]) -> Model | None:
    """The current model with some changes, rendered and rated; None if they do not fit the code or the validator refuses the result."""
    names = ", ".join(c.name[:40] for c in chosen)
    try:
        code, missed = apply_edits(best.code, "\n@@\n".join(c.edits for c in chosen))
        if missed:
            logger.info("{} | {}: {} blocks left out: {}", session.label, names, len(missed), missed[:3])
        if code == best.code:
            return None
        async with CHANGES_AT_ONCE:
            return await rated(critic, await show(session, code, best.shot), best.rating)
    except (ModuleRejected, BadAnswer, BudgetExhausted) as error:
        logger.info("{} | {}: {}", session.label, names, str(error).replace("\n", " | ")[:200])
        return None


async def improved(session: Session, critic: Critic, best: Model, proposals: Sequence[Change]) -> tuple[Model | None, list[Change], list[Change], list[Change]]:
    """The current model with those of the proposed changes that bring it closer to the photo, or None if none does; and three lists: the changes that
    were tried in vain, those that are part of the new model, and those that helped by themselves but could not be made together with the others."""

    async def ahead(one: Model, other: Model, margin: float = 0.0) -> bool:
        return await aside(critic.ahead, one.rating, other.rating, margin)

    async def by_itself(change: Change) -> tuple[Change, bool]:
        """The change tried by itself, and whether it helps. The pictures of one that does not are not kept: a round has many, in many prompts at once."""
        model = await changed(session, critic, best, [change])
        helps = model is not None and await ahead(model, best, PLAN["margin"])
        return replace(change, alone=model if helps or not model else replace(model, sheet=b"", rating=replace(model.rating, views=[], traces=[], exact=[]))), helps

    room = max(0, views_left(session, critic, best) - ALTOGETHER - LATER)
    found = await asyncio.gather(*(by_itself(change) for change in proposals[:room]))
    tried = [change for change, _ in found]
    good: list[Change] = []  # the best first
    for change in (change for change, helps in found if helps):
        place = 0
        while place < len(good) and not await ahead(change.alone, good[place].alone):
            place += 1
        good.insert(place, change)
    logger.info("{} | now {:.2f} | {}", session.label, best.rating.quick, " | ".join(f"{c.name[:30]} {best.rating.quick - c.alone.rating.quick:+.2f}" if c.alone else f"{c.name[:30]} refused" for c in tried))
    fitting = list[Change]()
    for change in good:
        if not fitting or compatible(best.code, [*fitting, change]):
            fitting.append(change)
    model, used = (good[0].alone, good[:1]) if good else (None, [])
    # Good changes mostly add up. If they do not, the better half of them is tried, and then the best one stays alone.
    sizes = [n for n in dict.fromkeys((len(fitting), -(-len(fitting) // 2))) if n > 1]
    for part in sizes:
        if (both := await changed(session, critic, best, fitting[:part])) and await ahead(both, model):
            model, used = both, fitting[:part]
            break
    # Those that are left out then are added one by one, the best first.
    failed = fitting[1:2] if len(used) == 1 and 2 in sizes else []  # beside the best one
    again = [c for c in fitting if all(c is not other for other in [*used, *failed])]
    for change in again[:ONE_BY_ONE]:
        if (more := await changed(session, critic, best, [*used, change])) and await ahead(more, model):
            model, used = more, [*used, change]
    # A change that the validator refuses alone may only lack what another one brings.
    if used and (lacking := [c for c in tried if not c.alone]):
        if (more := await changed(session, critic, best, [*used, *lacking])) and await ahead(more, model, PLAN["margin"]):
            model, used = more, [*used, *lacking]
    left = [c for c in tried if all(c is not other for other in used)]
    if model:
        logger.info("{} | {:.2f} with {} of {} good changes, {} of which can be made together", session.label, model.rating.quick, len(used), len(good), len(fitting))
    return model, [c for c in left if all(c is not other for other in good)], used, [c for c in left if any(c is other for other in good)]


async def edited(session: Session, code: str, shot: camera.Shot, answer: str) -> Model | None:
    """The code with the edits of an answer, rendered; None if the validator refuses it for good."""
    changed, missed = apply_edits(code, answer)
    if missed:
        logger.warning("{} | {} edits did not match: {}", session.label, len(missed), missed[:3])
    if changed == code:
        raise BadAnswer("The new version is identical")
    return await repaired(session, changed, shot)


async def attempt(session: Session, photo: Photo, notes: Notes, critic: Critic, best: Model, step: dict[str, Any], tried: Sequence[str], name: str) -> tuple[Model, str] | None:
    """A new version of the current model by one big edit, and the answer that made it."""
    text = prompts.EDITS.format(tried=prompts.TRIED.format(notes="\n".join(tried)) if tried else "", code=numbered(best.code))
    parts = [*shown(photo, notes, best), *await aside(marked, photo, best, critic), text]
    try:
        answer = await session.ask(name, instructions=prompts.EDIT, parts=parts, least=step["least"], **step_args(step))
    except CutOff as error:
        answer = finished(error.text)
        logger.warning("{} | {}; the edits that were finished are used", session.label, error)
    except StepFailed as error:
        logger.warning("{} | {} failed: {}", session.label, name, error)
        return None
    except BudgetExhausted:
        logger.info("{} | {}: no credits", session.label, name)
        return None
    try:
        child = await edited(session, best.code, best.shot, answer)
    except BadAnswer as error:
        logger.warning("{} | {} not usable: {}", session.label, name, error)
        return None
    return (await rated(critic, child), answer) if child else None


async def strengthened(session: Session, photo: Photo, notes: Notes, critic: Critic, best: Model) -> Model:
    """Work through the plan's big edits. A new version replaces the current one if it is closer to the photo."""
    tried, rough, fresh = list[str](), True, True
    for number, step in enumerate(PLAN["edits"], 1):
        try:
            if fresh:
                best, fresh = await seen(session, photo, best, notes.flat), False
            found = await attempt(session, photo, notes, critic, best, step, tried, f"edit {number}")
        except BudgetExhausted:
            continue  # too dear by now
        if not found:
            continue
        child, answer = found
        logger.info("{} | edit {}: {:.2f} after {:.2f}", session.label, number, child.rating.quick, best.rating.quick)
        if not await aside(critic.ahead, child.rating, best.rating):
            tried = [*tried, "- " + " ".join(answer.split("\n@@", 1)[0].split())[:500]]
            continue
        best, tried, fresh = child, [], True
        if rough:  # a draft is often too rough to tell how far it should lean, so it is measured again; the networks keep the better one of the two
            anew, rough = await rated(critic, await settled(session, photo, notes, best)), False
            if anew.source == best.source or not await aside(critic.ahead, best.rating, anew.rating):
                best = anew
            best = await steadied(session, critic, best)
    return best


async def in_rounds(session: Session, photo: Photo, notes: Notes, critic: Critic, best: Model, rounds: Sequence[Sequence[dict[str, Any]]], told: Told, name: str) -> Model:
    """Rounds of separate changes, each starting from the best model so far, and each told what became of the earlier ones."""
    fresh = True
    for number, steps in enumerate(rounds, 1):
        if views_left(session, critic, best) - LATER < LEAST_VIEWS:
            break
        try:
            if fresh and not all(step.get("fit") for step in steps):
                best, fresh = await seen(session, photo, best, notes.flat), False
            proposals = await proposed(session, photo, notes, critic, best, steps, told, f"{name} {number}")
        except BudgetExhausted:
            continue  # too dear by now; a cheaper round further down the plan may still fit
        model, *lists = await improved(session, critic, best, proposals)
        vain, told.helped, told.left = ([f"- {c.name}" for c in found if c.name] for found in lists)
        told.vain = [*told.vain, *vain][-TRIED:]
        if model:
            best, fresh = model, True
    return best


async def refine(session: Session, photo: Photo, notes: Notes, critic: Critic, best: Model) -> Model:
    """What follows the draft: an inspection, big edits, a round of separate changes by strong models, a look at the running time, rounds in which a cheap
    model fits the main measures, another inspection, and a last search for the lean."""
    told = Told()
    best = await inspected(session, photo, critic, best)
    best = await strengthened(session, photo, notes, critic, best)
    best = await in_rounds(session, photo, notes, critic, best, PLAN["rounds"], told, "changes")
    best = await lightened(session, critic, best)
    best = await in_rounds(session, photo, notes, critic, best, PLAN["fits"], told, "fit")
    best = await inspected(session, photo, critic, best)
    return await steadied(session, critic, best)


async def generate(image: bytes, seed: int, witness: Any) -> str | None:
    session = Session(witness, hashlib.sha256(image).hexdigest()[:8])
    photo = Photo(image)
    critic = await aside(Critic, photo.image, photo.cutout)
    best: Model | None = None
    try:
        notes = await read_photo(session, photo)
        best = await first_model(session, photo, notes, critic)
        best = await refine(session, photo, notes, critic, best)
    except BudgetExhausted as error:
        logger.info("{} | budget used up at {}", session.label, error)
    b = session.budget
    logger.info("{} | done: {} calls, {} renders, {:.0f}k credits", session.label, b.calls, b.renders, b.credits / 1000)
    return best.source if best else None
