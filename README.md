# Sculptor

A miner for Bittensor subnet 17 (404-GEN), image to Three.js. It turns one photo into one Three.js module.

`main.py` exports `async generate(image, seed, witness)`, the entry point the validator replays.

## How a module is made

1. **Reading.** One short call reads any lettering on the object and says whether the object is mainly one flat face (a sign, a clock)
   or has no fixed way up (a rock).
2. **Draft.** One call of the strongest model writes the complete module from the photo. If the validator refuses it, up to two calls repair it,
   and if that fails as well, a draft by a cheaper model follows.
3. **Inspection.** Another call reads the finished code beside the photo and looks for four faults that the networks (see below) do not notice: a round thing
   that is built oval; the whole object or several of its parts squeezed together, or built on slanted axes; a material without light on a large part that does
   not glow, or a strong emission on anything that does not; and a loose surface that is no part of the object and only carries a shadow or light, on the ground
   around it, in front of it, or as a stack of see-through sheets inside glass.
   What it finds goes to a stronger model, which corrects it, or to the same one if only the last two faults were found or the credits left are too few. If credits are left, the result is
   inspected once more; a second correction is not looked at again. Two radii, or a factor and 1, that differ by less than 8% count as no fault. A correction stays even if the networks find it somewhat further from the photo; only one that goes badly wrong is not taken. The same
   inspection follows after the last change to the code (step 7).
4. **Two big edits.** The strongest model sees the photo beside renders from the judge's four front cameras, the model from behind, and the photo
   beside a render from the photo's own direction, enlarged region by region. It names the differences that count most and puts each of them right
   with edits by line number. Every version is rendered from the judge's four front cameras and rated against the photo by two small neural networks of
   our own (see below), and replaces the current one only if they find it closer to the photo.
5. **A round of separate changes.** Three models see the same pictures, and each answers with three to six changes that work alone. If the credits left are
   too few for all three, the strongest model comes first. Every change is made by itself, rendered and rated, until the
   previews run short, of which a prompt gets 74 for all steps, and fewer if its object fills much of the pictures (see below). Those that bring the model closer to the photo are made together. If that is no better than the best of them alone, the better half is tried, and then the best one stays alone; up to three
   of those left out are then tried beside it, one by one. Changes that the validator refused alone are tried once more, all together, beside the
   accepted ones: such a change may only lack what another one brings. This round leaves the later steps
   200,000 credits, or 110,000 if the strongest model could not be asked otherwise.
6. **Running time.** The validator stops a module that works for longer than five seconds. So the model is rendered once with all of its work done twice.
   If that is refused, a cheaper model makes it lighter, in up to two tries, and the lighter version stays if it passes the same test and looks about as
   close to the photo. Otherwise the model stays as it was: it has passed every ordinary preview. The small changes of the next step are not tested
   this way again.
7. **Two rounds of measures.** What is left are sizes and angles of which pictures do not tell for sure how far they are off, or even in which direction.
   A cheap model gets four calls side by side in each round: about the whole object, about lengths and heights, about the look from the two sides and,
   in the first round, about the places that the networks find furthest from the photo, in the second about the upper half. Each names two measures of
   the shape, such as the length of a limb or the angle of a roof, and writes two changes for each: larger and smaller. Every change is tried in the
   same way as in step 5. The second round is told which changes helped, which did not, and which helped but could not be made together with the
   others. Then the inspection of step 3 follows once more.
8. **Lean.** An object that the photo looks down on leans towards the front (see "What is in a module"). A draft is often too rough to tell how far, so
   the angle is measured again after the first edit, and the networks keep the old or the new lean, whichever is closer to the photo. Then and at the end
   the same model is also tried leaned 8 and then 4 degrees more and less, and the lean with which the networks find it closest to the photo stays.

The calls of steps 4 and 5 also get measurements: the proportions of the model's outline in each of the four views beside the photo's, and, from the
photo's direction, how dark and how finely contrasted both objects are and the places where they differ most in colour. And they get close-ups of
the five parts of the photo that the networks find worst matched in the four views; so does the call of step 7 that is asked about these places.
All this only tells the models where to look; no code of ours changes a colour or a shape because of it.

`sculptor/plan.json` holds the steps, models, efforts and output limits.

## The networks that choose

`sculptor/critic.py` rates the judge's four front views of a model against the photo with two small neural networks of our own; the mean of both counts. A network
reads photo and view separately; then every patch of the view looks for its counterpart in the photo and the other way round, and the rating follows from how much their
content, colours, fineness and places differ.

Both have the same build, apart from how finely they describe a patch (384 and 512 numbers), and about 93 million weights each. They started from DINOv2
ViT-B/14 with registers and were trained by us, before the round, to foresee the verdicts of the open judge model (GLM-4.6V-Flash). They learned from published models and verdicts of rounds 0 to 13 and from versions of our own models that we had judged
ourselves, never from this round's prompts. The second one was then trained further on ratings that a formula reads from the judge model's inner states,
most of them of small changes to a shape. No part of the judge model is in this repository. Two networks choose more safely than one: whoever makes many
choices in a row also adds up what it gets wrong itself, and the other one gets other things wrong.

The weights are committed in `sculptor/critic_weights/` and run in plain NumPy on the processor, a few seconds per version. A replay has half an hour, and
most of it goes into the ratings. So three things keep them short: a version that fills much of the pictures is shown to the second network alone; a separate change
that the second one finds clearly worse than the model as it was is not shown to the first one; and the ratings of one prompt together may take only so much
computing (`WORK` in `sculptor/pipeline.py`), after which the rounds of steps 5 and 7 stop. All three depend on the pictures alone, never on a clock.

The networks only choose between versions that the language models wrote and between a few leans of the same model, and point to places in the
pictures that the language models are shown. They never see or change code. Apart from the lean that they chose, nothing of them ends up in a module:
no shapes, no textures, no colours.

## What is in a module

Every module contains the code the model wrote for this photo, between two marker lines, and the same wrapper
(`sculptor/wrapper.js`) around it. `sculptor/js.py` puts right a few slips of spelling in that code which JavaScript or the validator would refuse: a variable
with a forbidden name such as `window` gets another one (`windowPart`), a negated power gets brackets (`-x ** 2` becomes `-(x ** 2)`), digits
of another script become ordinary ones, also in a text that the module draws, and invisible characters are left out. Nothing else about shapes, colours or lettering changes. After the model's code has run, the wrapper does the same to every model:

- It removes the notes (`userData`) that the code left on objects and materials, and shader hooks that are not functions: the renderer refuses both
  in some cases.
- It merges static meshes that share a material, and splits a mesh that has several materials.
- It leaves out single triangles with invalid coordinates; a model in which one point in 200 or more is invalid is refused. Invalid vertex colours get the mean
  of the valid ones, and a model with a mesh in which more than half of them are invalid is refused. A refused model goes back to the language model
  for correction. An instance with an invalid place is laid onto a valid one of the same mesh.
  If single points shoot out to more than 40 times the size of everything else, as a curve through two equal points can
  do, they would shrink the object to a speck. Then every triangle with a point more than five such sizes away from the rest is left out.
- Models over the size limits get instances for parts that are equal in everything, fewer vertices and smaller textures. For fewer vertices, points that lie close
  together and face the same way become one, so a texture may shift a little at a seam.
- See-through meshes stay separate, with their own place and their own render order (one that the code sets on a group is not passed on to its meshes), so that
  the renderer sorts them as the code intends. Only in a model
  with more than 200 draw calls, which the validator would refuse, those in the same material become one mesh.
- It makes the winding of each triangle agree with its normals and draws opaque materials from both sides, unless the code asks for the back side
  only, so that surfaces are lit correctly and leave no holes.
- A mesh with vertex colours in a plain white or very light material that would hide them gets a copy of that material that shows them.
- **It leans the object towards the front when the photo looks down on it.** The judge's cameras stand level with the object, so of a tray,
  a boat or a car that the photo shows from above they would mostly see the rim. The angle from which the photo looks down is measured by
  comparing the photo with renders; if there is no such render, the lean stays as it was, and a draft leans by the angle that its own
  first line names. An object up to 0.6 times as high as it is wide, or one without a fixed way up, leans by 15 to 38
  degrees, a higher one by 8 to 30. What the photo shows from less than 5 degrees above stays upright, and so does every flat face, every
  slim object (at least 1.6 times as high as wide) and whatever has no fixed way up and looks round from all four cameras, such as a ball. The rule is `leaned` in `sculptor/pipeline.py`. From there the networks search
  the lean that brings the judge's four front views closest to the photo, up to 12 degrees further at a time and between 4 and 38 degrees
  (`steadied` in the same file); what stands upright stays upright. The lean of a draft is measured again after the first big edit, and the networks choose between
  the old one and the new one. The angle stands in the module as `scene.rotation.x`.
- It centres the result and scales it by one factor for all three axes to fit the unit cube.

Apart from that lean, no code of ours turns or stretches the model. Colours and materials stay as the model chose them, except for the cases above: invalid
values, both sides of opaque surfaces, and vertex colours that a white or very light material would hide. The wrapper refuses a module in which a group that holds a
third or more of the object's points is scaled by amounts that differ by more than 1% between its axes, and the model then has to correct it. What such a check cannot see, namely
distortions that the code writes into single points, is what the inspection of step 3 looks for. None of our code looks at the prompt's name, at the judge's views or at earlier results while a module runs.

## Proportions

One photo hardly shows how deep an object is, so the depth is the model's own estimate. The prompts ask for a depth with which the object
looks as it does in the photo and, where the photo leaves it open, for the smallest one that a real thing of the kind can have: models tend
to overdo depth, and renders from a wide lens close by exaggerate it. The prompts ask for a first line that names the size with
which the model starts; most modules have one, but later edits change parts of the model and do not always bring that line up to date. Later
the depth of single large parts is fitted like every other measure: both a larger and a smaller one are rendered, and the networks choose.
Round things have to be round and square corners square; the prompts say so, and the inspection checks it. The turn of an object is chosen
so that its left and right end lie about equally far back, as long as that leaves it credible proportions. All this is in
`sculptor/guide.md`, `orientation.md` and `drafting.md`.

The prompts tell the model to keep objects level and to turn them the way the photo shows. There are two exceptions: a thing that is thin or mainly one
flat face is built upright with that face to the front (+Z), and a thing without a fixed way up, such as a stone, with the side that the photo shows to the front.

## Colours, light and shade

All shapes, textures and colours are written by the model for each photo; the photo's pixels are never copied into a module. The renderer has one
lamp at the camera, plain grey surroundings and no shadows, so the light and the shade that give the object in the photo its depth would be missing. The
prompts therefore let the model paint them into the colours of its surfaces, as hand-painted textures do, where the photo shows them and as strong
as there:

- gaps, seams and overlaps are dark, and one part may throw a soft shade on another, such as an eave on the wall below it;
- a thing that is lit from one side may have a lighter and a darker side and a shaded underside;
- satin, velvet and varnish may have their sheen, polished metal, chrome and glass their dark and light bands, and lacquer, glaze, paint and plastic
  the highlights and reflections that the renderer does not bring by itself.

All of this is fixed to the object and is the same from every side; no module reads a camera, a view or a lamp. It lies in the colours of the object's own
surfaces. Small things of this kind may also be thin pieces of their own right on the surface, such as the glint in an eye, a ripple on water or a streak on glass
or metal; in a solid ball or block of clear glass, where mirrored lamps seem to lie inside, they are drawn on a layer inside it, and the soft glow around a flame or a lit lamp may be a faint shell around it. The object gets no floor, no shadow on the ground around it and no
planes in front of it that only carry the light of a lamp.

The renderer's tone mapping dulls bright and vivid tones: white comes out as a light grey, a bright yellow as a dull one. The prompts therefore let the
model give such a surface, or a glint on glass or chrome, some emission in its own colour, if needed without tone mapping; it still answers to the light.
The prompts ask to keep it weak on whatever does not glow, and the inspection of step 3 looks for a strong one.

## Replay

- Every decision depends only on recorded answers, recorded renders and the photo. Request ids follow the order of the
  plan, not the order in which calls finish.
- Everything measured in pictures for the texts that go to the models uses whole-number arithmetic, so another processor gives the same text.
- Network trouble during a model call, or a request that the provider refuses, raises out of `generate()`, and the prompt is tried again later. A step
  is skipped only for reasons that are recorded: an unusable answer or a refused render. A preview that the renderer
  fails to draw three times, or for which no connection comes about in four tries, counts as refused and is not asked for again in that run; after 24
  failed tries in one prompt a single failure is enough. Since no render of it is recorded, replay takes the same path. While the Pod itself is in trouble, or if its answer got lost and the picture may be on record,
  it is asked once a minute; after 15 minutes the prompt is left for later. Of big edits and separate changes that were cut off at the output limit, the
  finished ones are used; a repair, a correction or a lighter version that was cut off is not used.
- The networks' ratings are computed in single precision. Where two of them, or two possible places for a close-up, are too close to be sure of the
  order on every processor, they are computed again in double precision before anything is decided.
- `sculptor/budget.py` checks each call before it is sent, at the most it could cost. At least 2% of the credits and two calls stay
  unused.

## Files

| File | Purpose |
| --- | --- |
| `main.py` | Entry point, and the command line for a live round |
| `sculptor/pipeline.py` | The steps above and what the models are shown |
| `sculptor/plan.json` | Which model does which step, with its limits |
| `sculptor/calls.py`, `budget.py`, `pricing.json` | Model calls, previews, retries, spending |
| `sculptor/images.py`, `camera.py` | Cutting out the photo's object, finding its viewing direction, comparison pictures |
| `sculptor/critic.py`, `critic_weights/` | The two networks that rate versions, and their weights |
| `sculptor/js.py`, `wrapper.js` | Assembling modules, applying changes |
| `sculptor/prompts.py`, `*.md` | Everything the models are told |

## Running a round

Use the validators' Python 3.13 image or an equal environment, and install `requirements.txt`. Copy `circuit.bin`,
`proving.bin` and `verifying.bin` from `witness-server/worker/witness_pod/verifier/params/` in
[404-gen-subnet](https://github.com/404-Repo/404-gen-subnet) to `proof-parameters/`. Then:

```sh
export WITNESS_PROVER_CONTEXTS=4 GOMAXPROCS=8 GOMEMLIMIT=2048MiB  # twice as fast as the SDK's defaults
export OPENBLAS_NUM_THREADS=1  # for the networks: the least processor time per rating
OPENAI_API_KEY=... python main.py --prompts prompts.txt --seed SEED --wallet-name NAME --wallet-hotkey HOTKEY --api
```

`prompts.txt` and the seed are published in the round's folder of the competition repository. Without `--api` the run uses
the machine's Codex login. A stopped run can be started again: finished prompts are skipped, and answers already recorded
are reused.

Third-party code and text are listed in `THIRD_PARTY_NOTICES.txt`.
