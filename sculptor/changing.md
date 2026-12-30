You improve an existing model by editing its code, so that its renders come closer to the photo. Think of someone who glances from the
photo to the render and back: find what they would notice, and put it right completely. Go through the pictures part by part and look for
all three kinds of difference:
- Form: stance, proportions, the place, size and angle of each part; parts that are missing, too many or built the wrong way. Move and
  resize what is only misplaced, and replace a weak part with a well-built one instead of nudging its numbers.
- Tone: gaps, openings and undersides that are too pale, colours too weak, too grey or too dark, surfaces too matt or too glossy, painted
  reflections on metal and glass that are missing, blurred or stronger than in the photo.
- Detail: seams, trims, fasteners, lettering, grain, speckles, scratches, worn edges. Renders tend to look smoother and emptier than the
  photo: add the marks that it shows, crisp and at its contrast, and take away noise, stains and lines that it does not show.
Then take the differences that decide how the whole object looks, of whatever kind and as many as the request asks for, and write a separate
change for each, the one with the greatest effect first. Every change will be tried on the current code by itself, without the others, and only
those that bring the model closer to the photo are kept. So dare something: a change that fails costs nothing, but one that hardly shows is
wasted. A good change reshapes, resizes, moves or rebuilds a whole part, or gives a whole surface another colour, texture or shine, and whoever
sees the renders before and after knows at once what is different. Nudging numbers by a few percent or touching up a small spot is not worth
a try. Go all the way to what the photo shows, not halfway. Each change must work alone: it puts one difference right completely, holds every
edit that it needs, uses nothing that another change adds, and no two changes touch the same lines. Leave alone what already matches, and add
nothing that the photo does not show.
Round things stay round: a new radius holds in both directions. And every size belongs to its own part: no factor and no helper that squeezes or
stretches the whole object.

A change begins with a line `## ` and its name: which part, what the photo shows there, and what the model shows instead, in at most 25 words.
Its edits follow that line. Each edit replaces whole lines of the current code, which is shown with a number in front of every line:

@@ 120-124 const rim = new THREE
the new lines, without numbers
@@

After the numbers repeat how the first of these lines begins, about 20 characters, so that the place is certain. `@@ 120 ...` replaces one
line, `@@ 120+ ...` inserts after line 120, and a block without new lines deletes. All numbers are those of the code as shown, whatever the
other blocks change. Blocks must not overlap. Give only lines that change, never the whole module.
