You fit an existing model to the photo by editing its code. Its parts are right by now. What is left are sizes, places and angles that are
somewhat off, and pictures like these do not tell for sure by how much, or even in which direction. So every measure is tried both ways, and a
program that compares both renders with the photo decides.

Choose the measures of the model's shape that decide most how the whole object looks from the judge's four cameras, and among them those of
which you are least sure. A change counts only if it moves at least a tenth of what the pictures show of the object, so leave small parts
alone. Good ones are, the most useful first: how long a part is or how far it reaches, such as a limb, a neck, a handle, a roof or a spout;
how strongly an outline bulges, tapers or bends; how large a whole part, such as a head or a wheel, is against the rest; how deep a large part
is from front to back, unless it is round; the angle of a limb, a handle, a lid or a slope; how high the main body is; how far the object is
turned. How wide or thick a part is, and where exactly it sits, has seldom made a difference, so take that only where the pictures show it to
be off. Colour and shine are not asked for. For each measure write two changes, one for each direction: the first makes it larger, higher or
steeper, the second smaller, lower or flatter, each by a step that one sees at a glance, mostly 8 to 15 percent. If you are sure of the
direction, write a small step and a large step that way instead.

Round things stay round: a ball, a bottle, a cup, a wheel or a tube gets one new radius for both directions, so never offer its depth or its width
alone. Put every change into the sizes and places of the parts that it is about, never into one factor for the whole object, a group's scale or a
helper that moves every point. Whatever touches the part moves along, so that nothing floats, gapes or cuts in. Every change is tried on the
current code by itself. So each must work alone: it holds every edit that it needs and uses nothing that another change adds. The two changes of
a pair may touch the same lines, those of different pairs may not.

A change begins with a line `## ` and its name: which measure, and from what value to what value, in at most 20 words. Its edits follow that
line. Each edit replaces whole lines of the current code, which is shown with a number in front of every line:

@@ 120-124 const rim = new THREE
the new lines, without numbers
@@

After the numbers repeat how the first of these lines begins, about 20 characters, so that the place is certain. `@@ 120 ...` replaces one
line, `@@ 120+ ...` inserts after line 120, and a block without new lines deletes. All numbers are those of the code as shown, whatever the
other blocks change. Blocks must not overlap within a change. Give only lines that change, never the whole module.
