"""Turn a model's answer into a module the validator accepts, and apply its edits."""
from __future__ import annotations

import difflib
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).parent
WRAPPER = "\n".join(line for line in (HERE / "wrapper.js").read_text().splitlines() if not line.startswith("//"))
MAX_MODEL_BYTES = 400_000

# The validator refuses these names even for local variables. A car's `window` is the usual accident.
RESERVED = ("window", "document", "process", "module", "global", "self", "navigator", "performance", "crypto", "Worker", "Proxy", "Reflect", "Function", "require")


class BadAnswer(Exception):
    """The answer holds no usable module or edit. Recorded, so it repeats at replay."""


def extract(answer: str) -> str:
    """The module inside an answer, fenced or bare."""
    blocks = re.findall(r"```(?:[a-zA-Z]*)[ \t]*\n(.*?)\n[ \t]*```", answer, re.S)
    candidates = [b for b in blocks if "generate" in b] or ([answer] if "generate" in answer else [])
    if not candidates:
        raise BadAnswer("The answer contains no generate function")
    source = max(candidates, key=len).strip()
    if source.startswith("```"):  # opening fence without a closing one
        source = source.split("\n", 1)[-1]
    return tidy(source) + "\n"


def tidy(source: str) -> str:
    source = source.replace("\r\n", "\n").replace("\u2028", " ").replace("\u2029", " ").strip()
    # Models now and then write an invisible character into a number, or a number with another script's digits.
    source = re.sub("[\u200b-\u200d\u2060\ufeff]", "", source)
    source = re.sub(r"[^\x00-\x7f]", lambda m: str(unicodedata.decimal(m[0], m[0])), source)
    code = mask(source)
    for name in RESERVED:
        # Rename plain identifiers only: not properties (.window), not object keys (window:), not strings or comments.
        for match in reversed(list(re.finditer(rf"(?<![\w$.]){name}(?![\w$])(?!\s*:(?!:))", code))):
            source = source[: match.start()] + name + "Part" + source[match.end() :]
            code = mask(source)
    return powers(source)


# `-x ** 2` is a syntax error in JavaScript, and models write it often. It means -(x ** 2).
POWER = re.compile(
    r"(?P<before>(?:^|[=(,\[{?:;+\-*/%&|!~<>]|\breturn\b|=>)\s*)-\s*"
    r"(?P<base>(?:[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*|\[[^\[\]]*\]|\([^()]*(?:\([^()]*\)[^()]*)*\))*|\([^()]*(?:\([^()]*\)[^()]*)*\)|\d*\.?\d+))"
    r"\s*\*\*\s*(?P<power>[A-Za-z_$][\w$.]*|\d*\.?\d+|\([^()]*(?:\([^()]*\)[^()]*)*\))",
    re.M,
)


def powers(source: str) -> str:
    """Bracket every negated power, working on the code only, never inside strings or comments."""
    for match in reversed(list(POWER.finditer(mask(source)))):
        start, end = match.start("base"), match.end("power")
        source = f"{source[:start]}({source[start:end]}){source[end:]}"
    return source


def mask(source: str) -> str:
    """The source with comments and string contents blanked out, at unchanged positions."""
    pattern = re.compile(r"//[^\n]*|/\*.*?\*/|'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\"|`(?:\\.|[^`\\])*`", re.S)
    return pattern.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), source)


AGAIN = "if (!generate.again) { generate.again = true; generate(THREE); }"
ENTRY = re.compile(r"export\s+default\s+(?:function\s*[\w$]*\s*\(\s*THREE\s*\)|(?P<arrow>\(?\s*THREE\s*\)?\s*=>)|(?P<name>[\w$]+)\s*;?)")


def assemble(model: str, lean: int = 0, twice: bool = False) -> str:
    """The complete module: the wrapper with the generated model inside it, leaned towards the front by `lean` degrees. For one preview it does all of
    its work `twice`, which shows whether it is fast enough; what the first time gives is returned."""
    code = mask(model)
    entries = list(ENTRY.finditer(code))
    if len(entries) != 1 or len(re.findall(r"\bexport\b", code)) != 1:
        raise BadAnswer("Write exactly one export: `export default function generate(THREE) { ... }`")
    if re.search(r"\bbuildModel\b", code):
        raise BadAnswer("The name buildModel is taken; rename yours")
    entry = entries[0]
    if entry["name"]:  # `function generate(THREE) {...}  export default generate;`
        body = model[: entry.start()] + model[entry.end() :]
        found = re.search(rf"(?:function\s+{re.escape(entry['name'])}\s*\(\s*THREE\s*\))", mask(body))
        if not found:
            raise BadAnswer("Write the entry point as `export default function generate(THREE) { ... }`")
        body = body[: found.start()] + "function buildModel(THREE)" + body[found.end() :]
    elif entry["arrow"]:
        body = model[: entry.start()] + "const buildModel = (THREE) =>" + model[entry.end() :]
    else:
        body = model[: entry.start()] + "function buildModel(THREE)" + model[entry.end() :]
    if len(body.encode()) > MAX_MODEL_BYTES:
        raise BadAnswer("The module is too long")
    wrapper = WRAPPER.replace("__AGAIN__", AGAIN) if twice else WRAPPER.replace("  __AGAIN__\n", "")
    return wrapper.replace("__LEAN__", str(lean)).replace("__MODEL__", body)


def quoted(report: str, source: str) -> str:
    """The validator counts lines in the complete module, which the models never see: quote the line it means instead."""
    lines = source.split("\n")

    def line(match: re.Match[str]) -> str:
        number, column = int(match[1] or match[2]), int(match[3] or 0)
        text = lines[number - 1] if 1 <= number <= len(lines) else ""
        if not text.strip():
            return match[0]
        if match[1]:
            return f"in the line `{text.strip()[:300]}`"
        return f"where the arrow is in this line: `{text[max(0, column - 150) : column].lstrip()} --> {text[column : column + 100].rstrip()}`"

    return re.sub(r"at line (\d+)|\((\d+):(\d+)\)", line, report)


def numbered(source: str) -> str:
    """The code as the models see it when they are to answer with edits by line number."""
    return "\n".join(f"{i}| {line}" for i, line in enumerate(source.rstrip("\n").split("\n"), 1))


Edit = tuple[int, int, list[str]]  # the lines from the first number up to the second one are replaced by the text
EDIT = re.compile(r"^@@[ \t]*(\d+)(?:-(\d+)(?=[ \t|]|$)|(\+)(?=[ \t|]|$))?[ \t]*\|?[ \t]*(.*)$")  # the repeated line may itself begin with a sign and a number
SHIFT = 12  # how many lines beside the given number the repeated text may stand
LEAST_QUOTE, LIKE = 6, 60  # so long is a text that shows its line from the inside; so alike, in percent, are an old line and the new one that replaces it


def has_edits(answer: str) -> bool:
    return any(EDIT.match(row.strip()) for row in answer.split("\n"))


HEADING = re.compile(r"^#{2,4}\s+(?:change\s*)?(?:\d+\s*[.:)]\s*)?(\S.*)$", re.I)  # no line of code begins like this


def changes(answer: str) -> list[tuple[str, str]]:
    """The separate changes of an answer, each with its name and its edit blocks. Blocks without a heading are one change."""
    found, name, rows = list[tuple[str, str]](), "", list[str]()
    for row in [*answer.replace("\r\n", "\n").split("\n"), "## end"]:
        heading = HEADING.match(row.strip())
        if not heading:
            rows.append(row)
            continue
        if has_edits(text := "\n".join(rows)):
            found.append((name, text))
        name, rows = " ".join(heading[1].split())[:200], []
    return found


def finished(answer: str) -> str:
    """The part of a cut-off answer up to its last finished edit; nothing if none was finished."""
    rows = answer.replace("\r\n", "\n").split("\n")
    ends = [i for i, row in enumerate(rows) if row.strip() == "@@" or EDIT.match(row.strip())]
    done = "\n".join(rows[: ends[-1]]) if ends else ""
    return done if has_edits(done) else ""


def apply_edits(source: str, answer: str) -> tuple[str, list[str]]:
    """Apply every `@@ first-last start of the first line` ... `@@` block; all numbers are those of `source`.
    Returns the new source and the headers of the blocks that found no place."""
    lines = source.rstrip("\n").split("\n")
    edits, missed = blocks(lines, answer)
    if not edits and not missed:
        raise BadAnswer("The answer contains no edit block")
    kept: list[Edit] = []
    for edit in sorted(edits, key=lambda e: e[:2]):
        if kept and edit[0] < kept[-1][1]:
            missed.append(f"@@ {edit[0] + 1}-{edit[1]} overlaps another block")
        else:
            kept.append(edit)
    if not kept:
        raise BadAnswer("No edit block fits the source")
    code = joined(lines, kept)
    if broken(code):
        kept, dropped = mended(lines, kept)
        code, missed = joined(lines, kept), missed + dropped
    return code, missed


def blocks(lines: list[str], answer: str) -> tuple[list[Edit], list[str]]:
    """The edit blocks of an answer that find their place, and the headers of those that do not."""
    edits, missed = list[Edit](), list[str]()
    rows = answer.replace("\r\n", "\n").split("\n")
    at = 0
    while at < len(rows):
        found = EDIT.match(rows[at].strip())
        at += 1
        if not found:
            continue
        first = at
        while at < len(rows) and rows[at].strip() != "@@" and not EDIT.match(rows[at].strip()) and not HEADING.match(rows[at].strip()):
            at += 1
        text = undiffed(unfenced(rows[first:at]), lines)
        at += at < len(rows) and rows[at].strip() == "@@"
        first, last = int(found[1]), int(found[2] or found[1])
        if last < first and len(found[2]) < len(found[1]):  # `308-13` is short for 308-313
            last = int(found[1][: -len(found[2])] + found[2])
        place = placed(lines, first, last, found[4])
        if not found[3] and 1 <= first <= last <= len(lines) and (place is None or place[0] != first):
            place, text = numbers_right(lines, first, last, found[4], text, place)
        if place is None:
            missed.append(found[0][:300])
        else:
            begin, end = place
            edits.append((end, end, text) if found[3] else (begin - 1, end, text))
    return edits, missed


def undiffed(text: list[str], lines: list[str]) -> list[str]:
    """The new lines of a block. Now and then a model writes them like a diff: the old lines with a minus in front, the new ones with a plus. JavaScript
    would read both as signs and run both."""
    known = {line.strip() for line in lines} - {""}
    old = {i for i, row in enumerate(text) if row.startswith("-") and row[1:].strip() in known}
    if not old and not (any(text) and all(row.startswith("+  ") for row in text if row.strip())):
        return text
    return [row[1:] if row.startswith("+") else row for i, row in enumerate(text) if i not in old]


def numbers_right(lines: list[str], first: int, last: int, start: str, text: list[str], place: tuple[int, int] | None) -> tuple[tuple[int, int] | None, list[str]]:
    """The place and the new lines of a block whose repeated text does not begin the line with the given number. Often the numbers are right all the same: the
    text comes from the middle of that line, and then the new lines lack its beginning too, or it is the new line instead of the old one, or the one above."""
    old, start, row = lines[first - 1], start.strip().strip("`").rstrip(".\u2026").strip(), next((i for i, t in enumerate(text) if t.strip()), None)
    if row is None:
        return place, text
    before = old[: old.find(start)] if len(start) >= LEAST_QUOTE and start in old else ""
    if before.strip():
        whole = text[row].strip().startswith(before.strip())
        return (first, last), text if whole else [*text[:row], before + text[row].lstrip(), *text[row + 1 :]]
    here, there = alike(text[row], old), alike(text[row], lines[place[0] - 1]) if place else 0
    return ((first, last) if here >= LIKE and here > there else place), text


def joined(lines: list[str], edits: list[Edit]) -> str:
    lines = list(lines)
    for begin, end, text in reversed(edits):
        lines[begin:end] = text
    return tidy("\n".join(lines)) + "\n"


PAIRS = {"(": ")", "[": "]", "{": "}"}
DECLARATION = re.compile(r"(?:^|(?<=[;{}\n]))[ \t]*(?:export[ \t]+default[ \t]+)?(?P<kind>const|let|function|class)[ \t]+(?P<name>[A-Za-z_$][\w$]*)")
TOKEN = re.compile(r"[()\[\]{}]|(?<![\w$.])[A-Za-z_$][\w$]*")


def broken(source: str) -> bool:
    """Whether the code surely cannot be read: its brackets do not match, or a name is declared twice in one block."""
    code = mask(source)
    declared = {m.start("name"): m["kind"] for m in DECLARATION.finditer(code)}
    waiting: list[str] = []
    blocks: list[dict[str, str]] = [{}]
    for token in TOKEN.finditer(code):
        text = token[0]
        if text in PAIRS:
            waiting.append(PAIRS[text])
            blocks += [{}] * (text == "{")
        elif text in PAIRS.values():
            if not waiting or waiting.pop() != text:
                return True
            if text == "}":
                blocks.pop()
        elif kind := declared.get(token.start()):
            if blocks[-1].get(text, "function") != "function" or (text in blocks[-1] and kind != "function"):
                return True
            blocks[-1] = {**blocks[-1], text: kind}
    return bool(waiting)


REACH = 10  # how many lines the end of a block may be wrong


def mended(lines: list[str], edits: list[Edit]) -> tuple[list[Edit], list[str]]:
    """Models often miscount where the lines that they replace end, mostly inside a statement of several lines. The end of a block that by itself makes the code
    unreadable is moved to where it fits.
    If that does not help, the blocks that cannot be right are left out, so that they do not spoil the others; but if those are most, all stay, and the
    repair model gets the validator's report."""
    after = [begin for begin, _, _ in edits[1:]] + [len(lines)]
    moved = [
        (begin, matching_end(lines, begin, end, text, limit) if end > begin and broken(joined(lines, [(begin, end, text)])) else end, text)
        for (begin, end, text), limit in zip(edits, after)
    ]
    if not broken(joined(lines, moved)):
        return moved, []
    good: list[Edit] = []
    dropped = []
    for edit in moved:
        if broken(joined(lines, [*good, edit])):
            dropped.append(f"@@ {edit[0] + 1}-{edit[1]} does not fit its place")
        else:
            good.append(edit)
    return (good, dropped) if len(good) >= max(1, len(dropped)) else (edits, [])


def matching_end(lines: list[str], begin: int, end: int, text: list[str], limit: int) -> int:
    """The nearest end at which the brackets of the old and of the new lines agree, no name that the new lines declare is declared again right after them, and
    the last line resembles the last new one."""
    rows = [row for row in text if row.strip()]
    if not rows:
        return end
    wanted, names = depths(rows), declares(rows)
    ends = [n for n in range(max(begin + 1, end - REACH), min(limit, end + REACH) + 1) if depths(lines[begin:n]) == wanted and not names & declares(lines[n : n + REACH])]
    if not ends or end in ends:
        return end
    likeness, best = max((alike(rows[-1], lines[n - 1]) - 2 * abs(n - end), -n) for n in ends)
    return -best if likeness >= 40 else end


def depths(rows: list[str]) -> list[tuple[int, int]]:
    """For each kind of bracket: how many more are opened than closed, and how far that falls below the start on the way."""
    code, found = mask("\n".join(rows)), []
    for opening, closing in PAIRS.items():
        depth = lowest = 0
        for sign in re.findall(rf"[\{opening}\{closing}]", code):
            depth += 1 if sign == opening else -1
            lowest = min(lowest, depth)
        found.append((depth, lowest))
    return found


def declares(rows: list[str]) -> set[str]:
    return {m["name"] for m in DECLARATION.finditer("\n".join(rows))}


def alike(one: str, other: str) -> int:
    """0..100"""
    return round(100 * difflib.SequenceMatcher(None, one.strip(), other.strip(), autojunk=False).ratio())


def unfenced(text: list[str]) -> list[str]:
    """Without a code fence around the lines and without line numbers copied into them."""
    text = [t for i, t in enumerate(text) if not (i in (0, len(text) - 1) and t.strip().startswith("```"))]
    return [re.sub(r"^\d+\| ?", "", t) for t in text] if text and all(re.match(r"\d+\|", t) for t in text if t.strip()) else text


def placed(lines: list[str], first: int, last: int, start: str) -> tuple[int, int] | None:
    """The lines an edit means. The repeated start of the first line shows whether the number is right, and corrects it if not."""
    start = re.sub(r"^`?\d+\| ?", "", start.strip()).strip().rstrip("\u2026")
    forms = tuple(f for f in {start, start.rstrip("."), start.strip("`").rstrip(".\u2026")} if f)  # cut off with dots, or in quotes
    fits = [n for n in range(1, len(lines) + 1) if lines[n - 1].strip().startswith(forms)] if start else [first]
    near = sorted((abs(n - first), n) for n in fits if abs(n - first) <= SHIFT)
    if not near or (len(near) > 1 and near[0][0] == near[1][0] != 0):
        return None
    shift = near[0][1] - first
    return (first + shift, last + shift) if 1 <= first + shift <= last + shift <= len(lines) else None
