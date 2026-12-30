"""Credit and call accounting for one prompt, using the round's published table (pricing.json).

The witness Pod does not stop a prompt that spends too much; replay rejects it afterwards and
one rejected prompt fails the submission. So every call is checked here before it is sent, at
the most it could cost. Amounts depend only on recorded usage, so replay takes the same path.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

TABLE = json.loads(Path(__file__).with_name("pricing.json").read_text(), parse_float=Fraction, parse_int=int)
CREDITS: int = int(TABLE["credits_per_prompt"])
CALLS: int = TABLE["calls_per_prompt"]
LONG_INPUT: int = TABLE["long_context_above_input_tokens"]

KEEP_CREDITS = CREDITS // 50  # never planned for: covers an input estimate that turns out too low
KEEP_CALLS = 2
MAX_RENDERS = 74  # the Pod stores 10,000 previews per round and renders one at a time


class BudgetExhausted(Exception):
    """The next step does not fit. The caller stops and keeps the best model so far."""


def cost(model: str, input_tokens: int, output_tokens: int) -> int:
    rate, long = TABLE["models"][model], "long_" if input_tokens > LONG_INPUT else ""
    total = Fraction(rate[f"{long}input_credits_per_token"]) * input_tokens
    total += Fraction(rate[f"{long}output_credits_per_token"]) * output_tokens
    return -(-total.numerator // total.denominator)


def image_tokens(width: int, height: int) -> int:
    """OpenAI's published rule: 1.2 tokens per 32 px patch, at most 2,500 patches at high detail."""
    patches = min(2500, -(-width // 32) * -(-height // 32))
    return -(-patches * 12 // 10) + 16


def text_tokens(text: str) -> int:
    """Deliberately a little high: over 2,100 real calls the true number was 1 to 12 % lower. Code full of numbers has only 2.3 characters
    per token, prose more than 4, so words, digits, signs and blanks are counted one by one."""
    words, numbers, blanks = (len(re.findall(kind, text)) for kind in (r"[A-Za-z]+", r"[0-9]{1,3}", r"\s+"))
    signs = len(re.sub(r"[A-Za-z0-9\s]+", "", text).encode("utf-8", "replace"))
    return (75 * words + 140 * numbers + 60 * signs + 60 * blanks) // 100 + 8


@dataclass
class Budget:
    credits: int = 0
    reserved: int = 0  # for calls that are under way
    calls: int = 0
    renders: int = 0
    log: list[dict[str, object]] = field(default_factory=list)

    def left(self) -> int:
        return CREDITS - KEEP_CREDITS - self.credits - self.reserved

    def calls_left(self) -> int:
        return CALLS - KEEP_CALLS - self.calls

    def renders_left(self) -> int:
        return MAX_RENDERS - self.renders

    def fits(self, credits: int) -> bool:
        return credits <= self.left() and self.calls_left() > 0

    def output_room(self, model: str, input_tokens: int, wanted: int, spare: int = 0) -> int:
        """The largest output cap that still fits, up to `wanted`, after keeping `spare` credits."""
        rate, long = TABLE["models"][model], "long_" if input_tokens > LONG_INPUT else ""
        free = Fraction(self.left() - spare) - Fraction(rate[f"{long}input_credits_per_token"]) * input_tokens
        return max(0, min(wanted, int(free / Fraction(rate[f"{long}output_credits_per_token"]))))

    def charge(self, name: str, model: str, estimated_input: int, usage: object) -> int:
        """Record a finished call. Unknown usage is unacceptable at replay, so it is fatal here too."""
        used_in, used_out = getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None)
        if type(used_in) is not int or type(used_out) is not int:
            raise RuntimeError(f"Call {name} finished without token usage")
        spent = cost(model, used_in, used_out)
        self.credits += spent
        self.log.append({"call": name, "model": model, "in": used_in, "in_estimate": estimated_input, "out": used_out, "credits": spent})
        return spent
