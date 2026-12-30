"""Model calls and previews with replay-safe failure handling.

Rule: a step may only be skipped for reasons that are recorded and therefore repeat at replay
(an answer that is incomplete or unusable; a rejected render). Anything that
depends on the network raises out of generate(), and the runner tries the prompt again later.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
import openai
from loguru import logger
from renderer_client import RenderOptions, RenderRejected, RenderUnavailable

from . import budget as money

T = TypeVar("T")
RETRY_WAITS = (5, 15, 30, 60, 120, 240, 240, 240)  # a ChatGPT login refuses calls for a while when too many are open
LOGIN_WAIT = 60
RENDER_WAITS = (7, 20, 50)  # after a failure of the renderer
REFUSED_WAITS = (1, 2, 4)  # after a refused connection. At replay every preview without a record ends like this, so long waits would only use up its half hour
RENDER_FAILURES = 3  # so often the renderer may fail on one preview or run out of time; every third heavy one works the next time
PATIENCE = 24  # failed tries over a whole prompt; afterwards one failure ends a preview. Replay allows 64 tries of previews without a record for each prompt, which is then enough for 40 of them
OUTAGE_WAIT, OUTAGE = 60, 900  # seconds: how often a Pod in trouble is asked again, and after how long the prompt is left for later
PREVIEWS_AT_ONCE = asyncio.Semaphore(6)  # over all prompts: a Pod renders one at a time and drops requests that wait 210 s
TOO_HEAVY = (
    "The code passed the checks, but the renderer gave no picture. Most often the scene is too heavy for its limit of 30 seconds: make it much lighter, with fewer vertices, "
    "instances and transparent or transmissive surfaces. If it is light already, some call only fails in the renderer: keep to plain geometry, materials and DataTextures."
)
MOST_BYTES = 8_200_000  # the witness client refuses requests above 8 MiB
OVERHEAD_TOKENS = 200  # message framing and format schemas


class StepFailed(Exception):
    """A recorded, repeatable failure: skip this step and keep the current model."""


class NoWord(Exception):
    """A call ended in an error that says nothing about its result. Nothing catches this on the way out of generate(), so the runner tries the prompt again."""


class CutOff(StepFailed):
    """The answer ran into its output limit; `text` is what was written until then."""

    def __init__(self, what: str, text: str) -> None:
        super().__init__(what)
        self.text = text


class ModuleRejected(Exception):
    """The renderer refused the module; `detail` is what the model needs to repair it."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


@dataclass(frozen=True)
class Picture:
    data: bytes
    width: int
    height: int
    kind: str = "jpeg"

    @property
    def item(self) -> dict[str, str]:
        url = f"data:image/{self.kind};base64,{base64.b64encode(self.data).decode('ascii')}"
        return {"type": "input_image", "image_url": url, "detail": "high"}


Part = str | Picture


@dataclass(frozen=True)
class Order:
    """A call that is ready to be sent. Its number, its output limit and the credits set aside for it are fixed, so calls that run side by
    side take the same path at replay, whatever the order in which their answers arrive."""

    name: str
    model: str
    request: dict[str, Any]
    estimate: int  # tokens of the input
    most: int  # credits


def content(parts: Sequence[Part]) -> list[dict[str, str]]:
    return [{"type": "input_text", "text": p.encode("utf-8", "replace").decode()} if isinstance(p, str) else p.item for p in parts]


def input_estimate(instructions: str, parts: Sequence[Part], schema: dict[str, Any] | None = None) -> int:
    tokens = money.text_tokens(instructions) + OVERHEAD_TOKENS + (money.text_tokens(json.dumps(schema)) if schema else 0)
    return tokens + sum(money.text_tokens(p) if isinstance(p, str) else money.image_tokens(p.width, p.height) for p in parts)


async def _patiently(send: Callable[[], Awaitable[T]], what: str) -> T:
    """Repeat the identical request; the Pod returns the recorded answer if there already is one."""
    waits = iter((*RETRY_WAITS, None))
    while True:
        try:
            return await send()
        except openai.AuthenticationError:  # the login was ended: the client reads its file before every request, so a new one is found
            logger.error("{} | the login is refused: sign in again | next try in {} s", what, LOGIN_WAIT)
            await asyncio.sleep(LOGIN_WAIT)
        except openai.APIError as error:  # includes a refused request and a stream that ended in an error event: neither is an answer
            wait = next(waits)
            if wait is None or isinstance(error, openai.PermissionDeniedError | openai.NotFoundError):
                raise  # out of generate(), so that the runner tries the prompt again later: without the answer there is no way that replay could repeat
            logger.warning("{} | {} | retry in {} s", what, type(error).__name__, wait)
            await asyncio.sleep(wait)
        except (ValueError, KeyError, TypeError) as error:  # the steps would take such an error for an answer that cannot be read
            raise NoWord(f"{what}: {error!r}") from error


class Session:
    """One prompt's calls. Request ids are fixed by position in the plan, never by finishing order."""

    def __init__(self, witness: Any, label: str) -> None:
        self.witness, self.label = witness, label
        self.budget = money.Budget()
        self._next = 0
        self._under_way = 0
        self._given_up = set[tuple[str, RenderOptions]]()
        self._tries = 0  # previews that failed, each try counted
        self._asking = dict[tuple[str, RenderOptions], asyncio.Lock]()

    def order(
        self,
        name: str,
        *,
        model: str,
        effort: str,
        instructions: str,
        parts: Sequence[Part],
        output: int,
        least: int = 0,
        spare: int = 0,
        schema: dict[str, Any] | None = None,
    ) -> Order:
        """Set a call aside. `output` is trimmed to the credits left, but not below `least`."""
        if self._under_way:
            raise RuntimeError("What an unfinished call will cost must not decide about the next one")
        estimate = input_estimate(instructions, parts, schema)
        cap = self.budget.output_room(model, estimate, output, spare)
        most = money.cost(model, estimate, cap)
        if cap < max(least, 16) or not self.budget.fits(most):
            raise money.BudgetExhausted(name)
        request: dict[str, Any] = {
            "request_id": self._next + 1,
            "model": model,
            "store": False,
            "service_tier": "default",
            "reasoning": {"effort": effort},
            "max_output_tokens": cap,
            "instructions": instructions,
            "input": [{"role": "user", "content": content(parts)}],
        }
        if schema is not None:
            request["text"] = {"format": {"type": "json_schema", "name": "answer", "strict": True, "schema": schema}}
        if len(json.dumps(request)) > MOST_BYTES:
            raise money.BudgetExhausted(f"{name}, too large")
        self._next += 1
        self.budget.calls += 1
        self.budget.reserved += most
        return Order(name, model, request, estimate, most)

    async def answer(self, order: Order) -> str:
        """Send it and return the answer's text."""
        what = f"{self.label} | {order.request['request_id']:02d} {order.name}"
        self._under_way += 1
        try:
            result = await _patiently(lambda: self.witness.responses.create(**order.request), what)
        finally:
            self._under_way -= 1
            self.budget.reserved -= order.most
        spent = self.budget.charge(order.name, order.model, order.estimate, result.usage)
        logger.info("{} | {} | {} in / {} out | {:.0f}k credits, {:.0f}k left", what, result.status, result.usage.input_tokens, result.usage.output_tokens, spent / 1000, self.budget.left() / 1000)
        if result.status == "incomplete" and result.output_text.strip():
            raise CutOff(f"{order.name}: cut off at {order.request['max_output_tokens']} tokens", result.output_text)
        if result.status != "completed":
            raise StepFailed(f"{order.name}: {result.status}")
        if not result.output_text.strip():
            raise StepFailed(f"{order.name}: empty answer")
        return result.output_text

    async def ask(self, name: str, **call: Any) -> str:
        return await self.answer(self.order(name, **call))

    async def render(self, source: str, options: RenderOptions) -> bytes:
        """Render a preview. Giving up has one outcome whatever the cause, so replay, which knows no causes, repeats it. A preview that was given up
        is not asked for again: if it worked the next time, it would be on record, and replay would have it from the start."""
        if self.budget.renders >= money.MAX_RENDERS:
            raise money.BudgetExhausted("render")
        self.budget.renders += 1  # per preview, not per attempt: replay never sees the failed attempts
        wanted = hashlib.sha256(source.encode()).hexdigest(), options
        async with self._asking.setdefault(wanted, asyncio.Lock()):  # two answers of a round can lead to the same code
            waits, refused, failed, trouble = iter(RENDER_WAITS), iter(REFUSED_WAITS), 0, 0.0
            while wanted not in self._given_up:
                async with PREVIEWS_AT_ONCE:
                    started = time.monotonic()
                    try:
                        return await self.witness.render(source, options)
                    except RenderRejected as error:
                        raise ModuleRejected(describe(error.details)) from error
                    except (ValueError, KeyError, TypeError) as error:
                        raise NoWord(f"{self.label} | preview: {error!r}") from error
                    except RenderUnavailable as error:
                        took, refusal = time.monotonic() - started, error
                        logger.warning("{} | preview failed after {:.0f} s: {}", self.label, took, str(error)[:200])
                cause = refusal.__cause__
                none = isinstance(cause, httpx.HTTPStatusError) and cause.response.status_code in (500, 504)  # the renderer failed or ran out of time: no picture
                wait = None
                if none or isinstance(cause, httpx.ConnectError) and not trouble:
                    failed += none
                    self._tries += 1
                    if failed < RENDER_FAILURES and self._tries <= PATIENCE:
                        wait = next(waits if none else refused, OUTAGE_WAIT if trouble else None)
                else:
                    # The Pod is in trouble, or its answer got lost and the picture may be on record: only the Pod's own word may end this. Replay
                    # assumes failed connections for a preview without a record, so it never gets here.
                    trouble = trouble or started
                    if time.monotonic() - trouble > OUTAGE:
                        raise refusal  # out of generate(), so that the runner tries the prompt again later
                    wait = next(waits, OUTAGE_WAIT)
                if wait is None:
                    self._given_up.add(wanted)
                else:
                    await asyncio.sleep(wait + took / 3)  # a slow failure means a busy renderer
        raise ModuleRejected(TOO_HEAVY)


def describe(details: dict[str, object]) -> str:
    failures = details.get("failures")
    if isinstance(failures, list) and failures:
        return "\n".join(f"{f.get('rule')}: {f.get('detail')}"[:600] for f in failures[:6] if isinstance(f, dict))
    return str(details.get("error"))[:1200]
