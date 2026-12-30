"""SN17 entry point: `generate` for the validator, and the live run for a round."""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from sculptor import pipeline

__all__ = ["generate"]


async def generate(image: bytes, seed: int, witness: Any) -> str | None:
    return await pipeline.generate(image, seed, witness)


async def main() -> None:
    from miner_runtime.batch import run  # only needed for live runs

    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompts", type=Path, help="The round's prompts.txt")
    inputs.add_argument("--image", action="append", help="Image file or URL named PROMPT_ID.png; repeatable")
    parser.add_argument("--seed", type=int, required=True, help="The round's published seed")
    parser.add_argument("--parallel-prompts", type=int, default=12)
    parser.add_argument("--parallel-calls", type=int, default=24)
    parser.add_argument("--parallel-preparations", type=int, default=4, help="Calls proving their credential at once; match WITNESS_PROVER_CONTEXTS")
    parser.add_argument("--parallel-ratings", type=int, default=3, help="Versions that the networks rate at once; each takes one processor core")
    parser.add_argument("--attempts", type=int, default=10, help="Passes over unfinished prompts")
    parser.add_argument("--wallet-name", default="miner")
    parser.add_argument("--wallet-hotkey", default="default")
    parser.add_argument("--wallet-path", default="~/.bittensor/wallets")
    parser.add_argument("--api", action="store_true", help="Bill OPENAI_API_KEY instead of a Codex login")
    args = parser.parse_args()
    pipeline.RATERS = ThreadPoolExecutor(args.parallel_ratings)
    sources = args.image or [line.strip() for line in args.prompts.read_text().splitlines() if line.strip()]
    await run(
        generate,
        {Path(source).stem: source for source in sources},
        args.seed,
        witness_config=Path(__file__).resolve().with_name("witness.json"),
        workers=args.parallel_prompts,
        parallel_calls=args.parallel_calls,
        parallel_preparations=args.parallel_preparations,
        attempts=args.attempts,
        wallet_name=args.wallet_name,
        wallet_hotkey=args.wallet_hotkey,
        wallet_path=args.wallet_path,
        api=args.api,
    )


if __name__ == "__main__":
    asyncio.run(main())
