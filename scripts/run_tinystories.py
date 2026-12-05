#!/usr/bin/env python3
"""Run the trained TinyStories model at runtime.

Encodes a text prompt with the gpt2 BPE tokenizer (tiktoken, the same
encoder prepare_tinystories.py used for the corpus) and drives
build/run_tinystories for KV-cache generation. With --random (or no prompt),
the C++ binary seeds itself from a random window of the training text.

Usage:
  python3 scripts/run_tinystories.py "Once upon a time"
  python3 scripts/run_tinystories.py --random
  python3 scripts/run_tinystories.py "A brave little robot" \
      --temperature 1.0 --max-tokens 500 --samples 3

Build the binary first if needed:
  cmake -S . -B build && cmake --build build -j"$(nproc)"
"""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "run_tinystories")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a story from the trained TinyStories checkpoint.",
        epilog="Without a prompt (or with --random), the binary seeds itself "
               "from a random window of data/train.bin.",
    )
    parser.add_argument("prompt", nargs="?", help="story prompt text (gpt2 BPE encoded)")
    parser.add_argument("--random", action="store_true",
                        help="seed from a random window of the training text")
    parser.add_argument("--ckpt", help="checkpoint path (default: checkpoints/best.bin)")
    parser.add_argument("--temperature", type=float, help="sampling temperature, <=0 greedy")
    parser.add_argument("--top-k", type=int, help="top-k filtering, 0 disables")
    parser.add_argument("--top-p", type=float, help="nucleus sampling, >=1 disables")
    parser.add_argument("--max-tokens", type=int, help="max new tokens per story")
    parser.add_argument("--samples", type=int, help="number of stories to generate")
    parser.add_argument("--seed", type=int, help="RNG seed (default: time-based)")
    args = parser.parse_args()

    if args.prompt and args.random:
        parser.error("give either a prompt or --random, not both")

    if not os.path.exists(BIN):
        sys.exit(f"error: {BIN} not found; build it first:\n"
                 f"  cmake -S {ROOT} -B {os.path.join(ROOT, 'build')} && "
                 f"cmake --build {os.path.join(ROOT, 'build')} -j")

    cmd = [BIN]
    if args.prompt:
        try:
            import tiktoken
        except ImportError:
            sys.exit("error: tiktoken is required to encode text prompts "
                     "(pip install tiktoken), or use --random instead")
        ids = tiktoken.get_encoding("gpt2").encode_ordinary(args.prompt)
        if not ids:
            sys.exit("error: the prompt encodes to zero tokens")
        cmd += ["--tokens", ",".join(map(str, ids))]

    for flag, value in (("--ckpt", args.ckpt),
                        ("--temperature", args.temperature),
                        ("--top-k", args.top_k),
                        ("--top-p", args.top_p),
                        ("--max-tokens", args.max_tokens),
                        ("--samples", args.samples),
                        ("--seed", args.seed)):
        if value is not None:
            cmd += [flag, str(value)]

    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())