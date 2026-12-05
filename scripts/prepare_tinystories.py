#!/usr/bin/env python3
"""Download TinyStories and BPE-encode it for the C++ engine.

Outputs (all raw little-endian binary):

  data/train.bin          uint16 token ids, ~20M tokens of TinyStoriesV2-GPT4-train
  data/val.bin            uint16 token ids, ~1M tokens of TinyStoriesV2-GPT4-valid
  data/vocab_decode.bin   token id -> UTF-8 text lookup table for C++ decoding

vocab_decode.bin layout (so C++ never needs a BPE encoder):

  uint32      vocab_size              (50257)
  then vocab_size entries, each:
      uint16  byte_len                number of UTF-8 bytes that follow
      uint8   byte_len bytes          the decoded token text

The train corpus is fetched with HTTP range requests rather than downloaded
whole: TinyStoriesV2-GPT4-train.txt is ~2.2 GB but only the first ~20M tokens
(~90 MB of text) are used. Chunks are pulled until the token budget is met.
"""

import argparse
import os
import sys
import urllib.request

import numpy as np
import tiktoken

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data")

BASE_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
TRAIN_FILE = "TinyStoriesV2-GPT4-train.txt"
VALID_FILE = "TinyStoriesV2-GPT4-valid.txt"

TRAIN_TOKEN_BUDGET = 20_000_000
VALID_TOKEN_BUDGET = 1_000_000

CHUNK_BYTES = 16 * 1024 * 1024       # bytes per range request
MAX_CHUNKS = 32                      # safety cap on the number of requests
GPT2_VOCAB_SIZE = 50257


def fetch_range(url: str, start: int, end: int) -> bytes:
    """Fetch bytes [start, end) from url using an HTTP range request."""
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def _split_trailing_utf8(buf: bytes):
    """Split buf into (complete, incomplete) at the last UTF-8 boundary.

    `incomplete` holds a trailing multi-byte sequence that was cut in half by
    the chunk boundary; it must be prepended to the next chunk before decoding.
    """
    if not buf:
        return buf, b""

    last = buf[-1]
    if last < 0x80:
        return buf, b""  # ASCII: nothing can be split

    # Walk back over continuation bytes (10xxxxxx) to the sequence's lead byte.
    start = len(buf) - 1
    while start > 0 and (buf[start] & 0xC0) == 0x80:
        start -= 1

    lead = buf[start]
    if lead < 0xC0:
        # Not a lead byte: malformed tail. Drop it rather than guess.
        return buf[:start], b""

    if lead < 0xE0:
        expected = 2
    elif lead < 0xF0:
        expected = 3
    else:
        expected = 4

    available = len(buf) - start
    if available >= expected:
        return buf, b""  # sequence is complete
    return buf[:start], buf[start:]


def encode_streaming(url: str, token_budget: int, label: str) -> np.ndarray:
    """Encode the first `token_budget` tokens of `url` using gpt2 BPE.

    Text is fetched in CHUNK_BYTES slices until the budget is satisfied. A
    multi-byte UTF-8 character straddling a chunk boundary is carried over to
    the next request so it is never split.
    """
    enc = tiktoken.get_encoding("gpt2")

    tokens = []
    consumed = 0
    offset = 0
    trailing = b""  # incomplete UTF-8 sequence carried between chunks

    for chunk_index in range(MAX_CHUNKS):
        raw = fetch_range(url, offset, offset + CHUNK_BYTES)
        if not raw:
            break
        offset += len(raw)

        complete, trailing = _split_trailing_utf8(trailing + raw)
        text = complete.decode("utf-8", errors="ignore")

        ids = enc.encode_ordinary(text)
        tokens.extend(ids)
        consumed += len(ids)
        print(f"  {label}: chunk {chunk_index} -> {len(ids):,} tokens "
              f"(total {consumed:,} / {token_budget:,})", flush=True)

        if consumed >= token_budget:
            break

    if consumed == 0:
        raise RuntimeError(f"no tokens decoded from {url}")

    tokens = tokens[:token_budget]
    print(f"  {label}: {len(tokens):,} tokens from {offset:,} bytes of text", flush=True)
    return np.asarray(tokens, dtype=np.uint16)


def write_vocab_decode(path: str) -> int:
    """Write the id -> UTF-8 text table. Returns the number of bytes written."""
    enc = tiktoken.get_encoding("gpt2")

    parts = [np.asarray([GPT2_VOCAB_SIZE], dtype=np.uint32).tobytes()]
    total = 4
    for token_id in range(GPT2_VOCAB_SIZE):
        # decode_tokens expects the special-token mapping handled separately;
        # decode_bytes on the raw id gives the text for normal tokens.
        text = enc.decode([token_id]).encode("utf-8")
        if len(text) > 0xFFFF:
            text = text[:0xFFFF]
        parts.append(np.asarray([len(text)], dtype=np.uint16).tobytes())
        parts.append(text)
        total += 2 + len(text)

    with open(path, "wb") as handle:
        handle.write(b"".join(parts))
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-train", action="store_true",
                        help="only write val.bin and vocab_decode.bin")
    parser.add_argument("--skip-vocab", action="store_true",
                        help="only write the token streams")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    if not args.skip_vocab:
        vocab_path = os.path.join(OUT_DIR, "vocab_decode.bin")
        written = write_vocab_decode(vocab_path)
        print(f"Wrote {vocab_path} ({written:,} bytes, vocab_size={GPT2_VOCAB_SIZE})")

    if not args.skip_train:
        train_path = os.path.join(OUT_DIR, "train.bin")
        print(f"Encoding TinyStories train split (budget {TRAIN_TOKEN_BUDGET:,} tokens)")
        train = encode_streaming(f"{BASE_URL}/{TRAIN_FILE}", TRAIN_TOKEN_BUDGET, "train")
        train.tofile(train_path)
        print(f"Wrote {train_path} ({os.path.getsize(train_path):,} bytes)")

    val_path = os.path.join(OUT_DIR, "val.bin")
    print(f"Encoding TinyStories valid split (budget {VALID_TOKEN_BUDGET:,} tokens)")
    val = encode_streaming(f"{BASE_URL}/{VALID_FILE}", VALID_TOKEN_BUDGET, "val")
    val.tofile(val_path)
    print(f"Wrote {val_path} ({os.path.getsize(val_path):,} bytes)")

    print("\nDone.")


if __name__ == "__main__":
    sys.exit(main())