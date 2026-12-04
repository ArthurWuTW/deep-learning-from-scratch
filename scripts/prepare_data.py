#!/usr/bin/env python3
"""Download TinyShakespeare and split it into train/val token files.

Outputs (under data/):
  input.txt  - raw text (downloaded only if missing)
  vocab.txt  - sorted character vocabulary, one char per line
  train.bin  - first 90% of the text as raw uint8 token IDs
  val.bin    - last 10% of the text as raw uint8 token IDs
"""

import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
EXPECTED_VOCAB_SIZE = 65


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    input_path = os.path.join(DATA_DIR, "input.txt")
    if not os.path.exists(input_path):
        print(f"Downloading TinyShakespeare to {input_path} ...")
        urllib.request.urlretrieve(URL, input_path)

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    chars = sorted(set(text))
    vocab_size = len(chars)
    print(f"vocab_size = {vocab_size}")
    assert vocab_size == EXPECTED_VOCAB_SIZE, (
        f"expected {EXPECTED_VOCAB_SIZE} unique characters, got {vocab_size}"
    )

    with open(os.path.join(DATA_DIR, "vocab.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(chars) + "\n")

    stoi = {ch: i for i, ch in enumerate(chars)}
    ids = [stoi[ch] for ch in text]
    n = len(ids)
    split = int(n * 0.9)

    with open(os.path.join(DATA_DIR, "train.bin"), "wb") as f:
        f.write(bytes(ids[:split]))
    with open(os.path.join(DATA_DIR, "val.bin"), "wb") as f:
        f.write(bytes(ids[split:]))

    print(f"total chars = {n}")
    print(f"train.bin = {split} tokens ({split / n:.1%})")
    print(f"val.bin   = {n - split} tokens ({(n - split) / n:.1%})")


if __name__ == "__main__":
    main()
