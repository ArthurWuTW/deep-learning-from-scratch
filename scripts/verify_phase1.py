#!/usr/bin/env python3
"""End-to-end Phase 1 verification.

Steps:
  1. Ensure the TinyShakespeare dataset exists (scripts/prepare_data.py,
     downloads only if missing; idempotent).
  2. Generate PyTorch FP32 golden .bin files for 2D and 3D batched GEMM
     across NN/NT/TN/TT at non-tile-aligned and tile-aligned dimensions
     (scripts/generate_gemm_reference.py).
  3. Configure and build the test_gemm target (C++17 / CUDA, -O2).
  4. Run test_gemm and assert max_abs_error < 1e-5 for every case.

Exit code is non-zero if any step fails.
"""

import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD_DIR = os.path.join(ROOT, "build")
THRESHOLD = 1e-5


def run(cmd: list, **kwargs) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=ROOT, **kwargs)
    if result.returncode != 0:
        print(f"ERROR: command failed with exit code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)
    return result


def main() -> None:
    # 1. Dataset (idempotent: downloads input.txt only if missing).
    run([sys.executable, os.path.join(ROOT, "scripts", "prepare_data.py")])

    # 2. PyTorch golden references.
    run([sys.executable, os.path.join(ROOT, "scripts", "generate_gemm_reference.py")])

    # 3. Configure + build.
    run(["cmake", "-S", ROOT, "-B", BUILD_DIR])
    run(["cmake", "--build", BUILD_DIR, "--target", "test_gemm", "-j", str(os.cpu_count() or 4)])

    # 4. Run verification and assert the threshold on every case.
    result = run([os.path.join(BUILD_DIR, "test_gemm")], capture_output=True, text=True)
    print(result.stdout, end="")

    failures = 0
    pattern = re.compile(r"max_abs_error = ([0-9.eE+-]+)\s+(PASS|FAIL)")
    cases = 0
    for line in result.stdout.splitlines():
        m = pattern.search(line)
        if m:
            cases += 1
            err = float(m.group(1))
            if m.group(2) != "PASS" or err >= THRESHOLD:
                failures += 1
                print(f"ASSERTION FAILED: {line.strip()}", file=sys.stderr)

    if cases == 0:
        print("ASSERTION FAILED: no GEMM cases were reported", file=sys.stderr)
        sys.exit(1)
    if failures > 0:
        print(f"Phase 1 verification FAILED: {failures}/{cases} cases exceeded "
              f"max_abs_error < {THRESHOLD:.0e}", file=sys.stderr)
        sys.exit(1)

    print(f"Phase 1 verification PASSED: {cases} GEMM cases, "
          f"all max_abs_error < {THRESHOLD:.0e}.")


if __name__ == "__main__":
    main()