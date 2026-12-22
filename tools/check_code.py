"""Run every self-contained Python code block in the course.

A ```python block is checked unless it contains the comment ``# no-check``
(illustrative fragments, or code that needs a package the course does not
require) or ``# gpu-only`` (code that needs a CUDA GPU). Each block runs in a
fresh interpreter on CPU with a timeout, so every checked block must be
self-contained.

Usage:
    python tools/check_code.py docs/chapters            # every chapter
    python tools/check_code.py docs/chapters/04-autograd-basics.md
    python tools/check_code.py docs/chapters -j 4       # run 4 blocks at a time
"""
import argparse
import concurrent.futures as cf
import os
import pathlib
import re
import subprocess
import sys
import tempfile

FENCE = re.compile(r"^```python[^\n]*\n(.*?)^```", re.S | re.M)
SKIP = ("# no-check", "# gpu-only")
PRELUDE = "import matplotlib\nmatplotlib.use('Agg')\n"


def blocks(path):
    text = path.read_text(encoding="utf-8")
    for i, m in enumerate(FENCE.finditer(text), 1):
        code = m.group(1)
        if any(s in code for s in SKIP):
            continue
        yield i, code


def run_block(name, i, code, timeout):
    with tempfile.TemporaryDirectory() as d:
        script = pathlib.Path(d) / "block.py"
        script.write_text(PRELUDE + code, encoding="utf-8")
        env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"),
                   CUDA_VISIBLE_DEVICES="")
        try:
            r = subprocess.run([sys.executable, "-I", str(script)], cwd=d, env=env,
                               capture_output=True, text=True, timeout=timeout)
            return name, i, r.returncode == 0, r.stderr[-1500:]
        except subprocess.TimeoutExpired:
            return name, i, False, f"timeout after {timeout} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", default=["docs/chapters"])
    ap.add_argument("-j", "--jobs", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=240)
    args = ap.parse_args()
    files = []
    for p in map(pathlib.Path, args.paths):
        files += sorted(p.glob("*.md")) if p.is_dir() else [p]
    jobs = [(f.name, i, code) for f in files for i, code in blocks(f)]
    failures = []
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(run_block, n, i, c, args.timeout) for n, i, c in jobs]
        for fut in futs:
            name, i, ok, err = fut.result()
            print(f"{'ok  ' if ok else 'FAIL'} {name} block {i}", flush=True)
            if not ok:
                failures.append((name, i, err))
    print(f"\n{len(jobs)} blocks run, {len(failures)} failed")
    for name, i, err in failures:
        print(f"\n--- {name} block {i} ---\n{err}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
