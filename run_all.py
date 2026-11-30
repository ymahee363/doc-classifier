#!/usr/bin/env python3
"""One command that regenerates every number, on Windows, Linux, macOS or Colab.

    python run_all.py            # full: ~7,900 docs; OCR dominates (about 15-25 min on 8 cores)
    python run_all.py --quick    # ~1,000 docs, about 5 min: checks that everything runs
    python run_all.py --skip-data   # reuse data/ and re-run models, reports and checks only

Set LLM_API_URL / LLM_API_KEY / LLM_MODEL first to measure the real LLM
(see README).  Ends with verify.py, which exits non-zero if a bar fails.
"""
import argparse, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")


def step(name, args, env=None):
    print(f"\n=== {name} ===", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, *args], cwd=SRC, env={**os.environ, **(env or {})})
    print(f"--- {name}: {time.time() - t:.0f}s, exit {r.returncode}", flush=True)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sample, fast check that everything runs")
    ap.add_argument("--skip-data", action="store_true", help="reuse existing data/ and extracted text")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    data = "../data_quick" if a.quick else "../data"
    results = "../results_quick" if a.quick else "../results"
    os.makedirs(os.path.join(SRC, results), exist_ok=True)
    sizes = ["--n-train", "500", "--n-test", "400", "--n-hard", "150", "--n-adv", "30"] if a.quick else \
            ["--n-train", "3000", "--n-test", "3600", "--n-hard", "1200", "--n-adv", "60"]
    if not a.skip_data:
        if step("1/7 generate synthetic documents", ["gen_data.py", "--out", data, "--seed", "7", *sizes]):
            return 1
        # single-threaded OCR per worker => honest vCPU-seconds per document
        if step("2/7 extract text (OCR)", ["extract_all.py", data], env={"OMP_THREAD_LIMIT": "1", "WORKERS": str(a.workers)}):
            return 1
    if step("3/7 train, stream, scenarios", ["run.py", "--data", data, "--out", results]):
        return 1
    step("4/7 bootstrap CIs", ["report.py", results])
    step("5/7 tables", ["tables.py", results])
    step("6/7 error analysis", ["errors.py", "--data", data, "--results", results])
    if not a.quick:
        step("chart", ["chart.py", results])
    step("format check: MSG, CSV, ZIP", ["format_check.py"])
    rc = step("7/7 verify against the brief's bars", ["verify.py", results])
    if a.quick:
        print("\nQuick mode trains on 500 documents (vs 3,000), so it checks that everything RUNS; "
              "the bars are judged on the full run (results/).")
        return 0
    return rc


if __name__ == "__main__":
    sys.exit(main())
