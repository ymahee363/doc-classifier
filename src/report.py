"""Bootstrap 95% CIs for the headline metrics + controller trace chart (SVG)."""
import csv, json, os, sys
import numpy as np
from sklearn.metrics import f1_score
from classes import CRITICAL, N_CLASSES

res = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def load(name):
    rows = list(csv.DictReader(open(os.path.join(res, f"preds_{name}.csv"), encoding="utf-8")))
    y = np.array([int(r["label"]) for r in rows]); p = np.array([int(r["pred"]) if r["pred"] else -1 for r in rows])
    return y, p


def stats(y, p):
    e2e = np.where(p == -1, y, p); L = list(range(N_CLASSES))
    cr = lambda q: min(((q == c) & (y == c)).sum() / (y == c).sum() for c in CRITICAL if (y == c).any())
    return [f1_score(y, e2e, labels=L, average="macro", zero_division=0), f1_score(y, p, labels=L, average="macro", zero_division=0), cr(e2e), cr(p)]


out = {}
NAMES = ["main_real_llm", "test_hard_real_llm", "main_llm090", "test_hard_llm090", "local_only_no_llm", "degraded_text_stress"]
for name in [n for n in NAMES if os.path.exists(os.path.join(res, f"preds_{n}.csv"))]:
    y, p = load(name); rng = np.random.default_rng(0)
    B = np.array([stats(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))])
    point = stats(y, p)
    out[name] = {k: dict(point=round(float(v), 4), lo=round(float(np.percentile(B[:, j], 2.5)), 4), hi=round(float(np.percentile(B[:, j], 97.5)), 4))
                 for j, (k, v) in enumerate(zip(["macro_f1_e2e", "macro_f1_strict", "min_crit_recall_e2e", "min_crit_recall_strict"], point))}
json.dump(out, open(os.path.join(res, "bootstrap_ci.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
