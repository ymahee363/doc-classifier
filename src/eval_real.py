"""Evaluate the trained cascade on REAL documents (public specimens), separately
from the synthetic results.

Put files under realset/<class_id>/ (class ids 0-14, see realset/README.md),
or list them in realset/labels.csv (columns: path,label).  Then:

    python run.py                 # trains and saves cache/cascade.pkl
    python eval_real.py [--realset ../realset] [--out ../results]

The real LLM is used if LLM_API_URL is set.  Without it this script runs the
local tiers only (the simulator needs ground truth, so it is not used on real
documents).  Reports per-class recall with Wilson 95% intervals and says
plainly when the sample is too small to check a bar.
"""
import argparse, csv, glob, json, os, pickle, sys

import numpy as np
from sklearn.metrics import f1_score

from classes import CLASS_NAMES, CRITICAL, N_CLASSES
from extract import extract
import llm as L
import pipeline as PL
from run import wilson, metrics, write_preds, BUCKET_N, BUDGET

MIN_CRIT, MIN_OTHER = 40, 10
EXTS = {"pdf", "jpg", "jpeg", "png", "tif", "tiff", "docx", "eml", "msg", "xlsx", "txt", "pptx", "rtf", "csv", "zip"}


def collect(root):
    lab = os.path.join(root, "labels.csv")
    if os.path.exists(lab):
        return [(os.path.join(root, r["path"]), int(r["label"])) for r in csv.DictReader(open(lab, encoding="utf-8"))]
    out = []
    for c in range(N_CLASSES):
        for f in sorted(glob.glob(os.path.join(root, str(c), "**", "*"), recursive=True)):
            if os.path.isfile(f) and f.rsplit(".", 1)[-1].lower() in EXTS:
                out.append((f, c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--realset", default="../realset"); ap.add_argument("--out", default="../results")
    ap.add_argument("--cascade", default="../cache/cascade.pkl")
    a = ap.parse_args()
    files = collect(a.realset)
    if not files:
        sys.exit(f"No documents found under {a.realset}. See realset/README.md for how to assemble the set.")
    B = pickle.load(open(a.cascade, "rb"))
    cas = B["cas"]
    api = L.from_env()

    import hashlib
    docs = []
    for i, (f, c) in enumerate(files):
        e = extract(f)
        docs.append(dict(path=f, file=f, label=c, fmt=f.rsplit(".", 1)[-1].lower(), sha256=hashlib.sha256(open(f, "rb").read()).hexdigest(),
                         text=PL.norm(e["text"]), secs=e["secs"], route=e["route"], low_text=e["low_text"], i=i))
        print(f"extracted {i + 1}/{len(files)}", end="\r", flush=True)
    print()
    P2, P3, s2, s3 = cas.local_scores([d["text"] for d in docs])
    # escalation ceiling: refitted with the real LLM when present (simulator otherwise; it only sees train labels)
    PL.fit_ceiling(cas, B["Xtr"], B["ytr"], B["tr_ids"], api or L.SimulatedLLM(0.90))
    out, ctl = PL.run_stream(cas, docs, P2, P3, s2, s3, api, BUDGET / BUCKET_N * len(docs), B["prior"],
                             use_llm=api is not None, adapt=False)
    byp = {d["path"]: d for d in docs}
    m = metrics(out, byp)
    y = np.array([o["label"] for o in out]); e2e = np.array([o["pred"] if o["pred"] is not None else o["label"] for o in out])
    per = {}
    for c in range(N_CLASSES):
        n = int((y == c).sum()); k = int(((e2e == c) & (y == c)).sum())
        need = MIN_CRIT if c in CRITICAL else MIN_OTHER
        per[CLASS_NAMES[c]] = dict(n=n, recall_e2e=(k / n if n else None), ci95=wilson(k, n), critical=c in CRITICAL,
                                   enough_for_bar=n >= need, target_n=need)
    m["per_class_real"] = per
    m["llm"] = api.name if api else "none (local tiers + human only)"
    if api:
        m["llm_api"] = api.stats()
    short = [k for k, v in per.items() if not v["enough_for_bar"]]
    m["sample_too_small_for"] = short
    os.makedirs(a.out, exist_ok=True)
    json.dump(m, open(os.path.join(a.out, "results_real.json"), "w"), indent=1, default=float)
    write_preds(os.path.join(a.out, "preds_real.csv"), out)

    print(f"REAL documents: n={len(docs)}  LLM={m['llm']}")
    print(f"macro-F1 e2e {m['macro_f1_e2e']:.3f}   strict {m['macro_f1_strict']:.3f}   human queue {m['human_pct']:.1%}   Rs/doc {m['cost_per_doc']:.5f}")
    print(f"{'class':<32s}{'n':>4s}  recall e2e  95% CI")
    for k, v in per.items():
        if v["n"]:
            flag = "" if v["enough_for_bar"] else f"  (n<{v['target_n']}: direction only)"
            print(f"{k + (' *' if v['critical'] else ''):<32s}{v['n']:>4d}  {v['recall_e2e']:.3f}      {v['ci95'][0]:.2f}-{v['ci95'][1]:.2f}{flag}")
    if short:
        print(f"\nToo few documents to check a bar for: {', '.join(short)}")
    print("* critical class.  This set checks direction, not certification; certification is the pilot audit.")


if __name__ == "__main__":
    main()
