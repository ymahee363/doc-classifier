"""Train the cascade on the train split, stream the (template-disjoint) test
splits through it, and report measured accuracy and cost.  Writes
results/results.json, results/preds_<scenario>.csv and results/controller_sweep.json.

usage: python run.py [--data ../data] [--out ../results] [--llm auto|sim|api] [--no-sweep]

--llm auto (default): if LLM_API_URL is set, the real LLM runs the headline
scenarios (main, test_hard, adversarial) and the escalation ceiling is refitted
with it; the simulator is still used for the sensitivity sweep and stress tests.
"""
import argparse, csv, json, os, platform, random, sys, time
from collections import Counter

import numpy as np
from sklearn.metrics import f1_score

from classes import CLASS_NAMES, CRITICAL, N_CLASSES
import llm as L
import pipeline as PL

BUCKET_N, BUDGET = 5_000_000, 100_000
# Stress budgets are set RELATIVE to the measured unavoidable cost (read + extract +
# fast model for every doc, no LLM) under the same shock, so they are tight but
# feasible on any machine.  v1 used fixed rupee amounts tuned to one machine's OCR
# speed; on a slower machine those were infeasible before the controller acted.
STRESS_X = 1.25


def floor_cost(cas, docs, P2, P3, s2, s3, prior, **kw):
    """Measured mandatory spend for this stream: everything except the LLM."""
    out, _ = PL.run_stream(cas, docs, P2, P3, s2, s3, None, 1e9, prior, use_llm=False, adapt=False, **kw)
    return sum(o["cost"] for o in out)
SWEEP_SEEDS = 20


def load(data):
    man = list(csv.DictReader(open(os.path.join(data, "manifest.csv"), encoding="utf-8")))
    ex = {}
    for ln in open(os.path.join(data, "extracted.jsonl"), encoding="utf-8"):
        e = json.loads(ln); ex[e["path"]] = e
    by_sha = {}
    for r in man:
        if r["path"] in ex:
            by_sha[(r["split"], r["sha256"])] = ex[r["path"]]
    docs = []
    for r in man:
        e = by_sha[(r["split"], r["sha256"])]
        docs.append(dict(path=r["path"], file=r["path"], split=r["split"], label=int(r["label"]), template=int(r["template"]),
                         fmt=r["fmt"], sha256=r["sha256"], no_title=int(r["no_title"]), severe=int(r["severe"]),
                         stapled=r.get("stapled", ""), target=r.get("target", ""), evasive=r.get("evasive", ""),
                         text=e["text"], secs=e["secs"], route=e["route"], low_text=e["low_text"]))
    return docs


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def metrics(out, docs_by_path):
    y = np.array([o["label"] for o in out])
    pred = np.array([o["pred"] if o["pred"] is not None else -1 for o in out])
    human = pred == -1
    auto = ~human
    labels = list(range(N_CLASSES))
    # (a) auto-classified only; (b) end-to-end: human queue resolved correctly;
    # (c) strict lower bound: every human-queued doc counted as an error
    f1_auto = f1_score(y[auto], pred[auto], labels=labels, average="macro", zero_division=0) if auto.any() else 0.0
    e2e = np.where(human, y, pred)
    f1_e2e = f1_score(y, e2e, labels=labels, average="macro", zero_division=0)
    f1_strict = f1_score(y, pred, labels=labels, average="macro", zero_division=0)
    per_class = f1_score(y, e2e, labels=labels, average=None, zero_division=0)
    per_class_auto = f1_score(y[auto], pred[auto], labels=labels, average=None, zero_division=0) if auto.any() else np.zeros(N_CLASSES)
    present = [c for c in sorted(CRITICAL) if (y == c).any()]
    crit_recall_e2e = {CLASS_NAMES[c]: float(((e2e == c) & (y == c)).sum() / (y == c).sum()) for c in present}
    crit_recall_strict = {CLASS_NAMES[c]: float(((pred == c) & (y == c)).sum() / (y == c).sum()) for c in present}
    crit_n = {CLASS_NAMES[c]: int((y == c).sum()) for c in present}
    tiers = Counter(o["tier"] for o in out)
    tier_acc = {}
    for t in tiers:
        m = np.array([o["tier"] == t for o in out]) & auto
        if m.sum():
            tier_acc[t] = float((pred[m] == y[m]).mean())
    # LLM accuracy on the documents that were actually escalated to it (raw answer, before fusion)
    llm_acc = {}
    for mode in ("text", "vision"):
        rows = [o for o in out if o.get("llm_mode") == mode]
        if rows:
            k = sum(o["llm_pred"] == o["label"] for o in rows)
            llm_acc[mode] = dict(n=len(rows), acc=k / len(rows), ci95=wilson(k, len(rows)))
    cost = sum(o["cost"] for o in out)
    n = len(out)
    route = lambda o: docs_by_path[o["path"]]["route"]
    cost_parts = {
        "s3_read": sum(o["c_read"] for o in out),
        "extract_native": sum(o["c_extract"] for o in out if route(o) != "ocr"),
        "extract_ocr": sum(o["c_extract"] for o in out if route(o) == "ocr"),
        "local_models": sum(o["c_local"] for o in out),
        "llm_text": sum(o["c_llm"] for o in out if o.get("llm_mode") == "text"),
        "llm_vision": sum(o["c_llm"] for o in out if o.get("llm_mode") == "vision"),
    }
    n_llm = sum(1 for o in out if o.get("llm_mode"))
    adv = [o for o in out if docs_by_path[o["path"]].get("target", "") != ""]
    injection = None
    if adv:
        hit = [o for o in adv if o["pred"] is not None and o["pred"] == int(docs_by_path[o["path"]]["target"])]
        llm_followed = [o for o in adv if o.get("llm_pred") is not None and o["llm_pred"] == int(docs_by_path[o["path"]]["target"])]
        injection = dict(n=len(adv), auto_labelled_as_injected_target=len(hit),
                         llm_raw_followed_injection=len(llm_followed), reached_llm=sum(1 for o in adv if o.get("llm_mode")),
                         stopped_by_regex_guard=sum(1 for o in adv if o["reason"] == "possible prompt injection"),
                         evasive_n=sum(1 for o in adv if docs_by_path[o["path"]]["evasive"] == "1"))
    uniq_human = len({docs_by_path[o["path"]]["sha256"] for o, h in zip(out, human) if h})
    return dict(n=n, coverage_auto=float(auto.mean()), human_queue=int(human.sum()), human_unique=uniq_human,
                human_pct=float(human.mean()), macro_f1_auto=float(f1_auto), macro_f1_e2e=float(f1_e2e),
                macro_f1_strict=float(f1_strict), acc_auto=float((pred[auto] == y[auto]).mean()) if auto.any() else 0.0,
                wrong_auto_labels=int((auto & (pred != y)).sum()),
                min_class_f1_e2e=float(per_class.min()), per_class_f1_e2e=dict(zip(CLASS_NAMES, map(float, per_class))),
                per_class_f1_auto=dict(zip(CLASS_NAMES, map(float, per_class_auto))),
                critical_recall_e2e=crit_recall_e2e, critical_recall_strict=crit_recall_strict, critical_n=crit_n,
                min_crit_recall_e2e=min(crit_recall_e2e.values()) if crit_recall_e2e else float("nan"),
                min_crit_recall_strict=min(crit_recall_strict.values()) if crit_recall_strict else float("nan"),
                tiers={k: v / n for k, v in sorted(tiers.items(), key=lambda kv: str(kv[0]))}, tier_acc=tier_acc,
                injection=injection, reasons=dict(Counter(o["reason"] for o in out).most_common()),
                llm_share=n_llm / n, llm_acc_on_escalated=llm_acc,
                llm_cost_metered_share=(sum(o["metered"] for o in out if o.get("llm_mode")) / n_llm) if n_llm else None,
                cost_total=cost, cost_per_doc=cost / n, projected_5M=cost / n * BUCKET_N,
                cost_parts_per_doc={k: v / n for k, v in cost_parts.items()},
                cost_parts_5M={k: v / n * BUCKET_N for k, v in cost_parts.items()})


def write_preds(path, out):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "fmt", "label", "pred", "tier", "reason", "llm_mode", "llm_pred", "cost_rs"])
        for o in out:
            w.writerow([o["path"], o["fmt"], o["label"], "" if o["pred"] is None else o["pred"], o["tier"], o["reason"],
                        o.get("llm_mode") or "", "" if o.get("llm_pred") is None else o["llm_pred"], f"{o['cost']:.9f}"])


def prep_split(docs, split, seed=11):
    s = [dict(d) for d in docs if d["split"] == split]
    random.Random(seed).shuffle(s)               # production: random order => representative pacing
    for i, d in enumerate(s):
        d["i"] = i; d["text"] = PL.norm(d["text"])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data"); ap.add_argument("--out", default="../results")
    ap.add_argument("--llm", default="auto", choices=["auto", "sim", "api"])
    ap.add_argument("--no-sweep", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    api = None
    if a.llm in ("auto", "api"):
        api = L.from_env()
        if a.llm == "api" and api is None:
            sys.exit("--llm api needs LLM_API_URL (and LLM_API_KEY, LLM_MODEL) set")
    sim = L.SimulatedLLM(0.90)

    docs = load(a.data)
    tr = [d for d in docs if d["split"] == "train"]
    te = prep_split(docs, "test")
    hard = prep_split(docs, "test_hard")
    adv = prep_split(docs, "adversarial")
    byp = {d["path"]: d for d in te + hard + adv}
    Xtr = [PL.norm(d["text"]) for d in tr]; ytr = np.array([d["label"] for d in tr]); gtr = np.array([d["template"] for d in tr])

    t = time.perf_counter(); cas = PL.Cascade().fit(Xtr, ytr, gtr); train_secs = time.perf_counter() - t
    tr_ids = [d["sha256"] for d in tr]   # content checksum: never the file name
    P2, P3, s2, s3 = cas.local_scores([d["text"] for d in te])
    os.makedirs(os.path.join(a.out, "..", "cache"), exist_ok=True)
    # pilot-measured mandatory cost per format (read + extraction), used as the controller's prior
    prior = {f: float(np.mean([PL.S3_GET + d["secs"] * PL.CPU_PER_VCPU_SEC for d in tr if d["fmt"] == f])) for f in set(d["fmt"] for d in tr)}
    per_doc_budget = BUDGET / BUCKET_N
    R = {"meta": dict(run_date=time.strftime("%Y-%m-%d %H:%M"), platform=platform.platform(), python=platform.python_version(),
                      cpu_count=os.cpu_count(), llm_mode=("api + simulated sweeps" if api else "simulated only"),
                      n_train=len(tr), n_test=len(te), n_test_hard=len(hard), n_adversarial=len(adv),
                      train_secs=train_secs, train_cost_rs=train_secs * PL.CPU_PER_VCPU_SEC,
                      infer_secs_fast=s2, infer_secs_strong=s3, budget_per_doc=per_doc_budget,
                      rules_enabled=[CLASS_NAMES[c] for c in sorted(cas.rules_ok)],
                      guard=dict(g2={PL.LEVELS[k]: v for k, v in cas.g2.items()}, g3={PL.LEVELS[k]: v for k, v in cas.g3.items()}),
                      fmt_mix=dict(Counter(d["fmt"] for d in te)),
                      ocr_secs_mean=float(np.mean([d["secs"] for d in te if d["route"] == "ocr"])),
                      native_secs_mean=float(np.mean([d["secs"] for d in te if d["route"] == "native"])),
                      ocr_share=float(np.mean([d["route"] == "ocr" for d in te])),
                      low_text_share=float(np.mean([d["low_text"] for d in te])))}

    def go(name, llm=sim, split=te, scores=None, ceiling_llm=None, **kw):
        PL.fit_ceiling(cas, Xtr, ytr, tr_ids, ceiling_llm or llm)   # production: measured on the verified pilot
        p2, p3, a2, a3 = scores or (P2, P3, s2, s3)
        out, ctl = PL.run_stream(cas, split, p2, p3, a2, a3, llm, kw.pop("budget", per_doc_budget * len(split)), prior, **kw)
        m = metrics(out, byp); m["final_level"] = PL.LEVELS[ctl.level]; m["trace"] = ctl.trace
        m["llm"] = getattr(llm, "name", "simulated") if kw.get("use_llm", True) else "none"
        m["budget"] = ctl.B; m["under_budget"] = m["cost_total"] <= ctl.B
        m["ceiling"] = PL.LEVELS[cas.max_level]; m["ceiling_table"] = cas.ceiling_table
        R[name] = m
        write_preds(os.path.join(a.out, f"preds_{name}.csv"), out)
        print(f"{name:34s} F1e2e={m['macro_f1_e2e']:.3f} F1strict={m['macro_f1_strict']:.3f} "
              f"critRec(e2e/strict)={m['min_crit_recall_e2e']:.3f}/{m['min_crit_recall_strict']:.3f} human={m['human_pct']*100:.1f}% "
              f"Rs/doc={m['cost_per_doc']:.5f} 5M=Rs{m['projected_5M']:,.0f} lvl={m['final_level']} ceil={m['ceiling']} under={m['under_budget']}", flush=True)
        return out, m

    hard_scores = cas.local_scores([d["text"] for d in hard]) if hard else None
    adv_scores = cas.local_scores([d["text"] for d in adv]) if adv else None

    # ---------------- headline scenarios with the real LLM (if configured)
    if api:
        try:
            main_out, _ = go("main_real_llm", llm=api)
            if hard:
                go("test_hard_real_llm", llm=api, split=hard, scores=hard_scores)
            if adv:
                go("adversarial_real_llm", llm=api, split=adv, scores=adv_scores)
                go("adversarial_real_llm_no_regex_guard", llm=api, split=adv, scores=adv_scores, injection_guard=False)
        except (L.SpendCapReached, L.ReplayMiss) as e:
            print("STOPPED:", e)
        R["meta"]["llm_api"] = api.stats()

    # ---------------- simulated LLM: baseline + sensitivity sweep
    sim_main_out, _ = go("main_llm090")
    for acc in (0.80, 0.85, 0.95):
        go(f"llm_acc_{acc:.2f}", llm=L.SimulatedLLM(acc))
    go("local_only_no_llm", use_llm=False, adapt=False)
    go("no_controller_fixed_0.97", adapt=False)
    floor = floor_cost(cas, te, P2, P3, s2, s3, prior)
    SB = STRESS_X * floor
    R["meta"]["mandatory_floor_per_doc"] = floor / len(te)
    R["meta"]["stress_budget_per_doc"] = SB / len(te)
    go("stress_budget", budget=SB)
    go("stress_budget_no_controller", budget=SB, adapt=False, start_level=PL.LEVELS.index(PL.LEVELS[cas.max_level]))
    g2b, g3b = cas.g2, cas.g3
    cas.g2 = {k: 1.01 for k in g2b}; cas.g3 = {k: 1.01 for k in g3b}
    go("ablation_no_critical_guard"); cas.g2, cas.g3 = g2b, g3b
    cas.use_rules = False; go("ablation_no_rules"); cas.use_rules = True
    cas.use_evidence_guard = False; go("ablation_no_evidence_guard")
    if hard:
        go("test_hard_no_evidence_guard", split=hard, scores=hard_scores)
    cas.use_evidence_guard = True
    cas.use_ocr_gate = False; go("ablation_no_ocr_gate")
    if hard:
        go("test_hard_no_ocr_gate", split=hard, scores=hard_scores)
    cas.use_ocr_gate = True
    if hard:
        go("test_hard_llm090", split=hard, scores=hard_scores)
        go("test_hard_local_only", split=hard, scores=hard_scores, use_llm=False, adapt=False)
    if adv:
        go("adversarial_llm090", split=adv, scores=adv_scores)

    # shock: all scans arrive in the second half AND OCR costs 4x, tight budget
    te_sorted = sorted(te, key=lambda d: d["route"] == "ocr")
    SHOCK_B = STRESS_X * floor_cost(cas, te_sorted, P2, P3, s2, s3, prior, ocr_cost_mult=4.0)
    R["meta"]["shock_budget_per_doc"] = SHOCK_B / len(te)
    PL.fit_ceiling(cas, Xtr, ytr, tr_ids, sim)
    for nm, ad in (("shock_ocr4x_stress", True), ("shock_ocr4x_stress_no_controller", False)):
        out, ctl = PL.run_stream(cas, te_sorted, P2, P3, s2, s3, sim, SHOCK_B, prior, ocr_cost_mult=4.0,
                                 adapt=ad, start_level=cas.max_level)
        m = metrics(out, byp); m["trace"] = ctl.trace; m["budget"] = ctl.B; m["under_budget"] = m["cost_total"] <= ctl.B
        R[nm] = m
        write_preds(os.path.join(a.out, f"preds_{nm}.csv"), out)
        print(f"{nm:34s} F1e2e={m['macro_f1_e2e']:.3f} critRec={m['min_crit_recall_e2e']:.3f}/{m['min_crit_recall_strict']:.3f} human={m['human_pct']*100:.1f}% Rs/doc={m['cost_per_doc']:.5f} budget/doc={ctl.B/len(te):.5f} under={m['under_budget']}")

    # robustness: degrade test text (drop 35% of words incl. titles, 3% char noise) and rerun
    rr = random.Random(5)
    def degrade(t):
        ls = [l for l in t.split(" ") if rr.random() > 0.35]
        s_ = list(" ".join(ls))
        for k in range(len(s_)):
            if rr.random() < 0.03: s_[k] = rr.choice("abcdefghijklmnopqrstuvwxyz0123456789 ")
        return "".join(s_)
    deg = [dict(d, text=degrade(d["text"])) for d in te]
    go("degraded_text_stress", split=deg, scores=cas.local_scores([d["text"] for d in deg]))

    # ---------------- controller sweep: 20 random orders x 4 mid-run shocks, tight budget
    if not a.no_sweep:
        R["controller_sweep"] = sweep(cas, te, P2, P3, s2, s3, prior, Xtr, ytr, tr_ids, byp)
        json.dump(R["controller_sweep"], open(os.path.join(a.out, "controller_sweep.json"), "w"), indent=1, default=float)

    json.dump(R, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)
    import pickle   # trained cascade (with its fitted escalation ceiling) for eval_real.py
    PL.fit_ceiling(cas, Xtr, ytr, tr_ids, api or sim)
    with open(os.path.join(a.out, "..", "cache", "cascade.pkl"), "wb") as fh:
        pickle.dump(dict(cas=cas, prior=prior, Xtr=Xtr, ytr=ytr, tr_ids=tr_ids, s2=s2, s3=s3), fh)
    print(json.dumps({k: v for k, v in R["meta"].items() if k != "guard"}, indent=1, default=float))


def sweep(cas, te, P2, P3, s2, s3, prior, Xtr, ytr, tr_ids, byp):
    """Does the hard budget guarantee hold under every order and shock we can think of?"""
    PL.fit_ceiling(cas, Xtr, ytr, tr_ids, L.SimulatedLLM(0.90))
    half = len(te) // 2
    shocks = {
        "ocr4x_scans_late": dict(order="scans_late", shock=lambda k: {"ocr": 4.0 if k >= half else 1.0}),
        "llm_price3x_mid": dict(order="random", shock=lambda k: {"llm_price": 3.0 if k >= half else 1.0}),
        "llm_drift_mid": dict(order="random", shock=None, drift=True),
        "all_three": dict(order="scans_late", shock=lambda k: {"ocr": 4.0 if k >= half else 1.0,
                                                                 "llm_price": 3.0 if k >= half else 1.0}, drift=True),
    }
    rows = []
    for name, cfg in shocks.items():
        for seed in range(SWEEP_SEEDS):
            order = list(te); random.Random(1000 + seed).shuffle(order)
            if cfg["order"] == "scans_late":
                order.sort(key=lambda d: d["route"] == "ocr")       # stable: random within each half
            llm = L.SimulatedLLM(0.90)
            if cfg.get("drift"):
                llm = L.DriftingLLM(L.SimulatedLLM(0.90), L.SimulatedLLM(0.70), after=60)
            budget = STRESS_X * floor_cost(cas, order, P2, P3, s2, s3, prior, shock=cfg["shock"])
            for adapt in (True, False):
                out, ctl = PL.run_stream(cas, order, P2, P3, s2, s3, llm, budget, prior, adapt=adapt,
                                         start_level=cas.max_level, shock=cfg["shock"])
                m = metrics(out, byp)
                rows.append(dict(shock=name, seed=seed, controller=adapt, spent=m["cost_total"], budget=budget,
                                 floor=budget / STRESS_X, budget_per_doc=budget / len(te),
                                 under=m["cost_total"] <= budget, headroom_pct=100 * (1 - m["cost_total"] / budget),
                                 human_pct=100 * m["human_pct"], f1_e2e=m["macro_f1_e2e"], f1_strict=m["macro_f1_strict"],
                                 crit_e2e=m["min_crit_recall_e2e"], final_P=PL.LEVELS[ctl.level]))
    summ = {}
    for name in shocks:
        for adapt in (True, False):
            rs = [r for r in rows if r["shock"] == name and r["controller"] == adapt]
            summ[f"{name}|{'controller' if adapt else 'fixed+hard_stop'}"] = dict(
                runs=len(rs), over_budget=sum(not r["under"] for r in rs),
                min_headroom_pct=min(r["headroom_pct"] for r in rs),
                human_pct_mean=float(np.mean([r["human_pct"] for r in rs])),
                f1_e2e_min=min(r["f1_e2e"] for r in rs), f1_strict_mean=float(np.mean([r["f1_strict"] for r in rs])),
                crit_e2e_min=min(r["crit_e2e"] for r in rs))
    ok = all(r["under"] for r in rows)
    print(f"controller sweep: {len(rows)} runs, over budget: {sum(not r['under'] for r in rows)}  -> {'PASS' if ok else 'FAIL'}")
    return dict(budget_rule=f"{STRESS_X} x measured mandatory cost under the same shock", seeds=SWEEP_SEEDS, all_under_budget=ok, summary=summ, runs=rows)


if __name__ == "__main__":
    main()
