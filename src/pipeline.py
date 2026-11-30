"""Cost-aware classification cascade with a budget controller.

Tier 0  manifest (free): checksum dedup, format routing
Tier 1  extraction: native text / OCR (2-pass)            -> CPU cost (measured)
Tier 1b anchor rules (regex), auto-pruned to precision>=0.99 on train
Tier 2  fast model: word TF-IDF + logistic regression      -> ~free
Tier 3  strong local model: char+word n-grams + calibrated linear SVM
        (stand-in for a fine-tuned small transformer on a T4)
Tier 4  LLM API on a ~1k-token snippet (vision call if OCR found no text)
Tier 5  human review queue

A document stops at the first tier whose calibrated confidence clears that
tier's per-class threshold AND passes the critical-recall guard.
"""
import re, time
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from classes import CRITICAL, N_CLASSES
import llm as L

# ---- rates (from the brief) ------------------------------------------------
CPU_PER_VCPU_SEC = 32 / 3600 / 8       # Rs per vCPU-second (8-vCPU box @ Rs32/h)
LLM_IN, LLM_OUT = 22 / 1e6, 88 / 1e6   # Rs per token
S3_GET = 0.033 / 1000                  # Rs per object read

LEVELS = [0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]  # precision demanded to accept locally
FLOOR_LEVEL = 1          # controller never accepts below 0.93 precision (non-critical)
CRIT_MIN_P = 0.97        # critical classes never accepted below 0.97 precision
CRIT_MISS_BUDGET = 0.003 # guard: <=0.3% of critical docs may be accepted as non-critical per tier

RULES = {   # class -> list of regexes that must ALL match (lower-cased text)
    9: [r"minimum amount due|min\. amt due", r"credit limit|total amount due|total dues"],
    6: [r"itr-v|income tax return|form itr-\d|return of income"],
    13: [r"gstr-?\s?(1|3b|9)\b|gst reg-06|goods and services tax"],
    12: [r"memorandum of association|articles of association|certificate of incorporation|resolved that"],
    11: [r"senior school certificate|higher secondary certificate|class xii|intermediate public|pre-university"],
    10: [r"secondary school examination|class x\b|matriculation|ssc examination"],
    5: [r"pay ?slip|salary slip|salary advice|net pay|take home"],
    14: [r"true and fair view|independent auditor|balance sheet as at|statement of profit and loss"],
    7: [r"sale deed|deed of conveyance|valuation report|encumbrance certificate|title search"],
    0: [r"statement of account|account statement|opening balance|balance b/f"],
    3: [r"elector photo identity|epic no|voter id"],
    2: [r"permanent account number card|e-pan"],
}
_RX = {c: [re.compile(p) for p in ps] for c, ps in RULES.items()}


def rule_hits(text):
    t = text.lower()
    return [c for c, rx in _RX.items() if all(x.search(t) for x in rx)]


def norm(t):
    return re.sub(r"\s+", " ", t.lower())[:4000]


REGEX_FEATS = [r"[a-z]{5}\d{4}[a-z]", r"\d{4} \d{4} \d{4}", r"[a-z]{4}0\d{6}", r"\d{2}[a-z]{5}\d{4}[a-z]1z",
               r"[ul]\d{5}[a-z]{2}\d{4}", r"xxxx", r"\d{1,3}(,\d{2,3})+\.\d{2}", r"\b(19|20)\d{2}-\d{2}\b",
               r"\d{2}/\d{2}/\d{4}", r"address", r"whereas", r"resolved", r"grade", r"%"]
_RF = [re.compile(p) for p in REGEX_FEATS]


def regex_feats(texts):
    return csr_matrix(np.array([[min(len(x.findall(t)), 20) / 20 for x in _RF] for t in texts]))


class Fast:
    def fit(self, X, y):
        self.v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=60000)
        self.m = LogisticRegression(C=20, max_iter=3000)
        self.m.fit(self.v.fit_transform([t[:3000] for t in X]), y); return self

    def proba(self, X):
        return self.m.predict_proba(self.v.transform([t[:3000] for t in X]))


class Strong:
    def fit(self, X, y):
        self.v = FeatureUnion([("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=200000)),
                               ("w", TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=100000))])
        F = hstack([self.v.fit_transform(X), regex_feats(X)]).tocsr()
        self.m = CalibratedClassifierCV(LinearSVC(C=0.5), method="sigmoid", cv=3).fit(F, y); return self

    def proba(self, X):
        return self.m.predict_proba(hstack([self.v.transform(X), regex_feats(X)]).tocsr())


# ------------------------------------------------------------ calibration
def per_class_thresholds(P, y, target):
    """Lowest confidence tau_c such that docs predicted c with conf>=tau_c reach
    `target` precision on out-of-fold data (one pseudo-error added for
    small-sample safety). Classes that never reach it get tau=1.01 (always escalate)."""
    pred, conf = P.argmax(1), P.max(1)
    tau = np.full(N_CLASSES, 1.01)
    for c in range(N_CLASSES):
        idx = np.where(pred == c)[0]
        if len(idx) == 0:
            continue
        o = idx[np.argsort(-conf[idx])]
        tp = np.cumsum(y[o] == c); n = np.arange(1, len(o) + 1)
        prec = tp / (n + 1)
        ok = np.where(prec >= target)[0]
        if len(ok) and ok.max() >= 4:          # deepest prefix meeting the target, >=5 docs
            tau[c] = conf[o[ok.max()]]
    return tau


def fit_guard(P, y, tau):
    """Largest g such that accepting non-critical predictions with
    max p(critical) < g loses <= CRIT_MISS_BUDGET of critical docs."""
    crit = np.array(sorted(CRITICAL))
    pred, conf = P.argmax(1), P.max(1)
    pc = P[:, crit].max(1)
    ncrit = max(1, np.isin(y, crit).sum())
    best = 0.0
    for g in np.arange(0.01, 0.51, 0.01):
        acc = (~np.isin(pred, crit)) & (conf >= tau[pred]) & (pc < g)
        miss = (acc & np.isin(y, crit)).sum() / ncrit
        if miss <= CRIT_MISS_BUDGET:
            best = g
    return best


def oof(model_cls, X, y, groups, k=3):
    P = np.zeros((len(X), N_CLASSES))
    for tr, te in GroupKFold(k).split(X, y, groups):
        m = model_cls().fit([X[i] for i in tr], y[tr])
        P[te] = m.proba([X[i] for i in te])
    return P


class Cascade:
    def __init__(self, use_rules=True, use_guard=True):
        self.use_rules, self.use_guard = use_rules, use_guard

    def fit(self, X, y, groups):
        t0 = time.perf_counter()
        self.P2, self.P3 = oof(Fast, X, y, groups), oof(Strong, X, y, groups)
        self.tau2, self.tau3, self.g2, self.g3 = {}, {}, {}, {}
        for li, p in enumerate(LEVELS):
            tgt = np.full(N_CLASSES, p)
            for c in CRITICAL:
                tgt[c] = max(p, CRIT_MIN_P)
            self.tau2[li] = np.array([per_class_thresholds(self.P2, y, tgt[c])[c] for c in range(N_CLASSES)])
            self.tau3[li] = np.array([per_class_thresholds(self.P3, y, tgt[c])[c] for c in range(N_CLASSES)])
            self.g2[li] = fit_guard(self.P2, y, self.tau2[li]) if self.use_guard else 1.01
            self.g3[li] = fit_guard(self.P3, y, self.tau3[li]) if self.use_guard else 1.01
        # rules: keep only those with precision >= 0.99 and support >= 15 on train
        self.rules_ok = set()
        hits = [rule_hits(t) for t in X]
        for c in RULES:
            fired = [i for i, h in enumerate(hits) if h == [c]]
            if len(fired) >= 15 and np.mean(y[fired] == c) >= 0.99:
                self.rules_ok.add(c)
        self.fast, self.strong = Fast().fit(X, y), Strong().fit(X, y)
        self.vocab = None                      # rebuilt lazily by ocr_quality()
        self.train_secs = time.perf_counter() - t0
        return self

    def local_scores(self, X):
        """Batch inference with measured per-doc compute time."""
        t = time.perf_counter(); P2 = self.fast.proba(X); s2 = (time.perf_counter() - t) / len(X)
        t = time.perf_counter(); P3 = self.strong.proba(X); s3 = (time.perf_counter() - t) / len(X)
        return P2, P3, s2, s3


def accept(p, tau, g, crit_idx):
    c = int(p.argmax())
    if p[c] < tau[c]:
        return None
    if c not in CRITICAL and p[crit_idx].max() >= g:
        return None
    return c


class Controller:
    """Paces spend against the budget.

    Forecast = spent + sum_f remaining_f x mandatory_cost_f + remaining x optional_cost.
    remaining_f (objects left per file format) comes from the FREE manifest, so a
    late wave of expensive scans is anticipated, not discovered.  mandatory_cost_f
    (read + extraction) starts from the pilot's measured cost and is updated with a
    running mean; optional_cost (LLM) is an EMA over recent windows.
    Knob: the precision level demanded before trusting local models.  Over
    forecast -> lower it (fewer LLM calls); well under -> raise it (buy accuracy),
    never above the value-of-escalation ceiling nor below the floor.
    Hard stop: LLM calls are disabled whenever spent + forecast mandatory cost
    would exceed the usable budget; such docs go to human review instead."""

    def __init__(self, budget, remaining_by_fmt, prior_cost_by_fmt, start_level=3, reserve=0.10, window=100,
                 fixed=0.0, adapt=True, max_level=len(LEVELS) - 1):
        self.max_level = max_level; self.adapt = adapt; self.B = budget; self.usable = budget * (1 - reserve) - fixed
        self.rem = dict(remaining_by_fmt); self.level = start_level; self.window = window
        self.msum = {f: prior_cost_by_fmt.get(f, 0.0) * 20 for f in self.rem}   # prior worth 20 docs
        self.mcnt = {f: 20 for f in self.rem}
        self.spent = 0.0; self.done = 0; self.opt_win = 0.0; self.win_n = 0
        self.opt_ema = 0.0; self.trace = []; self.llm_enabled = True

    def charge(self, rs):
        self.spent += rs

    def mandatory_forecast(self):
        return sum(n * self.msum[f] / self.mcnt[f] for f, n in self.rem.items())

    def end_doc(self, fmt, mandatory_cost, optional_cost, dup=False):
        self.done += 1; self.win_n += 1; self.rem[fmt] -= 1; self.opt_win += optional_cost
        if not dup:
            self.msum[fmt] += mandatory_cost; self.mcnt[fmt] += 1
        mand = self.mandatory_forecast()
        self.llm_enabled = self.spent + 1.1 * mand < self.usable
        if self.win_n >= self.window:
            self.opt_ema = 0.5 * self.opt_ema + 0.5 * self.opt_win / self.win_n if self.trace else self.opt_win / self.win_n
            proj = self.spent + mand + sum(self.rem.values()) * self.opt_ema
            if not self.adapt:
                pass
            elif proj > self.usable and self.level > FLOOR_LEVEL:
                self.level -= 1
            elif proj < 0.80 * self.usable and self.level < self.max_level:
                self.level += 1
            self.trace.append(dict(done=self.done, spent=self.spent, projected=proj, level=self.level,
                                   P=LEVELS[self.level], llm_on=self.llm_enabled))
            self.opt_win = 0.0; self.win_n = 0


_CRIT_RX = {c: [re.compile(p) for p in RULES[c]] for c in CRITICAL if c in RULES}
RULE_DISAGREE_P = 0.2   # a rule is overruled when the fast model's top class differs and gives the rule's class < 0.2


def critical_evidence(text):
    """Critical classes whose anchor phrase appears anywhere in the text (all anchors, pruned or not)."""
    t = text.lower()
    return [c for c, rx in _CRIT_RX.items() if all(x.search(t) for x in rx)]


def local_decide(cas, text, p2, p3, li):
    """Tiers 1-3. Returns (pred or None, tier name, reached_tier3).

    Evidence guard (in addition to the probability guard): a non-critical label is
    never auto-accepted while the text carries a critical class's anchor phrase,
    and a rule is overruled when the fast model clearly disagrees.  Both send the
    document onwards instead of accepting.  Found by error analysis on the harder
    split (stapled pages, cross-class text); on train out-of-fold and the main
    test set it escalates only 0.2-0.3% more documents."""
    crit_idx = np.array(sorted(CRITICAL))
    ev = critical_evidence(text) if getattr(cas, "use_evidence_guard", True) else []
    h = rule_hits(text) if cas.use_rules else []
    if len(h) == 1 and h[0] in cas.rules_ok and (h[0] in CRITICAL or p2[crit_idx].max() < cas.g2[li]):
        disagree = int(p2.argmax()) != h[0] and p2[h[0]] < RULE_DISAGREE_P
        if not (getattr(cas, "use_evidence_guard", True) and (disagree or (h[0] not in CRITICAL and ev))):
            return h[0], "T1 rule", False
    a = accept(p2, cas.tau2[li], cas.g2[li], crit_idx)
    if a is not None and not (a not in CRITICAL and ev):
        return a, "T2 fast", False
    a = accept(p3, cas.tau3[li], cas.g3[li], crit_idx)
    if a is not None and not (a not in CRITICAL and ev):
        return a, "T3 strong", True
    return None, None, True


def fuse(c_llm, confident, p3):
    """Tier-4 acceptance: the LLM label is accepted if it is confident and either
    agrees with the strong local model, or the disagreement involves no critical
    class.  A disagreement touching a critical class goes to a human (protects
    critical recall at the cost of a small review queue)."""
    if c_llm is None or not confident:
        return None
    top = int(p3.argmax())
    if c_llm == top:
        return c_llm
    if c_llm in CRITICAL or (top in CRITICAL and p3[top] >= 0.30):
        return None
    return c_llm


def fit_ceiling(cas, X, y, ids, llm):
    """Value-of-escalation test on out-of-fold train predictions.  Raising the
    precision level from k-1 to k sends a 'band' of docs to the LLM.  That only
    pays if the LLM (fused as in production) gets MORE of that band right
    automatically than the local model did.  Docs the fused LLM sends to a human
    count as NOT auto-correct: they cost reviewer time, so they cannot be used to
    justify extra spend.  (v1 counted them as correct, which let a better LLM
    unlock a level that only grew the review queue: the non-monotonic result.)
    The controller may never go above the highest level that passes.  In
    production the LLM accuracy comes from running the real LLM on the
    human-verified pilot set."""
    rows = []
    prev = [local_decide(cas, X[i], cas.P2[i], cas.P3[i], 0)[0] for i in range(len(X))]
    ceiling = 0
    for k in range(1, len(LEVELS)):
        cur = [local_decide(cas, X[i], cas.P2[i], cas.P3[i], k)[0] for i in range(len(X))]
        band = [i for i in range(len(X)) if prev[i] is not None and cur[i] is None]
        if band:
            loc = float(np.mean([prev[i] == y[i] for i in band]))
            fl = [fuse(*llm.classify(ids[i], X[i], int(y[i])), cas.P3[i]) for i in band]
            llm_auto_correct = float(np.mean([f == y[i] for i, f in zip(band, fl)]))
            to_human = float(np.mean([f is None for f in fl]))
        else:
            loc = llm_auto_correct = to_human = float("nan")
        ok = (not band) or (len(band) < 5) or (llm_auto_correct >= loc)
        rows.append(dict(level=LEVELS[k], band=len(band), local_acc=loc, llm_fused_auto_correct=llm_auto_correct,
                         llm_to_human=to_human, allowed=bool(ok)))
        if not ok:
            break
        ceiling = k; prev = cur
    cas.max_level = max(FLOOR_LEVEL, ceiling)
    cas.ceiling_table = rows
    return cas.max_level


# OCR-quality gate.  Share of OCR'd words (4+ letters) that appear in the training
# vocabulary.  Fitted on TRAIN scans only: below 0.7 the fast model's out-of-fold
# accuracy is 0.26-0.60; at or above 0.7 it is 0.99-1.00.  7% of train scans fall
# below.  Such pages skip the local models (trained on readable text, they label
# garbage confidently) and go to the vision LLM.  Found by the real-LLM run:
# Gemini was 34% right on garbled-OCR text but 100% on the page images.
OCR_GARBAGE_Q = 0.7
_WORD = re.compile(r"[a-z]{4,}")


def ocr_quality(cas, text):
    if getattr(cas, "vocab", None) is None:
        cas.vocab = {w for w in cas.fast.v.vocabulary_ if " " not in w}
    toks = _WORD.findall(text.lower())
    return sum(w in cas.vocab for w in toks) / len(toks) if toks else 0.0


def _llm_cost(llm, est):
    u = getattr(llm, "last_usage", None)
    ti, to = u if u else est
    return ti * LLM_IN + to * LLM_OUT, bool(u)


def run_stream(cas, docs, P2, P3, s2, s3, llm, budget, prior_cost_by_fmt, start_level=3, use_llm=True,
               ocr_cost_mult=1.0, fixed=0.0, window=100, adapt=True, shock=None, injection_guard=True):
    """docs: list of dicts (path, sha256, label, text, secs, route, low_text, i) in stream order.

    shock(k) -> dict(ocr=mult, llm_price=mult) applied to the k-th doc of the stream
    (mid-run cost shocks for the controller tests).  Each output record carries
    its cost split (read / extract / local / llm), the raw LLM answer and a reason code."""
    manifest_fmt = Counter(d["fmt"] for d in docs)            # free: from the S3 inventory
    ctl = Controller(budget, manifest_fmt, prior_cost_by_fmt, start_level=min(start_level, cas.max_level),
                     window=window, fixed=fixed, adapt=adapt, max_level=cas.max_level)
    seen, out = {}, []
    for k, d in enumerate(docs):
        sh = shock(k) if shock else {}
        om = sh.get("ocr", ocr_cost_mult); pm = sh.get("llm_price", 1.0)
        rec = dict(path=d["path"], label=d["label"], fmt=d["fmt"], cost=0.0, tier=None, pred=None,
                   c_read=0.0, c_extract=0.0, c_local=0.0, c_llm=0.0, llm_pred=None, llm_mode=None,
                   metered=False, reason="")
        if d["sha256"] in seen:                       # tier 0: duplicate -> reuse label, no read
            rec.update(pred=seen[d["sha256"]], tier="T0 dedup", reason="duplicate")
            out.append(rec); ctl.end_doc(d["fmt"], 0.0, 0.0, dup=True); continue
        rec["c_read"] = S3_GET
        rec["c_extract"] = d["secs"] * CPU_PER_VCPU_SEC * (om if d["route"] == "ocr" else 1)
        rec["c_local"] = s2 * CPU_PER_VCPU_SEC
        c = rec["c_read"] + rec["c_extract"] + rec["c_local"]
        ctl.charge(c); rec["cost"] += c; mand = c
        i = d["i"]; li = ctl.level
        pred = tier = None; reason = ""
        if d["route"] == "error":
            tier, reason = "T5 human", "corrupt/unreadable file"
        elif d["low_text"] and d["route"] != "ocr":     # non-image file with no text: nothing a model can read
            tier, reason = "T5 human", "no text in a non-image file"
        elif d["low_text"] or (d["route"] == "ocr" and getattr(cas, "use_ocr_gate", True)
                               and ocr_quality(cas, d["text"]) < OCR_GARBAGE_Q):
            # scan with no readable text, or OCR that is mostly non-words -> show the vision LLM the page
            garbled = not d["low_text"]
            if use_llm and ctl.llm_enabled:
                p, ok = llm.classify(d["sha256"], d["text"], d["label"], vision=True, image_path=d.get("file", d["path"]),
                                     **({"content_hash": d["sha256"]} if isinstance(llm, L.ApiLLM) else {}))
                lc, met = _llm_cost(llm, L.vision_call_tokens()); lc *= pm
                ctl.charge(lc); rec["cost"] += lc; rec["c_llm"] += lc; rec["metered"] = met
                rec["llm_pred"], rec["llm_mode"] = p, "vision"
                pred, tier = (p, "T4 vision-LLM") if ok else (None, "T5 human")
                reason = ("garbled OCR; " if garbled else "") + ("vision LLM confident" if ok else "vision LLM unsure")
            else:
                tier, reason = "T5 human", ("garbled OCR" if garbled else "no text") + ("; LLM off (budget hard stop)" if use_llm else "; no LLM")
        else:
            pred, tier, reached3 = local_decide(cas, d["text"], P2[i], P3[i], li)
            if reached3:
                c3 = s3 * CPU_PER_VCPU_SEC; ctl.charge(c3); rec["cost"] += c3; rec["c_local"] += c3
            if pred is not None:
                reason = "local accept"
            elif injection_guard and L.injection_flag(d["text"]):
                tier, reason = "T5 human", "possible prompt injection"
            elif use_llm and ctl.llm_enabled:
                p, ok = llm.classify(d["sha256"], d["text"], d["label"])
                lc, met = _llm_cost(llm, L.text_call_tokens(d["text"])); lc *= pm
                ctl.charge(lc); rec["cost"] += lc; rec["c_llm"] += lc; rec["metered"] = met
                rec["llm_pred"], rec["llm_mode"] = p, "text"
                pred = fuse(p, ok, P3[i])
                tier = "T4 LLM" if pred is not None else "T5 human"
                reason = ("LLM confident, no critical clash" if pred is not None else
                          "LLM unsure" if not ok or p is None else "critical class in dispute")
            else:
                tier, reason = "T5 human", "LLM off (budget hard stop)" if use_llm else "no LLM"
        rec.update(pred=pred, tier=tier, level=LEVELS[li], reason=reason)
        seen[d["sha256"]] = pred
        out.append(rec); ctl.end_doc(d["fmt"], mand, rec["cost"] - mand)
    return out, ctl
