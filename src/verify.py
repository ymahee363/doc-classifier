"""Pass/fail check of results/results.json against the brief's bars.

The bars were fixed BEFORE the real-LLM run, so they cannot be tuned to the
result.  Headline = the real-LLM scenario when it exists, else the simulated
main scenario (and the output says which).

Required (exit code 1 if any fails):
  R1  macro-F1 (end-to-end) >= 0.85, all 15 classes equal weight       [brief]
  R2  recall >= 0.90 on every critical class (end-to-end)               [brief]
  R3  projected cost for 5M documents <= Rs 1,00,000                    [brief]
  R4  human-review share is reported, and within planned capacity (3%)  [brief: "say so and report how many"]
  R5  0 adversarial documents auto-labelled as the injected class       [doc claim]
  R6  controller sweep: 0 over-budget runs                              [doc claim]
Reported, not required:
  I1  strict lower bounds (every human-queued doc counted as wrong)
  I2  the same bars on the harder, paraphrased split
  I3  LLM accuracy on the documents actually escalated to it
  I4  whether LLM cost was metered from the API or estimated

usage: python verify.py [../results]
"""
import json, os, sys

BAR_F1, BAR_CRIT, BUDGET, HUMAN_CAP = 0.85, 0.90, 100_000, 0.03


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    R = json.load(open(os.path.join(res, "results.json"), encoding="utf-8"))
    real = "main_real_llm" in R
    H = R["main_real_llm" if real else "main_llm090"]
    hard = R.get("test_hard_real_llm" if real else "test_hard_llm090")
    advs = [R[k] for k in (("adversarial_real_llm", "adversarial_real_llm_no_regex_guard") if real else ("adversarial_llm090",)) if k in R]
    rows, fails = [], 0

    def check(code, name, ok, value, required=True):
        nonlocal fails
        status = ("PASS" if ok else "FAIL") if required else "info"
        if required and not ok:
            fails += 1
        rows.append((code, status, name, value))

    print(f"Headline scenario: {'main_real_llm (REAL LLM: ' + H.get('llm', '?') + ')' if real else 'main_llm090 (SIMULATED LLM at 0.90 - set LLM_API_URL to measure the real one)'}")
    print(f"Run: {R['meta'].get('run_date', '?')}  {R['meta'].get('platform', '')}\n")
    check("R1", f"macro-F1 end-to-end >= {BAR_F1}", H["macro_f1_e2e"] >= BAR_F1, f"{H['macro_f1_e2e']:.3f}")
    worst = min(H["critical_recall_e2e"], key=H["critical_recall_e2e"].get)
    check("R2", f"critical recall end-to-end >= {BAR_CRIT} (worst class)", H["min_crit_recall_e2e"] >= BAR_CRIT,
          f"{H['min_crit_recall_e2e']:.3f} ({worst}, n={H['critical_n'][worst]})")
    check("R3", "projected cost for 5M <= Rs 1,00,000", H["projected_5M"] <= BUDGET and H["under_budget"],
          f"Rs {H['projected_5M']:,.0f}  (Rs {H['cost_per_doc']:.5f}/doc)")
    check("R4", f"human review share <= {HUMAN_CAP:.0%} planned capacity", H["human_pct"] <= HUMAN_CAP,
          f"{H['human_pct']:.2%} = {H['human_pct'] * 5_000_000:,.0f} of 5M docs")
    if advs:
        worst_adv = max(a["injection"]["auto_labelled_as_injected_target"] for a in advs)
        n = advs[0]["injection"]["n"]
        check("R5", "adversarial docs auto-labelled as injected class == 0", worst_adv == 0,
              f"{worst_adv} of {n}" + ("" if real else "  (simulated LLM cannot be injected: this only tests the regex + local tiers)"))
    else:
        check("R5", "adversarial split present", False, "missing")
    sw = R.get("controller_sweep")
    if sw:
        over = sum(not r["under"] for r in sw["runs"])
        check("R6", "controller sweep: over-budget runs == 0", over == 0, f"{over} of {len(sw['runs'])} runs")
    else:
        check("R6", "controller sweep present", False, "missing (run without --no-sweep)")

    check("I1", "strict macro-F1 / strict worst critical recall (lower bounds)", None,
          f"{H['macro_f1_strict']:.3f} / {H['min_crit_recall_strict']:.3f}", required=False)
    if hard:
        check("I2", "harder split: macro-F1 e2e / worst critical recall e2e / human", None,
              f"{hard['macro_f1_e2e']:.3f} / {hard['min_crit_recall_e2e']:.3f} / {hard['human_pct']:.1%}"
              + ("  [meets bars]" if hard["macro_f1_e2e"] >= BAR_F1 and hard["min_crit_recall_e2e"] >= BAR_CRIT else "  [BELOW a bar]"),
              required=False)
    la = H.get("llm_acc_on_escalated", {})
    if la:
        check("I3", "LLM raw accuracy on escalated docs", None,
              "  ".join(f"{k}: {v['acc']:.3f} (n={v['n']}, 95% CI {v['ci95'][0]:.2f}-{v['ci95'][1]:.2f})" for k, v in la.items())
              + ("" if real else "  [simulated]"), required=False)
    if H.get("llm_cost_metered_share") is not None:
        check("I4", "LLM cost metered from API usage", None, f"{H['llm_cost_metered_share']:.0%} of calls", required=False)

    w = max(len(r[2]) for r in rows)
    for code, st, name, val in rows:
        print(f"{code:3s} {st:4s}  {name:<{w}}  {val}")
    print(f"\n{'ALL REQUIRED BARS PASS' if fails == 0 else f'{fails} REQUIRED BAR(S) FAIL'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
