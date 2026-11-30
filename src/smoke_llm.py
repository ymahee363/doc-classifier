"""20-document smoke test of the real LLM endpoint, before the full run.

Checks the endpoint answers, replies parse, usage is metered, the cache works,
one vision call works, and prints accuracy and Rs/doc at the brief's rates.
Uses freshly synthesised text (no dataset needed).  Costs ~Rs 0.5.

usage: LLM_API_URL=... LLM_API_KEY=... LLM_MODEL=... python smoke_llm.py [--n 20] [--no-vision]
"""
import argparse, os, random, tempfile, time

import llm as L
from classes import CLASS_NAMES, N_CLASSES, synth_text_hard


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=20); ap.add_argument("--no-vision", action="store_true")
    a = ap.parse_args()
    api = L.from_env()
    if api is None:
        raise SystemExit("Set LLM_API_URL (and LLM_API_KEY, LLM_MODEL) first.")
    r = random.Random(3)
    ok = parsed = conf = 0; rs = 0.0; t0 = time.time()
    for i in range(a.n):
        c = i % N_CLASSES
        lines, _ = synth_text_hard(c, 6 + i % 2, r)
        p, cf = api.classify(f"smoke{i}", "\n".join(lines).lower(), None)
        u = api.last_usage
        rs += (u[0] * L.LLM_IN + u[1] * L.LLM_OUT) if u else 0
        parsed += p is not None; ok += p == c; conf += cf
        err = f"  ERROR {api.last_error}" if p is None and api.last_error else ""
        api.last_error = None
        print(f"{i:2d} true={CLASS_NAMES[c]:<30s} llm={CLASS_NAMES[p] if p is not None else 'UNPARSEABLE':<30s} conf={'high' if cf else 'low '} usage={u} raw={api.last_raw!r}{err}")
    print(f"\ntext: parsed {parsed}/{a.n}, correct {ok}/{a.n}, confident {conf}/{a.n}, Rs/call {rs / a.n:.5f} at brief rates, {time.time() - t0:.1f}s")
    hits0 = api.cache_hits
    lines, _ = synth_text_hard(0, 6, random.Random(3))
    api.classify("again", "\n".join(lines).lower(), None)
    print(f"cache: repeat call served from cache = {api.cache_hits > hits0}")
    if not a.no_vision:
        from gen_data import render_image
        lines, _ = synth_text_hard(2, 6, random.Random(5))
        p = os.path.join(tempfile.mkdtemp(), "card.jpg")
        render_image(lines, random.Random(5), card=True).save(p, "JPEG")
        c, cf = api.classify("vision", "", None, vision=True, image_path=p)
        print(f"vision ({api.vision_model}): true=Proof of Identity llm={CLASS_NAMES[c] if c is not None else 'NONE'} conf={cf} usage={api.last_usage} raw={api.last_raw!r}")
    print("\n", api.stats())


if __name__ == "__main__":
    main()
