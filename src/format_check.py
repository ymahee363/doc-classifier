"""Format coverage check for the brief's formats missing from the synthetic test set: MSG, CSV, ZIP.

Real test documents are converted (EML -> Outlook MSG, XLSX/TXT -> CSV, PDF/JPG/TIFF -> inside a
ZIP), then each copy is extracted and classified by the trained local tiers (no LLM) and compared
with the original file.  Writes results/format_check.md.

    cd src && python format_check.py
"""
import csv, email, os, pickle, random, sys, tempfile, zipfile
from email import policy

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
import pipeline as PL
from classes import CLASS_NAMES, CRITICAL
from extract import extract
from test_core import make_ole   # minimal OLE writer (no library writes new .msg files)

N_PER = 3   # converted docs per (class, conversion) when available


def to_msg(src, out):
    m = email.message_from_bytes(open(src, "rb").read(), policy=policy.default)
    body = m.get_body(preferencelist=("plain", "html"))
    text = body.get_content() if body else ""
    open(out, "wb").write(make_ole([("__substg1.0_0037001F", str(m["subject"] or "").encode("utf-16-le")),
                                    ("__substg1.0_1000001F", text.encode("utf-16-le"))]))


def to_csv(src, out):
    if src.endswith(".xlsx"):
        import openpyxl
        ws = openpyxl.load_workbook(src, read_only=True, data_only=True).worksheets[0]
        rows = [["" if v is None else v for v in r] for r in ws.iter_rows(values_only=True)]
    else:
        rows = [[l] for l in open(src, encoding="utf-8", errors="ignore").read().splitlines()]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)


def to_zip(src, out):
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(src, "scan/" + os.path.basename(src))
        z.writestr("cover_note.txt", "Documents attached as requested.")


CONVERSIONS = {"msg": (("eml",), to_msg), "csv": (("xlsx", "txt"), to_csv),
               "zip": (("pdf_digital", "pdf_scan", "jpg", "tiff"), to_zip)}


def classify(cas, e, li):
    """Local tiers as in run_stream: no text or garbled OCR escalates (to the vision LLM there)."""
    text = e["text"]
    if e["low_text"] or (e["route"] == "ocr" and PL.ocr_quality(cas, text) < PL.OCR_GARBAGE_Q):
        return None, "escalate"
    p2, p3, _, _ = cas.local_scores([text])
    pred, tier, _ = PL.local_decide(cas, text, p2[0], p3[0], li)
    return pred, tier or "escalate"


def main():
    cas = pickle.load(open(os.path.join(HERE, "..", "cache", "cascade.pkl"), "rb"))["cas"]
    li = cas.max_level
    man = [r for r in csv.DictReader(open(os.path.join(HERE, "..", "data", "manifest.csv"), encoding="utf-8"))
           if r["split"] == "test"]
    rng = random.Random(7)
    rows = []
    with tempfile.TemporaryDirectory() as d:
        for kind, (fmts, conv) in CONVERSIONS.items():
            for c in range(len(CLASS_NAMES)):
                pool = [r for r in man if r["fmt"] in fmts and int(r["label"]) == c]
                for r in rng.sample(pool, min(N_PER, len(pool))):
                    src = os.path.join(HERE, r["path"])
                    out = os.path.join(d, f"{kind}_{len(rows)}.{kind}")
                    conv(src, out)
                    eo, ec = extract(src), extract(out)
                    po, to = classify(cas, eo, li)
                    pc, tc = classify(cas, ec, li)
                    rows.append(dict(kind=kind, src_fmt=r["fmt"], label=c, sniffed=ec["sniffed"], route=ec["route"],
                                     same_pred=(po == pc), pred=pc, tier=tc,
                                     words_o=len(eo["text"].split()), words_c=len(ec["text"].split())))
    o = ["# Format check: MSG, CSV, ZIP (formats in the brief, absent from the synthetic test set)\n",
         f"Real test documents converted to each format, then extracted and classified by the trained local tiers "
         f"(no LLM; precision level {PL.LEVELS[li]}). Up to {N_PER} documents per class per conversion. "
         "'Escalated' documents would go to the LLM or a reviewer in the full pipeline.\n",
         "| Converted to | From | Docs | Classes | Type sniffed correctly | Same decision as original | Auto-labelled | Auto-label accuracy | Escalated |",
         "|---|---|---|---|---|---|---|---|---|"]
    for kind, (fmts, _) in CONVERSIONS.items():
        R = [r for r in rows if r["kind"] == kind]
        auto = [r for r in R if r["pred"] is not None]
        acc = np.mean([r["pred"] == r["label"] for r in auto]) if auto else float("nan")
        o.append(f"| {kind.upper()} | {', '.join(fmts)} | {len(R)} | {len({r['label'] for r in R})} | "
                 f"{np.mean([r['sniffed'] == kind for r in R]):.0%} | {np.mean([r['same_pred'] for r in R]):.0%} | "
                 f"{len(auto)} | {acc:.3f} | {len(R) - len(auto)} |")
    wrong = [r for r in rows if r["pred"] is not None and r["pred"] != r["label"]]
    o.append(f"\nWrong automatic labels: {len(wrong)}" + "".join(
        f"\n* {r['kind']} from {r['src_fmt']}: {CLASS_NAMES[r['label']]} -> {CLASS_NAMES[r['pred']]}" for r in wrong))
    o.append("\nMSG files are built with a minimal OLE writer (tests/test_core.py: make_ole) because no Python "
             "library writes new Outlook files; the reader uses olefile and the standard MAPI property streams "
             "(subject 0x0037, body 0x1000, attachment names 0x3707/0x3704). ZIP: the largest document inside "
             "(max 50 MB, one level of nesting) is unpacked and extracted like any other file, OCR included.")
    open(os.path.join(HERE, "..", "results", "format_check.md"), "w", encoding="utf-8").write("\n".join(o) + "\n")
    print("\n".join(o))


if __name__ == "__main__":
    main()
