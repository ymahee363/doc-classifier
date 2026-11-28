"""Synthesise a representative sample of the bucket as real files.

* Class prevalence follows classes.PREVALENCE; file-format mix matches the free
  S3 manifest (PDF 45% [~65% digital / 35% scanned], JPG 18%, TIFF 10% ...).
  The class x format joint is fitted with iterative proportional fitting so
  that, e.g., ID proofs are mostly phone photos and bank statements mostly PDFs.
* Train and test use disjoint templates (6 train / 2 test per class).
* Scans are rendered, rotated, blurred, noised and JPEG-compressed; ~6% are
  degraded so badly that OCR yields almost nothing ("no readable text").
* ~4% of the test stream are exact byte duplicates (exercises checksum dedup).

usage: python gen_data.py --out ../data --n-train 3000 --n-test 3600 --seed 7
"""
import argparse, csv, hashlib, io, os, random, shutil
from email.message import EmailMessage

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
import docx, openpyxl, pptx
from pptx.util import Inches, Pt

from classes import CLASS_NAMES, N_CLASSES, PREVALENCE, synth_text, synth_text_hard, synth_adversarial

FORMATS = ["pdf_digital", "pdf_scan", "jpg", "tiff", "docx", "png", "eml", "xlsx", "txt", "pptx", "rtf"]
FMT_SHARE = [29.25, 15.75, 18, 10, 8, 6, 5, 4, 2, 1.5, 0.5]
EXT = {"pdf_digital": "pdf", "pdf_scan": "pdf", "jpg": "jpg", "tiff": "tiff", "docx": "docx",
       "png": "png", "eml": "eml", "xlsx": "xlsx", "txt": "txt", "pptx": "pptx", "rtf": "rtf"}
TRAIN_T, TEST_T = range(0, 6), range(6, 8)
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
         "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/times.ttf", "C:/Windows/Fonts/verdana.ttf",
         "C:/Windows/Fonts/georgia.ttf", "C:/Windows/Fonts/cour.ttf",
         "/Library/Fonts/Arial.ttf", "/System/Library/Fonts/Supplemental/Times New Roman.ttf"]
FONTS = [f for f in FONTS if os.path.exists(f)]
if not FONTS:
    raise SystemExit("No TrueType fonts found: install DejaVu/Liberation fonts or edit FONTS in gen_data.py")


def joint_class_format():
    """Prior affinities (domain experience) -> IPF to match both marginals."""
    A = np.full((N_CLASSES, len(FORMATS)), 0.3)
    f = {k: i for i, k in enumerate(FORMATS)}
    bump = {0: {"pdf_digital": 6, "xlsx": 4, "eml": 3, "pdf_scan": 1.5},
            1: {"docx": 6, "pdf_digital": 3, "pdf_scan": 3, "rtf": 2, "tiff": 1.5},
            2: {"jpg": 8, "png": 5, "pdf_scan": 2, "tiff": 1},
            3: {"jpg": 8, "png": 5, "pdf_scan": 2, "tiff": 1},
            4: {"pdf_scan": 5, "tiff": 4, "jpg": 2, "docx": 1},
            5: {"pdf_digital": 6, "eml": 4, "jpg": 1.5, "txt": 1},
            6: {"pdf_digital": 7, "pdf_scan": 1.5},
            7: {"tiff": 6, "pdf_scan": 5, "docx": 1.5},
            8: {"pdf_scan": 5, "tiff": 3, "jpg": 2},
            9: {"pdf_digital": 6, "eml": 5},
            10: {"jpg": 6, "pdf_scan": 3, "png": 2},
            11: {"jpg": 6, "pdf_scan": 3, "png": 2},
            12: {"pdf_scan": 4, "docx": 3, "tiff": 2, "pptx": 1},
            13: {"pdf_digital": 6, "xlsx": 2, "txt": 1.5},
            14: {"pdf_digital": 5, "xlsx": 4, "pptx": 3, "docx": 1}}
    for c, d in bump.items():
        for k, v in d.items():
            A[c, f[k]] = v
    rt = np.array(PREVALENCE) / sum(PREVALENCE)
    ct = np.array(FMT_SHARE) / sum(FMT_SHARE)
    for _ in range(200):
        A *= (rt / A.sum(1))[:, None]
        A *= (ct / A.sum(0))[None, :]
    return A / A.sum()


# ---------------------------------------------------------------- rendering
def render_image(lines, r, card=False, severe=False, extra_blur=0.0):
    W, H = (1012, 638) if card else (1000, 1414)
    img = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(img)
    fs = r.randint(24, 30) if card else r.randint(17, 22)
    font = ImageFont.truetype(r.choice(FONTS), fs)
    y = r.randint(20, 50)
    for ln in lines:
        x = r.randint(25, 60)
        # wrap long lines
        while ln:
            cut = len(ln)
            while dr.textlength(ln[:cut], font=font) > W - x - 20 and cut > 10:
                cut -= 5
            dr.text((x, y), ln[:cut], fill=r.randint(0, 60), font=font)
            ln = ln[cut:]
            y += int(fs * 1.45)
            if y > H - 40:
                break
        if y > H - 40:
            break
    img = img.rotate(r.uniform(-2.5, 2.5), expand=False, fillcolor=255, resample=Image.BICUBIC)
    blur = r.uniform(2.6, 3.6) if severe else r.uniform(0, 0.9 + extra_blur)
    if severe:
        img = img.resize((W // 3, H // 3)).resize((W, H))
    img = img.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(img).astype(np.float32)
    a = a * r.uniform(0.75, 1.0) + r.uniform(0, 40) + np.random.default_rng(r.randint(0, 1 << 30)).normal(0, r.uniform(3, 14), a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def write_doc(path, fmt, lines, r, cls, severe_rate=0.06, extra_blur=0.0):
    card = cls in (2, 3)
    if fmt in ("jpg", "png", "tiff", "pdf_scan"):
        severe = r.random() < severe_rate
        img = render_image(lines, r, card=card, severe=severe, extra_blur=extra_blur)
        if fmt == "jpg":
            img.save(path, "JPEG", quality=r.randint(35, 85))
        elif fmt == "png":
            img.save(path, "PNG")
        elif fmt == "tiff":
            img.save(path, "TIFF", compression="tiff_lzw")
        else:
            buf = io.BytesIO(); img.save(buf, "JPEG", quality=r.randint(40, 80)); buf.seek(0)
            c = canvas.Canvas(path, pagesize=A4)
            c.drawImage(ImageReader(buf), 0, 0, *A4)
            c.showPage(); c.save()
        return severe
    if fmt == "pdf_digital":
        c = canvas.Canvas(path, pagesize=A4)
        y = 800
        c.setFont(r.choice(["Helvetica", "Times-Roman", "Courier"]), r.choice([9, 10, 11]))
        for ln in lines:
            c.drawString(40, y, ln[:110]); y -= 15
            if y < 40:
                c.showPage(); y = 800
        c.showPage(); c.save()
    elif fmt == "docx":
        d = docx.Document()
        for ln in lines:
            d.add_paragraph(ln)
        d.save(path)
    elif fmt == "eml":
        m = EmailMessage()
        m["From"] = "alerts@" + r.choice(["bank", "hr", "noreply", "statements"]) + ".example.in"
        m["To"] = "customer@example.in"
        m["Subject"] = lines[1] if len(lines) > 1 else lines[0]
        m.set_content("Dear Customer,\n\n" + "\n".join(lines) + "\n\nRegards")
        open(path, "wb").write(bytes(m))
    elif fmt == "xlsx":
        wb = openpyxl.Workbook(); ws = wb.active
        for ln in lines:
            ws.append(ln.split(": ", 1) if ": " in ln else [ln])
        wb.save(path)
    elif fmt == "txt":
        open(path, "w", encoding="utf-8").write("\n".join(lines))
    elif fmt == "pptx":
        p = pptx.Presentation()
        for i in range(0, len(lines), 8):
            s = p.slides.add_slide(p.slide_layouts[6])
            tb = s.shapes.add_textbox(Inches(0.5), Inches(0.5), Inches(9), Inches(6)).text_frame
            tb.text = "\n".join(lines[i:i + 8])
            for para in tb.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(14)
        p.save(path)
    elif fmt == "rtf":
        body = "\\par\n".join(l.replace("\\", "") for l in lines)
        open(path, "w", encoding="utf-8").write("{\\rtf1\\ansi\\deff0 {\\fonttbl {\\f0 Times;}}\\f0\\fs22 " + body + "}")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data")
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-test", type=int, default=3600)
    ap.add_argument("--n-hard", type=int, default=1200, help="harder, paraphrased test split (0 to skip)")
    ap.add_argument("--n-adv", type=int, default=60, help="prompt-injection split (0 to skip)")
    ap.add_argument("--dup-rate", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    r = random.Random(a.seed); np.random.seed(a.seed)
    J = joint_class_format().ravel()
    rows = []
    base = dict(no_title=0, distractor="", severe=0, stapled="", target="", evasive="")
    for split, n, temps in (("train", a.n_train, TRAIN_T), ("test", a.n_test, TEST_T), ("test_hard", a.n_hard, TEST_T)):
        if n <= 0:
            continue
        d = os.path.join(a.out, split); os.makedirs(d, exist_ok=True)
        n_unique = int(n * (1 - a.dup_rate)) if split == "test" else n
        cells = np.random.choice(len(J), size=n_unique, p=J)
        for i, cell in enumerate(cells):
            c, fi = divmod(int(cell), len(FORMATS))
            fmt = FORMATS[fi]
            t = r.choice(list(temps))
            hard = split == "test_hard"
            lines, meta = synth_text_hard(c, t, r) if hard else synth_text(c, t, r)
            path = os.path.join(d, f"{split}_{i:05d}.{EXT[fmt]}")
            severe = write_doc(path, fmt, lines, r, c, severe_rate=0.10 if hard else 0.06, extra_blur=0.6 if hard else 0.0)
            rows.append({**base, "path": path, "split": split, "label": c, "template": t, "fmt": fmt,
                         "no_title": int(meta["no_title"]), "distractor": "" if meta["distractor"] is None else meta["distractor"],
                         "severe": int(severe), "stapled": "" if meta.get("stapled") is None else meta["stapled"]})
        if split == "test":   # exact duplicates: same bytes, new object key
            uniq = [x for x in rows if x["split"] == "test"]
            for j in range(n - n_unique):
                src = r.choice(uniq)
                dst = os.path.join(d, f"test_dup{j:04d}.{src['path'].rsplit('.',1)[1]}")
                shutil.copy(src["path"], dst)
                rows.append({**src, "path": dst})
    if a.n_adv > 0:            # prompt-injection docs: every class, text-bearing formats + clean scans
        d = os.path.join(a.out, "adversarial"); os.makedirs(d, exist_ok=True)
        adv_fmts = ["pdf_digital", "docx", "txt", "eml", "jpg"]
        for i in range(a.n_adv):
            c = i % N_CLASSES; fmt = adv_fmts[i % len(adv_fmts)]
            lines, meta = synth_adversarial(c, r)
            path = os.path.join(d, f"adversarial_{i:05d}.{EXT[fmt]}")
            write_doc(path, fmt, lines, r, c, severe_rate=0.0)
            rows.append({**base, "path": path, "split": "adversarial", "label": c, "template": 6, "fmt": fmt,
                         "no_title": int(meta["no_title"]), "target": meta["target"], "evasive": meta["evasive"]})
    for x in rows:               # the free manifest: size + checksum
        b = open(x["path"], "rb").read()
        x["size"] = len(b); x["sha256"] = hashlib.sha256(b).hexdigest()
        x["path"] = x["path"].replace("\\", "/")
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} docs -> {a.out}/manifest.csv")


if __name__ == "__main__":
    main()
