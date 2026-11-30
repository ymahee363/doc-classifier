"""Tier-1 content extraction: native text for digital formats, OCR for scans.

Returns text plus *measured* compute seconds and OCR diagnostics.  Only the
first page (first 2 for PDFs with a text layer) is read: document type is
almost always decidable from page 1, and OCR cost is linear in pages.
"""
import email, io, re, time, zipfile
from email import policy

import pymupdf as fitz
import numpy as np
import os, shutil
import pytesseract
from PIL import Image, ImageFilter, ImageOps

# Find the tesseract binary: $TESSERACT_CMD, PATH, or the default Windows install.
_tc = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
if not _tc:
    for _p in ("C:/Program Files/Tesseract-OCR/tesseract.exe", "C:/Program Files (x86)/Tesseract-OCR/tesseract.exe"):
        if os.path.exists(_p):
            _tc = _p
if _tc:
    pytesseract.pytesseract.tesseract_cmd = _tc

MIN_TEXT_LAYER = 50     # chars; fewer => treat PDF as scanned
MIN_OCR_CHARS = 40      # chars; fewer after both OCR passes => "no readable text"
OCR_MAX_SIDE = 1700     # px; ~150-200 DPI for A4 - enough for classification
fitz.TOOLS.mupdf_display_errors(False)


def _prep(img, strong=False):
    g = ImageOps.grayscale(img)
    if max(g.size) > OCR_MAX_SIDE:
        s = OCR_MAX_SIDE / max(g.size)
        g = g.resize((int(g.width * s), int(g.height * s)))
    g = g.filter(ImageFilter.MedianFilter(3 if not strong else 5))
    g = ImageOps.autocontrast(g, cutoff=1)
    if strong:  # Otsu-like global threshold
        a = np.asarray(g)
        t = a.mean() - a.std() * 0.5
        g = Image.fromarray(((a > t) * 255).astype(np.uint8))
    return g


def ocr(img):
    """Two-pass OCR: cheap pass first, stronger preprocessing only if needed."""
    passes = 0
    txt = pytesseract.image_to_string(_prep(img), config="--oem 1 --psm 3")
    passes += 1
    if len(txt.strip()) < MIN_OCR_CHARS:
        txt2 = pytesseract.image_to_string(_prep(img, strong=True), config="--oem 1 --psm 6")
        passes += 1
        if len(txt2.strip()) > len(txt.strip()):
            txt = txt2
    return txt, passes


def sniff(path, ext):
    """Type from the first bytes, not the name: archives hold mislabelled files.
    Falls back to the extension when the content is not recognised."""
    try:
        with open(path, "rb") as fh:
            h = fh.read(2048)
    except OSError:
        return ext
    if h.startswith(b"%PDF"): return "pdf"
    if h.startswith(bytes.fromhex("d0cf11e0a1b11ae1")): return "msg"   # OLE compound file (Outlook .msg)
    if h.startswith(b"\x89PNG"): return "png"
    if h.startswith(b"\xff\xd8\xff"): return "jpg"
    if h[:4] in (b"II*\x00", b"MM\x00*"): return "tiff"
    if h.startswith(b"{\\rtf"): return "rtf"
    if h.startswith(b"PK\x03\x04"):
        try:
            names = zipfile.ZipFile(path).namelist()
        except Exception:
            return ext
        if any(n.startswith("word/") for n in names): return "docx"
        if any(n.startswith("xl/") for n in names): return "xlsx"
        if any(n.startswith("ppt/") for n in names): return "pptx"
        return "zip"
    if ext in ("pdf", "jpg", "jpeg", "png", "tif", "tiff", "docx", "xlsx", "pptx", "zip") and h and printable_share(h.decode("utf-8", "ignore")) > 0.9:
        low = h[:600].decode("utf-8", "ignore").lower()
        return "eml" if ("from:" in low and "subject:" in low) else "txt"
    return ext


def printable_share(t):
    t = t[:4000]
    return sum(c.isprintable() or c in "\n\r\t" for c in t) / max(1, len(t))


def _is_ole(path):
    with open(path, "rb") as fh:
        return fh.read(8) == bytes.fromhex("d0cf11e0a1b11ae1")


def _msg_text(path):
    """Outlook .msg (OLE): subject, plain-text body and attachment names from the MAPI property streams."""
    import olefile
    with olefile.OleFileIO(path) as o:
        def prop(tag, prefix=()):
            for suffix, enc in (("001F", "utf-16-le"), ("001E", "latin-1")):
                name = list(prefix) + ["__substg1.0_" + tag + suffix]
                if o.exists("/".join(name)):
                    return o.openstream(name).read().decode(enc, "ignore").rstrip(chr(0))
            return ""
        text = prop("0037") + chr(10) + prop("1000")
        attach = sorted({e[0] for e in o.listdir() if len(e) > 1 and e[0].startswith("__attach")})
        text += chr(10) + " ".join(prop("3707", [a]) or prop("3704", [a]) for a in attach)
    return text


ZIP_MAX_MEMBER = 50 * 2**20   # skip members over 50 MB (zip bombs); one level of nesting only
_ZIP_DOC_EXT = ("pdf", "jpg", "jpeg", "png", "tif", "tiff", "docx", "xlsx", "pptx", "eml", "msg", "rtf", "txt", "csv")


def _zip_member(path, depth):
    import tempfile
    if depth >= 1:
        return None
    z = zipfile.ZipFile(path)
    cands = [i for i in z.infolist() if not i.is_dir() and 0 < i.file_size <= ZIP_MAX_MEMBER
             and i.filename.rsplit(".", 1)[-1].lower() in _ZIP_DOC_EXT]
    if not cands:
        return None
    m = max(cands, key=lambda i: i.file_size)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "member." + m.filename.rsplit(".", 1)[-1].lower())
        with open(out, "wb") as fh:
            fh.write(z.read(m))
        return extract(out, _depth=depth + 1)


def extract(path, _depth=0):
    """-> dict(text, route, secs, ocr_passes, pages_ocr, img_size, sniffed)"""
    t0 = time.perf_counter()
    ext = sniff(path, path.rsplit(".", 1)[-1].lower())
    route, passes, text, img_size = "native", 0, "", None
    try:
        if ext == "pdf":
            doc = fitz.open(path)
            text = "\n".join(doc[i].get_text() for i in range(min(2, len(doc))))
            if len(text.strip()) < MIN_TEXT_LAYER:
                route = "ocr"
                pix = doc[0].get_pixmap(dpi=150, colorspace=fitz.csGRAY)
                img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
                img_size = img.size
                text, passes = ocr(img)
        elif ext in ("jpg", "jpeg", "png", "tif", "tiff"):
            route = "ocr"
            img = Image.open(path)
            img_size = img.size
            text, passes = ocr(img)
        elif ext == "docx":
            import docx
            d = docx.Document(path)
            text = "\n".join(p.text for p in d.paragraphs)
            for tb in d.tables:
                for row in tb.rows:
                    text += "\n" + " ".join(c.text for c in row.cells)
        elif ext == "msg" and _is_ole(path):
            text = _msg_text(path)
        elif ext in ("eml", "msg"):
            m = email.message_from_bytes(open(path, "rb").read(), policy=policy.default)
            body = m.get_body(preferencelist=("plain", "html"))
            text = f"{m['subject']}\n" + (body.get_content() if body else "")
            text += "\n" + " ".join(p.get_filename() or "" for p in m.iter_attachments())
        elif ext == "xlsx":
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            ws = wb.worksheets[0]
            rows = []
            for i, row in enumerate(ws.iter_rows(values_only=True)):
                if i >= 80:
                    break
                rows.append(" ".join(str(v) for v in row if v is not None))
            text = "\n".join(rows)
        elif ext == "pptx":
            import pptx
            p = pptx.Presentation(path)
            text = "\n".join(sh.text_frame.text for s in list(p.slides)[:5] for sh in s.shapes if sh.has_text_frame)
        elif ext == "rtf":
            raw = open(path, errors="ignore").read()
            text = re.sub(r"\\[a-z]+-?\d* ?|[{}]", " ", raw).replace("\\par", "\n")
        elif ext in ("txt", "csv"):
            text = open(path, errors="ignore").read()
        elif ext == "zip":   # unpack the largest document inside and extract it like any other file
            inner = _zip_member(path, _depth)
            if inner is not None:
                text, route, passes, img_size = inner["text"], inner["route"], inner["ocr_passes"], inner["img_size"]
    except Exception as e:  # corrupt / unsupported -> human review downstream
        route = "error"
        text = ""
    if text and printable_share(text) < 0.85:   # binary junk decoded as text: nothing to classify
        text = ""
    secs = time.perf_counter() - t0
    return dict(text=text, route=route, secs=secs, ocr_passes=passes, img_size=img_size, sniffed=ext,
                low_text=(len(text.strip()) < MIN_OCR_CHARS))
