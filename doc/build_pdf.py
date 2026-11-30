"""Render the submission PDF: Parts 1-2 (design_prototype.html) followed by Part 3,
the two-page approach doc (approach.html). Needs Chrome/Chromium and pymupdf.

    cd doc && python build_pdf.py   # edit design_prototype.html / approach.html / style.css, then rebuild
"""
import os, shutil, subprocess, sys
import pymupdf as fitz

D = os.path.dirname(os.path.abspath(__file__))
CHROME = os.environ.get("CHROME") or shutil.which("chrome") or shutil.which("chromium") or shutil.which("google-chrome") \
    or r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def render(name):
    src, out = os.path.join(D, name + ".html"), os.path.join(D, name + ".pdf")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out}", "file:///" + src.replace(os.sep, "/")],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return fitz.open(out)


parts, approach = render("design_prototype"), render("approach")
if len(approach) != 2:
    sys.exit(f"approach doc must be exactly 2 pages, got {len(approach)}")
merged = fitz.open()
merged.insert_pdf(parts)
merged.insert_pdf(approach)
merged.set_metadata({"title": "IDFY Assignment - Mahendra Yadav", "author": "Mahendra Yadav"})
out = os.path.join(D, "..", "IDFY_Assignment_Mahendra_Yadav.pdf")
merged.save(out)
print(f"Parts 1-2: {len(parts)} pages, Part 3 approach doc: {len(approach)} pages -> {os.path.normpath(out)} ({len(merged)} pages)")
