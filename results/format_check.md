# Format check: MSG, CSV, ZIP (formats in the brief, absent from the synthetic test set)

Real test documents converted to each format, then extracted and classified by the trained local tiers (no LLM; precision level 0.93). Up to 3 documents per class per conversion. 'Escalated' documents would go to the LLM or a reviewer in the full pipeline.

| Converted to | From | Docs | Classes | Type sniffed correctly | Same decision as original | Auto-labelled | Auto-label accuracy | Escalated |
|---|---|---|---|---|---|---|---|---|
| MSG | eml | 36 | 14 | 100% | 100% | 36 | 1.000 | 0 |
| CSV | xlsx, txt | 39 | 14 | 100% | 100% | 39 | 1.000 | 0 |
| ZIP | pdf_digital, pdf_scan, jpg, tiff | 45 | 15 | 100% | 100% | 42 | 1.000 | 3 |

Wrong automatic labels: 0

MSG files are built with a minimal OLE writer (tests/test_core.py: make_ole) because no Python library writes new Outlook files; the reader uses olefile and the standard MAPI property streams (subject 0x0037, body 0x1000, attachment names 0x3707/0x3704). ZIP: the largest document inside (max 50 MB, one level of nesting) is unpacked and extracted like any other file, OCR included.
