# Real-document check set

Synthetic results show the design works; this folder holds the evidence that it
works on documents nobody generated. Its results are reported **separately**
(`results/results_real.json`) and never mixed into the synthetic numbers.

## Rules (non-negotiable)

* **Public specimens only.** Use government/bank sample formats, blank or
  specimen forms, published annual reports, and documents you create yourself
  (e.g. your own fake-filled form, printed and photographed).
* **Never real customer data, and never anyone else's personal documents.**
  Don't commit or send to an external LLM anything with a real person's
  PAN, Aadhaar, account number or address. Redact or fill with dummy values.
* Keep a note of the source URL of every file in `sources.csv`
  (`path,source_url,notes`) so a grader can check provenance.

## Layout

One folder per class id (or a `labels.csv` with `path,label`):

| id | class | critical | target n | where to look for specimens |
|---|---|---|---|---|
| 0 | Bank Statement | | 10 | bank "sample statement" PDFs; your own statement with numbers redacted |
| 1 | Legal Contract | yes | 40 | model agreements (rent, NDA, loan agreement templates) from law/govt portals |
| 2 | Proof of Identity | yes | 40 | UIDAI / Income Tax / Passport Seva specimen images; self-made dummy cards |
| 3 | Proof of Address | | 10 | ECI voter-ID specimen, DL specimen, Aadhaar back-side specimen |
| 4 | Loan Application Form | | 10 | blank loan application forms published by banks |
| 5 | Salary Slip | | 10 | payslip templates, filled with dummy values |
| 6 | ITR | yes | 40 | ITR-V / ITR form PDFs from the Income Tax portal, filled with dummy values |
| 7 | Property & Collateral | yes | 40 | model sale-deed formats, valuation report formats, EC formats from state portals |
| 8 | Credit Card Application | | 10 | blank credit-card application forms published by banks |
| 9 | Credit Card Statement | | 10 | bank "how to read your statement" sample PDFs |
| 10 | Class 10 Marksheet | | 10 | board specimen marksheets; your own with roll no redacted |
| 11 | Class 12 Marksheet | | 10 | board specimen marksheets |
| 12 | Company Constitution & BR | | 10 | MCA Table A/F MOA-AOA formats, board resolution templates |
| 13 | GST Registration/Return | yes | 40 | GST REG-06 specimen, GSTR-3B/GSTR-1 formats from the GST portal |
| 14 | Audited Financial Statements | | 10 | listed companies' published annual reports (first pages) |

Mix formats as the bucket does: include phone photos and scans, not only clean PDFs.

## Why these sizes

With n = 40, a measured recall of 0.95 has a 95% interval of roughly 0.84 to 0.99,
enough to tell "clears 0.90" from "clearly fails". With n = 20 the interval is
about ±13 points, which can't check the bar. Non-critical classes need only
enough documents to see whether macro-F1 holds up. This set checks
**direction**; certification is the 3,000-document pilot audit described in the doc.

## Run

```bash
python run_all.py            # or: cd src && python run.py   (trains and saves cache/cascade.pkl)
cd src && python eval_real.py
```
