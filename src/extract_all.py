"""Run tier-1 extraction over every object in the manifest (2 worker processes)
and cache text + measured compute seconds to data/extracted.jsonl.
Duplicates (same sha256) are skipped here exactly as in production: the
pipeline reuses the first copy's result, so they incur no read or compute."""
import csv, json, os, sys
from multiprocessing import Pool

from extract import extract


def work(row):
    e = extract(row["path"])
    e.pop("img_size", None)
    return {"path": row["path"], **e}


if __name__ == "__main__":
    data = sys.argv[1] if len(sys.argv) > 1 else "../data"
    rows = list(csv.DictReader(open(os.path.join(data, "manifest.csv"), encoding="utf-8")))
    seen, todo = set(), []
    for r in rows:
        key = (r["split"], r["sha256"])
        if key not in seen:
            seen.add(key); todo.append(r)
    out = open(os.path.join(data, "extracted.jsonl"), "w", encoding="utf-8")
    with Pool(int(os.environ.get("WORKERS", 2))) as p:
        for i, res in enumerate(p.imap_unordered(work, todo, chunksize=8)):
            out.write(json.dumps(res) + "\n")
            if i % 500 == 0:
                print(i, flush=True)
    print("done", len(todo), "unique of", len(rows))
