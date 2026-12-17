"""Zips the whole project folder (code, notebooks, data, results, weights, .pkl files) plus the Word report.

    python make_zip.py <output.zip> [<report.docx>]

Weights and .pkl files are stored without compression (they do not compress and it is much faster); text is deflated.
"""
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = Path(sys.argv[1])
REPORT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
STORED = {".pt", ".pkl", ".safetensors", ".parquet", ".png", ".zip", ".docx"}
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints"}

t0 = time.time()
tmp = OUT.with_suffix(".zip.partial")
files = [p for p in sorted(ROOT.rglob("*")) if p.is_file() and not (set(p.parts) & SKIP_DIRS)]
total = sum(p.stat().st_size for p in files)
done = 0
with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
    for i, p in enumerate(files, 1):
        method = zipfile.ZIP_STORED if p.suffix.lower() in STORED else zipfile.ZIP_DEFLATED
        z.write(p, Path(ROOT.name) / p.relative_to(ROOT), compress_type=method)
        done += p.stat().st_size
        if i % 200 == 0:
            print(f"{i}/{len(files)} files, {done / 2**30:.1f} of {total / 2**30:.1f} GB", flush=True)
    if REPORT and REPORT.exists():
        z.write(REPORT, Path(ROOT.name) / REPORT.name, compress_type=zipfile.ZIP_STORED)
tmp.replace(OUT)
print(f"zip done: {OUT} ({OUT.stat().st_size / 2**30:.2f} GB, {len(files)} files) in {(time.time() - t0) / 60:.1f} min")
