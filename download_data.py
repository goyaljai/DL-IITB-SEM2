import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent / "data"
HF = "https://huggingface.co/datasets"
SENTFIN = "d6294b768091ae7198051294c7fdeee2fbfbd224"
FILES = {
    "dolly/databricks-dolly-15k.jsonl": f"{HF}/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
    "tweets/sent_valid.csv": f"{HF}/zeroshot/twitter-financial-news-sentiment/resolve/main/sent_valid.csv",
    "sst2/validation.parquet": f"{HF}/nyu-mll/glue/resolve/main/sst2/validation-00000-of-00001.parquet",
}
for split in ("train", "validation", "test"):
    FILES[f"dialogsum/{split}.csv"] = f"{HF}/knkarthick/dialogsum/resolve/a968e7aee0602e257935f1321a02e4287f7d5848/{split}.csv"
    FILES[f"sentfin/{split}.parquet"] = f"{HF}/tasksource/sentfin/resolve/{SENTFIN}/data/{split}-00000-of-00001.parquet"
    FILES[f"chebi/{split}.txt"] = f"https://raw.githubusercontent.com/blender-nlp/MolT5/main/ChEBI-20_data/{split}.txt"


def check(path, name):
    if name.endswith(".parquet"):
        with path.open("rb") as stream:
            start = stream.read(4)
            stream.seek(-8, 2)
            size = int.from_bytes(stream.read(4), "little")
            if start != b"PAR1" or stream.read(4) != b"PAR1" or not 0 < size < path.stat().st_size:
                raise ValueError("Invalid Parquet file")
    elif name.endswith(".csv"):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            required = {"text", "label"} if name.startswith("tweets/") else {"dialogue", "summary"}
            if not required.issubset(rows.fieldnames or []):
                raise ValueError("Unexpected CSV columns")
            count = sum(1 for _ in rows)
            if count != {"sent_valid": 2388, "train": 12460, "validation": 500, "test": 1500}[Path(name).stem]:
                raise ValueError(f"Unexpected row count {count}")
    elif name.endswith(".jsonl"):
        with path.open() as stream:
            if sum(json.loads(line)["category"] == "information_extraction" for line in stream) != 1506:
                raise ValueError("Unexpected Dolly sample")
    else:
        with path.open() as stream:
            if not {"CID", "SMILES", "description"}.issubset(stream.readline().strip().split("\t")):
                raise ValueError("Unexpected ChEBI header")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data_file(name):
    path = ROOT / name
    if not path.exists():
        download([name])
    return path


def download(names):
    manifest = ROOT / "sha256.json"
    hashes = json.loads(manifest.read_text()) if manifest.exists() else {}
    failures = []
    for name in sorted(names):
        url = FILES[name]
        path = ROOT / name
        try:
            if path.exists():
                digest = check(path, name)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                    tmp = Path(temp.name)
                try:
                    with urlopen(url, timeout=90) as response, tmp.open("wb") as out:
                        shutil.copyfileobj(response, out)
                    digest = check(tmp, name)
                    if hashes.get(name, digest) != digest:
                        raise ValueError("Checksum mismatch")
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
            if hashes.get(name, digest) != digest:
                raise ValueError("Checksum mismatch")
            hashes[name] = digest
        except (OSError, ValueError, csv.Error, KeyError) as error:
            failures.append(name)
            print(name, error, file=sys.stderr)
    content = json.dumps(hashes, indent=2, sort_keys=True) + "\n"
    if not manifest.exists() or manifest.read_text() != content:
        manifest.write_text(content)
    if failures:
        raise RuntimeError(f"Missing dataset files: {failures}")


def main():
    download(FILES)


if __name__ == "__main__":
    main()
