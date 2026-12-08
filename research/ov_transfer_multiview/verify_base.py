"""Verify fetched base Git blobs before applying the drop-in N directory."""
import hashlib
import json
from pathlib import Path
def main():
    root=Path(__file__).resolve().parents[2]
    expected=json.loads(Path(__file__).with_name("BASE_BLOBS.json").read_text())
    errors=[]
    for path,sha in expected.items():
        p=root/path
        if not p.is_file():
            errors.append(f"missing {path}")
            continue
        b=p.read_bytes()
        actual=hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()
        if actual!=sha:
            errors.append(f"changed {path}: {actual} != {sha}")
    if errors:
        raise SystemExit("\n".join(errors)+"\nReview dependency changes before running N-series.")
    print(f"Verified {len(expected)} original repository blobs")
if __name__=="__main__":
    main()
