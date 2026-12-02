"""Verify the archive and immutable file manifest using only the Python standard library."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    manifest = json.loads((ROOT/"MANIFEST.json").read_text())
    base = ROOT.resolve()
    for entry, record in manifest["files"].items():
        path = ROOT/entry
        if path.is_symlink() or path.resolve().parent != base and base not in path.resolve().parents:
            raise ValueError("Unsafe manifest path: "+entry)
        if not path.is_file():
            raise FileNotFoundError(entry)
        if path.stat().st_size!=record["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest()!=record["sha256"]:
            raise ValueError("Checksum mismatch: "+entry)
    print(f"Verified {len(manifest['files'])} immutable release files.")


if __name__=="__main__":
    main()
