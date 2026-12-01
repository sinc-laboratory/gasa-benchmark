from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

PREFIX = "TrackType: SFX, "


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", default=PREFIX)
    args = ap.parse_args()
    rows = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            r = dict(r)
            r["prompt_original"] = r["prompt"]
            r["prompt"] = args.prefix + r["prompt"]
            r["prompt_prefix"] = args.prefix
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    md5 = hashlib.md5(args.out.read_bytes()).hexdigest()
    print(f"wrote {args.out} rows={n} prefix={args.prefix!r} md5={md5}")
    print("first prompt:", (args.prefix + rows[0]["prompt"]))


if __name__ == "__main__":
    main()
