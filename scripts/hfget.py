#!/usr/bin/env python3
"""hfget.py REPO REV DIR [RATE]: download every file of a public HF model repo at a pinned revision with curl
(resumable, rate-limited), then verify each LFS file's sha256 against the Hub's. No token is sent."""
import hashlib, json, os, subprocess, sys, urllib.request
repo, rev, d = sys.argv[1:4]; rate = sys.argv[4] if len(sys.argv) > 4 else "40M"
tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=1"))
files = [f for f in tree if f["type"] == "file"]
print(f"{len(files)} files, {sum(f.get('size', 0) for f in files)/1e9:.1f} GB", flush=True)
for f in files:
    p = os.path.join(d, f["path"]); os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p) and os.path.getsize(p) == f["size"]:
        continue
    subprocess.run(["curl", "-fsSL", "--retry", "5", "-C", "-", "--limit-rate", rate, "-o", p,
                    f"https://huggingface.co/{repo}/resolve/{rev}/{f['path']}"], check=True)
    print("got", f["path"], flush=True)
bad = 0
for f in files:
    p = os.path.join(d, f["path"])
    if os.path.getsize(p) != f["size"]:
        print("SIZE MISMATCH", f["path"]); bad += 1; continue
    oid = (f.get("lfs") or {}).get("oid")
    if oid:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        if h.hexdigest() != oid:
            print("SHA MISMATCH", f["path"]); bad += 1
open(os.path.join(d, ".revision"), "w").write(rev + "\n")
print("VERIFY", "OK" if bad == 0 else f"FAILED {bad}", flush=True)
