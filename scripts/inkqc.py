#!/usr/bin/env python3
"""inkqc: the cross-recipe quality test (item list frozen before its first run; `--list` prints it and its sha256).

A fixed subset of the inkq v2 quality suite (scripts/inkq/inkq2.py; items, prompts, max_tokens and grading imported
unchanged from it):
  gsm8k  200  GSM8K test items 0-199, 10-shot CoT (inkq2's fixed shots), max_tokens 2048, exact final number
  qeval   75  all 75 code / JSON / math / reasoning / format / prose tasks behind the ~1.1K-token preamble,
              max_tokens = task budget + 1536, graded by each task's checker (code runs in an isolated interpreter)
  lc      20  long-context lookups: the first 5 items of each size (4K / 8K / 16K / 32K; 3 single + 2 two-hop each),
              max_tokens 1024, exact 5-digit code
Settings (all recipes alike): reasoning_effort low (chat_template_kwargs), temperature 0.6, top_p 1, per-request
seed = 1,000,003 * SEED + item index (one SEED per repeat: 1, 2, 3), non-streaming, all 295 items in one pool at
--conc (24; 8 for recipes with 8 slots), longest prompts submitted first.

  python3 inkqc.py --url URL --model NAME --seed 1 --conc 24 --label L --out DIR
  python3 inkqc.py --list       # print the frozen item ids and their sha256
"""
import argparse, concurrent.futures as cf, hashlib, json, os, sys, time, urllib.request

INKQ = os.environ.get("INKQ_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "inkq"))
sys.path.insert(0, INKQ)
import inkq2  # noqa: E402


def items():
    g = inkq2.gsm8k_items()[:200]
    q = inkq2.qeval_items()
    lc = [it for it in inkq2.lc_items() if int(it["id"].split("-")[2]) < 5]
    out = lc + q + g
    assert len(out) == 295 and len(lc) == 20 and len(q) == 75
    return out


def digest(its):
    h = hashlib.sha256()
    for it in its:
        h.update(json.dumps([it["id"], it["max_tokens"], it["prompt"]]).encode())
    return h.hexdigest()


def ask(a, idx, it):
    body = {"model": a.model, "temperature": 0.6, "top_p": 1.0, "seed": 1000003 * a.seed + idx,
            "max_tokens": it["max_tokens"], "stream": False, "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [{"role": "user", "content": it["prompt"]}]}
    req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=a.timeout))
    msg = r["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    ok, reason = inkq2.grade(it["check"], content, reasoning)
    u = r.get("usage") or {}
    return dict(id=it["id"], family=it["family"], ok=bool(ok), reason=reason, seconds=round(time.time() - t0, 2),
                prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                finish=r["choices"][0].get("finish_reason"), sha=hashlib.sha256(content.encode()).hexdigest()[:12],
                tail=(content or reasoning)[-160:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url"); ap.add_argument("--model"); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--conc", type=int, default=24); ap.add_argument("--label", default="")
    ap.add_argument("--out"); ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    its = items()
    if a.list:
        print("\n".join(it["id"] for it in its)); print("sha256", digest(its)); return 0
    os.makedirs(a.out, exist_ok=True)
    t0, res = time.time(), []
    with cf.ThreadPoolExecutor(a.conc) as ex:
        futs = {ex.submit(ask, a, i, it): it for i, it in enumerate(its)}
        for f in cf.as_completed(futs):
            it = futs[f]
            try:
                res.append(f.result())
            except Exception as exc:  # noqa: BLE001  a failed request is a failed item, reported
                res.append(dict(id=it["id"], family=it["family"], ok=False, reason=f"request failed: {exc!r}"[:160],
                                finish=None, completion_tokens=None, prompt_tokens=None))
    res.sort(key=lambda r: r["id"])
    fams = {f: [sum(r["ok"] for r in res if r["family"] == f), sum(r["family"] == f for r in res)]
            for f in ("gsm8k", "qeval", "lc")}
    doc = dict(label=a.label, url=a.url, model=a.model, seed=a.seed, conc=a.conc, items_sha256=digest(its),
               wall_s=round(time.time() - t0, 1), correct=sum(r["ok"] for r in res), total=len(res), families=fams,
               failed_requests=sum(str(r["reason"]).startswith("request failed") for r in res),
               length_finishes=sum(r.get("finish") == "length" for r in res),
               completion_tokens=sum(r.get("completion_tokens") or 0 for r in res), items=res)
    json.dump(doc, open(os.path.join(a.out, f"inkqc-seed{a.seed}.json"), "w"), indent=1)
    print(f"[inkqc {a.label} seed {a.seed}] {doc['correct']}/{doc['total']} {fams} in {doc['wall_s']} s; "
          f"length {doc['length_finishes']}, failed {doc['failed_requests']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
