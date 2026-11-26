#!/usr/bin/env python3
"""inkq v2 (frozen 2026-11-25 before any v2 arm; protocol v2 of the hoist bracket). v1 = inkq.py.
Changes vs v1: max_tokens raised so that length finishes are near zero (gsm8k 768 -> 2048, lc 256 -> 1024, qeval
task budget + 512 -> + 1536); compare takes three baselines and two lever runs (rule below). Items, prompts, order,
grading and concurrency are unchanged.

inkq: an offline, automatically graded quality eval for Inkling-2-Mini serving arms, sized so that every item's
prompt is >= 1K tokens (prefill levers such as the loop-bank hoist engage from ~600 prefill rows).

  python3 inkq.py run --url http://127.0.0.1:8000 --label L --out DIR [--families gsm8k,lc,qeval] [--limit N]
  python3 inkq2.py compare --A A1.json A2.json A3.json --L L1.json L2.json   # protocol v2 bracket

Families (575 items, T = 0, reasoning_effort low, one fixed order; ~15-18 min per arm on one GB10):
  gsm8k  400  GSM8K test items 0-399, 10-shot chain-of-thought (fixed shots: train items 0-9), prompt ~1.1K tokens;
              graded by exact match of the final number (last number in the answer vs the reference "#### n").
  lc     100  synthetic long-context retrieval, fixed seed: 25 each at ~4K / 8K / 16K / 32K tokens; half single
              lookups ("the code of item X"), half two-hop ("the code of the item that item X points to");
              graded by exact match of the code.
  qeval   75  the qeval tasks (code run against hidden asserts in an isolated interpreter, JSON schema,
              numeric, format constraints, prose degeneration), each behind a fixed ~1.1K-token reference preamble
              so the prefill is >= 1K rows; graded by the task's own checker.
Concurrency: 16 (gsm8k, qeval), 8 (lc). Output DIR/inkq.json: per item {id, family, ok, reason, prompt_tokens,
completion_tokens, answer tail}, per-family accuracy, wall time. Data: DATA_DIR (default: ./data next to this file),
gsm8k_test.jsonl / gsm8k_train.jsonl (openai/grade-school-math, sha256 3730d312... / 17f347dc...).

compare (protocol v2, registered 2026-11-25 before any v2 data): EACH lever run must pass, for A = {A1, A2, A3}:
  total within [min(A) - 1, max(A) + 1];
  flips vs each A <= 1.5 * max(pairwise A-A flips) + 3;
  every family >= min over A of that family - 2;
  McNemar exact two-sided p >= 0.05 vs each A.
Both lever runs must pass. Length finishes per arm are reported (the v2 budgets aim at ~0).
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import random
import re
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("INKQ_DATA", os.path.join(HERE, "data"))
MODEL = "inkling-2-mini"


# ------------------------------------------------------------------------------------------------ items
def gsm8k_items():
    def load(name):
        with open(os.path.join(DATA, name)) as f:
            return [json.loads(line) for line in f if line.strip()]

    train, test = load("gsm8k_train.jsonl"), load("gsm8k_test.jsonl")
    shots = "".join(f"Question: {ex['question']}\nAnswer: {ex['answer'].replace('####', 'The answer is')}\n\n"
                    for ex in train[:10])
    out = []
    for i, ex in enumerate(test[:400]):
        ref = ex["answer"].split("####")[-1].strip().replace(",", "")
        prompt = (shots + f"Question: {ex['question']}\nAnswer: Solve it step by step like the examples, then end "
                  "with 'The answer is N.'")
        out.append(dict(id=f"gsm8k-{i:03d}", family="gsm8k", max_tokens=2048, prompt=prompt,
                        check=("number", ref)))
    return out


_WORDS = ("amber basil cedar delta ember fable glade harbor iris juniper kestrel lumen maple nectar onyx pebble quartz "
          "raven saffron tundra umber velvet willow xenon yarrow zephyr").split()


def lc_items():
    rng = random.Random(20261125)
    out = []
    for size in (4000, 8000, 16000, 32000):
        lines_n = size // 20  # ~20 tokens per record line
        for j in range(25):
            names = [f"{rng.choice(_WORDS)}-{rng.randrange(10, 99)}-{k}" for k in range(lines_n)]
            codes = [rng.randrange(10000, 99999) for _ in range(lines_n)]
            points = [rng.randrange(lines_n) for _ in range(lines_n)]
            lines = [f"Record {k}: item {names[k]} has code {codes[k]} and points to item {names[points[k]]}."
                     for k in range(lines_n)]
            t = rng.randrange(lines_n)
            if j % 2 == 0:
                q = f"What is the code of item {names[t]}?"
                ans = codes[t]
            else:
                q = f"Item {names[t]} points to another item. What is the code of that other item?"
                ans = codes[points[t]]
            prompt = ("Below is a list of records. Answer the question at the end using only these records.\n\n"
                      + "\n".join(lines) + f"\n\nQuestion: {q} Reply with the 5-digit code only.")
            out.append(dict(id=f"lc-{size // 1000}k-{j:02d}", family="lc", max_tokens=1024, prompt=prompt,
                            check=("code", str(ans))))
    return out


_PREAMBLE = None


def preamble():
    """A fixed ~1.1K-token neutral reference text (deterministic), so qeval prompts prefill >= 1K rows."""
    global _PREAMBLE
    if _PREAMBLE is None:
        rng = random.Random(7)
        paras = []
        for k in range(14):
            words = [rng.choice(_WORDS) for _ in range(55)]
            paras.append(f"Section {k + 1}. " + " ".join(words).capitalize() + ".")
        _PREAMBLE = ("Reference notes (background material; not needed for the task below):\n\n"
                     + "\n\n".join(paras) + "\n\n---\n\nTask:\n")
    return _PREAMBLE


def qeval_items():
    sys.path.insert(0, HERE)
    import qeval_tasks

    return [dict(id=f"qeval-{t['id']}", family="qeval", max_tokens=int(t["max_tokens"]) + 1536,
                 prompt=preamble() + t["prompt"], check=("qeval", t["checker"])) for t in qeval_tasks.TASKS]


FAMILIES = {"gsm8k": (gsm8k_items, 16), "lc": (lc_items, 8), "qeval": (qeval_items, 16)}


# ------------------------------------------------------------------------------------------------ grading
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def grade(check, content, reasoning):
    kind, ref = check
    if kind == "number":
        text = content or reasoning or ""
        m = re.findall(r"answer is\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text, re.I) or _NUM.findall(text)
        if not m:
            return False, "no number"
        got = m[-1].replace(",", "").rstrip(".")
        try:
            return math.isclose(float(got), float(ref), abs_tol=1e-6), f"got {got}"
        except ValueError:
            return False, f"got {got!r}"
    if kind == "code":
        m = re.findall(r"\b\d{5}\b", content or "")
        return (bool(m) and m[-1] == ref), (f"got {m[-1]}" if m else "no code")
    ok, reason = ref(content or "")
    return bool(ok), str(reason)[:120]


# ------------------------------------------------------------------------------------------------ client
def ask(url, item, timeout):
    body = {"model": MODEL, "temperature": 0.0, "max_tokens": item["max_tokens"], "stream": False,
            "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [{"role": "user", "content": item["prompt"]}]}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=timeout))
    msg = r["choices"][0]["message"]
    content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or ""
    ok, reason = grade(item["check"], content, reasoning)
    u = r.get("usage") or {}
    return dict(id=item["id"], family=item["family"], ok=ok, reason=reason, seconds=round(time.time() - t0, 2),
                prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                finish=r["choices"][0].get("finish_reason"), tail=(content or reasoning)[-160:])


def run(a):
    os.makedirs(a.out, exist_ok=True)
    fams = [f for f in a.families.split(",") if f]
    results, t_start = [], time.time()
    for fam in fams:
        build, conc = FAMILIES[fam]
        items = build()[: a.limit] if a.limit else build()
        t0 = time.time()
        with cf.ThreadPoolExecutor(conc) as ex:
            futs = {ex.submit(ask, a.url, it, a.timeout): it for it in items}
            for f in cf.as_completed(futs):
                it = futs[f]
                try:
                    results.append(f.result())
                except Exception as exc:  # noqa: BLE001  (a failed request is a failed item, reported)
                    results.append(dict(id=it["id"], family=fam, ok=False, reason=f"request failed: {exc!r}"[:160],
                                        seconds=None, prompt_tokens=None, completion_tokens=None, finish=None,
                                        tail=""))
        n_ok = sum(r["ok"] for r in results if r["family"] == fam)
        print(f"[inkq {a.label}] {fam}: {n_ok}/{len(items)} in {time.time() - t0:.0f} s", flush=True)
    results.sort(key=lambda r: r["id"])
    fam_acc = {f: [sum(r["ok"] for r in results if r["family"] == f), sum(r["family"] == f for r in results)]
               for f in fams}
    min_prompt = min((r["prompt_tokens"] for r in results if r["prompt_tokens"]), default=None)
    doc = dict(label=a.label, url=a.url, wall_s=round(time.time() - t_start, 1), families=fam_acc,
               correct=sum(r["ok"] for r in results), total=len(results), min_prompt_tokens=min_prompt,
               failed_requests=sum(r["reason"].startswith("request failed") for r in results), items=results)
    with open(os.path.join(a.out, "inkq.json"), "w") as f:
        json.dump(doc, f, indent=1)
    print(f"[inkq {a.label}] total {doc['correct']}/{doc['total']} in {doc['wall_s']} s; families {fam_acc}; "
          f"min prompt tokens {min_prompt}; failed requests {doc['failed_requests']}", flush=True)
    return 0 if doc["failed_requests"] == 0 else 1


# ------------------------------------------------------------------------------------------------ compare
def mcnemar(b, c):
    """Exact two-sided McNemar p for b vs c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def compare(a):
    def load(p):
        with open(p) as f:
            return json.load(f)

    A = [load(p) for p in a.A]
    L = [load(p) for p in a.L]
    ok = lambda d: {r["id"]: r["ok"] for r in d["items"]}  # noqa: E731
    Ao, Lo = [ok(d) for d in A], [ok(d) for d in L]
    ids = sorted(set.intersection(*[set(o) for o in Ao + Lo]))
    fams = sorted({i.split("-")[0] for i in ids})

    def flips(x, y):
        return sum(1 for i in ids if x[i] and not y[i]), sum(1 for i in ids if y[i] and not x[i])

    def tot(o, fam=None):
        return sum(o[i] for i in ids if fam is None or i.startswith(fam + "-"))

    pair = [sum(flips(Ao[i], Ao[j])) for i in range(len(Ao)) for j in range(i + 1, len(Ao))]
    budget = 1.5 * max(pair) + 3
    at = [tot(o) for o in Ao]
    lo, hi = min(at) - 1, max(at) + 1
    for d in A + L:
        lengths = sum(1 for r in d["items"] if r.get("finish") == "length")
        print(f"{d['label']}: total {d['correct']}/{d['total']}, families {d['families']}, length finishes {lengths}, "
              f"failed requests {d['failed_requests']}, wall {d['wall_s']} s")
    print(f"baselines: totals {at}, pairwise flips {pair} -> flip budget {budget:.1f}; total range [{lo}, {hi}]")
    all_ok = True
    for d, lo_ in zip(L, Lo):
        checks = [("total", lo <= tot(lo_) <= hi, f"{tot(lo_)} in [{lo}, {hi}]")]
        for k, (b, c) in enumerate(flips(lo_, x) for x in Ao):
            checks.append((f"flips vs {A[k]['label']}", b + c <= budget, f"{b + c} (lever-only {b}, A-only {c})"))
            p = mcnemar(b, c)
            checks.append((f"McNemar vs {A[k]['label']}", p >= 0.05, f"p {p:.3f}"))
        for fam in fams:
            m = min(tot(o, fam) for o in Ao)
            checks.append((f"family {fam}", tot(lo_, fam) >= m - 2, f"{tot(lo_, fam)} >= {m} - 2"))
        good = all(c[1] for c in checks)
        all_ok = all_ok and good
        print(f"lever {d['label']}: {'PASS' if good else 'FAIL'}")
        for name, g, det in checks:
            print(f"  {'PASS' if g else 'FAIL'}  {name}: {det}")
    print("VERDICT", "PASS" if all_ok else "FAIL", "(both lever runs must pass)")
    return 0 if all_ok else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] not in ("run", "compare", "-h", "--help"):
        sys.argv.insert(1, "run")  # inkq.py --url URL --label L --out DIR
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("--url", default="http://127.0.0.1:8000")
    r.add_argument("--label", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--families", default="gsm8k,lc,qeval")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--timeout", type=float, default=900)
    c = sub.add_parser("compare")
    c.add_argument("--A", nargs=3, required=True)
    c.add_argument("--L", nargs=2, required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        return run(a)
    if a.cmd == "compare":
        return compare(a)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
