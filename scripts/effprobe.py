#!/usr/bin/env python3
"""effprobe.py URL MODEL OUT: does the server honour reasoning_effort? 3 fixed prompts x effort none/low/high, sent via
chat_template_kwargs (speedbench's 'template' field) and via the top-level OpenAI field; T=0, max_tokens 3072.
Records completion tokens and reasoning characters per cell."""
import json, sys, urllib.request
url, model, out = sys.argv[1:4]
P = ["A train leaves at 9:40 and arrives at 13:05. How long is the trip in minutes?",
     "Write a Python function that returns the n-th Fibonacci number iteratively.",
     "In two sentences, why do leaves change colour in autumn?"]
res = []
for field in ("template", "top"):
    for eff in ("none", "low", "high"):
        for i, p in enumerate(P):
            b = {"model": model, "temperature": 0, "max_tokens": 3072, "messages": [{"role": "user", "content": p}]}
            if field == "template":
                b["chat_template_kwargs"] = {"reasoning_effort": eff}
            else:
                b["reasoning_effort"] = eff
            req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
            try:
                r = json.load(urllib.request.urlopen(req, timeout=600)); m = r["choices"][0]["message"]
                rc = m.get("reasoning_content") or m.get("reasoning") or ""
                res.append(dict(field=field, effort=eff, prompt=i, completion_tokens=r["usage"]["completion_tokens"], reasoning_chars=len(rc)))
            except Exception as e:  # noqa: BLE001
                res.append(dict(field=field, effort=eff, prompt=i, error=repr(e)[:200]))
json.dump(res, open(out, "w"), indent=1)
for field in ("template", "top"):
    print(field, {e: sum(x.get("completion_tokens", 0) for x in res if x["field"] == field and x["effort"] == e) for e in ("none", "low", "high")})
