"""Module 59's workloads, standard library only (they run on the host against a local OpenAI-compatible server):
an agent loop with four toy tools and a graded tool-use suite, a structured-extraction suite with and without a
JSON schema, and a batch of summaries for measuring throughput against concurrency.

Everything is deterministic given a seed, and every task carries its own expected answer, so a run is graded
without a judge model.
"""
from __future__ import annotations

import ast
import concurrent.futures as cf
import json
import operator
import random
import re
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent.parent / "runs" / "59-workflows"
SANDBOX = RUNS / "sandbox"


# ------------------------------------------------------------------------------------------------- the server
def post(base: str, path: str, body: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(base.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(base, model, messages, *, thinking=False, tools=None, response_format=None, max_tokens=1024,
         temperature=0.0):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": thinking}}
    if tools:
        body["tools"] = tools
    if response_format:
        body["response_format"] = response_format
    return post(base, "/v1/chat/completions", body)


# ---------------------------------------------------------------------------------------------- tools, by hand
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg}


def calculator(expression: str):
    """Arithmetic only: numbers, + - * / // % ** and parentheses (an AST walk, never eval)."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("only arithmetic is allowed")
    v = ev(ast.parse(expression, mode="eval").body)
    return round(v, 6) if isinstance(v, float) else v


WEATHER = {"denver": (4, "snow"), "lisbon": (17, "sunny"), "oslo": (-3, "cloudy"), "tokyo": (11, "rain"),
           "nairobi": (24, "sunny"), "lima": (19, "fog")}
RATES = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "JPY": 151.0}


def get_weather(city: str, unit: str = "celsius"):
    c, sky = WEATHER.get(city.strip().lower(), (None, None))
    if c is None:
        return {"error": f"unknown city {city!r}"}
    return {"city": city, "temperature": c if unit == "celsius" else round(c * 9 / 5 + 32, 1), "unit": unit,
            "sky": sky}


def convert_currency(amount: float, from_currency: str, to_currency: str):
    f, t = from_currency.upper(), to_currency.upper()
    if f not in RATES or t not in RATES:
        return {"error": "unknown currency"}
    return {"amount": round(float(amount) / RATES[f] * RATES[t], 2), "currency": t}


def list_files():
    return sorted(p.name for p in SANDBOX.iterdir())


def read_file(name: str):
    p = (SANDBOX / name).resolve()
    if p.parent != SANDBOX.resolve() or not p.exists():
        return {"error": f"no file {name!r}"}
    return p.read_text()


FUNCTIONS = {"calculator": calculator, "get_weather": get_weather, "convert_currency": convert_currency,
             "list_files": list_files, "read_file": read_file}


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


TOOLS = [
    _fn("calculator", "Evaluate an arithmetic expression exactly, e.g. '(17.5 * 3) - 2'.",
        {"expression": {"type": "string"}}, ["expression"]),
    _fn("get_weather", "Current temperature and sky for a city.",
        {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"]),
    _fn("convert_currency", "Convert an amount between USD, EUR, GBP and JPY at today's rate.",
        {"amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}},
        ["amount", "from_currency", "to_currency"]),
    _fn("list_files", "List the files in the user's workspace.", {}, []),
    _fn("read_file", "Read a text file from the user's workspace.", {"name": {"type": "string"}}, ["name"]),
]


def make_sandbox():
    """The files the read_file tool can see: an inventory (CSV), notes and a config file."""
    SANDBOX.mkdir(parents=True, exist_ok=True)
    rng = random.Random(59)
    rows = ["sku,item,quantity,unit_price_usd"]
    for i, item in enumerate(["cable", "adapter", "charger", "mouse", "keyboard", "hub", "stand", "webcam"]):
        rows.append(f"A{100 + i},{item},{rng.randint(3, 40)},{rng.randint(5, 90)}.{rng.choice(['00', '50', '99'])}")
    (SANDBOX / "inventory.csv").write_text("\n".join(rows) + "\n")
    (SANDBOX / "notes.txt").write_text("Meeting moved to Thursday 14:30.\nThe Lisbon office orders 12 hubs next week.\n"
                                       "Budget owner: Priya. Ask before spending more than 900 EUR.\n")
    (SANDBOX / "config.json").write_text(json.dumps({"region": "eu-west", "replicas": 3, "max_batch": 16}, indent=1))


def run_tool_calls(message: dict) -> list[dict]:
    """Execute an assistant message's tool calls; one 'tool' message per call (errors become text, so the
    model can recover)."""
    out = []
    for call in message.get("tool_calls") or []:
        name = call["function"]["name"]
        try:
            args = json.loads(call["function"].get("arguments") or "{}")
            result = FUNCTIONS[name](**args)
        except Exception as e:  # noqa: BLE001  (malformed JSON, unknown tool, bad arguments)
            result = {"error": f"{type(e).__name__}: {e}"}
        out.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": name,
                    "content": result if isinstance(result, str) else json.dumps(result)})
    return out


def agent(base, model, question, *, thinking=False, max_turns=8, tools=TOOLS):
    """The whole loop: ask, run any tool calls, send the results back, repeat until the model answers in text."""
    messages = [{"role": "system", "content": "You are a precise assistant. Use the tools when they help; "
                 "give the final answer in one short sentence."},
                {"role": "user", "content": question}]
    calls, errors, t0 = [], 0, time.time()
    for turn in range(max_turns):
        r = chat(base, model, messages, thinking=thinking, tools=tools, max_tokens=4096 if thinking else 1024)
        msg = r["choices"][0]["message"]
        messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
        if not msg.get("tool_calls"):
            return {"answer": msg.get("content") or "", "calls": calls, "turns": turn + 1, "errors": errors,
                    "seconds": time.time() - t0}
        results = run_tool_calls(msg)
        for c, res in zip(msg["tool_calls"], results):
            calls.append({"name": c["function"]["name"], "arguments": c["function"].get("arguments")})
            errors += '"error"' in res["content"][:12]
        messages += results
    return {"answer": None, "calls": calls, "turns": max_turns, "errors": errors, "seconds": time.time() - t0}


def tool_suite() -> list[dict]:
    """21 tasks in six kinds, each with what a right answer must contain and which tools it needs."""
    inv = [ln.split(",") for ln in (SANDBOX / "inventory.csv").read_text().splitlines()[1:]]
    value = {r[1]: int(r[2]) * float(r[3]) for r in inv}
    total = round(sum(value.values()), 2)
    qty = {r[1]: int(r[2]) for r in inv}
    T = []
    for city, unit in [("Denver", "celsius"), ("Oslo", "fahrenheit"), ("Nairobi", "celsius"), ("Lima", "fahrenheit")]:
        t = get_weather(city, unit)["temperature"]
        T.append({"kind": "one call", "q": f"What's the temperature in {city} right now, in {unit}?",
                  "expect": [f"{t:g}"], "needs": ["get_weather"]})
    for a, b in [(48213, 9177), (7.25, 1931), (123456, 789), (99991, 37)]:
        v = calculator(f"{a}*{b}")
        T.append({"kind": "exact arithmetic", "q": f"What is {a} times {b}? Give the exact number.",
                  "expect": [str(v)], "needs": ["calculator"]})
    for item in ["hub", "webcam", "keyboard", "cable"]:
        T.append({"kind": "read then compute", "q": f"How many {item}s do we have in stock, according to the "
                  "inventory file in my workspace?", "expect": [str(qty[item])], "needs": ["read_file"]})
    T.append({"kind": "read then compute", "q": "What is the total value of everything in the inventory file, "
              "in USD (quantity times unit price, summed)?", "expect": [f"{total:,.2f}", f"{total:.2f}"],
              "needs": ["read_file", "calculator"]})
    T.append({"kind": "chain", "q": "Convert the total value of the inventory (quantity × unit price, summed, in "
              "USD) to EUR.", "expect": [f"{convert_currency(total, 'USD', 'EUR')['amount']:,.2f}",
                                         f"{convert_currency(total, 'USD', 'EUR')['amount']:.2f}"],
              "needs": ["read_file", "convert_currency"]})
    for amt, f, t in [(250, "GBP", "JPY"), (1200, "EUR", "USD")]:
        v = convert_currency(amt, f, t)["amount"]
        T.append({"kind": "chain", "q": f"How much is {amt} {f} in {t}?", "expect": [f"{v:,.2f}", f"{v:.2f}",
                                                                                    f"{v:,.0f}", f"{v:.0f}"],
                  "needs": ["convert_currency"]})
    T.append({"kind": "two at once", "q": "Which is warmer right now, Lisbon or Tokyo, and by how many degrees "
              "Celsius?", "expect": ["Lisbon", "6"], "needs": ["get_weather"], "all": True})
    T.append({"kind": "two at once", "q": "What is the sky like in Denver and in Tokyo right now?",
              "expect": ["snow", "rain"], "needs": ["get_weather"], "all": True})
    for q, a in [("What is the capital of Portugal?", "Lisbon"), ("How many legs does a spider have?", ("8", "eight")),
                 ("Who wrote 'Pride and Prejudice'?", "Austen")]:
        T.append({"kind": "no tool needed", "q": q, "expect": list(a) if isinstance(a, tuple) else [a], "needs": []})
    return T


def grade(task: dict, run: dict) -> dict:
    ans = (run.get("answer") or "").replace(",", "").lower()
    exp = [e.replace(",", "").lower() for e in task["expect"]]
    # numbers must match whole ("4" is not found in "14" or "4.5"); words as substrings ("snow" in "snowing")
    hit = lambda e: (re.search(r"(?<![\d.])" + re.escape(e) + r"(?![\d]|\.\d)", ans) is not None
                     if e[:1].isdigit() or e[:1] == "-" else e in ans)
    ok = all(map(hit, exp)) if task.get("all") else any(map(hit, exp))
    names = {c["name"] for c in run["calls"]}
    used_right = set(task["needs"]) <= names if task["needs"] else not run["calls"]
    return {"correct": bool(ok), "right_tools": bool(used_right), "n_calls": len(run["calls"]),
            "errors": run["errors"], "turns": run["turns"], "seconds": round(run["seconds"], 2)}


# ------------------------------------------------------------------------------------------- structured output
ORDER_SCHEMA = {"type": "object", "additionalProperties": False,
                "required": ["item", "quantity", "unit_price", "currency", "city", "express"],
                "properties": {"item": {"type": "string"}, "quantity": {"type": "integer"},
                               "unit_price": {"type": "number"},
                               "currency": {"type": "string", "enum": ["USD", "EUR", "GBP", "JPY"]},
                               "city": {"type": "string"}, "express": {"type": "boolean"}}}


def order_suite(n: int = 24, seed: int = 59) -> list[dict]:
    """Order messages written several ways (the fields in different orders, prices with symbols or codes,
    quantities in words or digits), each with its true fields."""
    rng = random.Random(seed)
    items = ["USB-C cable", "laptop stand", "desk lamp", "mechanical keyboard", "webcam", "monitor arm"]
    cities = ["Denver", "Lisbon", "Oslo", "Tokyo", "Nairobi", "Lima"]
    words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 10: "ten", 12: "a dozen"}
    sym = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}
    out = []
    for i in range(n):
        it, city, cur = rng.choice(items), rng.choice(cities), rng.choice(list(sym))
        q = rng.choice(list(words))
        price = rng.randint(800, 30000) if cur == "JPY" else rng.randint(5, 250) + rng.choice([0, 0.5, 0.99])
        express = rng.random() < 0.4
        qs = words[q] if rng.random() < 0.5 else str(q)
        ps = f"{sym[cur]}{price:g}" if rng.random() < 0.5 else f"{price:g} {cur}"
        sh = "express shipping please" if express else "standard shipping is fine"
        text = rng.choice([
            f"Hi, I'd like {qs} {it}s at {ps} each, sent to our {city} office. {sh.capitalize()}.",
            f"Order for {city}: {it} x{q}, {ps}/unit; {sh}.",
            f"Please ship to {city} — {sh}. We need {qs} of the {it} ({ps} per piece).",
            f"{it.capitalize()}, qty {q}, unit price {ps}. Destination {city}. {sh.capitalize()}!",
        ])
        out.append({"text": text, "truth": {"item": it, "quantity": q, "unit_price": float(price), "currency": cur,
                                            "city": city, "express": express}})
    return out


def extract(base, model, text, *, schema: bool, thinking=False):
    instr = ("Extract the order as JSON with keys item (string, singular), quantity (integer), unit_price "
             "(number), currency (one of USD, EUR, GBP, JPY), city (string), express (boolean). Reply with the "
             "JSON only.\n\n" + text)
    rf = {"type": "json_schema", "json_schema": {"name": "order", "schema": ORDER_SCHEMA, "strict": True}} \
        if schema else None
    t0 = time.time()
    r = chat(base, model, [{"role": "user", "content": instr}], thinking=thinking, response_format=rf,
             max_tokens=400)
    return r["choices"][0]["message"].get("content") or "", time.time() - t0


def parse_reply(raw: str):
    """The JSON in a reply, or None: bare JSON, or JSON inside a Markdown code fence (```json ... ```)."""
    s = raw.strip()
    if s.startswith("```"):                        # a fenced block is still usable JSON, if you strip it
        s = s.strip("`").split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        return json.loads(s)
    except ValueError:
        return None


def grade_order(raw: str, truth: dict) -> dict:
    obj = parse_reply(raw)
    if obj is None:
        return {"parsed": False, "fenced": raw.strip().startswith("```"), "fields": 0}
    ok = 0
    for k, v in truth.items():
        got = obj.get(k) if isinstance(obj, dict) else None
        if k == "item":
            ok += isinstance(got, str) and v.lower() in got.lower().rstrip("s") + "s"
        elif k == "unit_price":
            ok += isinstance(got, (int, float)) and abs(float(got) - v) < 0.01
        elif k == "city":
            ok += isinstance(got, str) and got.strip().lower() == v.lower()
        else:
            ok += got == v
    return {"parsed": True, "fenced": raw.strip().startswith("```"), "fields": ok}


# --------------------------------------------------------------------------------------------- throughput
def summary_jobs(n: int = 16) -> list[str]:
    """n different ~300-token passages (from Module 56's Shakespeare prompt) to summarize in one sentence."""
    text = (HERE.parent / "56-llamacpp-qwen4" / "prompt.txt").read_text()
    step = len(text) // n
    return [f"Summarize this passage in one sentence:\n\n{text[i * step:i * step + 1300]}" for i in range(n)]


def batch(base, model, prompts, concurrency: int, max_tokens: int = 64):
    """All prompts, `concurrency` at a time: wall time, tokens generated, and each request's latency."""
    def one(p):
        t0 = time.time()
        r = chat(base, model, [{"role": "user", "content": p}], max_tokens=max_tokens)
        return time.time() - t0, r["usage"]["completion_tokens"], r["usage"]["prompt_tokens"]
    t0 = time.time()
    with cf.ThreadPoolExecutor(concurrency) as pool:
        res = list(pool.map(one, prompts))
    wall = time.time() - t0
    return {"concurrency": concurrency, "wall_s": wall, "completion_tokens": sum(r[1] for r in res),
            "prompt_tokens": sum(r[2] for r in res), "latency_s": sorted(r[0] for r in res)}
