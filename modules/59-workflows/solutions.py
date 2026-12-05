"""Reference solutions for Module 59 (see exercises.py for the specifications)."""
import json
import math


def sse_text(lines):
    out = []
    for ln in lines:
        if not ln.startswith("data: "):
            continue
        payload = ln[6:].strip()
        if payload == "[DONE]":
            continue
        ch = json.loads(payload).get("choices") or []
        if ch:
            c = (ch[0].get("delta") or {}).get("content")
            if c:
                out.append(c)
    return "".join(out)


def tool_messages(message, functions):
    out = []
    for call in message.get("tool_calls") or []:
        fn = call["function"]
        try:
            args = json.loads(fn.get("arguments") or "{}")
            result = functions[fn["name"]](**args)
            content = result if isinstance(result, str) else json.dumps(result)
        except Exception as e:  # noqa: BLE001  (the error goes back to the model)
            content = json.dumps({"error": f"{type(e).__name__}: {e}"})
        out.append({"role": "tool", "tool_call_id": call.get("id"), "content": content})
    return out


_TYPES = {"object": lambda v: isinstance(v, dict), "array": lambda v: isinstance(v, list),
          "string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool),
          "null": lambda v: v is None,
          "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
          "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)}


def schema_errors(obj, schema, path="$"):
    errs = []
    t = schema.get("type")
    if t and not _TYPES[t](obj):
        return [f"{path}: expected {t}, got {type(obj).__name__}"]
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{path}: {obj!r} not in {schema['enum']}")
    if isinstance(obj, dict):
        props = schema.get("properties", {})
        for r in schema.get("required", []):
            if r not in obj:
                errs.append(f"{path}: missing required {r!r}")
        for k, v in obj.items():
            if k in props:
                errs += schema_errors(v, props[k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: unexpected property {k!r}")
    if isinstance(obj, list) and "items" in schema:
        for i, v in enumerate(obj):
            errs += schema_errors(v, schema["items"], f"{path}[{i}]")
    return errs


def top_k_cosine(query, docs, k):
    def norm(v):
        return math.sqrt(sum(x * x for x in v))
    qn = norm(query)
    sims = []
    for i, d in enumerate(docs):
        dn = norm(d)
        s = sum(a * b for a, b in zip(query, d)) / (qn * dn) if qn and dn else 0.0
        sims.append((-s, i))
    return [i for _, i in sorted(sims)[:k]]


def best_concurrency(runs, max_p95_s=None):
    best = None
    for r in runs:
        lat = sorted(r["latency_s"])
        p95 = lat[math.ceil(0.95 * len(lat)) - 1]
        if max_p95_s is not None and p95 > max_p95_s:
            continue
        tput = r["completion_tokens"] / r["wall_s"]
        if best is None or tput > best[0] or (tput == best[0] and r["concurrency"] < best[1]):
            best = (tput, r["concurrency"])
    return None if best is None else best[1]
