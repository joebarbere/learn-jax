"""Reference solutions for Module 60 (see exercises.py for the specifications)."""
import fnmatch
import re


def select_files(files, include=None, exclude=None):
    def any_match(f, pats):
        return any(fnmatch.fnmatch(f, p) for p in pats)
    return [f for f in files if (include is None or any_match(f, include)) and not any_match(f, exclude or [])]


def cache_usage(entries):
    blobs, repos = {}, {}
    for e in entries:
        blobs[e["blob"]] = e["size"]
        repos.setdefault(e["repo"], {})[e["blob"]] = e["size"]
    return {"total": sum(blobs.values()), "apparent": sum(e["size"] for e in entries),
            "repos": {r: sum(b.values()) for r, b in repos.items()}}


_SPLIT = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def gguf_sets(paths):
    sets = {}
    for p in paths:
        m = _SPLIT.match(p)
        key, k, n = (m.group(1), int(m.group(2)), int(m.group(3))) if m else (p, 1, 1)
        s = sets.setdefault(key, {"files": [], "parts": 0, "_ks": set()})
        s["files"].append(p)
        s["parts"] = max(s["parts"], n)
        s["_ks"].add(k)
    for s in sets.values():
        s["files"].sort()
        s["complete"] = s.pop("_ks") == set(range(1, s["parts"] + 1)) and len(s["files"]) == s["parts"]
    return sets


def pick_quant(options, vram_gib, overhead_gib):
    fit = [o for o in options if o[2] + overhead_gib <= vram_gib]
    if not fit:
        return None
    return max(fit, key=lambda o: (o[1], -o[2]))[0]


def parse_metrics(text):
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "{" in line:
            key = line[:line.index("}") + 1]
            rest = line[line.index("}") + 1:].split()
        else:
            key, *rest = line.split()
        out[key] = float(rest[0])
    return out
