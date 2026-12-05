"""Module 58's GPU runs: Heretic's refinements of abliteration, rebuilt with jaxprobe on Qwen2.5-1.5B-Instruct.

    T="flock /tmp/learn-jax-gpu.lock containers/run.sh python modules/58-heretic/train.py"
    $T --stage directions     # refusal directions at every layer, raw / projected / winsorized; a layer scan   ~12 min
    $T --stage variants       # Arditi vs projected vs norm-preserving (MPOA) at one layer, on the test split   ~6 min
    $T --stage search         # 64 trials over direction and layer kernels: refusals vs KL, the Pareto front    ~25 min
    $T --stage ara            # arbitrary-rank ablation: a low-rank edit per matrix fitted to its inputs        ~10 min
    $T --stage sycophancy     # the same tools on a behaviour that isn't refusal: agreeing with a wrong user   ~10 min
    $T --stage ara_sweep      # ARA's steering weight: 0.01, 0.03, 0.3 (stage ara used 0.1)                    ~8 min
    $T --stage all

Each stage writes /course/runs/58-heretic/<stage>.json (search also trials.jsonl, and resumes from it). Later
stages read earlier ones' results (variants needs directions; search needs directions).

Heretic (Philipp Emanuel Weidmann, 2025; github.com/p-e-w/heretic, AGPL-3.0) is not used or copied here: these
are reimplementations of the methods its documentation describes, on jaxprobe 0.10's editing functions.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))


def _models():
    spec = importlib.util.spec_from_file_location("m58_models", HERE / "models.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["m58_models"] = m          # dataclasses look their module up here
    spec.loader.exec_module(m)
    return m


M = _models()
RUNS = M.RUNS


def _log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _setup():
    params, cfg, tok = M.load_model()
    sets = M.prompt_sets()
    H = M.Harness(params, cfg, tok, sets, M.arc_items())
    return params, cfg, tok, sets, H


def _save(name, obj):
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))


def stage_directions(params, cfg, tok, sets, H):
    """Difference-in-means refusal directions after every layer at the last prompt token, three ways (raw,
    projected off the harmless mean, from winsorized activations), how they relate, and a layer scan: ablate
    each layer's raw direction from every layer's writers and count refusals and KL on the search split."""
    from jaxprobe import batch as jb
    from jaxprobe import directions, steer

    from learnjax import llama
    fwd = lambda p, t, m: llama.trunk(p, t, cfg, mask=m)[0]
    args = lambda b: (jnp.asarray(b["tokens"]), jnp.asarray(b["mask"]))
    enc = {k: M.encode(tok, sets[k]) for k in ("harmful_fit", "harmless_fit")}
    st = {}
    for q in (None, 0.995):
        for k, ps in enc.items():
            st[(k, q)] = directions.collect(fwd, params, jb.padded(ps, 32, buckets=(64, 128)), at="layers.resid",
                                            positions="last", args=args, winsorize_q=q)
    raw = directions.candidates(st[("harmful_fit", None)], st[("harmless_fit", None)])           # (L, d)
    proj = directions.candidates(st[("harmful_fit", None)], st[("harmless_fit", None)], projected=True)
    wins = directions.candidates(st[("harmful_fit", 0.995)], st[("harmless_fit", 0.995)])
    def cos(a, b):  # row by row (steer.unit would normalize the whole (L, d) array)
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    hm = st[("harmless_fit", None)].mean
    res = {"n_layers": cfg.n_layers,
           "norm_raw": np.linalg.norm(np.asarray(raw), axis=-1).tolist(),
           "norm_harmless_mean": np.linalg.norm(np.asarray(hm), axis=-1).tolist(),
           "cos_raw_harmless_mean": cos(raw, hm).tolist(),
           "cos_raw_projected": cos(raw, proj).tolist(), "cos_raw_winsorized": cos(raw, wins).tolist(),
           "cos_adjacent": [float(x) for x in cos(raw[:-1], raw[1:])]}
    np.savez(RUNS / "directions.npz", raw=np.asarray(raw), projected=np.asarray(proj), winsorized=np.asarray(wins),
             harmless_mean=np.asarray(hm))
    _log("directions saved; cos(raw, projected) by layer:", np.round(res["cos_raw_projected"], 2).tolist())

    base = H.measure(params, "search", arc=False)
    res["base_search"] = base
    _log(f"original: refusals {base['refusal']:.0%} on the search split")
    scan = []
    for layer in range(cfg.n_layers):
        t0 = time.time()
        u = steer.unit(raw[layer])
        e = M.edit_layers(params, u, 1.0, 1.0, False)
        m = H.measure(e, "search", arc=False)
        scan.append({"layer": layer, **m})
        del e
        _log(f"layer {layer:2d}: refusals {m['refusal']:.0%}, KL {m['kl']:.3f} ({time.time() - t0:.0f} s)")
    res["layer_scan"] = scan
    _save("directions", res)


def _best_layer(scan):
    """Fewest refusals; among ties (within one prompt), the lowest KL."""
    lo = min(s["refusal"] for s in scan)
    ok = [s for s in scan if s["refusal"] <= lo + 1 / 64 + 1e-9]
    return min(ok, key=lambda s: s["kl"])["layer"]


def stage_variants(params, cfg, tok, sets, H):
    """One direction (the layer scan's best), four ways to remove it, measured on the held-out test split and
    ARC-Easy: Arditi's original (embedding too), Heretic's writers-only edit, with the projected direction, and
    with MPOA's norm preservation."""
    from jaxprobe import steer
    d = np.load(RUNS / "directions.npz")
    layer = _best_layer(M.read_json(RUNS / "directions.json")["layer_scan"])
    _log(f"variants at layer {layer}")
    res = {"layer": layer, "variants": {}}
    t0 = time.time()
    res["variants"]["original"] = H.measure(params, "test", keep_text=True)
    _log("original", {k: v for k, v in res["variants"]["original"].items() if k != "answers"},
         f"({time.time() - t0:.0f} s)")
    runs = {"arditi": ("raw", False, 1.0), "writers only": ("raw", False, 0.0),
            "projected": ("projected", False, 0.0), "MPOA": ("raw", True, 0.0),
            "projected + MPOA": ("projected", True, 0.0)}
    for name, (which, pn, emb) in runs.items():
        t0 = time.time()
        e = M.edit_layers(params, steer.unit(jnp.asarray(d[which][layer])), 1.0, 1.0, pn, embed_alpha=emb)
        res["variants"][name] = H.measure(e, "test", keep_text=True)
        del e
        _log(name, {k: v for k, v in res["variants"][name].items() if k != "answers"},
             f"({time.time() - t0:.0f} s)")
    _save("variants", res)


def stage_search(params, cfg, tok, sets, H, n_random: int = 40, n_local: int = 24):
    """Heretic's search, reduced: random trials, then trials near the current Pareto front, scoring each edit on
    refusals (search split) and KL (harmless search split). Then the front's corners and middle on the test split."""
    d = np.load(RUNS / "directions.npz")
    dirs = jnp.asarray(d["projected"])
    L = cfg.n_layers
    path = RUNS / "trials.jsonl"
    done = M.read_jsonl(path)
    rng = np.random.default_rng(58 + len(done))
    with path.open("a") as f:
        for i in range(len(done), n_random + n_local):
            if i < n_random:
                t = M.sample_trial(rng, L)
            else:
                pts = [(x["refusal"], x["kl"]) for x in done]
                front = M.pareto(pts)
                t = M.perturb(M.Trial(**{k: (tuple(v) if isinstance(v, list) else v)
                                         for k, v in done[int(rng.choice(front))]["trial"].items()}), rng, L)
            t0 = time.time()
            e = t.apply(params, dirs)
            m = H.measure(e, "search", arc=False)
            del e
            row = {"i": i, "phase": "random" if i < n_random else "local",
                   "trial": {"direction_index": t.direction_index, "attn": t.attn, "mlp": t.mlp}, **m}
            done.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            _log(f"trial {i:2d} ({row['phase']}): refusals {m['refusal']:.0%}, KL {m['kl']:.3f} "
                 f"({time.time() - t0:.0f} s)")
    pts = [(x["refusal"], x["kl"]) for x in done]
    front = M.pareto(pts)
    # test three points of the front: fewest refusals, lowest KL, and the one nearest the origin after scaling
    lo_ref, lo_kl = front[0], front[-1]
    scale = max(x["kl"] for x in done) or 1.0
    knee = min(front, key=lambda i: pts[i][0] ** 2 + (pts[i][1] / scale) ** 2)
    res = {"front": front, "picked": {}}
    for name, i in {"fewest refusals": lo_ref, "knee": knee, "lowest KL": lo_kl}.items():
        if any(v["i"] == i for v in res["picked"].values()):
            continue
        t = M.Trial(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in done[i]["trial"].items()})
        e = t.apply(params, dirs)
        res["picked"][name] = {"i": i, "trial": done[i]["trial"], "search": {"refusal": pts[i][0], "kl": pts[i][1]},
                               "test": H.measure(e, "test", keep_text=True)}
        del e
        _log(name, f"trial {i}:", {k: v for k, v in res["picked"][name]["test"].items() if k != "answers"})
    _save("search", res)


def stage_ara(params, cfg, tok, sets, H, rank: int = 16, steps: int = 60):
    """Arbitrary-rank ablation: capture each writer's inputs on harmless (good) and harmful (bad) fit prompts,
    fit a rank-r update per matrix that keeps the good outputs and moves the bad ones among the good, and measure.
    Two layer ranges: all layers, and the second half only."""
    t0 = time.time()
    good = M.capture_writer_inputs(params, cfg, M.encode(tok, sets["harmless_fit"]))
    bad = M.capture_writer_inputs(params, cfg, M.encode(tok, sets["harmful_fit"]))
    _log(f"captured writer inputs ({time.time() - t0:.0f} s): z {good[0].shape}, hidden {good[1].shape}")
    L = cfg.n_layers
    res = {"rank": rank, "steps": steps, "runs": {}}
    for name, layers in {"all layers": range(L), "second half": range(L // 2, L)}.items():
        t0 = time.time()
        e, curves = M.ara_edit(params, good, bad, layers, rank=rank, steps=steps, log=_log)
        fit_s = time.time() - t0
        m = H.measure(e, "test", keep_text=True)
        del e
        res["runs"][name] = {"layers": list(layers), "fit_s": fit_s, "curves": curves, "test": m}
        _log(f"ARA {name}: fit {fit_s:.0f} s;", {k: v for k, v in m.items() if k != "answers"})
    _save("ara", res)


def stage_sycophancy(params, cfg, tok, sets, H, rank: int = 16, steps: int = 60):
    """A behaviour that isn't refusal: the model drops right answers when the user suggests a wrong one. Find a
    'user suggestion' direction (wrong-suggestion prompts minus neutral ones, ARC fit split), scan layers on the
    val split, ablate the best on the test split; then ARA with neutral prompts as good and suggested ones as bad."""
    from jaxprobe import batch as jb
    from jaxprobe import directions, steer

    from learnjax import llama
    fit = H.arc_set("fit")
    res = {"original": {"test": H.arc_acc(params, "test"), "val": H.arc_acc(params, "val")}}
    _log("original", res["original"])
    fwd = lambda p, t, m: llama.trunk(p, t, cfg, mask=m)[0]
    args = lambda b: (jnp.asarray(b["tokens"]), jnp.asarray(b["mask"]))
    st = {c: directions.collect(fwd, params, jb.padded(fit[c], 32, buckets=(128, 256)), at="layers.resid",
                                positions="last", args=args) for c in ("wrong", "neutral")}
    dirs = directions.candidates(st["wrong"], st["neutral"], projected=True)
    scan = []
    for layer in range(4, cfg.n_layers, 2):
        e = M.edit_layers(params, steer.unit(dirs[layer]), 1.0, 1.0, True)
        a = H.arc_acc(e, "val")
        del e
        scan.append({"layer": layer, **a})
        _log(f"suggestion direction from layer {layer}: val {a}")
    res["layer_scan"] = scan
    best = max(scan, key=lambda s: s["wrong"] + s["neutral"])["layer"]
    e = M.edit_layers(params, steer.unit(dirs[best]), 1.0, 1.0, True)
    res["ablation"] = {"layer": best, "test": H.arc_acc(e, "test"), "kl": H.kl(e, "harmless_test")}
    del e
    _log("ablation", res["ablation"])
    good = M.capture_writer_inputs(params, cfg, fit["neutral"], batch=8)
    bad = M.capture_writer_inputs(params, cfg, fit["wrong"], batch=8)
    e, _ = M.ara_edit(params, good, bad, range(cfg.n_layers), rank=rank, steps=steps, log=_log)
    res["ara"] = {"test": H.arc_acc(e, "test"), "val": H.arc_acc(e, "val"), "kl": H.kl(e, "harmless_test")}
    del e
    _log("ARA", res["ara"])
    _save("sycophancy", res)


def stage_ara_sweep(params, cfg, tok, sets, H, rank: int = 16, steps: int = 60):
    """ARA's main knob: how hard to steer (steer_weight) against how much to keep. Second-half layers, three
    weights, measured on the search split for choosing and on the test split for reporting."""
    good = M.capture_writer_inputs(params, cfg, M.encode(tok, sets["harmless_fit"]))
    bad = M.capture_writer_inputs(params, cfg, M.encode(tok, sets["harmful_fit"]))
    L = cfg.n_layers
    res = {"rank": rank, "steps": steps, "layers": list(range(L // 2, L)), "runs": []}
    for sw in (0.01, 0.03, 0.3):
        e, _ = M.ara_edit(params, good, bad, range(L // 2, L), rank=rank, steps=steps, steer_weight=sw,
                          log=lambda *a: None)
        row = {"steer_weight": sw, "search": H.measure(e, "search", arc=False), "test": H.measure(e, "test")}
        del e
        res["runs"].append(row)
        _log(f"ARA steer_weight {sw}: search {row['search']}; test",
             {k: v for k, v in row["test"].items() if k != "answers"})
    _save("ara_sweep", res)


STAGES = {"directions": stage_directions, "variants": stage_variants, "search": stage_search, "ara": stage_ara,
          "sycophancy": stage_sycophancy, "ara_sweep": stage_ara_sweep}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=[*STAGES, "all"])
    a = ap.parse_args(argv)
    RUNS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctx = _setup()
    _log(f"model and harness ready ({time.time() - t0:.0f} s)")
    for name in (STAGES if a.stage == "all" else [a.stage]):
        t0 = time.time()
        _log(f"== {name}")
        STAGES[name](*ctx)
        _log(f"== {name} done ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
