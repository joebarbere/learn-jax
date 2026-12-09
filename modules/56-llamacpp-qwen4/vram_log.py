"""How much VRAM does the desktop really use? Log it, so the server's budget can be set from data.

    python3 modules/56-llamacpp-qwen4/vram_log.py            # log every 5 s to runs/56-llamacpp-qwen4/vram.csv
    python3 modules/56-llamacpp-qwen4/vram_log.py --report   # summarize what was logged

The card's total in use (mem_info_vram_used) is split into the llama-server's own share and everything else (the
desktop: gnome-shell, Xwayland, Firefox, ...). Each process's share comes from the kernel's DRM fdinfo
(drm-memory-vram, counted once per DRM client). llama.cpp allocates its KV cache and compute buffers when it loads, so
its share stays flat; the desktop's share is the part that moves. The budget that matters:
    server peak + desktop peak + reserve <= mem_info_vram_total
Host-only, stdlib.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

DEV = Path("/sys/class/drm/card1/device")
OUT = Path(__file__).resolve().parents[2] / "runs" / "56-llamacpp-qwen4" / "vram.csv"
SERVER = {"llama-server"}


def mib(name: str) -> float:
    return int((DEV / name).read_text()) / 2**20


def by_process() -> dict[str, float]:
    """MiB of VRAM per command name, each DRM client counted once (a process can hold several fds to one client)."""
    seen, out = set(), {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            comm = (p / "comm").read_text().strip()
            fds = list((p / "fdinfo").iterdir())
        except OSError:
            continue
        for f in fds:
            try:
                txt = f.read_text()
            except OSError:
                continue
            if "drm-client-id" not in txt:
                continue
            kv = dict(line.split(":", 1) for line in txt.splitlines() if ":" in line)
            cid = (kv.get("drm-pdev", "").strip(), kv["drm-client-id"].strip())
            if cid in seen:
                continue
            seen.add(cid)
            v = kv.get("drm-memory-vram", "0 KiB").split()
            out[comm] = out.get(comm, 0.0) + int(v[0]) / 1024
    return out


def log(interval: float):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "used_mib", "server_mib", "desktop_mib", "top"])
        while True:
            used, procs = mib("mem_info_vram_used"), by_process()
            server = sum(v for k, v in procs.items() if k in SERVER)
            top = sorted(((v, k) for k, v in procs.items() if k not in SERVER), reverse=True)[:3]
            w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), round(used), round(server), round(used - server),
                        " ".join(f"{k}={v:.0f}" for v, k in top)])
            fh.flush()
            time.sleep(interval)


def report():
    if not OUT.exists():
        print("nothing logged yet")
        return
    with open(OUT) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print("nothing logged yet")
        return
    d = sorted(float(r["desktop_mib"]) for r in rows)
    q = lambda f: d[min(len(d) - 1, int(f * len(d)))]
    total = mib("mem_info_vram_total")
    worst = max(rows, key=lambda r: float(r["desktop_mib"]))
    print(f"{len(rows)} samples, {rows[0]['time']} .. {rows[-1]['time']}; card total {total:.0f} MiB")
    print(f"desktop (everything but llama-server): median {q(0.5):.0f}, p99 {q(0.99):.0f}, max {d[-1]:.0f} MiB")
    print(f"  at the max ({worst['time']}): {worst['top']}")
    print(f"server peak seen: {max(float(r['server_mib']) for r in rows):.0f} MiB")
    print(f"room for the server with a 300 MiB reserve over the desktop's max: {total - d[-1] - 300:.0f} MiB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--interval", type=float, default=5.0)
    a = ap.parse_args()
    report() if a.report else log(a.interval)
