"""Module 56's measurements: Qwen4-35B-A3B on llama.cpp under different placements, settings and backends.

    flock /tmp/learn-jax-gpu.lock python3 modules/56-llamacpp-qwen4/sweep.py [--only NAME ...]   (on the host)

For each configuration in CONFIGS it starts a llama.cpp server, measures prompt processing (~4.3k tokens of
Shakespeare) and generation (256 tokens) through the HTTP API, records VRAM in use, and stops the server. One JSON
line per configuration goes to runs/56-llamacpp-qwen4/sweep.jsonl.

Backends:
  vulkan   ggml-org's server-vulkan-b12973 image (serve.sh)
  rocm     ggml-org's server-rocm-b12973 image, the same build compiled for HIP (serve.sh BACKEND=rocm)
  hip      the same source compiled here for gfx1102 with ROCm 10.1 (make build-llamacpp-hip; serve.sh BACKEND=hip)
  unsloth  the llama-server binary Unsloth Studio installed in ~/.unsloth (unslothai's build 12966, Vulkan), run
           directly on the host with the same flags, so the comparison is build-and-settings, not Studio's wrapper

Placement is always explicit (--fit off, --n-cpu-moe N): see serve.sh for why. A watchdog stops any server whose
VRAM use passes 14,000 MiB. Host-only (stdlib + podman): the server is the thing being measured.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "runs" / "56-llamacpp-qwen4"
PORT = 8085
NAME = "learn-jax-qwen4-sweep"
VRAM = Path("/sys/class/drm/card1/device/mem_info_vram_used")
VRAM_LIMIT_MIB = 14000
CACHE = Path.home() / ".local/share/containers/storage/volumes/learn-jax-cache/_data"   # /cache, seen from the host
UNSLOTH_SERVER = Path.home() / ".unsloth/llama.cpp/build/bin/llama-server"
ENGRAM_Q8 = "gguf/qwen4/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
MTP = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
NO_MTP = ["MTP=0"]   # handled by Server: serve.sh's MTP=0, or leaving the flags out for the host binary

# name -> (backend, n_cpu_moe, extra flags). serve.sh's defaults: 32k context, MTP on, engram on CPU via mmap.
CONFIGS = {
    # placement: how many layers' experts live in system RAM (41 = all of them)
    "vulkan-ncmoe41":       ("vulkan", 41, []),
    "vulkan-ncmoe34":       ("vulkan", 34, []),
    "vulkan-ncmoe29":       ("vulkan", 29, []),
    # speculative decoding with the model's own multi-token-prediction layer
    "vulkan-ncmoe29-nomtp": ("vulkan", 29, NO_MTP),
    "rocm-ncmoe29-nomtp":   ("rocm", 29, NO_MTP),
    # long context: KV cache cost (only the 10 attention layers have one) and an 8-bit cache
    "vulkan-ncmoe34-128k":  ("vulkan", 34, ["-c", "131072"]),
    "vulkan-ncmoe34-128k-kvq8": ("vulkan", 34, ["-c", "131072", "-ctk", "q8_0", "-ctv", "q8_0"]),
    # the engram table at Q8_0 (21.8 GB, rel. RMSE 0.005) instead of the bundled IQ4_NL (11.5 GB, 0.076)
    "vulkan-ncmoe29-engramq8": ("vulkan", 29, ["--ple", "/cache/" + ENGRAM_Q8]),
    # the same build, compiled for ROCm/HIP
    "rocm-ncmoe41":         ("rocm", 41, []),
    "rocm-ncmoe29":         ("rocm", 29, []),
    # the same source compiled natively for gfx1102 with ROCm 10.1: does MTP work there?
    "hip-ncmoe29":          ("hip", 29, []),
    "hip-ncmoe29-nomtp":    ("hip", 29, NO_MTP),
    # tuning the native HIP build (run with --gen-runs 4 --copy-task): draft length, prompt batch, extra drafting,
    # ROCm's hipBLASLt, loading the weights into RAM instead of mapping the file, CPU thread polling
    "hip-draft1":           ("hip", 29, ["--spec-draft-n-max", "1"]),
    "hip-draft3":           ("hip", 29, ["--spec-draft-n-max", "3"]),
    "hip-draft4":           ("hip", 29, ["--spec-draft-n-max", "4"]),
    "hip-ub1024":           ("hip", 29, ["-ub", "1024"]),
    "hip-ub1024-ncmoe30":   ("hip", 30, ["-ub", "1024"]),
    "hip-ub2048":           ("hip", 29, ["-ub", "2048"]),
    "hip-ub4096":           ("hip", 29, ["-b", "4096", "-ub", "4096"]),
    "hip-mtp-ngram":        ("hip", 29, ["--spec-type", "draft-mtp,ngram-mod"]),
    "hip-hipblaslt":        ("hip", 29, ["ENV:ROCBLAS_USE_HIPBLASLT=1"]),
    "hip-nommap":           ("hip", 29, ["--load-mode", "none"]),
    "hip-poll100":          ("hip", 29, ["--poll", "100"]),
    # 64k context (Hermes Agent's minimum) on llama.cpp b13097, for a daily driver: stock Q4 vs SC117's abliterated
    # 3-bit files (serve.sh MODEL_SET). "SH:NAME=value" sets serve.sh's environment. NCMOE chosen from the GGUF's
    # per-layer expert sizes for ~1 GB of margin under the watchdog.
    "b13097-q4-32k":        ("hip", 30, ["SH:LLAMA_TAG=b13097"]),   # today's default settings, newer build
    "b13097-q4-64k":        ("hip", 32, ["SH:LLAMA_TAG=b13097", "-c", "65536"]),
    "abl-q3-64k-ncmoe30":   ("hip", 30, ["SH:MODEL_SET=abl-q3", "-c", "65536"]),
    "abl-q3-64k-ncmoe29":   ("hip", 29, ["SH:MODEL_SET=abl-q3", "-c", "65536"]),
    "abl-q3-128k-kvq8":     ("hip", 30, ["SH:MODEL_SET=abl-q3", "-c", "131072", "-ctk", "q8_0", "-ctv", "q8_0"]),
    "gsq-iq3-64k-ncmoe27":  ("hip", 27, ["SH:MODEL_SET=gsq-iq3", "-c", "65536"]),
    "gsq-iq3-64k-ncmoe26":  ("hip", 26, ["SH:MODEL_SET=gsq-iq3", "-c", "65536"]),
    "gsq-iq3-128k-kvq8":    ("hip", 29, ["SH:MODEL_SET=gsq-iq3", "-c", "131072", "-ctk", "q8_0", "-ctv", "q8_0"]),
    # Unsloth's build, plain and with its GPU cache for CPU-resident experts
    "unsloth-ncmoe29":      ("unsloth", 29, []),
    "unsloth-ncmoe34":      ("unsloth", 34, []),
    "unsloth-ncmoe34-moecache2g": ("unsloth", 34, ["--moe-cache-mib", "2048"]),
}

BASE = ["--jinja", "--metrics", "--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "-c", "32768", "--fit", "off", "-ngl", "999"]


def vram_mib() -> float:
    return int(VRAM.read_text()) / 2**20


class Server:
    def __init__(self, backend: str, ncmoe: int, flags: list[str]):
        self.mtp = "MTP=0" not in flags
        self.env = " ".join(f[4:] for f in flags if f.startswith("ENV:"))   # "ENV:NAME=value" → inside the container
        self.sh = dict(f[3:].split("=", 1) for f in flags if f.startswith("SH:"))   # "SH:NAME=value" → serve.sh
        self.backend, self.ncmoe = backend, ncmoe
        self.flags = [f for f in flags if f != "MTP=0" and not f.startswith(("ENV:", "SH:"))]
        self.peak = 0.0
        self.proc = None

    def start(self) -> float:
        self.stop()
        if self.backend == "unsloth":
            q = CACHE / "gguf/qwen4"
            flags = [f.replace("/cache/", str(CACHE) + "/") for f in self.flags]
            cmd = [str(UNSLOTH_SERVER), "--host", "127.0.0.1", "--port", str(PORT),
                   "-m", str(q / "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
                   *BASE, *(MTP if self.mtp else []), "--n-cpu-moe", str(self.ncmoe), *flags]
            self.log = open(OUT / "unsloth-server.log", "w")  # noqa: SIM115  (open for the server process's lifetime)
            self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
            # serve.sh brings its own watchdog for the containers; the host binary gets this one, polling every 0.5 s
            threading.Thread(target=self._guard, args=(self.proc,), daemon=True).start()
        else:
            env = {**os.environ, "BACKEND": self.backend, "NCMOE": str(self.ncmoe), "MTP": "1" if self.mtp else "0",
                   "SERVE_ENV": self.env, **self.sh}
            # no pipes: serve.sh's watchdog keeps running in the background and would hold a captured pipe open
            subprocess.run([str(HERE / "serve.sh"), "--detach", "--name", NAME, "--port", str(PORT), "--", *self.flags],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        threading.Thread(target=self._peak, daemon=True).start()
        t0 = time.time()
        while time.time() - t0 < 900:
            self.watchdog()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        return time.time() - t0
            except OSError:
                pass
            if not self.running():
                raise RuntimeError("server exited")
            time.sleep(0.5)
        raise TimeoutError("server not ready after 900 s")

    def _guard(self, proc):
        while proc.poll() is None:
            if vram_mib() > VRAM_LIMIT_MIB:
                os.killpg(proc.pid, signal.SIGKILL)
                print(f"watchdog: VRAM above {VRAM_LIMIT_MIB} MiB, killed the unsloth server", flush=True)
                return
            time.sleep(0.5)

    def _peak(self):  # VRAM in use, sampled every 0.2 s while the server runs (prompt batches peak between samples)
        time.sleep(1)
        while self.running():
            self.peak = max(self.peak, vram_mib())
            time.sleep(0.2)

    def running(self) -> bool:
        if self.backend == "unsloth":
            return self.proc is not None and self.proc.poll() is None
        r = subprocess.run(["podman", "inspect", "-f", "{{.State.Running}}", NAME], capture_output=True, text=True, check=False)
        return r.stdout.strip() == "true"

    def watchdog(self):
        self.peak = max(self.peak, vram_mib())
        if vram_mib() > VRAM_LIMIT_MIB:
            self.stop()
            raise RuntimeError(f"watchdog: VRAM above {VRAM_LIMIT_MIB} MiB, server stopped")

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
        self.proc = None
        subprocess.run(["podman", "rm", "-f", "-t", "0", NAME], capture_output=True, check=False)


def post(path: str, body: dict, timeout=900) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


COPY_TASK = ("Here is a Python module. Rewrite it in full with every function renamed from snake_case to camelCase "
             "and nothing else changed.\n\n```python\n" + "\n\n".join(
                 f"def compute_value_{i}(x, y):\n    \"\"\"Return the {i}th combination of x and y.\"\"\"\n"
                 f"    total = x * {i} + y\n    if total > {i * 10}:\n        return total - {i}\n    return total"
                 for i in range(1, 13)) + "\n```")


def measure(srv: Server, gen_runs: int = 2, copy_task: bool = False) -> dict:
    """Prompt processing on ~4.3k tokens (twice, keep the faster), then 256 generated tokens with `gen_runs` seeds.
    copy_task: also time a reply that mostly copies its prompt (renaming functions in code), where drafting from
    the context (ngram speculative decoding) can help."""
    text = (HERE / "prompt.txt").read_text()
    pps = []
    for _ in range(2):
        pps.append(post("/completion", {"prompt": text, "n_predict": 1, "cache_prompt": False})["timings"])
        srv.watchdog()
    pp = max(pps, key=lambda t: t["prompt_per_second"])
    gens = []
    for seed in range(1, gen_runs + 1):
        r = post("/completion", {"prompt": "Write a short story about a lighthouse keeper who finds a message in a "
                                            "bottle.\n\n", "n_predict": 256, "temperature": 0.7, "top_p": 0.8,
                                 "top_k": 20, "seed": seed, "cache_prompt": False})
        gens.append(r["timings"])
        srv.watchdog()
    tg = [g["predicted_per_second"] for g in gens]
    out = {"pp_tokens": pp["prompt_n"], "pp_tok_s": pp["prompt_per_second"],
           "tg_tok_s": sum(tg) / len(tg), "tg_runs": tg,
           "draft_n": sum(g.get("draft_n") or 0 for g in gens),
           "draft_accepted": sum(g.get("draft_n_accepted") or 0 for g in gens)}
    if copy_task:
        r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": COPY_TASK}], "max_tokens": 700,
                                          "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        t = r["timings"]
        out.update(copy_tok_s=t["predicted_per_second"], copy_tokens=t["predicted_n"],
                   copy_draft_n=t.get("draft_n") or 0, copy_draft_accepted=t.get("draft_n_accepted") or 0)
        srv.watchdog()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--gen-runs", type=int, default=2, help="generation runs (seeds) per configuration")
    ap.add_argument("--copy-task", action="store_true", help="also time a copy-heavy reply (for ngram drafting)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    idle = vram_mib()
    for name, (backend, ncmoe, flags) in CONFIGS.items():
        if a.only and name not in a.only:
            continue
        print(f"== {name}", flush=True)
        row = {"name": name, "backend": backend, "n_cpu_moe": ncmoe, "flags": flags, "vram_idle_mib": round(idle)}
        srv = Server(backend, ncmoe, flags)
        try:
            row["load_s"] = round(srv.start(), 1)
            row["vram_loaded_mib"] = round(vram_mib())
            row.update(measure(srv, a.gen_runs, a.copy_task))
            row["gen_runs"] = a.gen_runs
            row["vram_after_mib"] = round(vram_mib())
            row["vram_peak_mib"] = round(srv.peak)
        except Exception as e:  # noqa: BLE001  (record the failure and move on)
            row["error"] = str(e)[-1000:]
        finally:
            srv.stop()
        print(json.dumps(row), flush=True)
        with open(OUT / "sweep.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        time.sleep(5)


if __name__ == "__main__":
    main()
