"""Module 60, section 1: everything big that models brought onto this machine, measured (standard library only).

    python3 modules/60-model-management/inventory.py            # prints a table, writes runs/60-model-management/inventory.json

Walks the course cache volume (GGUF files, the Hugging Face hub cache, datasets, llama.cpp builds), the container
images, LM Studio's model folder, and the host caches tools leave behind. The Hugging Face cache is measured by
resolving every snapshot symlink to the file it points at and counting each file once, which is what it costs on
disk; a plain `du` that follows links would count shared files once per repo that uses them.
"""
from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "60-model-management" / "inventory.json"
MIN = 100 * 2**20          # list things of 100 MiB or more


def du(path: Path) -> int:
    """Bytes on disk under path (real files only, each inode once)."""
    seen, total = set(), 0
    for dp, _, fs in os.walk(path):
        for f in fs:
            p = os.path.join(dp, f)
            if os.path.islink(p):
                continue
            st = os.stat(p)
            if (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                total += st.st_blocks * 512
    return total


def hf_repos(hub: Path) -> list[dict]:
    """One row per cached repo: its files followed through the symlinks, each counted once; plus how many bytes
    it shares with other repos."""
    owners: dict[str, set] = {}
    rows = []
    for repo in sorted(hub.glob("models--*")) + sorted(hub.glob("datasets--*")):
        files = {}
        for snap in (repo / "snapshots").glob("*"):
            for p in snap.rglob("*"):
                if p.is_file():
                    real = os.path.realpath(p)
                    files[real] = os.stat(real).st_blocks * 512
        for real in files:
            owners.setdefault(real, set()).add(repo.name)
        rows.append({"repo": repo.name.split("--", 1)[1].replace("--", "/"), "dir": repo.name, "bytes": sum(files.values()),
                     "files": files})
    for r in rows:
        r["shared_bytes"] = sum(b for f, b in r.pop("files").items() if len(owners[f]) > 1)
    return rows


def hf_entries(hub: Path) -> list[dict]:
    """Every snapshot file in the hub cache as {repo, revision, name, blob, size}: blob is the real file the
    symlink chain ends at (what the exercises' cache_usage dedupes on)."""
    out = []
    for repo in sorted(hub.glob("models--*")):
        for snap in sorted((repo / "snapshots").glob("*")):
            for p in sorted(snap.rglob("*")):
                if p.is_file():
                    real = os.path.realpath(p)
                    out.append({"repo": repo.name.split("--", 1)[1].replace("--", "/"), "revision": snap.name[:12],
                                "name": str(p.relative_to(snap)), "blob": os.path.relpath(real, hub),
                                "size": os.stat(real).st_size})
    return out


def repo_tree(repo: str) -> list[dict]:
    """A Hub repository's files and sizes (the public API; no download, no login)."""
    url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        return [{"path": x["path"], "size": x.get("size", 0)} for x in json.loads(r.read()) if x["type"] == "file"]


def main():
    vol = Path(subprocess.run(["podman", "volume", "inspect", "learn-jax-cache", "-f", "{{.Mountpoint}}"],
                              capture_output=True, text=True, check=True).stdout.strip())
    items = []

    def add(kind, name, path, size, note=""):
        if size >= MIN:
            items.append({"kind": kind, "name": name, "path": str(path), "bytes": size, "note": note})

    for p in sorted((vol / "gguf").rglob("*")):
        if p.is_file():
            add("gguf", p.name, p, p.stat().st_blocks * 512)
    hub = vol / "hf" / "hub"
    for r in hf_repos(hub):
        add("hf", r["repo"], hub / r["dir"], r["bytes"], f"{r['shared_bytes'] / 2**30:.1f} GiB shared with other repos"
            if r["shared_bytes"] else "")
    for d in ("learnjax", "llama.cpp", "jaxcache", "ccache"):
        for p in sorted((vol / d).glob("*")) if (vol / d).is_dir() else []:
            add({"learnjax": "dataset", "llama.cpp": "build"}.get(d, "cache"), f"{d}/{p.name}", p,
                du(p) if p.is_dir() else p.stat().st_blocks * 512)
    imgs = json.loads(subprocess.run(["podman", "images", "--format", "json"], capture_output=True, text=True,
                                     check=True).stdout)
    for im in {im["Id"]: im for im in imgs}.values():                 # one image with two tags is one image
        names = im.get("Names") or []
        name = names[0] if names else "<untagged> " + im["Id"][:12]
        note = "layers may be shared with other images" + (f"; also tagged {', '.join(names[1:])}" if names[1:] else "")
        add("image", name, "podman", im["Size"], note)
    lms = Path.home() / ".lmstudio" / "models"
    for p in sorted(lms.rglob("*.gguf")) if lms.is_dir() else []:
        add("lmstudio", p.name, p, p.stat().st_blocks * 512)
    for p in (Path.home() / ".unsloth", Path.home() / ".cache" / "uv", Path.home() / ".cache" / "huggingface"):
        if p.exists():
            add("host", str(p).replace(str(Path.home()), "~"), p, du(p))
    df = subprocess.run(["podman", "system", "df"], capture_output=True, text=True, check=False).stdout
    images_total = next((ln.split()[3] for ln in df.splitlines() if ln.startswith("Images")), "?")
    items.sort(key=lambda x: -x["bytes"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    try:
        tree = repo_tree("unsloth/Qwen4-35B-A3B-GGUF")
    except OSError:
        tree = None
    OUT.write_text(json.dumps({"items": items, "images_on_disk": images_total, "hf_entries": hf_entries(hub),
                               "qwen4_repo": tree,
                               "hub_shared_store_bytes": du(hub / "blobs") if (hub / "blobs").is_dir() else 0}, indent=1))
    for x in items:
        print(f"{x['bytes'] / 2**30:7.2f} GiB  {x['kind']:<8} {x['name'][:60]:<60} {x['note']}")
    print(f"container images, counted once each layer: {images_total}")


if __name__ == "__main__":
    main()
