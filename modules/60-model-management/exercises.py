"""Module 60 exercises: the bookkeeping behind downloading, storing and serving models.

Replace each `raise NotImplementedError` with your code, then run `make test N=60`. The lesson previews a real
download with your `select_files`, measures this machine's Hugging Face cache with your `cache_usage`, groups
the GGUF files on disk with your `gguf_sets`, picks a quantization for a VRAM budget with your `pick_quant`, and
reads a live server's metrics with your `parse_metrics`.

Plain Python; no JAX.
"""
import fnmatch  # noqa: F401  (for your code)
import re  # noqa: F401


# ---------------------------------------------------------------- 1. what a download fetches
def select_files(files, include=None, exclude=None):
    """Which repository files `hf download --include ... --exclude ...` would fetch.

    files: repo-relative paths ("UD-Q4_K_XL/x-00001-of-00002.gguf"). include/exclude: lists of glob patterns
    (fnmatch rules: "*" also matches "/"), or None. A file is kept if include is None or it matches at least one
    include pattern, AND it matches no exclude pattern. Return the kept paths in their original order.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 2. what the cache really holds
def cache_usage(entries):
    """Disk used by a Hugging Face cache, counting each stored file once.

    The hub cache keeps every file once under blobs/<hash>; each revision's snapshots/<rev>/<name> is a symlink to
    a blob, so two revisions sharing a file share its bytes. entries: a list of dicts
    {"repo": str, "revision": str, "name": str, "blob": str, "size": int}, one per snapshot file.
    Return {"total": bytes on disk (each blob once), "apparent": sum over all entries (what a naive walk through
    the symlinks would count), "repos": {repo: bytes of the distinct blobs that repo uses}}.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 3. split GGUF files
def gguf_sets(paths):
    """Group GGUF file paths into models.

    A split model's files are named "<stem>-00001-of-00003.gguf", "<stem>-00002-of-00003.gguf", … (five digits each,
    1-based). A file without that pattern is a model on its own. Return a dict {stem_or_path: {"files": sorted
    list of paths, "parts": n (as the names say; 1 if unsplit), "complete": bool}}, keyed by the path minus the
    "-0000k-of-0000n.gguf" suffix for split files, and by the path itself otherwise. A set is complete if it has
    exactly the parts 1..n. Files that say different n for the same stem: use the largest n.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 4. choosing a quantization
def pick_quant(options, vram_gib, overhead_gib):
    """The most precise quantization whose weights fit next to a fixed overhead (KV cache, buffers, display).

    options: a list of (name, bits_per_weight, size_gib). Fits: size_gib + overhead_gib <= vram_gib. Among those
    that fit, return the name with the most bits per weight (on a tie, the smaller file). None if nothing fits.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 5. reading a server's metrics
def parse_metrics(text):
    """Parse Prometheus text-format metrics (what llama-server's /metrics returns) into a dict.

    Lines starting with '#' (HELP, TYPE) and blank lines are skipped. Every other line is
    'name value' or 'name{label="x",other="y"} value', optionally followed by a timestamp. The key is the name, or
    the name with its label block exactly as written ('name{label="x"}'); the value is a float ('NaN', '+Inf' and
    '-Inf' included).
    """
    raise NotImplementedError
