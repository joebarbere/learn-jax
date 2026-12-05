"""Module 60, section 5 (step 2b): put the base model's tokenizer files next to a merged fine-tune.

    containers/run.sh env JAX_PLATFORMS=cpu python modules/60-model-management/fix_tokenizer.py <merged_dir> <base_repo>

Why: transformers 5 (which Unsloth saves with) writes tokenizer_config.json in a newer layout
("extra_special_tokens" as a list) and leaves out vocab.json and merges.txt. llama.cpp's converter at b12375
reads tokenizers through the older layout and stops ("Cannot find Llama BPE tokenizer"). A LoRA on attention
projections never changes the tokenizer, so the base repo's own files are the right ones. The originals are kept
as *.saved so the change is visible.
"""
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"]


def main(merged: str, repo: str):
    d = Path(merged)
    base = Path(snapshot_download(repo, allow_patterns=FILES))
    for f in FILES:
        if (d / f).exists():
            shutil.copy2(d / f, d / (f + ".saved"))
        if (base / f).exists():
            shutil.copy2(base / f, d / f)
            print(f"{f}: from {repo}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
