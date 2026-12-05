# /// script
# requires-python = ">=3.10"
# dependencies = ["openai>=2"]
# ///
"""Option 3 of Module 59 §1: the official openai package, run with uv so nothing is installed globally.

    uv run modules/59-workflows/clients/ask_openai.py "question"            # thinking off
    uv run modules/59-workflows/clients/ask_openai.py --think "question"    # thinking on, reasoning shown dim
    uv run modules/59-workflows/clients/ask_openai.py --stream "question"
    cat notes.txt | uv run modules/59-workflows/clients/ask_openai.py "Summarise this."

The client reads OPENAI_BASE_URL and OPENAI_API_KEY; the defaults here point at the local Qwen4 server. Unset
them (and set a real key) and the same script talks to OpenAI. Server-specific fields go in extra_body.
"""
import argparse
import os
import stat
import sys

from openai import OpenAI

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--think", action="store_true")
ap.add_argument("--stream", action="store_true")
ap.add_argument("--model", default=os.environ.get("MODEL", "qwen4-35b-a3b"))
a = ap.parse_args()
# read stdin only when it is a pipe or a file (an open terminal, or an idle inherited stdin, would block)
_mode = os.fstat(0).st_mode
q = a.question + ("\n\n" + sys.stdin.read() if stat.S_ISFIFO(_mode) or stat.S_ISREG(_mode) else "")

client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"),
                api_key=os.environ.get("OPENAI_API_KEY", "none"))
kw = {"model": a.model, "messages": [{"role": "user", "content": q}],
      "extra_body": {"chat_template_kwargs": {"enable_thinking": a.think}}}
if a.stream:
    for chunk in client.chat.completions.create(stream=True, **kw):
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print()
else:
    r = client.chat.completions.create(**kw)
    m = r.choices[0].message
    if getattr(m, "reasoning_content", None):   # llama-server's extra field, not part of OpenAI's schema
        print(f"\033[2m{m.reasoning_content}\033[0m\n", file=sys.stderr)
    print(m.content)
    print(f"[{r.usage.prompt_tokens} prompt + {r.usage.completion_tokens} completion tokens]", file=sys.stderr)
