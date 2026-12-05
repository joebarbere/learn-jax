import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="59 · Everyday workflows with local models")


@app.cell
def _():
    import marimo as mo
    import json
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    import learnjax as lj

    ex = lj.load_exercises(mo.notebook_dir())
    RUNS = Path(mo.notebook_dir()).parents[1] / "runs" / "59-workflows"
    return RUNS, ex, json, lj, mo, np, plt


@app.cell
def _(RUNS, json):
    def _rl(name):
        p = RUNS / f"{name}.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []

    tools_runs = _rl("tools")
    orders_runs = _rl("orders")
    batch_runs = _rl("batch")
    vision_runs = _rl("vision")
    embed = json.loads((RUNS / "embed.json").read_text()) if (RUNS / "embed.json").exists() else None
    return batch_runs, embed, orders_runs, tools_runs, vision_runs


@app.cell
def _(mo):
    mo.md(r"""
    # 59 · Everyday workflows with local models

    **Take first:** Module 19 (a local OpenAI-compatible server), Module 56 (Qwen4 on this card), Module 39 (agents
    and tools, built from scratch). Module 27 (LM Studio, its APIs) helps.

    **Goal:** a model behind a local server is only as useful as what you can do with it from a shell or a short
    script. This module is the toolbox: the three ways people usually talk to such a server, and five jobs they
    usually give it — calling tools, filling a JSON schema, reading an image, working through a batch, and
    searching their own files — each run against Qwen4 on this machine and measured, with a 1.5B model alongside
    for scale.

    **You will:** call the server with curl + jq, Simon Willison's `llm` and the `openai` package · write the
    agent loop that runs tool calls, and score two models on 21 graded tool tasks · see why a JSON schema beats
    "reply with JSON" · read receipts into JSON through the vision projector · find the batch size that maximizes
    throughput · index the course's own lessons with `llm` and a 30-line plugin · query your own prompt history.

    All measurements come from `run_all.sh` (about 40 minutes); the lesson reads them.
    """)
    return


@app.cell
def _(mo):
    mo.callout(mo.md(r"""
    **Where this came from**

    OpenAI's Chat Completions API (**2023**) became the common language of language-model servers, so llama.cpp,
    LM Studio, vLLM and Ollama all answer it, and any client written for one works with the rest. Function
    calling arrived in the same API in June **2023**; JSON mode and then schema-constrained "structured outputs"
    followed in **2023–2024**, the latter built on grammar-constrained decoding that llama.cpp had offered since
    **2023** (GBNF grammars). Simon Willison started the `llm` command-line tool in **2023**, logging every prompt
    to SQLite and growing a plugin system for local models, embeddings and, in **2025**, tools.

    *Timeline: Module 00b.*
    """), kind="neutral")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1 · One server, three clients

    `make qwen4-up` serves Qwen4 at `http://127.0.0.1:8080/v1`. Anything that speaks OpenAI's Chat Completions
    API can use it with any non-empty key. From a shell, people usually pick one of three tools; each is in
    `clients/`, tested against this server.

    **curl + jq**: nothing to install, and it shows the protocol itself. `clients/chat.sh` wraps it:

    ```bash
    curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model": "qwen4-35b-a3b",
           "messages": [{"role": "user", "content": "What is 17*23? Answer with the number only."}],
           "chat_template_kwargs": {"enable_thinking": false}}' \
      | jq -r '.choices[0].message.content'                          # → 391
    clients/chat.sh "question"                                       # the same, plus a token count on stderr
    STREAM=1 clients/chat.sh "question"                              # tokens as they arrive
    git diff | clients/chat.sh "Write a commit message for this."    # piped text joins the question
    ```

    `chat_template_kwargs` is llama-server's, not OpenAI's: it reaches the chat template, which is how thinking is
    switched per request. A thinking reply carries its reasoning in `reasoning_content`, beside `content`.

    **`llm`** (Simon Willison; `uv tool install llm`): the one to use every day. It logs every exchange to
    SQLite, continues conversations, and takes piped text, files and images:

    ```bash
    cp clients/extra-openai-models.yaml "$(dirname "$(llm logs path)")/"   # registers model id "qwen4"
    llm keys set local --value none
    llm -m qwen4 "Name three uses of a lighthouse."
    cat notes.txt | llm -m qwen4 -s "Summarise in three bullets."     # -s: a system prompt
    llm -c "Now in one sentence."                                     # continue the last conversation
    llm -m qwen4 -a photo.jpg "What is in this photo?"                # an attachment (the mmproj handles it)
    llm chat -m qwen4                                                 # an interactive session
    ```

    `llm` sends only standard OpenAI fields, so thinking follows the server's default (on); start the server with
    `serve.sh --detach -- --reasoning off` for quick questions.

    **The `openai` package**: for scripts. It no longer ships a command-line tool, so `clients/ask_openai.py`
    declares its dependency inline (PEP 723) and `uv run` builds a cached environment for it:
    `uv run clients/ask_openai.py --think --stream "question"`. The client reads `OPENAI_BASE_URL` and
    `OPENAI_API_KEY`, and so does every tool built on it that doesn't override them, which is often all it takes
    to point such a tool at a local server. Fields OpenAI doesn't define go in `extra_body=...`.

    **One trap all three share.** Each reads standard input when it isn't a terminal, to pick up piped text. Run
    from a script, cron job or agent whose stdin is an open pipe nobody writes to, it waits forever (`llm` did,
    the first time this module ran it from an automated shell). Add `< /dev/null` when nothing is piped in.
    """)
    return


@app.cell
def _(ex, lj, mo):
    _stream = [
        'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":null}}]}',
        'data: {"choices":[{"index":0,"delta":{"content":"Three"}}]}',
        'data: {"choices":[{"index":0,"delta":{"content":" hundred"}}]}',
        "",
        'data: {"choices":[{"index":0,"delta":{"content":" ninety-one."}}]}',
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
        'data: {"choices":[],"usage":{"prompt_tokens":24,"completion_tokens":5}}',
        "data: [DONE]"]
    _a = lj.attempt(ex.sse_text, _stream)
    mo.vstack([mo.md(r"""
    With `"stream": true` the reply arrives as **server-sent events**: one `data: {json}` line per chunk, each
    holding a `delta`, then `data: [DONE]`. `chat.sh` strips the prefix with `sed` and joins the deltas with
    `jq -j`. **Your turn:** `sse_text`, on the lines a stream really sends (a role-only first chunk, a blank
    keep-alive, an empty final delta and a usage chunk with no choices).
    """), _a.view(mo), mo.md("✅" if _a.ok and _a.value == "Three hundred ninety-one." else "")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2 · Tool calling, by hand

    A tool call is four messages. You send the conversation and a list of `tools` (a name, a description, and
    JSON Schema for the arguments). The model answers with `tool_calls` instead of text, each with an `id`, a
    function name and its arguments as a JSON *string*. You run them and append one `{"role": "tool",
    "tool_call_id": ..., "content": ...}` message per call. You send everything back, and the model either asks for
    more or answers in text. That loop is the whole of an agent (Module 39 built one around a small model with
    constrained decoding); `tasks.agent` is it in 20 lines of standard library:

    ```python
    for turn in range(max_turns):
        msg = chat(base, model, messages, tools=TOOLS)["choices"][0]["message"]
        messages.append(msg)
        if not msg.get("tool_calls"):
            return msg["content"]                      # done: the model answered
        messages += run_tool_calls(msg)                # one "tool" message per call
    ```

    The server does the hard part: llama-server (with `--jinja`) renders `tools` into the model's chat template
    in the format it was trained on, and parses what the model writes back into `tool_calls`. Errors are content
    too: if the arguments don't parse or the tool raises, send the error back as the tool's result, and a good
    model corrects itself.
    """)
    return


@app.cell
def _(ex, json, lj, mo):
    _fns = {"get_weather": lambda city, unit="celsius": {"city": city, "temperature": 4, "unit": unit},
            "calculator": lambda expression: 48213 * 9177}
    _msg = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_0", "type": "function", "function": {"name": "get_weather",
                                                           "arguments": '{"city": "Denver", "unit": "celsius"}'}},
        {"id": "call_1", "type": "function", "function": {"name": "calculator", "arguments": '{"expr": "48213*9177"}'}}]}
    _a = lj.attempt(ex.tool_messages, _msg, _fns)
    mo.vstack([mo.md("**Your turn:** `tool_messages`, on a reply with two calls, the second with a wrong argument "
                     "name (it should come back as an error the model can read):"), _a.view(mo),
               mo.md(f"```json\n{json.dumps(_a.value, indent=1)}\n```" if _a.ok else "")])
    return


@app.cell
def _(mo, tools_runs):
    mo.stop(not tools_runs, mo.callout(mo.md(
        "**Run the measurements first:** `flock /tmp/learn-jax-gpu.lock modules/59-workflows/run_all.sh` (about 40 "
        "minutes; it starts and stops the servers it needs). The exercises work without it."), kind="warn"))
    _kinds = list(tools_runs[0]["summary"]["by_kind"])
    _hdr = "| model | " + " | ".join(_kinds) + " | all 21 | right tools | s per task |"
    _sep = "|---" * (len(_kinds) + 4) + "|"
    _rows = []
    for r in tools_runs:
        _s = r["summary"]
        _n = {k: sum(x["kind"] == k for x in r["rows"]) for k in _kinds}
        _rows.append(f"| {r['label']}{', thinking' if r.get('thinking') else ''} | " +
                     " | ".join(f"{round(_s['by_kind'][k] * _n[k])}/{_n[k]}" for k in _kinds) +
                     f" | {100 * _s['correct']:.0f}% | {100 * _s['right_tools']:.0f}% | {_s['mean_seconds']:.1f} |")
    _table = "\n".join([_hdr, _sep] + _rows)
    mo.md(f"""
    ## 3 · How well does it work?

    `run_all.py tools` runs `tasks.agent` on 21 tasks with five toy tools (a calculator, a weather table,
    currency conversion, and listing and reading files in a small workspace), each with an answer it must contain:
    a temperature, an exact product, a count read from a CSV, a converted total, and three questions that need no
    tool at all. "Right tools" means it called every tool the task needs, and none when none is needed.

    {_table}
    """)
    return


@app.cell
def _(mo, tools_runs):
    mo.stop(not tools_runs)
    _bad = [(r["label"] + (", thinking" if r.get("thinking") else ""), x) for r in tools_runs for x in r["rows"]
            if not x["correct"]]
    _rows = "\n".join(f"| {lab} | {x['q'][:70]} | {', '.join(c['name'] for c in x['calls']) or '–'} | "
                      f"{(x['answer'] or '(none)')[:110].replace('|', '/').replace(chr(10), ' ')} |" for lab, x in _bad[:12])
    mo.md(f"""
    Every miss, with the tools it called and the start of its answer:

    | run | task | tools called | answer |
    |---|---|---|---|
    {_rows}

    The 1.5B model handles one call at a time well, and even two at once, but not a plan: asked to count items in
    a file, it *describes* the call it would make ("I will call the `list_files` function…") and stops, or lists
    the files and then invents the count without reading one. Qwen4 makes every tool call right; its one slip,
    with thinking on, is a garbled sentence after the thinking ended. A small model is fine for single,
    well-described calls; chains that must read a result before deciding the next step need the larger one, or
    Module 39's trick of constraining the small model's output to a tool call.
    """)
    return


@app.cell
def _(ex, lj, mo, orders_runs):
    mo.stop(not orders_runs)
    import sys as _sys
    _sys.path.insert(0, str(mo.notebook_dir()))
    import tasks as _T
    _rows = "\n".join(
        f"| {r['label']} | {m} | {100 * s['parsed']:.0f}% | {100 * s['fenced']:.0f}% | {100 * s['fields']:.0f}% | "
        f"{100 * s['all_six']:.0f}% | {s['mean_seconds']:.1f} |" for r in orders_runs for m, s in r["summary"].items())
    _samples = [x for x in orders_runs[0]["rows"] if not x["schema"]][:1] + \
        [x for x in orders_runs[0]["rows"] if x["schema"]][:1]
    _check = [lj.attempt(ex.schema_errors, _T.parse_reply(x["raw"]), _T.ORDER_SCHEMA) for x in _samples]
    _bad = lj.attempt(ex.schema_errors, {"item": "lamp", "quantity": "3", "unit_price": 12, "currency": "CAD",
                                         "city": "Oslo", "express": "yes", "note": "rush"}, _T.ORDER_SCHEMA)
    mo.vstack([mo.md(f"""
    ## 4 · Structured output: ask for JSON, or require it

    Twenty-four order messages, written several ways ("a dozen", "€19.5", "x4", express or not), each turned into six
    fields. Once with the instruction alone ("Reply with the JSON only"), once with the same instruction plus
    `response_format: {{"type": "json_schema", ...}}`, which llama-server turns into a grammar: at every step, tokens
    that would break the schema are masked out before sampling (Module 39's constrained decoding).

    | model | how | parses as JSON | wrapped in a ``` fence | fields right | all six right | s per order |
    |---|---|---|---|---|---|---|
    {_rows}

    "Reply with the JSON only" is a request; the schema is a guarantee. Without it Qwen4 wraps every reply in a
    Markdown code fence, so a script calling `json.loads` on the reply fails every time unless it strips the fence
    first (`tasks.grade_order` does). With it the reply is bare JSON, every field has the declared type and every
    enum a legal value — and it is faster, because there is nothing to say but the JSON.

    **Your turn:** `schema_errors`, a validator for the part of JSON Schema these tools use. Two real replies
    (should be valid) and one hand-made bad one:
    """), *[c.view(mo) for c in _check], _bad.view(mo)])
    return


@app.cell
def _(RUNS, mo, vision_runs):
    mo.stop(not vision_runs)
    _s = vision_runs[0]["summary"]
    _img = mo.image(str(RUNS / "receipts" / "receipt-03.png"), width=260)
    _r = vision_runs[0]["rows"][3]
    mo.hstack([_img, mo.md(f"""
    ## 5 · Reading images into JSON

    `make_receipts.py` draws ten receipts (store, a date in one of three formats, two to seven lines, tax, total,
    a slight rotation) and keeps the true fields. Each goes through the vision projector with a four-field schema:

    | field | right |
    |---|---|
    | store | {100 * _s['store']:.0f}% |
    | date (as YYYY-MM-DD) | {100 * _s['date']:.0f}% |
    | total | {100 * _s['total']:.0f}% |
    | number of line items | {100 * _s['n_items']:.0f}% |

    All four right on {100 * _s['all_four']:.0f}% of receipts, {_s['mean_seconds']:.1f} s each; an image costs about
    {_s['mean_prompt_tokens']:.0f} prompt tokens. This one came back as `{_r['raw']}`: the date printed day-first,
    returned in ISO form, because the prompt asked for it.
    """)], widths=[1, 2])
    return


@app.cell
def _(batch_runs, ex, lj, mo, np, plt):
    mo.stop(not batch_runs)
    _fig, _ax = plt.subplots(figsize=(6, 2.6))
    for _r in batch_runs:
        _c = [x["concurrency"] for x in _r["runs"]]
        _ax.plot(_c, [x["tok_s"] for x in _r["runs"]], "o-", label=_r["label"])
    _ax.set_xscale("log", base=2); _ax.set_xlabel("requests in flight"); _ax.set_ylabel("generated tokens / s")
    _ax.legend(fontsize=8); _ax.grid(alpha=0.3)
    _q4 = batch_runs[0]["runs"]
    _rows = "\n".join(f"| {x['concurrency']} | {x['wall_s']:.1f} | {x['tok_s']:.1f} | "
                      f"{np.percentile(x['latency_s'], 50):.1f} | {sorted(x['latency_s'])[int(np.ceil(0.95 * len(x['latency_s']))) - 1]:.1f} |"
                      for x in _q4)
    _a = lj.attempt(ex.best_concurrency, _q4)
    _b = lj.attempt(ex.best_concurrency, _q4, 10.0)
    mo.vstack([mo.md(f"""
    ## 6 · A batch: how many requests at once?

    Sixteen passages to summarize in one sentence (about 330 prompt tokens and up to 64 new tokens each), sent
    1, 2, 4 and 8 at a time. llama-server runs several requests in one batch (its `--parallel` slots, 4 here by
    default), so the GPU reads each weight once for all of them: the same trick as batching in training, and the
    reason generation, which is memory-bound (Module 56), speeds up per request in flight.

    | in flight | wall time (s) | tokens/s | median latency (s) | p95 latency (s) |
    |---|---|---|---|---|
    {_rows}

    Tokens per second here counts only generated tokens, and with 330-token prompts and short answers most of the
    wall time is reading prompts: one at a time, Qwen4 manages {_q4[0]['tok_s']:.0f} tokens/s on this job against
    the 30 it generates at when the prompt is already read (Module 56). Two in flight more than double throughput,
    four add a little more, and eight add nothing but latency: the server has four slots, so the other four wait
    in a queue. The small model still gains a little from four to eight ({batch_runs[-1]['runs'][-2]['tok_s']:.0f} →
    {batch_runs[-1]['runs'][-1]['tok_s']:.0f} tokens/s). For a batch job the answer is "as many as the server has slots"; for people
    waiting on answers, the latency column decides.
    """), _fig, mo.md("**Your turn:** `best_concurrency`, with no latency limit and with a 10-second p95 limit:"),
               _a.view(mo), _b.view(mo)])
    return


@app.cell
def _(embed, mo):
    mo.stop(embed is None)
    _rows = "\n".join(f"| {q['q']} | {q['want']} | {q['plain'] or '–'} | {q['instruct'] or '–'} |"
                      for q in embed["questions"])
    mo.md(f"""
    ## 7 · Searching your own files

    `llm` stores embeddings in SQLite collections (`llm embed-multi`) and searches them by cosine similarity (`llm
    similar`). Its built-in embedding models are OpenAI's, and they can't be pointed at another server, so
    `llm-local-embed/` is a plugin that registers any `/v1/embeddings` endpoint as model `local-embed`: one hook
    and one class, 30 lines (`llm install -e modules/59-workflows/llm-local-embed`). `run_all.sh` serves
    Qwen3-Embedding-0.6B on the CPU (LM Studio's copy, so nothing new to download) and `embed_eval.py` indexes the
    title and goal of each of the course's {embed['n_docs']} lessons, then asks 12 questions whose answer is one
    known module:

    ```bash
    llm embed-multi lessons -m local-embed --files runs/59-workflows/docs '*.md' --store
    llm similar lessons -c "Instruct: Given a question, retrieve the course lesson that answers it
    Query: How do I serve a model that is bigger than my GPU's memory?"
    ```

    | | top 1 | top 3 | mean reciprocal rank |
    |---|---|---|---|
    | plain question | {100 * embed['plain']['hit1']:.0f}% | {100 * embed['plain']['hit3']:.0f}% | {embed['plain']['mrr']:.2f} |
    | with Qwen3-Embedding's query instruction | {100 * embed['instruct']['hit1']:.0f}% | {100 * embed['instruct']['hit3']:.0f}% | {embed['instruct']['mrr']:.2f} |

    | question | right lesson | its rank, plain | with instruction |
    |---|---|---|---|
    {_rows}

    Qwen3-Embedding's model card asks for an instruction in front of each *query* (not each document). Here it
    changed nothing measurable: the same {sum(q['plain'] == 1 for q in embed['questions'])} of 12 questions rank
    the right lesson first either way. Twelve questions over short, on-topic texts is too small a test to see
    it; the card's numbers come from benchmarks with millions of documents. The misses are more instructive than
    the prefix: "how does a mixture of experts route tokens?" ranks Module 17 far down because its indexed goal
    never says "experts" (only its title says "MoE"), and the serving and agents questions land on Modules 19 and
    27, which are reasonable answers too. Retrieval can only find what the indexed text says: index more than a
    title and a paragraph, or write the summaries you index with the questions in mind.
    """)
    return


@app.cell
def _(embed, ex, lj, mo):
    _docs = [[1.0, 0.0, 0.2], [0.1, 1.0, 0.0], [0.7, 0.7, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.1, 0.0]]
    _a = lj.attempt(ex.top_k_cosine, [0.9, 0.3, 0.0], _docs, 3)
    mo.vstack([mo.md("**Your turn:** `top_k_cosine`, what `llm similar` does after embedding the query "
                     "(expect `[0, 2, 1]`):"), _a.view(mo)])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 8 · Your history is data

    Every `llm` prompt and response, with its model, timing and token counts, lands in a SQLite file
    (`llm logs path`). That makes your own use something you can query:

    ```bash
    llm logs -n 3                                   # the last three exchanges
    llm logs -q "lighthouse"                        # full-text search
    sqlite3 "$(llm logs path)" "select model, count(*), round(avg(duration_ms)) as ms,
      sum(input_tokens), sum(output_tokens) from responses group by model"
    llm templates edit summarize                    # save a prompt you reuse: llm -t summarize < file
    ```

    Templates (`-t`) and fragments (`-f`, reusable pieces of context such as a style guide or a file) make the
    prompts you rely on versioned files instead of things you retype. `llm --functions tools.py` exposes Python
    functions to the model as tools, the same protocol as section 2 with the loop run for you.

    **Coding assistants.** The same server drives them: Module 27 §10 points Claude Code at a local model through
    the Anthropic-compatible endpoint (llama-server has one too), and Module 19 §8 sets up aider. At Qwen4's 30
    tokens a second on this card, they are usable for focused edits and slow for broad refactors.
    """)
    return


@app.cell
def _(mo):
    quiz = mo.ui.radio(
        options={"Ask more firmly in the prompt: 'Reply with valid JSON only, no Markdown.'": "a",
                 "Send a JSON Schema as response_format, so the server constrains decoding to it": "b",
                 "Use a bigger model": "c"},
        label="**Check yourself:** a script parses a model's replies with `json.loads` and fails now and then. What fixes it for good?")
    quiz
    return (quiz,)


@app.cell
def _(mo, quiz):
    _fb = {
        "a": mo.callout(mo.md("It helps, but it is still a request: section 4's model wrapped every reply in a code "
                              "fence despite 'JSON only'."), kind="warn"),
        "b": mo.callout(mo.md("Right: with a schema, tokens that would break it can't be sampled, so every reply "
                              "parses and validates (and section 4 found it faster too)."), kind="success"),
        "c": mo.callout(mo.md("Qwen4 is the bigger model here, and it fenced every reply. Formatting is a decoding "
                              "problem, not a capability one."), kind="warn"),
    }
    _fb.get(quiz.value, mo.md(""))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Further reading

    * Simon Willison, [llm documentation](https://llm.datasette.io/) — other OpenAI-compatible servers
      (`extra-openai-models.yaml`), logs, templates, fragments, tools and writing plugins.
    * OpenAI, [Function calling guide](https://platform.openai.com/docs/guides/function-calling) — the protocol
      every server here imitates.
    * ggml-org, [llama-server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) —
      `response_format`, tool calling with `--jinja`, `/v1/embeddings`, `--parallel`.
    * Qwen, [Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) — the model card, including the
      query instruction format.

    **Next:** Module 60 — managing models: downloads and the cache, GGUF files, LM Studio headless, fine-tune to
    served model, and running Heretic.
    """)
    return


if __name__ == "__main__":
    app.run()
