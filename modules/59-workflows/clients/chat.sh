#!/usr/bin/env bash
# Option 1 of Module 59 §1: talk to the server with curl + jq, nothing to install.
#   clients/chat.sh "question"                 # one answer, thinking off
#   THINK=1 clients/chat.sh "question"         # thinking on (the reasoning goes to stderr, the answer to stdout)
#   STREAM=1 clients/chat.sh "question"        # print tokens as they arrive
#   cat notes.txt | clients/chat.sh "Summarise this in three bullets."   # piped text is appended to the question
# BASE (default http://127.0.0.1:8080/v1) and OPENAI_API_KEY point it at any OpenAI-compatible server.
set -euo pipefail
BASE=${BASE:-http://127.0.0.1:8080/v1}; MODEL=${MODEL:-qwen4-35b-a3b}
q="${1:?usage: chat.sh \"question\"}"
# read stdin only when it is a pipe or a file: an open terminal (or an idle inherited stdin) would wait forever
{ [ -p /dev/stdin ] || [ -f /dev/stdin ]; } && q="$q"$'\n\n'"$(cat)"
think=$([ "${THINK:-0}" = 1 ] && echo true || echo false)
body=$(jq -n --arg m "$MODEL" --arg q "$q" --argjson t "$think" --argjson s "$([ "${STREAM:-0}" = 1 ] && echo true || echo false)" \
  '{model:$m, messages:[{role:"user",content:$q}], stream:$s, chat_template_kwargs:{enable_thinking:$t}}')
args=(-s "$BASE/chat/completions" -H 'Content-Type: application/json' -H "Authorization: Bearer ${OPENAI_API_KEY:-none}" -d "$body")
if [ "${STREAM:-0}" = 1 ]; then
  # server-sent events: one "data: {json}" line per chunk, then "data: [DONE]"
  curl -N "${args[@]}" | sed -un 's/^data: //p' | grep --line-buffered -v '^\[DONE\]' \
    | jq -rj --unbuffered '.choices[0].delta.content // empty'; echo
else
  r=$(curl "${args[@]}")
  jq -r '.choices[0].message.reasoning_content // empty' <<<"$r" >&2
  jq -r '.choices[0].message.content' <<<"$r"
  jq -r '"[\(.usage.prompt_tokens) prompt + \(.usage.completion_tokens) completion tokens]"' <<<"$r" >&2
fi
