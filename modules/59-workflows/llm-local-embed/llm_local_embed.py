"""An llm plugin in 30 lines: register a local embedding server as an llm embedding model.

    llm install -e modules/59-workflows/llm-local-embed
    llm embed-models                          # now lists local-embed
    llm embed-multi notes -m local-embed --files notes/ '*.md'
    llm similar notes -c "how do I ..."

The server is any OpenAI-compatible /v1/embeddings endpoint (llama-server --embedding, LM Studio); set
LLM_LOCAL_EMBED_BASE (default http://127.0.0.1:8082/v1). llm's built-in OpenAI embedding models can't be pointed
at another server, which is why this plugin exists.
"""
import json
import os
import urllib.request

import llm


@llm.hookimpl
def register_embedding_models(register):
    register(LocalEmbedding())


class LocalEmbedding(llm.EmbeddingModel):
    model_id = "local-embed"
    batch_size = 32

    def embed_batch(self, items):
        base = os.environ.get("LLM_LOCAL_EMBED_BASE", "http://127.0.0.1:8082/v1").rstrip("/")
        body = json.dumps({"input": [i if isinstance(i, str) else i.decode() for i in items]}).encode()
        req = urllib.request.Request(base + "/embeddings", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = json.loads(r.read())["data"]
        return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]
