// dump-logits: run a GGUF model on a fixed list of token ids and write every position's logits, so Python can
// compare them with the JAX model's. Built by build.sh against the patched libllama.
//
//   dump-logits model.gguf tokens.i32 out.f32 [prefill|step|last] [n_gpu_layers] [default|precise]
//
// tokens.i32: little-endian int32 token ids. out.f32: float32 logits, n_tokens x n_vocab, row-major.
// prefill: one batch with all tokens (the prompt path). step: one token per llama_process call, so every
// position after the first reads its past from the KV cache (the generation path). last: one batch, but only the
// last position's logits (for long prompts on big-vocabulary models). The last argument: default
// (llama.cpp's own settings: f16 KV cache, flash attention when the backend has it) or precise (f32 KV cache,
// no flash attention), to see how much of a difference comes from those two shortcuts.
//
// With DUMP_TENSORS=<dir> set, it also saves the graph's named intermediates as raw files plus an index.txt of
// "name type ne0 ne1 ne2 ne3" (type f32 or i32), through llama.cpp's eval callback: the debugging hook
// llama-eval-callback uses, but keeping whole tensors instead of printing a preview. Which tensors: DUMP_NAMES, a
// comma-separated list of name prefixes (Module 55 uses it on Qwen4: "ffn_moe_topk-,hc_inject-,ple_gate"), or by
// default speedgpt's cb() names: attn_norm-0, Qcur_rope-0, Vcur_ve-0, ffn_out-0, l_out-0, ..., result_norm,
// result_output.
#include "ggml-backend.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct dumper {
    std::string dir;
    FILE * index = nullptr;
    std::vector<uint8_t> buf;
    std::vector<std::string> prefixes = {"attn_norm-", "Qcur_rope-", "Vcur_ve-", "ffn_out-", "l_out-", "result_norm",
                                         "result_output"};
    bool wanted(const char * name) const {
        if (strchr(name, ' ')) return false;                    // skip views like "Vcur-0 (reshaped)"
        for (const auto & p : prefixes) {
            if (strncmp(name, p.c_str(), p.size()) == 0) return true;
        }
        return false;
    }
};

// ask == true: "do you want this tensor's data?"  ask == false: here it is (possibly on the GPU)
static bool on_tensor(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * d = (dumper *) user_data;
    if (ask) {
        return d->wanted(t->name);
    }
    if (!d->wanted(t->name) || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32)) {
        return true;
    }
    const size_t esize = ggml_type_size(t->type);                  // 4 for both
    d->buf.resize(ggml_nelements(t) * esize);
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, d->buf.data(), 0, d->buf.size());   // copies from whichever device holds it
    } else if (t->buffer && ggml_backend_buffer_is_host(t->buffer)) {
        // a strided view (e.g. a slice of a bigger tensor): gather it element by element from host memory
        uint8_t * dst = d->buf.data();
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
        for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
            memcpy(dst, (const uint8_t *) t->data + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3], esize);
            dst += esize;
        }
    } else {
        return true;                                               // a strided view on a GPU: skipped
    }
    const char * ext = t->type == GGML_TYPE_F32 ? "f32" : "i32";
    const std::string path = d->dir + "/" + t->name + "." + ext;
    FILE * f = fopen(path.c_str(), "wb");
    fwrite(d->buf.data(), 1, d->buf.size(), f);
    fclose(f);
    fprintf(d->index, "%s %s %lld %lld %lld %lld\n", t->name, ext, (long long) t->ne[0], (long long) t->ne[1],
            (long long) t->ne[2], (long long) t->ne[3]);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf tokens.i32 out.f32 [prefill|step] [n_gpu_layers] [default|precise]\n", argv[0]);
        return 1;
    }
    const std::string mode = argc > 4 ? argv[4] : "prefill";
    const int ngl = argc > 5 ? std::atoi(argv[5]) : 0;
    const bool precise = argc > 6 && std::string(argv[6]) == "precise";

    std::vector<llama_token> tokens;
    {
        FILE * f = fopen(argv[2], "rb");
        if (!f) { perror(argv[2]); return 1; }
        int32_t t;
        while (fread(&t, sizeof t, 1, f) == 1) tokens.push_back(t);
        fclose(f);
    }
    const int n = (int) tokens.size();

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "failed to load %s\n", argv[1]); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n; cp.n_batch = n; cp.n_ubatch = n;
    if (precise) {
        cp.type_k = GGML_TYPE_F32;
        cp.type_v = GGML_TYPE_F32;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    dumper dump;
    if (const char * dir = getenv("DUMP_TENSORS")) {
        dump.dir = dir;
        dump.index = fopen((dump.dir + "/index.txt").c_str(), "w");
        if (!dump.index) { perror(dir); return 1; }
        if (const char * names = getenv("DUMP_NAMES")) {
            dump.prefixes.clear();
            std::string all = names;
            for (size_t a = 0, b; a <= all.size(); a = b + 1) {
                b = all.find(',', a);
                if (b == std::string::npos) b = all.size();
                if (b > a) dump.prefixes.push_back(all.substr(a, b - a));
            }
        }
        cp.cb_eval = on_tensor;
        cp.cb_eval_user_data = &dump;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "failed to create the context\n"); return 1; }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const bool last = mode == "last";
    std::vector<float> out((size_t) (last ? 1 : n) * n_vocab);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    auto add = [&](int i, bool output = true) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, output);
    };

    if (mode == "prefill" || last) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) add(i, !last || i == n - 1);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "decode failed\n"); return 1; }
        if (last) {
            memcpy(out.data(), llama_get_logits_ith(ctx, n - 1), n_vocab * sizeof(float));
        } else {
            for (int i = 0; i < n; ++i) memcpy(&out[(size_t) i * n_vocab], llama_get_logits_ith(ctx, i), n_vocab * sizeof(float));
        }
    } else {
        for (int i = 0; i < n; ++i) {
            llama_batch_ext_clear(batch);
            add(i);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "decode %d failed\n", i); return 1; }
            memcpy(&out[(size_t) i * n_vocab], llama_get_logits_ith(ctx, 0), n_vocab * sizeof(float));
        }
    }

    FILE * f = fopen(argv[3], "wb");
    fwrite(out.data(), sizeof(float), out.size(), f);
    fclose(f);
    fprintf(stderr, "dump-logits: %d tokens x %d vocab (%s, ngl %d, %s) -> %s\n", n, n_vocab, mode.c_str(), ngl,
            precise ? "precise" : "default", argv[3]);

    if (dump.index) fclose(dump.index);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
