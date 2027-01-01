// Greedy, grammar-constrained answers checked in one pass (used by r3/wide.py).
// argv: model gpu_layers sequences threads grammar_file token_A token_B
// stdin:  "<id> <n_draft> <tok>..." per sequence, blank line = run the batch, EOF = stop
// stdout: "<id> <best:logitA:logitB>..." for the token after the prompt and after each draft token,
//         where best is the most likely token that the grammar allows at that point.
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
struct Seq { std::string id; int nd; std::vector<llama_token> t; };
int main(int c, char ** v) {
    if (c < 8) return 2;
    llama_log_set([](ggml_log_level l, const char * s, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(s, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = atoi(v[2]);
    auto * m = llama_model_load_from_file(v[1], mp); if (!m) return 3;
    const auto * vc = llama_model_get_vocab(m); const int nv = llama_vocab_n_tokens(vc);
    std::ifstream gf(v[5]); std::stringstream gs; gs << gf.rdbuf(); const std::string g = gs.str();
    const int A = atoi(v[6]), B = atoi(v[7]), ns = atoi(v[3]), cap = ns * 512;
    auto cp = llama_context_default_params();
    cp.n_ctx = cap; cp.n_batch = cap; cp.n_ubatch = cap; cp.n_seq_max = ns; cp.kv_unified = true;
    cp.n_threads = cp.n_threads_batch = atoi(v[4]);
    auto * ctx = llama_init_from_model(m, cp); if (!ctx) return 4;
    printf("ready\n"); fflush(stdout);
    std::string line; std::vector<Seq> q;
    while (std::getline(std::cin, line)) {
        if (!line.empty()) { std::istringstream s(line); Seq x; s >> x.id >> x.nd; llama_token t; while (s >> t) x.t.push_back(t); q.push_back(x); continue; }
        llama_memory_clear(llama_get_memory(ctx), true);
        auto b = llama_batch_init(cap, 0, 1); b.n_tokens = 0;
        for (size_t i = 0; i < q.size(); i++) for (size_t p = 0; p < q[i].t.size(); p++) {
            if (b.n_tokens >= cap) { fprintf(stderr, "batch too long\n"); return 6; }
            const int k = b.n_tokens++; b.token[k] = q[i].t[p]; b.pos[k] = p; b.n_seq_id[k] = 1; b.seq_id[k][0] = i;
            b.logits[k] = p + 1 >= q[i].t.size() - q[i].nd;
        }
        if (llama_decode(ctx, b)) return 5;
        int k = 0;
        for (auto & x : q) {
            printf("%s", x.id.c_str());
            auto * gr = llama_sampler_init_grammar(vc, g.c_str(), "root"); if (!gr) return 7;
            for (size_t p = 0; p < x.t.size(); p++, k++) {
                if (p + 1 < x.t.size() - x.nd) continue;
                if (p >= x.t.size() - x.nd) llama_sampler_accept(gr, x.t[p]);
                const float * lg = llama_get_logits_ith(ctx, k);
                std::vector<llama_token_data> d(nv); for (int j = 0; j < nv; j++) d[j] = {j, lg[j], 0};
                llama_token_data_array a = {d.data(), d.size(), -1, false}; llama_sampler_apply(gr, &a);
                int best = -1; float bl = -INFINITY; for (size_t j = 0; j < a.size; j++) if (a.data[j].logit > bl) { bl = a.data[j].logit; best = a.data[j].id; }
                printf(" %d:%.6f:%.6f", best, lg[A], lg[B]);
            }
            printf("\n"); llama_sampler_free(gr);
        }
        printf("done\n"); fflush(stdout); llama_batch_free(b); q.clear();
    }
    llama_free(ctx); llama_model_free(m); return 0;
}
