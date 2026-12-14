// dual-buffer fork: the plan of the single-read load (src/llama-load-plan.h, docs/DECISIONS.md 69). Every weight is read from
// the file once; its other instances are made from memory: from the host instance in the original format when it has one (the
// one whose buffer is ready first), else from a read buffer; a GPU weight alone is streamed.

#include "../src/llama-load-plan.h"

#include <cstdio>
#include <set>
#include <string>
#include <vector>

static int n_fail = 0;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        if (!(cond)) {                                           \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
            n_fail++;                                            \
        }                                                        \
    } while (0)

static llama_load_inst inst(const char * name, llama_load_kind kind, size_t nbytes, int rank = 0, size_t offs = 0, bool stream = false, int type = 12) {
    llama_load_inst li;
    li.name   = name;
    li.type   = type;
    li.nbytes = nbytes;
    li.kind   = kind;
    li.rank   = rank;
    li.offs   = offs;
    li.stream = stream;
    return li;
}

static const llama_load_group * group_of(const std::vector<llama_load_group> & gs, int i) {
    for (const auto & g : gs) {
        if (g.src == i) {
            return &g;
        }
        for (int d : g.deps) {
            if (d == i) {
                return &g;
            }
        }
    }
    return nullptr;
}

int main() {
    // the instances of a dual-buffer + flex + park model, in the order of their contexts
    std::vector<llama_load_inst> in = {
        inst("blk.0.ffn_up_exps.weight", LLAMA_LOAD_CPU,  100),            // 0: zone 3, repacked
        inst("blk.0.ffn_up_exps.weight", LLAMA_LOAD_HOST, 100, 2, 1000),   // 1: zone 3, the pinned copy (background rank 2)
        inst("blk.1.attn_q.weight",      LLAMA_LOAD_GPU,  10, 0, 0, true), // 2: zone 2: VRAM
        inst("blk.1.attn_q.weight",      LLAMA_LOAD_CPU,  10),             // 3: the repacked twin
        inst("blk.1.attn_q.weight",      LLAMA_LOAD_HOST, 10, 3, 2000),    // 4: the host copy
        inst("blk.1.ffn_norm.weight",    LLAMA_LOAD_GPU,  4, 0, 0, true, 0), // 5: zone 2, not repackable: VRAM
        inst("blk.1.ffn_norm.weight",    LLAMA_LOAD_HOST, 4, 1, 3000, false, 0), // 6: its CPU twin (rank 1)
        inst("blk.2.attn_q.weight",      LLAMA_LOAD_GPU,  10, 0, 0, true), // 7: zone 1: VRAM
        inst("blk.2.attn_q.weight",      LLAMA_LOAD_HOST, 10, 4, 500),     // 8: the park copy
        inst("output.weight",            LLAMA_LOAD_GPU,  50, 0, 0, true), // 9: a GPU weight alone: streamed
        inst("blk.3.attn_q.weight",      LLAMA_LOAD_GPU,  20, 0, 0, true), // 10: flex without a host copy: VRAM
        inst("blk.3.attn_q.weight",      LLAMA_LOAD_CPU,  20),             // 11: and the repacked twin: one read buffer
        inst("blk.4.attn_k.weight",      LLAMA_LOAD_CPU,  30),             // 12: a repacked weight alone: a read buffer
        inst("token_embd.weight",        LLAMA_LOAD_HOST, 40, 0, 50, false, 1), // 13: host, ready (rank 0)
        inst("token_embd.weight",        LLAMA_LOAD_GPU,  40, 0, 0, true, 1),   // 14: a tied output's GPU copy
        inst("blk.5.odd.weight",         LLAMA_LOAD_HOST, 8, 0, 60),       // 15: the same name ...
        inst("blk.5.odd.weight",         LLAMA_LOAD_CPU,  16),             // 16: ... with another size: a second read
        inst("blk.6.two_hosts.weight",   LLAMA_LOAD_HOST, 6, 3, 70),       // 17: two host instances: the earlier rank reads
        inst("blk.6.two_hosts.weight",   LLAMA_LOAD_HOST, 6, 1, 70),       // 18
    };

    const auto gs = llama_load_plan_make(in);

    // every instance is in exactly one group, as its source or a dependent
    std::vector<int> seen(in.size(), 0);
    for (const auto & g : gs) {
        if (g.src >= 0) {
            seen[g.src]++;
        }
        for (int d : g.deps) {
            seen[d]++;
        }
    }
    for (size_t i = 0; i < in.size(); ++i) {
        CHECK(seen[i] == 1, "instance %zu is in %d groups", i, seen[i]);
    }

    // one group per (name, type, size): one file read
    CHECK(gs.size() == 11, "groups: %zu", gs.size());

    // the source is the host instance; the others are made from it
    CHECK(group_of(gs, 0)->src == 1, "zone 3: the pinned copy is read, the repack is made from it");
    CHECK(group_of(gs, 2)->src == 4 && group_of(gs, 2)->deps.size() == 2, "zone 2: the host copy is read, VRAM and the twin from it");
    CHECK(group_of(gs, 5)->src == 6, "zone 2, not repackable: the CPU twin is read, VRAM from it");
    CHECK(group_of(gs, 7)->src == 8, "zone 1: the park copy is read, VRAM from it");
    CHECK(group_of(gs, 13)->src == 13 && group_of(gs, 13)->deps.size() == 1, "a tied output: from the host instance");
    CHECK(group_of(gs, 17)->src == 18, "two host instances: the one ready first reads");

    // without a host instance: a GPU weight alone is streamed, else one read buffer for all instances
    CHECK(group_of(gs, 9)->src == -1 && group_of(gs, 9)->stream, "a GPU weight alone is streamed");
    CHECK(group_of(gs, 10)->src == -1 && !group_of(gs, 10)->stream && group_of(gs, 10)->deps.size() == 2, "VRAM + twin: one read buffer");
    CHECK(group_of(gs, 12)->src == -1 && !group_of(gs, 12)->stream, "a repacked weight alone: a read buffer");

    // the same name with another size: a second read, counted
    CHECK(group_of(gs, 15) != group_of(gs, 16), "another size: its own group");
    CHECK(group_of(gs, 16)->again, "another size: a second read");
    CHECK(!group_of(gs, 15)->again, "the first one is not");

    const auto st = llama_load_plan_count(in, gs);
    CHECK(st.n_read == 11, "reads: %zu", st.n_read);
    CHECK(st.bytes_read == 100 + 10 + 4 + 10 + 50 + 20 + 30 + 40 + 8 + 16 + 6, "bytes read: %zu", st.bytes_read);
    CHECK(st.n_mem == 1 + 2 + 1 + 1 + 1 + 1 + 1, "from memory: %zu", st.n_mem);
    CHECK(st.bytes_mem == 100 + 20 + 4 + 10 + 20 + 40 + 6, "bytes from memory: %zu", st.bytes_mem);
    CHECK(st.n_mem_buf == 1 && st.bytes_mem_buf == 20, "from a read buffer: %zu, %zu", st.n_mem_buf, st.bytes_mem_buf);
    CHECK(st.n_again == 1 && st.bytes_again == 16, "again: %zu, %zu", st.n_again, st.bytes_again);

    // the order: the groups without a host instance first, biggest first; then the sources by rank and place in the file
    const auto order = llama_load_plan_order(in, gs);
    CHECK(order.size() == gs.size(), "order size");
    std::vector<int> firsts;
    for (size_t gi : order) {
        firsts.push_back(gs[gi].src >= 0 ? gs[gi].src : gs[gi].deps[0]);
    }
    const std::vector<int> want = { 9, 12, 10, 16, 13, 15, 18, 6, 1, 4, 8 };
    CHECK(firsts == want, "order");
    if (firsts != want) {
        for (int f : firsts) {
            fprintf(stderr, " %d", f);
        }
        fprintf(stderr, "\n");
    }
    // the ranks of the sources never go down (a background buffer is waited for once)
    int last_rank = -1;
    for (size_t gi : order) {
        if (gs[gi].src >= 0) {
            CHECK(in[gs[gi].src].rank >= last_rank, "ranks go up");
            last_rank = in[gs[gi].src].rank;
        }
    }

    if (n_fail > 0) {
        fprintf(stderr, "%d checks failed\n", n_fail);
        return 1;
    }
    printf("test-load-plan: OK\n");
    return 0;
}
