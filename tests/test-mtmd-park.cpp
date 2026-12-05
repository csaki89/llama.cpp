// dual-buffer fork, llama_park: the projector parks in place (mtmd_park): its weights go to host memory and it computes
// on the CPU, the unpark puts them back on the same device; nothing is loaded again from the file.
// A small llava-type (mlp) projector is written to a temporary gguf, beside the text model given with -m (its n_embd is the
// projection size). The image embeddings on the device, parked (CPU) and after the unpark are compared.
// Without -m or without a GPU the test is skipped.

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static int n_fail = 0;

#define CHECK(cond, ...)                                       \
    do {                                                       \
        if (!(cond)) {                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                      \
            fprintf(stderr, "\n");                             \
            n_fail++;                                          \
        }                                                      \
    } while (0)

// a deterministic small value per element
static float test_val(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return ((float) ((s >> 8) & 0xffff) / 65535.0f - 0.5f) * 0.1f;
}

static bool write_mmproj(const std::string & path, int n_proj) {
    const int E = 64, H = 128, n_layer = 2, img = 28, patch = 14;
    const int n_pos = (img / patch) * (img / patch);

    gguf_context * gctx = gguf_init_empty();
    gguf_set_val_str (gctx, "general.architecture", "clip");
    gguf_set_val_str (gctx, "clip.projector_type", "mlp");
    gguf_set_val_bool(gctx, "clip.has_vision_encoder", true);
    gguf_set_val_bool(gctx, "clip.use_gelu", true);
    gguf_set_val_u32 (gctx, "clip.vision.embedding_length", E);
    gguf_set_val_u32 (gctx, "clip.vision.attention.head_count", 4);
    gguf_set_val_u32 (gctx, "clip.vision.feed_forward_length", H);
    gguf_set_val_u32 (gctx, "clip.vision.block_count", n_layer);
    gguf_set_val_u32 (gctx, "clip.vision.projection_dim", n_proj);
    gguf_set_val_f32 (gctx, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32 (gctx, "clip.vision.image_size", img);
    gguf_set_val_u32 (gctx, "clip.vision.patch_size", patch);
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(gctx, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gctx, "clip.vision.image_std",  GGUF_TYPE_FLOAT32, mean, 3);

    ggml_init_params ip = { 64u << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    uint32_t seed = 1234;
    auto add = [&](const std::string & name, ggml_type type, std::vector<int64_t> ne, float fill = NAN) {
        ggml_tensor * t = ggml_new_tensor(ctx, type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; i++) {
            const float v = std::isnan(fill) ? test_val(seed) : fill;
            if (type == GGML_TYPE_F16) {
                ((ggml_fp16_t *) t->data)[i] = ggml_fp32_to_fp16(v);
            } else {
                ((float *) t->data)[i] = v;
            }
        }
        gguf_add_tensor(gctx, t);
    };
    add("v.patch_embd.weight", GGML_TYPE_F16, { patch, patch, 3, E });
    add("v.position_embd.weight", GGML_TYPE_F32, { E, n_pos });
    for (int il = 0; il < n_layer; il++) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        for (const char * w : { "attn_q", "attn_k", "attn_v", "attn_out" }) {
            add(p + w + ".weight", GGML_TYPE_F16, { E, E });
            add(p + w + ".bias", GGML_TYPE_F32, { E });
        }
        add(p + "ln1.weight", GGML_TYPE_F32, { E }, 1.0f);
        add(p + "ln1.bias",   GGML_TYPE_F32, { E }, 0.0f);
        add(p + "ln2.weight", GGML_TYPE_F32, { E }, 1.0f);
        add(p + "ln2.bias",   GGML_TYPE_F32, { E }, 0.0f);
        add(p + "ffn_up.weight",   GGML_TYPE_F16, { E, H });
        add(p + "ffn_up.bias",     GGML_TYPE_F32, { H });
        add(p + "ffn_down.weight", GGML_TYPE_F16, { H, E });
        add(p + "ffn_down.bias",   GGML_TYPE_F32, { E });
    }
    add("mm.0.weight", GGML_TYPE_F16, { E, H });
    add("mm.0.bias",   GGML_TYPE_F32, { H });
    add("mm.2.weight", GGML_TYPE_F16, { H, n_proj });
    add("mm.2.bias",   GGML_TYPE_F32, { n_proj });

    const bool ok = gguf_write_to_file(gctx, path.c_str(), false);
    gguf_free(gctx);
    ggml_free(ctx);
    return ok;
}

// the embeddings of one image
static std::vector<float> encode(mtmd_context * mctx, int n_embd) {
    std::vector<unsigned char> rgb(28 * 28 * 3);
    for (size_t i = 0; i < rgb.size(); i++) {
        rgb[i] = (unsigned char) ((i * 37) % 251);
    }
    mtmd_bitmap * bmp = mtmd_bitmap_init(28, 28, rgb.data());
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const std::string prompt = std::string("x ") + mtmd_default_marker();
    mtmd_input_text text = { prompt.c_str(), prompt.size(), false, true };
    const mtmd_bitmap * bmps[] = { bmp };
    std::vector<float> res;
    if (mtmd_tokenize(mctx, chunks, &text, bmps, 1) == 0) {
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
            const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(c) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                continue;
            }
            if (mtmd_encode_chunk(mctx, c) == 0) {
                const float * e = mtmd_get_output_embd(mctx);
                res.assign(e, e + mtmd_input_chunk_get_n_tokens(c) * (size_t) n_embd);
            }
        }
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);
    return res;
}

static double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) {
        return INFINITY;
    }
    double d = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        d = std::max(d, (double) std::fabs(a[i] - b[i]));
    }
    return d;
}

static double max_abs(const std::vector<float> & a) {
    double m = 0.0;
    for (float v : a) {
        m = std::max(m, (double) std::fabs(v));
    }
    return m;
}

static void run(const llama_model * model, ggml_backend_dev_t gpu, const std::string & path, bool warmup) {
    const int n_embd = llama_model_n_embd(model);
    mtmd_context_params mp = mtmd_context_params_default();
    mp.use_gpu       = true;
    mp.device        = gpu;
    mp.print_timings = false;
    mp.n_threads     = 4;
    mp.warmup        = warmup;
    mtmd_context * mctx = mtmd_init_from_file(path.c_str(), model, mp);
    CHECK(mctx != nullptr, "the projector did not load");
    if (!mctx) {
        return;
    }
    const std::vector<float> a = encode(mctx, n_embd);
    CHECK(!a.empty() && max_abs(a) > 0.0, "no embeddings on the device");
    const double tol = 1e-2 * std::max(1.0, max_abs(a)); // the CPU computes in another order (f16 weights)

    for (int round = 0; round < 2; round++) {
        size_t free0 = 0, free1 = 0, free2 = 0, total = 0;
        ggml_backend_dev_memory(gpu, &free0, &total);
        size_t moved = 0;
        CHECK(mtmd_park(mctx, true, &moved) == 0, "park (round %d)", round);
        CHECK(moved > 0, "park moved no weights (round %d)", round);
        ggml_backend_dev_memory(gpu, &free1, &total);
        size_t again = 1;
        CHECK(mtmd_park(mctx, true, &again) == 0 && again == 0, "a second park is a no-op (round %d)", round);
        const std::vector<float> b = encode(mctx, n_embd);
        const double db = max_diff(a, b);
        CHECK(db <= tol, "parked (CPU) embeddings differ: %g > %g (round %d)", db, tol, round);
        size_t back = 0;
        CHECK(mtmd_park(mctx, false, &back) == 0 && back == moved, "unpark (round %d): %zu of %zu bytes", round, back, moved);
        ggml_backend_dev_memory(gpu, &free2, &total);
        const std::vector<float> c = encode(mctx, n_embd);
        const double dc = max_diff(a, c);
        CHECK(dc <= 1e-5 * std::max(1.0, max_abs(a)), "unparked embeddings differ from the first ones: %g (round %d)", dc, round);
        printf("warmup %d round %d: %.3f MiB of weights moved; device free %.1f -> %.1f -> %.1f MiB; parked diff %g, unparked diff %g\n",
            warmup, round, moved / 1048576.0, free0 / 1048576.0, free1 / 1048576.0, free2 / 1048576.0, db, dc);
    }
    size_t none = 1;
    CHECK(mtmd_park(mctx, false, &none) == 0 && none == 0, "an unpark of an unparked projector is a no-op");
    // freed while parked: no leak or double free
    CHECK(mtmd_park(mctx, true, nullptr) == 0, "park before the free");
    mtmd_free(mctx);
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string keep_path;
    for (int i = 1; i + 1 < argc; i++) {
        if (std::strcmp(argv[i], "-m") == 0) {
            model_path = argv[i + 1];
        }
        if (std::strcmp(argv[i], "-o") == 0) {
            keep_path = argv[i + 1]; // keep the projector there (a run of llama-server with it)
        }
    }
    if (model_path.empty()) {
        printf("test-mtmd-park: skipped (no text model, -m)\n");
        return 0;
    }
    ggml_backend_load_all();
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    gpu = gpu ? gpu : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    if (!gpu) {
        printf("test-mtmd-park: skipped (no GPU)\n");
        return 0;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; // only its n_embd and vocab are used
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "FAIL: the text model did not load\n");
        return 1;
    }
    const std::string path = !keep_path.empty() ? keep_path : (std::filesystem::temp_directory_path() / "test-mtmd-park-mmproj.gguf").string();
    if (!write_mmproj(path, llama_model_n_embd(model))) {
        fprintf(stderr, "FAIL: the projector file was not written\n");
        return 1;
    }
    printf("test-mtmd-park: projector on %s\n", ggml_backend_dev_name(gpu));
    run(model, gpu, path, true);
    run(model, gpu, path, false);
    llama_model_free(model);
    llama_backend_free();
    if (keep_path.empty()) {
        std::filesystem::remove(path);
    }
    if (n_fail > 0) {
        printf("test-mtmd-park: %d FAILED\n", n_fail);
        return 1;
    }
    printf("test-mtmd-park: OK\n");
    return 0;
}
