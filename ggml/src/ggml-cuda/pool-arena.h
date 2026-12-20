#pragma once

// dual-buffer fork (llama.cpp docs/DECISIONS.md 80): the bookkeeping of a pool's arena, one device allocation of the size the
// zones booked for the runtime temporaries. Blocks are placed first fit (the live blocks sorted by offset, each rounded up to
// the alignment); a block that does not fit is refused, with the most that would have been live, so the caller sees what went
// beyond the booking. Plain C++ (no device calls): the pool makes and frees the memory, the tests use it alone

#include <cstddef>
#include <utility>
#include <vector>

struct ggml_pool_arena {
    static constexpr size_t npos = (size_t) -1;

    size_t size  = 0;
    size_t align = 256;
    size_t live  = 0;      // the bytes of the live blocks
    size_t peak  = 0;      // the most that was live (or asked) since the last reset
    size_t over  = 0;      // the most that would have been live with a refused block (0: none)
    std::vector<std::pair<size_t, size_t>> blocks; // offset, size

    void reset(size_t bytes) {
        size = bytes;
        live = 0;
        peak = 0;
        over = 0;
        blocks.clear();
    }

    static size_t pad(size_t n, size_t a) {
        return (n + a - 1) / a * a;
    }

    // the offset of a block of n bytes (its size, rounded, in *got), npos if it does not fit
    size_t alloc(size_t n, size_t * got) {
        const size_t need = pad(n > 0 ? n : 1, align);
        size_t off = 0;
        size_t pos = 0;
        for (; pos < blocks.size(); ++pos) {
            if (blocks[pos].first >= off + need) {
                break;
            }
            off = blocks[pos].first + blocks[pos].second;
        }
        if (off + need > size) {
            over = live + need > over ? live + need : over;
            return npos;
        }
        blocks.insert(blocks.begin() + pos, { off, need });
        live += need;
        peak = live > peak ? live : peak;
        if (got) {
            *got = need;
        }
        return off;
    }

    // false if no live block starts at off
    bool release(size_t off) {
        for (size_t i = 0; i < blocks.size(); ++i) {
            if (blocks[i].first == off) {
                live -= blocks[i].second;
                blocks.erase(blocks.begin() + i);
                return true;
            }
        }
        return false;
    }
};
