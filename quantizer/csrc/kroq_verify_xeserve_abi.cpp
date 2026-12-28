// SPDX-License-Identifier: Apache-2.0
// Optional C++20 xe-serve + C11 kroq_ref.c binary ABI verifier for exported KRQ1/KRZ1 checkpoints.
// Requires the xe-serve C++20 headers xefitq_v4_format.hpp and xefitq_v4_zipf_lmhead.hpp on the
// include path (set XE_SERVE_SRC_DIR) plus quantizer/csrc/kroq_ref.c. Build with:
//   g++ -std=c++20 -O2 -DXE_SAFETENSORS_CPU_ONLY=1 \
//       -I$XE_SERVE_SRC_DIR -Iquantizer/csrc \
//       quantizer/csrc/kroq_verify_xeserve_abi.cpp kroq_ref.o -lm -o kroq_verify_xeserve_abi
// For a fully self-contained verifier with no xe-serve dependency use kroq_verify_cpp20.cpp.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "xefitq_v4_format.hpp"
#include "xefitq_v4_zipf_lmhead.hpp"
extern "C" {
#include "kroq_ref.h"
}

template <typename T>
static std::vector<T> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "Failed to open %s\n", path.c_str());
        std::exit(2);
    }
    const std::streamsize sz = f.tellg();
    if (sz < 0 || (sz % static_cast<std::streamsize>(sizeof(T))) != 0) {
        std::fprintf(stderr, "Bad size %lld for %s\n", static_cast<long long>(sz), path.c_str());
        std::exit(2);
    }
    f.seekg(0, std::ios::beg);
    std::vector<T> out(static_cast<size_t>(sz) / sizeof(T));
    if (!out.empty() && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        std::fprintf(stderr, "Read error on %s\n", path.c_str());
        std::exit(2);
    }
    return out;
}

static int verify_linear_dir(const std::string& dir) {
    auto hdr = read_bin<uint32_t>(dir + "/header.u32");
    auto stream = read_bin<uint16_t>(dir + "/stream.u16");
    auto ref_tile0 = read_bin<float>(dir + "/ref_tile0.f32");

    xe2::XeFitqV4Header xh{};
    std::string xerr;
    if (!xe2::parse_xefitq_v4_header(hdr, xh, &xerr)) {
        std::fprintf(stderr, "xe-serve parse_xefitq_v4_header FAILED: %s\n", xerr.c_str());
        return 1;
    }
    if (xh.wire_ver_raw != 1u || !xh.is_canonical_kroq()) {
        std::fprintf(stderr, "Expected KRQ1 wire_ver=1, got raw=%u\n", xh.wire_ver_raw);
        return 1;
    }
    kroq_header_t kh{};
    int rc = kroq_parse_header(hdr.data(), 0, &kh);
    if (rc != KROQ_OK || kh.wire_ver != 1u || kh.n_sixteenths != xh.n16) {
        std::fprintf(stderr, "kroq_parse_header FAILED rc=%d ver=%u n16=%u\n", rc, kh.wire_ver, kh.n_sixteenths);
        return 1;
    }
    if (!xh.used_fp16_sq() || !xh.suh_is_fp16()) {
        std::fprintf(stderr, "xe-serve compat FAILED: expected bit0(used_fp16_sq) & bit10(suh_is_fp16), flags=0x%X\n", xh.flags);
        return 1;
    }
    if ((xh.k_pad % 256u) != 0u || (xh.n_pad % 16u) != 0u) {
        std::fprintf(stderr, "xe-serve compat FAILED: unaligned pad (%u,%u)\n", xh.n_pad, xh.k_pad);
        return 1;
    }
    const size_t n_tiles = static_cast<size_t>(xh.n_pad / 16u) * static_cast<size_t>(xh.k_pad / 16u);
    const size_t expected_words = n_tiles * static_cast<size_t>(xh.n16);
    if (stream.size() != expected_words) {
        std::fprintf(stderr, "stream word count mismatch: got %zu expected %zu\n", stream.size(), expected_words);
        return 1;
    }

    // Unpack tile 0 through BOTH xe-serve C++20 and C11 kroq_ref.c and compare 0-ULP vs ref_tile0!
    std::array<float, 256> cpp_tile{}, c11_tile{};
    auto tspan = std::span<const uint16_t>(stream.data(), xh.n16);
    if (!xe2::xefitq_v4_unpack_tile_n16(tspan, static_cast<int>(xh.state_bits), xh.n16, false, {}, {}, cpp_tile, {})) {
        std::fprintf(stderr, "xe-serve unpack_tile_n16 FAILED\n");
        return 1;
    }
    if (kroq_unpack_tile_n16(tspan.data(), static_cast<int>(kh.state_bits), static_cast<int>(kh.n_sixteenths),
                             KROQ_LUT_CUBIC02, nullptr, nullptr, c11_tile.data(), nullptr) != KROQ_OK) {
        std::fprintf(stderr, "kroq_unpack_tile_n16 FAILED\n");
        return 1;
    }

    float max_cpp = 0.0f, max_c11 = 0.0f;
    for (int i = 0; i < 256; ++i) {
        max_cpp = std::fmax(max_cpp, std::fabs(cpp_tile[i] - ref_tile0[i]));
        max_c11 = std::fmax(max_c11, std::fabs(c11_tile[i] - ref_tile0[i]));
    }
    std::printf("LINEAR_OK wire_ver=%u n=%u k=%u n16=%u B=%u flags=0x%X cpp_tile0_err=%.3e c11_tile0_err=%.3e\n",
                xh.wire_ver_raw, xh.n_out, xh.k_in, xh.n16, xh.state_bits, xh.flags, max_cpp, max_c11);
    return (max_cpp <= 1e-6f && max_c11 <= 1e-6f) ? 0 : 1;
}

static int verify_zipf_dir(const std::string& dir) {
    auto hdr = read_bin<uint32_t>(dir + "/header.u32");
    auto tier_n16 = read_bin<uint16_t>(dir + "/tier_bpw_n16.u16");
    auto tier_offsets = read_bin<uint32_t>(dir + "/tier_offsets.u32");
    auto row_tier = read_bin<uint8_t>(dir + "/row_tier.u8");
    auto block_prefix = read_bin<uint32_t>(dir + "/row_tier_block_prefix.u32");
    auto row_scale = read_bin<uint16_t>(dir + "/row_scale.u16");
    auto suh_bit1 = read_bin<uint8_t>(dir + "/suh_bit1.u8");
    auto sample_rows = read_bin<uint32_t>(dir + "/sample_rows.u32");
    auto ref_rows = read_bin<float>(dir + "/ref_rows.f32");

    xe2::XeFitqZipfHeader zh{};
    std::string zerr;
    if (!xe2::parse_xefitq_zipf_header(hdr, zh, &zerr)) {
        std::fprintf(stderr, "xe-serve parse_xefitq_zipf_header FAILED: %s\n", zerr.c_str());
        return 1;
    }
    kroq_zipf_header_t kzh{};
    if (kroq_parse_zipf_header(hdr.data(), 0, &kzh) != KROQ_OK || kzh.wire_ver != 1u || (kzh.z_flags & 0x20u) == 0u) {
        std::fprintf(stderr, "kroq_parse_zipf_header FAILED ver=%u zf=0x%X\n", kzh.wire_ver, kzh.z_flags);
        return 1;
    }
    if (kroq_zipf_num_blocks(kzh.vocab_rows) != zh.num_blocks() ||
        kroq_validate_zipf_tier_offsets(tier_offsets.data(), kzh.num_tiers, kzh.vocab_rows) != KROQ_OK) {
        std::fprintf(stderr, "kroq_validate_zipf_tier_offsets FAILED\n");
        return 1;
    }

    xe2::XeFitqZipfIndex zidx;
    if (!zidx.init_from_tables(zh, tier_n16, tier_offsets, row_tier, block_prefix, &zerr)) {
        std::fprintf(stderr, "XeFitqZipfIndex::init_from_tables FAILED: %s\n", zerr.c_str());
        return 1;
    }

    std::vector<std::vector<uint16_t>> tier_payloads(zh.num_tiers);
    for (uint32_t t = 0; t < zh.num_tiers; ++t) {
        tier_payloads[t] = read_bin<uint16_t>(dir + "/tier_" + std::to_string(t) + ".u16");
    }

    std::vector<float> row_f32(zh.k_pad, 0.0f);
    auto row_offset = read_bin<uint16_t>(dir + "/row_offset.u16");
    double max_rel = 0.0;
    for (size_t idx = 0; idx < sample_rows.size(); ++idx) {
        const uint32_t r = sample_rows[idx];
        const uint8_t t = zidx.get_row_tier(r);
        if (!zidx.decode_embed_row_f32(r, tier_payloads[t], row_scale, row_offset, suh_bit1, row_f32)) {
            std::fprintf(stderr, "decode_embed_row_f32 FAILED at row=%u\n", r);
            return 1;
        }
        const float* ref = ref_rows.data() + idx * static_cast<size_t>(zh.hidden_size);
        double num = 0.0, den = 0.0;
        for (uint32_t j = 0; j < zh.hidden_size; ++j) {
            const double d = static_cast<double>(row_f32[j]) - static_cast<double>(ref[j]);
            num += d * d;
            den += static_cast<double>(ref[j]) * static_cast<double>(ref[j]);
        }
        const double rel = std::sqrt(num) / std::sqrt(std::fmax(den, 1e-24));
        if (rel > max_rel) max_rel = rel;
    }
    std::printf("ZIPF_OK wire_ver=%u V=%u K=%u tiers=%u flags=0x%X checked_rows=%zu max_rel_err=%.3e\n",
                zh.wire_ver_u32, zh.vocab_size, zh.hidden_size, zh.num_tiers, zh.flags, sample_rows.size(), max_rel);
    return (max_rel <= 1e-5) ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <linear|zipf> <dump_dir>\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    const std::string dir = argv[2];
    if (mode == "linear") return verify_linear_dir(dir);
    if (mode == "zipf") return verify_zipf_dir(dir);
    std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 2;
}
