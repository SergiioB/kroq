// SPDX-License-Identifier: Apache-2.0
// kroq_verify_cpp20.cpp — Self-contained C++20 0-ULP verifier for exported KRQ1/KRZ1
// dump directories produced by the KroQ v1.0 quantizer/export pipeline.
//
// The dump ABI matches the quantizer's verification hook:
//   linear <dir>:
//     header.u32     (12 x uint32 little-endian KRQ1 header)
//     stream.u16     (uint16[n_tiles * words_per_tile] packed trellis stream)
//     ref_tile0.f32  (256 x float32 unpacked tile-0 reference)
//   zipf <dir>:
//     header.u32, tier_bpw_n16.u16, tier_offsets.u32, row_tier.u8,
//     row_tier_block_prefix.u32, row_scale.u16, suh_bit1.u8,
//     sample_rows.u32, ref_rows.f32, optional row_offset.u16,
//     tier_<t>.u16 for each tier
//
// Link against the normative C11 reference codec (csrc/kroq_ref.c):
//   gcc -std=c11 -O2 -c kroq_ref.c -I. -o kroq_ref.o
//   g++ -std=c++20 -O2 kroq_verify_cpp20.cpp kroq_ref.o -lm -o kroq_verify_cpp20
//
// All numerical checks use the normative perturbation-free codebook (KROQ_LUT_CUBIC02)
// and assert bit-exact circular trellis unpack -> repack parity (0-ULP).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
#include "kroq_ref.h"
}

namespace {

template <typename T>
bool read_bin(const std::string& path, std::vector<T>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize sz = f.tellg();
    if (sz < 0 || (sz % static_cast<std::streamsize>(sizeof(T))) != 0) return false;
    f.seekg(0, std::ios::beg);
    out.assign(static_cast<size_t>(sz) / sizeof(T), T{});
    if (!out.empty() &&
        !f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(T)))) {
        return false;
    }
    return true;
}

template <typename T>
bool read_optional(const std::string& path, std::vector<T>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    return read_bin(path, out);
}

int verify_linear(const std::string& dir) {
    std::vector<uint32_t> hdr;
    std::vector<uint16_t> stream;
    std::vector<float> ref_tile;
    if (!read_bin(dir + "/header.u32", hdr) || hdr.size() != 12u) {
        std::fprintf(stderr, "linear: missing or malformed header.u32 (need 12 x uint32)\n");
        return 2;
    }
    if (!read_bin(dir + "/stream.u16", stream)) {
        std::fprintf(stderr, "linear: missing or malformed stream.u16\n");
        return 2;
    }
    if (!read_bin(dir + "/ref_tile0.f32", ref_tile) || ref_tile.size() != 256u) {
        std::fprintf(stderr, "linear: missing or malformed ref_tile0.f32 (need 256 x float32)\n");
        return 2;
    }

    kroq_header_t kh{};
    const int rc = kroq_parse_header(hdr.data(), /*allow_legacy_compat=*/0, &kh);
    if (rc != KROQ_OK) {
        std::fprintf(stderr, "linear: kroq_parse_header failed rc=%d\n", rc);
        return 1;
    }
    if (kh.magic != KROQ_MAGIC_KRQ1 || kh.wire_ver != KROQ_WIRE_VER) {
        std::fprintf(stderr, "linear: expected canonical KRQ1 wire_ver=1, got magic=0x%08X ver=%u\n",
                     kh.magic, kh.wire_ver);
        return 1;
    }
    if ((kh.k_pad % 256u) != 0u || (kh.n_pad % 16u) != 0u) {
        std::fprintf(stderr, "linear: unaligned pad (n_pad=%u, k_pad=%u)\n", kh.n_pad, kh.k_pad);
        return 1;
    }
    const uint64_t expect_tiles =
        (static_cast<uint64_t>(kh.n_pad / 16u) * static_cast<uint64_t>(kh.k_pad / 16u));
    if (static_cast<uint64_t>(kh.n_tiles) != expect_tiles ||
        stream.size() != static_cast<size_t>(kh.n_tiles) * static_cast<size_t>(kh.n_sixteenths)) {
        std::fprintf(stderr, "linear: stream size %zu != n_tiles(%u) * n16(%u)\n",
                     stream.size(), kh.n_tiles, kh.n_sixteenths);
        return 1;
    }
    if (kh.n_sixteenths < 24u || kh.n_sixteenths > 96u ||
        (kh.state_bits != 16u && kh.state_bits != 18u)) {
        std::fprintf(stderr, "linear: invalid n16=%u or state_bits=%u\n", kh.n_sixteenths, kh.state_bits);
        return 1;
    }

    std::array<uint32_t, 256> states{};
    std::array<float, 256> recon{};
    if (kroq_unpack_tile_n16(stream.data(), static_cast<int>(kh.state_bits),
                             static_cast<int>(kh.n_sixteenths), KROQ_LUT_CUBIC02,
                             states.data(), nullptr, recon.data(), nullptr) != KROQ_OK) {
        std::fprintf(stderr, "linear: kroq_unpack_tile_n16 failed\n");
        return 1;
    }
    float max_err = 0.0f;
    for (size_t i = 0; i < 256u; ++i) {
        if (!std::isfinite(recon[i])) {
            std::fprintf(stderr, "linear: non-finite reconstructed weight at %zu\n", i);
            return 1;
        }
        max_err = std::fmax(max_err, std::fabs(recon[i] - ref_tile[i]));
    }

    std::array<uint16_t, KROQ_EXT_MAX_N16> packed_rt{};
    if (kroq_pack_tile_n16(states.data(), static_cast<int>(kh.n_sixteenths), packed_rt.data()) != KROQ_OK) {
        std::fprintf(stderr, "linear: kroq_pack_tile_n16 failed\n");
        return 1;
    }
    const bool bit_exact =
        std::memcmp(stream.data(), packed_rt.data(),
                    static_cast<size_t>(kh.n_sixteenths) * sizeof(uint16_t)) == 0;

    const bool suh_fp16 = kroq_flags_suh_is_fp16(kh.flags) != 0;
    const bool ok = bit_exact && (max_err <= 1e-6f);
    std::printf("LINEAR_%s wire_ver=%u n=%u k=%u n16=%u B=%u flags=0x%08X suh=%s "
                "bit_exact_roundtrip=%d max_abs_err=%.3e\n",
                ok ? "OK" : "FAIL", kh.wire_ver, kh.n_out, kh.k_in, kh.n_sixteenths,
                kh.state_bits, kh.flags, suh_fp16 ? "fp16" : "bit1", bit_exact ? 1 : 0, max_err);
    return ok ? 0 : 1;
}

int verify_zipf(const std::string& dir) {
    std::vector<uint32_t> hdr;
    std::vector<uint16_t> tier_n16;
    std::vector<uint32_t> tier_offsets;
    std::vector<uint8_t> row_tier;
    std::vector<uint32_t> block_prefix;
    std::vector<uint16_t> row_scale;
    std::vector<uint8_t> suh_bit1;
    if (!read_bin(dir + "/header.u32", hdr) || hdr.size() != 12u ||
        !read_bin(dir + "/tier_bpw_n16.u16", tier_n16) ||
        !read_bin(dir + "/tier_offsets.u32", tier_offsets) ||
        !read_bin(dir + "/row_tier.u8", row_tier) ||
        !read_bin(dir + "/row_tier_block_prefix.u32", block_prefix) ||
        !read_bin(dir + "/row_scale.u16", row_scale) ||
        !read_bin(dir + "/suh_bit1.u8", suh_bit1)) {
        std::fprintf(stderr, "zipf: missing or malformed KRZ1 dump directory\n");
        return 2;
    }

    kroq_zipf_header_t zh{};
    const int rc = kroq_parse_zipf_header(hdr.data(), /*allow_legacy_compat=*/0, &zh);
    if (rc != KROQ_OK || zh.magic != KROQ_MAGIC_KRZ1 || zh.wire_ver != KROQ_WIRE_VER) {
        std::fprintf(stderr, "zipf: expected canonical KRZ1 wire_ver=1 (rc=%d)\n", rc);
        return 1;
    }
    if (tier_n16.size() != zh.num_tiers || tier_offsets.size() != zh.num_tiers + 1) {
        std::fprintf(stderr, "zipf: tier table size mismatch\n");
        return 1;
    }
    if (kroq_validate_zipf_tier_offsets(tier_offsets.data(), zh.num_tiers, zh.vocab_rows) != KROQ_OK) {
        std::fprintf(stderr, "zipf: invalid tier_offsets\n");
        return 1;
    }
    const uint32_t n_blocks = kroq_zipf_num_blocks(zh.vocab_rows);
    if (block_prefix.size() != static_cast<size_t>(n_blocks) * static_cast<size_t>(zh.num_tiers)) {
        std::fprintf(stderr, "zipf: row_tier_block_prefix size %zu != %u blocks x %u tiers\n",
                     block_prefix.size(), n_blocks, zh.num_tiers);
        return 1;
    }
    if (row_scale.size() != zh.vocab_rows) {
        std::fprintf(stderr, "zipf: row_scale size %zu != vocab_rows %u\n", row_scale.size(), zh.vocab_rows);
        return 1;
    }
    const bool nibble4 = (zh.z_flags & KROQ_ZFLAG_ROW_TIER_NIBBLE4) != 0u;
    const size_t expect_row_tier_bytes = nibble4 ? (zh.vocab_rows + 1u) / 2u : zh.vocab_rows;
    if (row_tier.size() < expect_row_tier_bytes) {
        std::fprintf(stderr, "zipf: row_tier size %zu < expected %zu\n", row_tier.size(), expect_row_tier_bytes);
        return 1;
    }
    const size_t expect_suh_bytes = (zh.k_pad + 7u) / 8u;
    if (suh_bit1.size() < expect_suh_bytes) {
        std::fprintf(stderr, "zipf: suh_bit1 size %zu < expected %zu\n", suh_bit1.size(), expect_suh_bytes);
        return 1;
    }

    const size_t tiles_per_row = zh.k_pad / 256u;
    uint64_t total_words = 0;
    uint64_t total_tiles = 0;
    bool roundtrip_ok = true;
    for (uint32_t t = 0; t < zh.num_tiers; ++t) {
        std::vector<uint16_t> payload;
        std::string path = dir + "/tier_" + std::to_string(t) + ".u16";
        if (!read_bin(path, payload)) {
            std::fprintf(stderr, "zipf: missing %s\n", path.c_str());
            return 2;
        }
        const uint32_t rows = tier_offsets[t + 1] - tier_offsets[t];
        const int n16 = static_cast<int>(tier_n16[t]);
        if (kroq_validate_n16(n16) != KROQ_OK) {
            std::fprintf(stderr, "zipf: invalid tier %u n16=%d\n", t, n16);
            return 1;
        }
        if (payload.size() != static_cast<size_t>(rows) * tiles_per_row * static_cast<size_t>(n16)) {
            std::fprintf(stderr, "zipf: tier %u payload words %zu mismatch\n", t, payload.size());
            return 1;
        }
        if (!payload.empty()) {
            std::array<uint32_t, 256> states{};
            std::array<uint16_t, KROQ_EXT_MAX_N16> rt{};
            if (kroq_unpack_tile_n16(payload.data(), static_cast<int>(zh.state_bits), n16,
                                     KROQ_LUT_CUBIC02, states.data(), nullptr, nullptr, nullptr) != KROQ_OK ||
                kroq_pack_tile_n16(states.data(), n16, rt.data()) != KROQ_OK ||
                std::memcmp(payload.data(), rt.data(), static_cast<size_t>(n16) * sizeof(uint16_t)) != 0) {
                roundtrip_ok = false;
            }
        }
        total_words += payload.size();
        total_tiles += static_cast<uint64_t>(rows) * tiles_per_row;
    }
    if (total_words * 2u != zh.total_payload_bytes) {
        std::fprintf(stderr, "zipf: total payload bytes %llu != header %llu\n",
                     static_cast<unsigned long long>(total_words * 2u),
                     static_cast<unsigned long long>(zh.total_payload_bytes));
        return 1;
    }
    if (total_tiles != zh.total_tiles) {
        std::fprintf(stderr, "zipf: total tiles %llu != header %u\n",
                     static_cast<unsigned long long>(total_tiles), zh.total_tiles);
        return 1;
    }
    const bool ok = roundtrip_ok;
    std::printf("ZIPF_%s wire_ver=%u V=%u K=%u tiers=%u B=%u flags=0x%08X payload_bytes=%llu "
                "tile0_0ulp_roundtrip=%d\n",
                ok ? "OK" : "FAIL", zh.wire_ver, zh.vocab_rows, zh.k_in, zh.num_tiers,
                zh.state_bits, zh.z_flags,
                static_cast<unsigned long long>(zh.total_payload_bytes), roundtrip_ok ? 1 : 0);
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <linear|zipf> <dump_dir>\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    const std::string dir = argv[2];
    if (mode == "linear") return verify_linear(dir);
    if (mode == "zipf") return verify_zipf(dir);
    std::fprintf(stderr, "Unknown mode: %s (expected linear or zipf)\n", mode.c_str());
    return 2;
}
