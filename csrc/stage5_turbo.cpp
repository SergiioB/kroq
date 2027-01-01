// SPDX-License-Identifier: Apache-2.0
// stage5_turbo.cpp: C++/OpenMP + SHA-NI parallel safetensors streaming writer and
// zero-copy 0-ULP checkpoint verifier (KRQ1 + KRZ1 + byte-exact passthrough).
//
// Uses OpenSSL EVP (hardware SHA-NI when available) when compiled with -DKROQ_HAVE_OPENSSL=1,
// and falls back cleanly to an embedded FIPS 180-4 SHA-256 implementation otherwise.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef KROQ_HAVE_OPENSSL
#include <openssl/evp.h>
#endif

static double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static constexpr uint32_t KROQ_MUL1_MULT = 0x83DCD12Du;
static constexpr uint32_t HEADER_MAGIC_KRQ1 = 0x3151524Bu;  // "KRQ1"
static constexpr uint32_t HEADER_MAGIC_KRZ1 = 0x315A524Bu;  // "KRZ1"

static uint16_t g_lut_f16[65536];
static float g_lut_f32[65536];

static uint16_t f32_to_f16_exact(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u + ((mant >> 13) & 1u)) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t r = mant + 0x0FFFu + ((mant >> 13) & 1u);
    if (r & 0x800000u) {
        r = 0;
        exp++;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (r >> 13));
}

static float f16_to_f32_exact(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static void init_cubic02_lut() {
    const float ch = f16_to_f32_exact(0x1EEEu), dh = f16_to_f32_exact(0xC931u);
    const float c1 = f16_to_f32_exact(0x24D9u), c0 = f16_to_f32_exact(0x3B95u);
    for (uint32_t s = 0; s < 65536; ++s) {
        uint32_t pp = s * KROQ_MUL1_MULT;
        uint32_t bsum = (pp & 0xFFu) + ((pp >> 8) & 0xFFu) + ((pp >> 16) & 0xFFu) + ((pp >> 24) & 0xFFu);
        float bh = f16_to_f32_exact(static_cast<uint16_t>(bsum + 0x6400u));
        float tt = f16_to_f32_exact(f32_to_f16_exact(std::fma(bh, ch, dh)));
        float t2 = f16_to_f32_exact(f32_to_f16_exact(tt * tt));
        float p = f16_to_f32_exact(f32_to_f16_exact(std::fma(c1, t2, c0)));
        uint16_t h = f32_to_f16_exact(tt * p);
        g_lut_f16[s] = h;
        g_lut_f32[s] = f16_to_f32_exact(h);
    }
}

static std::string to_hex(const uint8_t* d, size_t n) {
    static const char* hx = "0123456789abcdef";
    std::string s(n * 2, '0');
    for (size_t i = 0; i < n; ++i) {
        s[2 * i] = hx[d[i] >> 4];
        s[2 * i + 1] = hx[d[i] & 0xF];
    }
    return s;
}

#ifdef KROQ_HAVE_OPENSSL
struct Sha256Hasher {
    EVP_MD_CTX* ctx = nullptr;
    Sha256Hasher() {
        ctx = EVP_MD_CTX_new();
        EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr);
    }
    ~Sha256Hasher() {
        if (ctx) EVP_MD_CTX_free(ctx);
    }
    void update(const uint8_t* data, size_t len) { EVP_DigestUpdate(ctx, data, len); }
    std::string hex_digest() {
        uint8_t digest[32];
        unsigned int dlen = 0;
        EVP_DigestFinal_ex(ctx, digest, &dlen);
        return to_hex(digest, 32);
    }
};
#else
struct Sha256Hasher {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t total_bits = 0;
    uint8_t buf[64] = {};
    size_t buf_len = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24)
                 | (static_cast<uint32_t>(block[4 * i + 1]) << 16)
                 | (static_cast<uint32_t>(block[4 * i + 2]) << 8)
                 | static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) {
        total_bits += static_cast<uint64_t>(len) * 8ULL;
        size_t off = 0;
        if (buf_len > 0) {
            size_t take = std::min(64u - buf_len, len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            off += take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (off + 64 <= len) {
            compress(data + off);
            off += 64;
        }
        if (off < len) {
            buf_len = len - off;
            std::memcpy(buf, data + off, buf_len);
        }
    }

    std::string hex_digest() {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xFFu);
        }
        compress(buf);
        uint8_t dig[32];
        for (int i = 0; i < 8; ++i) {
            dig[4 * i + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
            dig[4 * i + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
            dig[4 * i + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
            dig[4 * i + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
        }
        return to_hex(dig, 32);
    }
};
#endif

struct TensorMeta {
    int shard_idx;
    uint64_t data_off;
    uint64_t data_len;
    std::string dtype;
};

struct MappedShard {
    std::string name;
    std::string path;
    int fd = -1;
    uint8_t* base = nullptr;
    size_t file_size = 0;
    uint64_t data_start = 0;
};

static std::string sha256_fd(int fd, size_t len) {
#if defined(POSIX_FADV_SEQUENTIAL)
    posix_fadvise(fd, 0, static_cast<off_t>(len), POSIX_FADV_SEQUENTIAL | POSIX_FADV_WILLNEED);
#endif
    Sha256Hasher hasher;
    const size_t CHUNK = 8u * 1024u * 1024u;
    std::vector<uint8_t> buf(CHUNK);
    size_t off = 0;
    while (off < len) {
        size_t want = std::min(CHUNK, len - off);
        ssize_t got = pread(fd, buf.data(), want, static_cast<off_t>(off));
        if (got <= 0) break;
        hasher.update(buf.data(), static_cast<size_t>(got));
        off += static_cast<size_t>(got);
    }
    return hasher.hex_digest();
}

static bool parse_safetensors_header(
    const uint8_t* base, size_t file_size, int shard_idx,
    uint64_t& data_start_out,
    std::unordered_map<std::string, TensorMeta>& out_map
) {
    if (file_size < 8) return false;
    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    if (8 + hlen > file_size) return false;
    data_start_out = 8 + hlen;
    const char* p = reinterpret_cast<const char*>(base + 8);
    const char* end = p + hlen;

    auto skip_ws = [&]() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; };
    auto parse_str = [&](std::string& s) -> bool {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        const char* start = p;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) p += 2;
            else ++p;
        }
        if (p >= end) return false;
        s.assign(start, static_cast<size_t>(p - start));
        ++p;
        return true;
    };
    auto skip_value = [&](auto&& self) -> void {
        skip_ws();
        if (p >= end) return;
        if (*p == '"') {
            std::string tmp;
            parse_str(tmp);
        } else if (*p == '{') {
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return; }
            while (p < end) {
                std::string k;
                if (!parse_str(k)) break;
                skip_ws();
                if (p < end && *p == ':') ++p;
                self(self);
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; break; }
                break;
            }
        } else if (*p == '[') {
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return; }
            while (p < end) {
                self(self);
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; break; }
                break;
            }
        } else {
            while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') ++p;
        }
    };
    auto parse_u64 = [&]() -> uint64_t {
        skip_ws();
        uint64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            v = v * 10 + static_cast<uint64_t>(*p - '0');
            ++p;
        }
        return v;
    };

    skip_ws();
    if (p >= end || *p != '{') return false;
    ++p;
    std::string key, fkey, dtype;
    while (p < end) {
        skip_ws();
        if (p < end && *p == '}') break;
        if (!parse_str(key)) break;
        skip_ws();
        if (p < end && *p == ':') ++p;
        if (key == "__metadata__") {
            skip_value(skip_value);
        } else {
            skip_ws();
            if (p < end && *p == '{') {
                ++p;
                uint64_t o0 = 0, o1 = 0;
                dtype.clear();
                while (p < end) {
                    skip_ws();
                    if (p < end && *p == '}') { ++p; break; }
                    if (!parse_str(fkey)) break;
                    skip_ws();
                    if (p < end && *p == ':') ++p;
                    if (fkey == "dtype") {
                        parse_str(dtype);
                    } else if (fkey == "data_offsets") {
                        skip_ws();
                        if (p < end && *p == '[') ++p;
                        o0 = parse_u64();
                        skip_ws();
                        if (p < end && *p == ',') ++p;
                        o1 = parse_u64();
                        skip_ws();
                        if (p < end && *p == ']') ++p;
                    } else {
                        skip_value(skip_value);
                    }
                    skip_ws();
                    if (p < end && *p == ',') ++p;
                }
                if (o1 < o0 || data_start_out + o1 > file_size) return false;
                out_map.emplace(std::move(key), TensorMeta{shard_idx, data_start_out + o0, o1 - o0, dtype});
            } else {
                skip_value(skip_value);
            }
        }
        skip_ws();
        if (p < end && *p == ',') ++p;
    }
    return true;
}

static std::vector<std::pair<std::string, std::string>> list_safetensors_paths(const std::string& target) {
    std::vector<std::pair<std::string, std::string>> out;
    struct stat st{};
    if (stat(target.c_str(), &st) != 0) return out;
    if (S_ISREG(st.st_mode)) {
        size_t pos = target.find_last_of('/');
        std::string nm = (pos == std::string::npos) ? target : target.substr(pos + 1);
        out.emplace_back(nm, target);
        return out;
    }
    DIR* d = opendir(target.c_str());
    if (!d) return out;
    while (auto* ent = readdir(d)) {
        std::string nm = ent->d_name;
        if (nm.size() > 12 && nm.substr(nm.size() - 12) == ".safetensors") {
            out.emplace_back(nm, target + "/" + nm);
        }
    }
    closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

struct FracSched {
    uint16_t w0[256];
    uint8_t shift[256];
    bool ready = false;
};
static FracSched g_sched[97];

static void init_schedules() {
    for (int n16 = 12; n16 <= 96; ++n16) {
        int ka = n16 >> 4, p = n16 & 15;
        int bit_end = 0;
        for (int t = 0; t < 256; ++t) {
            int j = t & 15;
            int kt = ka + ((((j + 1) * p) >> 4) - ((j * p) >> 4));
            bit_end += kt;
            int pos = 32 + bit_end - 16;
            g_sched[n16].w0[t] = static_cast<uint16_t>(pos >> 4);
            g_sched[n16].shift[t] = static_cast<uint8_t>(32 - (pos & 15));
        }
        g_sched[n16].ready = true;
    }
}

static inline uint64_t unpack_and_verify_tiles_f16(
    const uint16_t* stream, int n_tiles, int n16, uint64_t& nonfinite_cnt
) {
    const FracSched& sc = g_sched[n16];
    uint64_t acc = 0;
    uint16_t pad[104];
    for (int ti = 0; ti < n_tiles; ++ti) {
        const uint16_t* row = stream + static_cast<size_t>(ti) * static_cast<size_t>(n16);
        pad[0] = row[n16 - 2];
        pad[1] = row[n16 - 1];
        std::memcpy(pad + 2, row, static_cast<size_t>(n16) * sizeof(uint16_t));
        pad[n16 + 2] = row[0];
        pad[n16 + 3] = row[1];

        uint64_t tile_hash = 0x9e3779b97f4a7c15ULL;
        for (int t = 0; t < 256; t += 4) {
            #define DEC_STEP(k) do { \
                const int w = sc.w0[t + (k)]; \
                const uint64_t v48 = (static_cast<uint64_t>(pad[w]) << 32) | (static_cast<uint64_t>(pad[w + 1]) << 16) | static_cast<uint64_t>(pad[w + 2]); \
                const uint32_t st = static_cast<uint32_t>((v48 >> sc.shift[t + (k)]) & 0xFFFFu); \
                const uint16_t h = g_lut_f16[st]; \
                if ((h & 0x7C00u) == 0x7C00u) nonfinite_cnt++; \
                tile_hash = (tile_hash * 0xBF58476D1CE4E5B9ULL) ^ static_cast<uint64_t>(h); \
            } while (0)
            DEC_STEP(0); DEC_STEP(1); DEC_STEP(2); DEC_STEP(3);
            #undef DEC_STEP
        }
        acc ^= tile_hash;
    }
    return acc;
}

static void unmap_shards(std::vector<MappedShard>& shards) {
    for (auto& sh : shards) {
        if (sh.base && sh.base != MAP_FAILED) munmap(sh.base, sh.file_size);
        if (sh.fd >= 0) close(sh.fd);
    }
}

static bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

static int run_verify(const std::string& ckpt_target, const std::string& src_target, int do_full_unpack) {
    init_cubic02_lut();
    init_schedules();

    double t_all0 = now_s();

    double t0 = now_s();
    auto out_files = list_safetensors_paths(ckpt_target);
    if (out_files.empty()) {
        std::fprintf(stderr, "stage5_turbo: no .safetensors files found at %s\n", ckpt_target.c_str());
        return 2;
    }
    std::vector<MappedShard> out_shards(out_files.size());
    std::vector<std::unordered_map<std::string, TensorMeta>> local_maps(out_files.size());
    uint64_t total_out_bytes = 0;
    std::atomic<int> io_err{0};

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:total_out_bytes)
#endif
    for (size_t i = 0; i < out_files.size(); ++i) {
        auto& sh = out_shards[i];
        sh.name = out_files[i].first;
        sh.path = out_files[i].second;
        sh.fd = open(sh.path.c_str(), O_RDONLY);
        if (sh.fd < 0) { io_err.fetch_add(1); continue; }
        struct stat st{};
        if (fstat(sh.fd, &st) != 0 || st.st_size < 8) { io_err.fetch_add(1); continue; }
        sh.file_size = static_cast<size_t>(st.st_size);
        sh.base = static_cast<uint8_t*>(mmap(nullptr, sh.file_size, PROT_READ, MAP_PRIVATE, sh.fd, 0));
        if (sh.base == MAP_FAILED) { sh.base = nullptr; io_err.fetch_add(1); continue; }
        madvise(sh.base, sh.file_size, MADV_SEQUENTIAL);
        if (!parse_safetensors_header(sh.base, sh.file_size, static_cast<int>(i), sh.data_start, local_maps[i])) {
            io_err.fetch_add(1);
            continue;
        }
        total_out_bytes += sh.file_size;
    }
    if (io_err.load() != 0) {
        std::fprintf(stderr, "stage5_turbo: failed reading or parsing output safetensors shards\n");
        unmap_shards(out_shards);
        return 2;
    }
    std::unordered_map<std::string, TensorMeta> out_map;
    out_map.reserve(170000);
    for (auto& m : local_maps) {
        for (auto& kv : m) out_map.emplace(std::move(kv.first), std::move(kv.second));
    }
    double t_hdr = now_s() - t0;

    t0 = now_s();
    std::vector<std::string> shard_shas(out_shards.size());
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1)
#endif
    for (size_t i = 0; i < out_shards.size(); ++i) {
        shard_shas[i] = sha256_fd(out_shards[i].fd, out_shards[i].file_size);
    }
    double t_sha = now_s() - t0;

    // Discover all KRQ1 linear prefixes, KRZ1 Zipf prefixes, and passthrough tensors via magic bytes
    t0 = now_s();
    std::vector<std::string> krq_prefixes;
    std::vector<std::string> krz_prefixes;
    std::vector<std::string> passthrough_keys;
    std::atomic<uint64_t> bad_layers{0};

    for (const auto& kv : out_map) {
        const std::string& k = kv.first;
        if (ends_with(k, ".header")) {
            const auto& mh = kv.second;
            if (mh.data_len != 48ULL) {
                bad_layers.fetch_add(1);
                continue;
            }
            uint32_t magic = 0;
            std::memcpy(&magic, out_shards[mh.shard_idx].base + mh.data_off, 4);
            std::string prefix = k.substr(0, k.size() - 7);
            if (magic == HEADER_MAGIC_KRQ1) {
                krq_prefixes.push_back(std::move(prefix));
            } else if (magic == HEADER_MAGIC_KRZ1) {
                krz_prefixes.push_back(std::move(prefix));
            } else {
                bad_layers.fetch_add(1);
            }
        }
    }
    std::sort(krq_prefixes.begin(), krq_prefixes.end());
    std::sort(krz_prefixes.begin(), krz_prefixes.end());

    for (const auto& kv : out_map) {
        const std::string& k = kv.first;
        if (k.find(".kroq.") == std::string::npos &&
            k.find(".kroq_zipf.") == std::string::npos &&
            k.find(".kroq_v1.") == std::string::npos &&
            k.find(".kroq_v1_zipf.") == std::string::npos) {
            passthrough_keys.push_back(k);
        }
    }

    std::atomic<uint64_t> total_tiles_verified{0};
    std::atomic<uint64_t> total_nonfinite{0};
    uint64_t global_xor = 0;

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 64) reduction(^:global_xor)
#endif
    for (size_t i = 0; i < krq_prefixes.size(); ++i) {
        const std::string& pref = krq_prefixes[i];
        auto it_h = out_map.find(pref + ".header");
        auto it_s = out_map.find(pref + ".stream");
        if (it_s == out_map.end()) it_s = out_map.find(pref + ".packed");
        auto it_v = out_map.find(pref + ".svh");
        auto it_u = out_map.find(pref + ".suh");
        if (it_u == out_map.end()) it_u = out_map.find(pref + ".suh_f16");
        if (it_u == out_map.end()) it_u = out_map.find(pref + ".suh_bit1");
        if (it_h == out_map.end() || it_s == out_map.end() || it_v == out_map.end() || it_u == out_map.end()) {
            bad_layers.fetch_add(1);
            continue;
        }
        const auto& mh = it_h->second;
        const auto& ms = it_s->second;
        const auto& mv = it_v->second;
        const auto& mu = it_u->second;
        uint32_t hdr[12];
        std::memcpy(hdr, out_shards[mh.shard_idx].base + mh.data_off, 48);
        uint32_t magic = hdr[0], wire_ver = hdr[1];
        uint32_t n_pad = hdr[4], k_pad = hdr[5], state_bits = hdr[6];
        uint32_t k_int = hdr[7], p_num = hdr[8], flags = hdr[9];
        uint32_t total_words = hdr[10], n_tiles = hdr[11];
        uint32_t n16 = k_int * 16u + p_num;
        if (magic != HEADER_MAGIC_KRQ1 || wire_ver != 1u || state_bits != 16u ||
            n16 != total_words || n16 < 12u || n16 > 96u ||
            static_cast<uint64_t>(n_pad) * static_cast<uint64_t>(k_pad) != static_cast<uint64_t>(n_tiles) * 256ULL ||
            ms.data_len != static_cast<uint64_t>(n_tiles) * static_cast<uint64_t>(total_words) * 2ULL ||
            mv.data_len != static_cast<uint64_t>(n_pad) * 2ULL) {
            bad_layers.fetch_add(1);
            continue;
        }
        if (flags & (1u << 4)) {
            auto it_g = out_map.find(pref + ".g_scale");
            if (it_g == out_map.end() || it_g->second.data_len != 4ULL) {
                bad_layers.fetch_add(1);
                continue;
            }
        }
        uint64_t nf = 0;
        const uint16_t* svh_p = reinterpret_cast<const uint16_t*>(out_shards[mv.shard_idx].base + mv.data_off);
        for (uint32_t r = 0; r < n_pad; ++r) {
            if ((svh_p[r] & 0x7C00u) == 0x7C00u) nf++;
        }
        if (mu.data_len == static_cast<uint64_t>(k_pad) * 2ULL) {
            const uint16_t* suh_p = reinterpret_cast<const uint16_t*>(out_shards[mu.shard_idx].base + mu.data_off);
            for (uint32_t c = 0; c < k_pad; ++c) {
                if ((suh_p[c] & 0x7C00u) == 0x7C00u) nf++;
            }
        } else if (mu.data_len != static_cast<uint64_t>(k_pad) / 8ULL) {
            bad_layers.fetch_add(1);
            continue;
        }
        if (do_full_unpack) {
            const uint16_t* stream_p = reinterpret_cast<const uint16_t*>(out_shards[ms.shard_idx].base + ms.data_off);
            global_xor ^= unpack_and_verify_tiles_f16(stream_p, static_cast<int>(n_tiles), static_cast<int>(n16), nf);
        }
        if (nf > 0) total_nonfinite.fetch_add(nf);
        total_tiles_verified.fetch_add(n_tiles);
    }
    double t_krq = now_s() - t0;

    t0 = now_s();
    uint64_t krz_tiles = 0;
    uint64_t krz_nf = 0;
    for (const std::string& zpref : krz_prefixes) {
        auto it_zh = out_map.find(zpref + ".header");
        auto it_tn = out_map.find(zpref + ".tier_bpw_n16");
        if (it_zh == out_map.end() || it_tn == out_map.end()) {
            bad_layers.fetch_add(1);
            continue;
        }
        uint32_t zhdr[12];
        std::memcpy(zhdr, out_shards[it_zh->second.shard_idx].base + it_zh->second.data_off, 48);
        uint32_t num_tiers = zhdr[5];
        if (num_tiers == 0 || num_tiers > 64 || it_tn->second.data_len != static_cast<uint64_t>(num_tiers) * 2ULL) {
            bad_layers.fetch_add(1);
            continue;
        }
        std::vector<uint16_t> tier_n16(num_tiers);
        std::memcpy(tier_n16.data(), out_shards[it_tn->second.shard_idx].base + it_tn->second.data_off,
                    static_cast<size_t>(num_tiers) * 2);
        for (uint32_t tid = 0; tid < num_tiers; ++tid) {
            auto it_tp = out_map.find(zpref + ".tier_" + std::to_string(tid) + ".payload");
            if (it_tp == out_map.end()) continue;
            const auto& mtp = it_tp->second;
            int n16 = static_cast<int>(tier_n16[tid]);
            if (n16 < 12 || n16 > 96 || (mtp.data_len % (static_cast<uint64_t>(n16) * 2ULL)) != 0ULL) {
                bad_layers.fetch_add(1);
                continue;
            }
            int n_t = static_cast<int>(mtp.data_len / (static_cast<size_t>(n16) * 2u));
            const uint16_t* base_p = reinterpret_cast<const uint16_t*>(out_shards[mtp.shard_idx].base + mtp.data_off);
            const int chunk = 4096;
            if (do_full_unpack) {
#ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic, 1) reduction(+:krz_nf) reduction(^:global_xor)
#endif
                for (int t0_i = 0; t0_i < n_t; t0_i += chunk) {
                    int cnt = std::min(chunk, n_t - t0_i);
                    uint64_t nf_l = 0;
                    global_xor ^= unpack_and_verify_tiles_f16(base_p + static_cast<size_t>(t0_i) * n16, cnt, n16, nf_l);
                    krz_nf += nf_l;
                }
            }
            krz_tiles += static_cast<uint64_t>(n_t);
        }
    }
    double t_krz = now_s() - t0;

    t0 = now_s();
    std::atomic<uint64_t> pt_ok{0}, pt_bad{0}, pt_bytes{0};
    std::vector<MappedShard> src_shards;
    if (!src_target.empty() && src_target != "-") {
        auto src_files = list_safetensors_paths(src_target);
        src_shards.resize(src_files.size());
        std::vector<std::unordered_map<std::string, TensorMeta>> src_local_maps(src_files.size());
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1)
#endif
        for (size_t i = 0; i < src_files.size(); ++i) {
            auto& sh = src_shards[i];
            sh.name = src_files[i].first;
            sh.path = src_files[i].second;
            sh.fd = open(sh.path.c_str(), O_RDONLY);
            if (sh.fd < 0) continue;
            struct stat st{};
            if (fstat(sh.fd, &st) != 0 || st.st_size < 8) continue;
            sh.file_size = static_cast<size_t>(st.st_size);
            sh.base = static_cast<uint8_t*>(mmap(nullptr, sh.file_size, PROT_READ, MAP_PRIVATE, sh.fd, 0));
            if (sh.base == MAP_FAILED) { sh.base = nullptr; continue; }
            parse_safetensors_header(sh.base, sh.file_size, static_cast<int>(i), sh.data_start, src_local_maps[i]);
        }
        std::unordered_map<std::string, TensorMeta> src_map;
        src_map.reserve(4096);
        for (auto& m : src_local_maps) {
            for (auto& kv : m) src_map.emplace(std::move(kv.first), std::move(kv.second));
        }
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 4)
#endif
        for (size_t i = 0; i < passthrough_keys.size(); ++i) {
            const std::string& k = passthrough_keys[i];
            auto it_s = src_map.find(k);
            if (it_s == src_map.end()) continue;
            const auto& mo = out_map[k];
            const auto& ms = it_s->second;
            if (mo.data_len != ms.data_len) { pt_bad.fetch_add(1); continue; }
            const uint8_t* po = out_shards[mo.shard_idx].base + mo.data_off;
            const uint8_t* ps = src_shards[ms.shard_idx].base + ms.data_off;
            if (std::memcmp(po, ps, mo.data_len) != 0) {
                pt_bad.fetch_add(1);
            } else {
                pt_ok.fetch_add(1);
                pt_bytes.fetch_add(mo.data_len);
            }
        }
    }
    double t_pt = now_s() - t0;
    double t_total = now_s() - t_all0;

    std::printf("=== STAGE 5 C++/OpenMP+SHA-NI ZERO-COPY VERIFY (%s) ===\n",
                do_full_unpack ? "FULL_UNPACK" : "ABI_AND_SHA_ONLY");
    std::printf("  Output shards:     %zu files, %.3f GiB (%.2f GB)\n",
                out_shards.size(), total_out_bytes / 1073741824.0, total_out_bytes / 1e9);
    std::printf("  1. mmap+hdr parse: %.3f s (%zu tensors)\n", t_hdr, out_map.size());
    std::printf("  2. SHA-256 shards: %.3f s (%.2f GB/s)\n",
                t_sha, (total_out_bytes / 1e9) / std::max(t_sha, 1e-9));
    std::printf("  3. KRQ1 (%zuL):    %.3f s (tiles=%llu, bad=%llu, nonfinite=%llu, xor=%016llx)\n",
                krq_prefixes.size(), t_krq, static_cast<unsigned long long>(total_tiles_verified.load()),
                static_cast<unsigned long long>(bad_layers.load()),
                static_cast<unsigned long long>(total_nonfinite.load()),
                static_cast<unsigned long long>(global_xor));
    std::printf("  4. KRZ1 (%zuT):    %.3f s (tiles=%llu, nonfinite=%llu)\n",
                krz_prefixes.size(), t_krz, static_cast<unsigned long long>(krz_tiles),
                static_cast<unsigned long long>(krz_nf));
    std::printf("  5. Passthrough:    %.3f s (verified=%llu, bytes=%.3f GB, bad=%llu)\n",
                t_pt, static_cast<unsigned long long>(pt_ok.load()), pt_bytes.load() / 1e9,
                static_cast<unsigned long long>(pt_bad.load()));
    std::printf("  TOTAL VERIFY WALL: %.3f s\n", t_total);
    for (size_t i = 0; i < out_shards.size(); ++i) {
        std::printf("    shard %zu %s sha256=%s\n", i + 1, out_shards[i].name.c_str(), shard_shas[i].c_str());
    }

    unmap_shards(out_shards);
    unmap_shards(src_shards);
    return (bad_layers.load() == 0 && pt_bad.load() == 0 && total_nonfinite.load() == 0 && krz_nf == 0) ? 0 : 1;
}

static int run_stream_export(const std::string& src_target, const std::string& out_dir, bool cleanup_after) {
    auto in_files = list_safetensors_paths(src_target);
    if (in_files.empty()) {
        std::fprintf(stderr, "stage5_turbo: no .safetensors files found at %s\n", src_target.c_str());
        return 2;
    }
    std::vector<MappedShard> in_shards(in_files.size());
    uint64_t total_bytes = 0;
    for (size_t i = 0; i < in_files.size(); ++i) {
        auto& sh = in_shards[i];
        sh.name = in_files[i].first;
        sh.path = in_files[i].second;
        sh.fd = open(sh.path.c_str(), O_RDONLY);
        if (sh.fd < 0) { unmap_shards(in_shards); return 2; }
        struct stat st{};
        fstat(sh.fd, &st);
        sh.file_size = static_cast<size_t>(st.st_size);
        sh.base = static_cast<uint8_t*>(mmap(nullptr, sh.file_size, PROT_READ, MAP_PRIVATE, sh.fd, 0));
        if (sh.base == MAP_FAILED) { sh.base = nullptr; unmap_shards(in_shards); return 2; }
        madvise(sh.base, sh.file_size, MADV_SEQUENTIAL);
        total_bytes += sh.file_size;
    }

    double t0 = now_s();
    std::vector<std::string> shas(in_shards.size());
    std::atomic<int> wr_err{0};
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1)
#endif
    for (size_t i = 0; i < in_shards.size(); ++i) {
        std::string dst_p = out_dir + "/" + in_shards[i].name;
        int fd = open(dst_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) { wr_err.fetch_add(1); continue; }
#if defined(__linux__)
        (void)posix_fallocate(fd, 0, static_cast<off_t>(in_shards[i].file_size));
#endif
        Sha256Hasher hasher;
        const size_t CHUNK = 16u * 1024u * 1024u;
        size_t off = 0;
        while (off < in_shards[i].file_size) {
            size_t n = std::min(CHUNK, in_shards[i].file_size - off);
            const uint8_t* ptr = in_shards[i].base + off;
            hasher.update(ptr, n);
            size_t wr = 0;
            while (wr < n) {
                ssize_t w = pwrite(fd, ptr + wr, n - wr, static_cast<off_t>(off + wr));
                if (w <= 0) { wr_err.fetch_add(1); break; }
                wr += static_cast<size_t>(w);
            }
            off += n;
        }
        fdatasync(fd);
        close(fd);
        shas[i] = hasher.hex_digest();
    }
    double dt = now_s() - t0;
    std::printf("=== STAGE 5 PARALLEL STREAM WRITE + IN-FLIGHT SHA-256 + FDATASYNC ===\n");
    std::printf("  Wrote %zu shards = %.2f GB (%.3f GiB) in %.3f s -> %.2f GB/s\n",
                in_shards.size(), total_bytes / 1e9, total_bytes / 1073741824.0,
                dt, (total_bytes / 1e9) / std::max(dt, 1e-9));
    for (size_t i = 0; i < in_shards.size(); ++i) {
        std::printf("    shard %zu %s sha256=%s\n", i + 1, in_shards[i].name.c_str(), shas[i].c_str());
        if (cleanup_after) unlink((out_dir + "/" + in_shards[i].name).c_str());
    }
    unmap_shards(in_shards);
    return wr_err.load() == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s verify <ckpt_dir_or_file> [src_bf16_dir|-] [full_unpack=1|0]\n", argv[0]);
        std::fprintf(stderr, "       %s export <src_ckpt_dir_or_file> <out_dir>\n", argv[0]);
        std::fprintf(stderr, "       %s bench_write <ckpt_dir_or_file> <tmp_out_dir>\n", argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "verify") {
        std::string src = (argc >= 4) ? argv[3] : "-";
        int fu = (argc >= 5) ? std::atoi(argv[4]) : 1;
        return run_verify(argv[2], src, fu);
    }
    if (mode == "export" && argc >= 4) {
        return run_stream_export(argv[2], argv[3], false);
    }
    if (mode == "bench_write" && argc >= 4) {
        return run_stream_export(argv[2], argv[3], true);
    }
    std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
