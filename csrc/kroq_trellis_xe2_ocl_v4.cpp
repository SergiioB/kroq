// SPDX-License-Identifier: Apache-2.0
// kroq_trellis_xe2_ocl_v4.cpp: Intel Arc Battlemage (Xe2 bmg_g31 + bmg_g21) OpenCL
// workgroup-beam KroQ trellis encoder v4.1:
//   - 2-pass circular tail-biting + forced-tail lookahead (n16 in [12..96], step_salt, K=256/512/1024)
//   - SWAR / FP16-P1 paths for kt <= 4 (0-ULP exact)
//   - Branchless packed-key uint Top-4 for kt >= 5 (D in {32, 64})
//   - Specialized k3/k4/k5/k6 2-pass circular kernels for K=256/512, 0-spill dual-SKU verified.

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 300
#endif

#include <CL/cl.h>
#include <CL/cl_ext.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {
#include "kroq_ref.h"
#include "kroq_trellis_xe2_ocl.h"
}

#ifdef KROQ_OCL_HAS_EMBED
#include "kernels_embed.inc"
#endif

#define KROQ_OCL_OK 0
#define KROQ_OCL_ERR_ARG (-1)
#define KROQ_OCL_ERR_DS (-2)
#define KROQ_OCL_ERR_DEVICE (-3)
#define KROQ_OCL_ERR_CL (-4)
#define KROQ_OCL_ERR_MODE (-5)
#define KROQ_OCL_ERR_LUT (-6)
#define KROQ_OCL_MIN_N16 12
#define KROQ_OCL_MODE_STEP_SALT 0x10000

static const int kKBeamVals[3] = {256, 512, 1024};
static const int kDefaultGrid[3] = {256, 128, 64};

struct BinRef {
    const unsigned char* data;
    size_t len;
};

static BinRef bin_ref(int ki, int cb_kind) {
#ifdef KROQ_OCL_HAS_EMBED
    if (ki == 0) {
        if (cb_kind == 0) return BinRef{g_bin_k256_inline, g_bin_k256_inline_len};
        if (cb_kind == 1) return BinRef{g_bin_k256_inlinecubic, g_bin_k256_inlinecubic_len};
        return BinRef{g_bin_k256_lut, g_bin_k256_lut_len};
    }
    if (ki == 1) {
        if (cb_kind == 0) return BinRef{g_bin_k512_inline, g_bin_k512_inline_len};
        if (cb_kind == 1) return BinRef{g_bin_k512_inlinecubic, g_bin_k512_inlinecubic_len};
        return BinRef{g_bin_k512_lut, g_bin_k512_lut_len};
    }
    if (cb_kind == 0) return BinRef{g_bin_k1024_inline, g_bin_k1024_inline_len};
    if (cb_kind == 1) return BinRef{g_bin_k1024_inlinecubic, g_bin_k1024_inlinecubic_len};
    return BinRef{g_bin_k1024_lut, g_bin_k1024_lut_len};
#else
    (void)ki;
    (void)cb_kind;
    return BinRef{nullptr, 0u};
#endif
}

struct LutCache {
    int kind = -1;  // -1 none, 0 inline 0x3600, 1 inline cubic02, 2 custom float LUT
    const float* last_cubic_ptr = nullptr;
    uint64_t last_cubic_sig = 0;
    std::vector<float> last_custom;
    cl_mem b_lut = nullptr;
    size_t cap_lut = 0;
    cl_mem b_sv = nullptr;
    size_t cap_sv = 0;
    cl_mem b_ss = nullptr;
    size_t cap_ss = 0;
};

struct DevState {
    bool cl_ready = false;
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    std::string dev_name;
    size_t max_wg = 0;
    cl_uint cu = 0;
    cl_ulong local_mem = 0;
    // spec_kind: 0=generic, 1=k4 (n16=64), 2=k3 (n16=48), 3=k5 (n16=80), 4=k6 (n16=96)
    cl_kernel kern[3][3][5] = {};
    cl_program prog[3][3] = {};
    LutCache lut;
    cl_mem b_x = nullptr;
    size_t cap_x = 0;
    cl_mem b_scratch = nullptr;
    size_t cap_scratch = 0;
    cl_mem b_pk = nullptr;
    size_t cap_pk = 0;
    cl_mem b_st = nullptr;
    size_t cap_st = 0;
    cl_mem b_q = nullptr;
    size_t cap_q = 0;
};

static const int kMaxDevices = 8;

struct RuntimeState {
    bool enumerated = false;
    std::vector<cl_platform_id> dev_plats;
    std::vector<cl_device_id> dev_ids;
    std::vector<std::string> dev_platform_names;
    DevState states[kMaxDevices];
    int current = -1;
    bool explicit_device = false;
    std::string last_error;
};

static RuntimeState g_rt;

static void set_err(const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    g_rt.last_error = buf;
}

static bool verbose() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("KROQ_OCL_VERBOSE");
        v = (e != nullptr && e[0] != '\0' && e[0] != '0') ? 1 : 0;
    }
    return v == 1;
}

static bool enumerate_devices() {
    if (g_rt.enumerated) return true;
    cl_uint np = 0;
    cl_int err = clGetPlatformIDs(0, nullptr, &np);
    if (err != CL_SUCCESS || np == 0) {
        set_err("clGetPlatformIDs failed err=%d", static_cast<int>(err));
        return false;
    }
    std::vector<cl_platform_id> plats(np);
    clGetPlatformIDs(np, plats.data(), nullptr);
    struct Cand {
        cl_platform_id plat;
        cl_device_id dev;
        uint64_t pci;
        int order;
        std::string pname;
    };
    std::vector<Cand> cands;
    int order = 0;
    for (auto p : plats) {
        char pname[256] = {0};
        clGetPlatformInfo(p, CL_PLATFORM_NAME, sizeof(pname), pname, nullptr);
        cl_uint nd = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
        std::vector<cl_device_id> devs(nd);
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, devs.data(), nullptr) != CL_SUCCESS) continue;
        for (auto d : devs) {
            uint64_t pci = 0;
            bool have_pci = false;
#ifdef CL_DEVICE_PCI_BUS_INFO_KHR
            cl_device_pci_bus_info_khr bi;
            size_t bi_sz = 0;
            if (clGetDeviceInfo(d, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(bi), &bi, &bi_sz) == CL_SUCCESS) {
                pci = (static_cast<uint64_t>(bi.pci_domain) << 32)
                    | (static_cast<uint64_t>(bi.pci_bus) << 16)
                    | (static_cast<uint64_t>(bi.pci_device) << 8)
                    | static_cast<uint64_t>(bi.pci_function);
                have_pci = true;
            }
#endif
            cands.push_back({p, d, have_pci ? pci : static_cast<uint64_t>(order), order, std::string(pname)});
            order++;
        }
    }
    if (cands.empty()) {
        set_err("no OpenCL GPU device found");
        return false;
    }
    bool have_intel = false;
    for (auto& c : cands) {
        if (c.pname.find("Intel") != std::string::npos) {
            have_intel = true;
            break;
        }
    }
    std::vector<Cand> filtered;
    for (auto& c : cands) {
        if (!have_intel || c.pname.find("Intel") != std::string::npos) filtered.push_back(c);
    }
    std::sort(filtered.begin(), filtered.end(), [](const Cand& a, const Cand& b) {
        if (a.pci != b.pci) return a.pci < b.pci;
        return a.order < b.order;
    });
    for (auto& c : filtered) {
        g_rt.dev_plats.push_back(c.plat);
        g_rt.dev_ids.push_back(c.dev);
        g_rt.dev_platform_names.push_back(c.pname);
    }
    g_rt.enumerated = true;
    return true;
}

static bool ensure_buf(cl_context ctx, cl_mem& mem, size_t& cap, size_t need, const char* what) {
    if (need == 0) need = 4;
    if (mem != nullptr && cap >= need) return true;
    if (mem != nullptr) {
        clReleaseMemObject(mem);
        mem = nullptr;
        cap = 0;
    }
    cl_int err = CL_SUCCESS;
    mem = clCreateBuffer(ctx, CL_MEM_READ_WRITE, need, nullptr, &err);
    if (err != CL_SUCCESS || mem == nullptr) {
        mem = nullptr;
        set_err("clCreateBuffer(%s, %zu B) failed err=%d", what, need, static_cast<int>(err));
        return false;
    }
    cap = need;
    return true;
}

static bool init_device_state(int idx) {
    if (!enumerate_devices()) return false;
    if (idx < 0 || idx >= static_cast<int>(g_rt.dev_ids.size()) || idx >= kMaxDevices) {
        set_err("device_index %d out of range (visible GPU devices=%zu)", idx, g_rt.dev_ids.size());
        return false;
    }
    DevState& ds = g_rt.states[idx];
    if (ds.cl_ready) return true;
    ds.dev = g_rt.dev_ids[idx];
    char dname[256] = {0};
    clGetDeviceInfo(ds.dev, CL_DEVICE_NAME, sizeof(dname), dname, nullptr);
    ds.dev_name = dname;
    clGetDeviceInfo(ds.dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(ds.max_wg), &ds.max_wg, nullptr);
    clGetDeviceInfo(ds.dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(ds.cu), &ds.cu, nullptr);
    clGetDeviceInfo(ds.dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(ds.local_mem), &ds.local_mem, nullptr);
    cl_int err = CL_SUCCESS;
    ds.ctx = clCreateContext(nullptr, 1, &ds.dev, nullptr, nullptr, &err);
    if (err != CL_SUCCESS || ds.ctx == nullptr) {
        set_err("clCreateContext(device %d) failed err=%d", idx, static_cast<int>(err));
        return false;
    }
    const char* penv = getenv("KROQ_OCL_PROFILE");
    const bool want_prof = (penv != nullptr && penv[0] != '\0' && penv[0] != '0');
    cl_queue_properties props[] = {
        CL_QUEUE_PROPERTIES,
        static_cast<cl_queue_properties>(want_prof ? CL_QUEUE_PROFILING_ENABLE : 0),
        0
    };
    ds.q = clCreateCommandQueueWithProperties(ds.ctx, ds.dev, props, &err);
    if (err != CL_SUCCESS || ds.q == nullptr) {
        set_err("clCreateCommandQueueWithProperties(device %d) failed err=%d", idx, static_cast<int>(err));
        return false;
    }
    ds.cl_ready = true;
    return true;
}

static bool load_cl_source_fallback(std::string& out_src) {
#ifdef KROQ_OCL_HAS_EMBED
    out_src.assign(reinterpret_cast<const char*>(g_src_beam_wg), g_src_beam_wg_len);
    return true;
#else
    const char* src_env = getenv("KROQ_OCL_KERNEL_SRC");
    const std::string path = (src_env && src_env[0] != '\0')
        ? std::string(src_env)
        : std::string("kernels/xe2/kroq_beam_encode_wg_v4.cl");
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        set_err("failed to open OpenCL kernel source: %s (set KROQ_OCL_KERNEL_SRC or embed AOT binaries)",
                path.c_str());
        return false;
    }
    out_src.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return !out_src.empty();
#endif
}

static cl_kernel get_kernel(DevState& ds, int ki, int cb_kind, int spec_kind, int device_index) {
    if (spec_kind < 0 || spec_kind > 4 || ki >= 2) spec_kind = 0;
    if (ds.kern[ki][cb_kind][spec_kind] != nullptr) return ds.kern[ki][cb_kind][spec_kind];
    const int kbeam = kKBeamVals[ki];
    BinRef br = bin_ref(ki, cb_kind);
    const char* cb_tag = (cb_kind == 0) ? "inline3600" : ((cb_kind == 1) ? "inlinecubic02" : "lut");
    const char* cb_file = (cb_kind == 0) ? "inline" : ((cb_kind == 1) ? "inlinecubic" : "lut");
    const int inline_flag = (cb_kind == 0) ? 1 : ((cb_kind == 1) ? 2 : 0);
    const char* kname = "kroq_beam_encode_wg";
    if (spec_kind == 1) kname = "kroq_beam_encode_wg_k4";
    else if (spec_kind == 2) kname = "kroq_beam_encode_wg_k3";
    else if (spec_kind == 3) kname = "kroq_beam_encode_wg_k5";
    else if (spec_kind == 4) kname = "kroq_beam_encode_wg_k6";

    cl_int err = CL_SUCCESS;
    cl_int bstatus = CL_SUCCESS;
    cl_program prog = ds.prog[ki][cb_kind];
    if (prog == nullptr) {
        const char* kdir = getenv("KROQ_OCL_KERNEL_DIR");
        std::vector<unsigned char> disk_blob;
        const unsigned char* bin_ptr = br.data;
        size_t bin_len = br.len;
        if (kdir != nullptr && kdir[0] != '\0') {
            char path[1024];
            snprintf(path, sizeof(path), "%s/kroq_beam_wg_k%d_%s.bin", kdir, kbeam, cb_file);
            FILE* fp = fopen(path, "rb");
            if (fp != nullptr) {
                fseek(fp, 0, SEEK_END);
                long n = ftell(fp);
                fseek(fp, 0, SEEK_SET);
                if (n > 0) {
                    disk_blob.resize(static_cast<size_t>(n));
                    if (fread(disk_blob.data(), 1, static_cast<size_t>(n), fp) == static_cast<size_t>(n)) {
                        bin_ptr = disk_blob.data();
                        bin_len = disk_blob.size();
                    }
                }
                fclose(fp);
            }
        }
        bool ok = false;
        if (bin_ptr != nullptr && bin_len > 0) {
            const size_t len_sz = bin_len;
            const unsigned char* ptr = bin_ptr;
            prog = clCreateProgramWithBinary(ds.ctx, 1, &ds.dev, &len_sz, &ptr, &bstatus, &err);
            ok = (err == CL_SUCCESS && bstatus == CL_SUCCESS && prog != nullptr);
            if (ok) {
                err = clBuildProgram(prog, 1, &ds.dev, nullptr, nullptr, nullptr);
                if (err != CL_SUCCESS) {
                    clReleaseProgram(prog);
                    prog = nullptr;
                    ok = false;
                }
            } else if (prog != nullptr) {
                clReleaseProgram(prog);
                prog = nullptr;
            }
        }
        if (!ok) {
            std::string src_str;
            if (!load_cl_source_fallback(src_str)) return nullptr;
            char opts[192];
            snprintf(opts, sizeof(opts), "-cl-std=CL3.0 -DK_BEAM=%d -DUSE_INLINE_CB=%d", kbeam, inline_flag);
            const char* src = src_str.c_str();
            size_t src_len = src_str.size();
            prog = clCreateProgramWithSource(ds.ctx, 1, &src, &src_len, &err);
            if (err != CL_SUCCESS || prog == nullptr) {
                set_err("clCreateProgramWithSource failed err=%d", static_cast<int>(err));
                return nullptr;
            }
            err = clBuildProgram(prog, 1, &ds.dev, opts, nullptr, nullptr);
            if (err != CL_SUCCESS) {
                size_t lsz = 0;
                clGetProgramBuildInfo(prog, ds.dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &lsz);
                std::string log(lsz, '\0');
                if (lsz > 0) clGetProgramBuildInfo(prog, ds.dev, CL_PROGRAM_BUILD_LOG, lsz, log.data(), nullptr);
                set_err("JIT clBuildProgram(K=%d %s) failed err=%d: %s", kbeam, cb_tag,
                        static_cast<int>(err), log.c_str());
                clReleaseProgram(prog);
                return nullptr;
            }
        }
        ds.prog[ki][cb_kind] = prog;
    }
    cl_kernel kern = clCreateKernel(prog, kname, &err);
    if (err != CL_SUCCESS || kern == nullptr) {
        set_err("clCreateKernel(%s K=%d) failed err=%d", kname, kbeam, static_cast<int>(err));
        return nullptr;
    }
    ds.kern[ki][cb_kind][spec_kind] = kern;
    if (verbose()) {
        fprintf(stderr, "[kroq_xe2_ocl_v4] loaded kernel %s K=%d %s on device[%d]\n",
                kname, kbeam, cb_tag, device_index);
    }
    return kern;
}

static const std::vector<float>& get_cubic02_lut() {
    static std::vector<float> cached;
    if (cached.empty()) {
        cached.resize(65536);
        for (uint32_t s = 0; s < 65536u; ++s) {
            const uint16_t h = kroq_eval_cubic02_f16bits(s, 16);
            cached[static_cast<size_t>(s)] = kroq_fp16_to_f32(h);
        }
    }
    return cached;
}

static uint64_t quick_lut_sig(const float* p) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
    static const int idxs[8] = {0, 1, 7, 255, 1024, 16384, 32768, 65535};
    for (int i : idxs) {
        h ^= static_cast<uint64_t>(u[i]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

static constexpr float kFp16P1MaxAbs = 180.0f;

static bool targets_safe_for_fp16_p1(const float* targets, size_t n_elems) {
    int unsafe = 0;
#ifdef _OPENMP
    #pragma omp parallel for reduction(|:unsafe) schedule(static) if (n_elems >= 262144)
#endif
    for (size_t i = 0; i < n_elems; ++i) {
        const float x = targets[i];
        if (!(fabsf(x) <= kFp16P1MaxAbs)) unsafe = 1;
    }
    return unsafe == 0;
}

static bool prepare_sorted_lut(DevState& ds, const float* lut, int* cb_kind_out, bool allow_fp16_p1) {
    int want_kind = 0;
    if (lut != nullptr) {
        if (allow_fp16_p1) {
            const uint64_t sig = quick_lut_sig(lut);
            if (ds.lut.kind == 1 && ds.lut.last_cubic_ptr == lut && ds.lut.last_cubic_sig == sig) {
                *cb_kind_out = 1;
                return true;
            }
            const std::vector<float>& cubic = get_cubic02_lut();
            if (memcmp(lut, cubic.data(), 65536 * sizeof(float)) == 0) {
                want_kind = 1;
                ds.lut.last_cubic_ptr = lut;
                ds.lut.last_cubic_sig = sig;
            } else {
                want_kind = 2;
            }
        } else {
            want_kind = 2;
        }
    }
    if (ds.lut.kind == want_kind) {
        if (want_kind != 2) {
            *cb_kind_out = want_kind;
            return true;
        }
        if (ds.lut.last_custom.size() == 65536 &&
            memcmp(ds.lut.last_custom.data(), lut, 65536 * sizeof(float)) == 0) {
            *cb_kind_out = 2;
            return true;
        }
    }
    std::vector<float> cb(65536);
    if (want_kind == 0) {
        int8_t i8[65536];
        if (kroq_build_lut_3600_i8(16, i8) != KROQ_OK) {
            set_err("kroq_build_lut_3600_i8 failed");
            return false;
        }
        for (int s = 0; s < 65536; ++s) cb[static_cast<size_t>(s)] = static_cast<float>(i8[s]) * KROQ_SCALE_3600_F32;
    } else if (want_kind == 1) {
        cb = get_cubic02_lut();
    } else {
        for (int s = 0; s < 65536; ++s) {
            const float v = lut[s];
            if (!std::isfinite(v)) {
                set_err("custom LUT contains non-finite value at state %d", s);
                return false;
            }
            cb[static_cast<size_t>(s)] = v;
        }
    }
    std::vector<uint16_t> order(65536);
    for (int s = 0; s < 65536; ++s) order[static_cast<size_t>(s)] = static_cast<uint16_t>(s);
    std::sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
        const float va = cb[static_cast<size_t>(a)];
        const float vb = cb[static_cast<size_t>(b)];
        if (va != vb) return va < vb;
        return a < b;
    });
    std::vector<float> sv(65536);
    for (int i = 0; i < 65536; ++i) sv[static_cast<size_t>(i)] = cb[static_cast<size_t>(order[static_cast<size_t>(i)])];
    if (!ensure_buf(ds.ctx, ds.lut.b_sv, ds.lut.cap_sv, 65536 * sizeof(float), "sort_val")) return false;
    if (!ensure_buf(ds.ctx, ds.lut.b_ss, ds.lut.cap_ss, 65536 * sizeof(uint16_t), "sort_state")) return false;
    cl_int err = clEnqueueWriteBuffer(ds.q, ds.lut.b_sv, CL_TRUE, 0, 65536 * sizeof(float),
                                      sv.data(), 0, nullptr, nullptr);
    if (err != CL_SUCCESS) { set_err("write sort_val failed err=%d", static_cast<int>(err)); return false; }
    err = clEnqueueWriteBuffer(ds.q, ds.lut.b_ss, CL_TRUE, 0, 65536 * sizeof(uint16_t),
                               order.data(), 0, nullptr, nullptr);
    if (err != CL_SUCCESS) { set_err("write sort_state failed err=%d", static_cast<int>(err)); return false; }
    if (want_kind == 2) {
        if (!ensure_buf(ds.ctx, ds.lut.b_lut, ds.lut.cap_lut, 65536 * sizeof(float), "lut")) return false;
        err = clEnqueueWriteBuffer(ds.q, ds.lut.b_lut, CL_TRUE, 0, 65536 * sizeof(float),
                                   cb.data(), 0, nullptr, nullptr);
        if (err != CL_SUCCESS) { set_err("write lut failed err=%d", static_cast<int>(err)); return false; }
        ds.lut.last_custom = cb;
    } else {
        ds.lut.last_custom.clear();
    }
    ds.lut.kind = want_kind;
    *cb_kind_out = want_kind;
    return true;
}

static int resolve_k_index(int mode) {
    if (mode == 256 || mode == 7) return 0;
    if (mode == 1024 || mode == 5) return 2;
    if (mode == 512 || mode == 6 || mode == -1 || (mode >= 0 && mode <= 4)) return 1;
    return -1;
}

static bool validate_ds(const int* ds, int* n16_out, int* total_words_out) {
    int total_bits = 0;
    for (int t = 0; t < 256; ++t) {
        if (ds[t] < 0 || ds[t] > 8) {
            set_err("invalid ds[%d]=%d", t, ds[t]);
            return false;
        }
        total_bits += ds[t];
    }
    if (total_bits <= 0 || (total_bits % 16) != 0) {
        set_err("ds total bits %d not a positive multiple of 16", total_bits);
        return false;
    }
    const int n16 = total_bits / 16;
    if (n16 < KROQ_OCL_MIN_N16 || n16 > KROQ_EXT_MAX_N16) {
        set_err("n16=%d out of supported range [%d..%d]", n16, KROQ_OCL_MIN_N16, KROQ_EXT_MAX_N16);
        return false;
    }
    for (int t = 0; t < 256; ++t) {
        const int kt = kroq_step_bits_n16(n16, t);
        if (ds[t] != kt) {
            set_err("ds[%d]=%d is not the fractional Bresenham schedule for n16=%d (expected %d)",
                    t, ds[t], n16, kt);
            return false;
        }
    }
    *n16_out = n16;
    *total_words_out = n16;
    return true;
}

extern "C" int kroq_trellis_encode_batch_ocl(
    const float* targets, int n_tiles, const int* ds_in, const float* lut, int mode,
    float* out_q, uint16_t* out_states, uint16_t* out_packed, int device_index
) {
    if (targets == nullptr || ds_in == nullptr || n_tiles < 0) {
        set_err("invalid argument: targets=%p ds_in=%p n_tiles=%d",
                static_cast<const void*>(targets), static_cast<const void*>(ds_in), n_tiles);
        return KROQ_OCL_ERR_ARG;
    }
    if (n_tiles == 0) return KROQ_OCL_OK;
    const bool mode_salt = (mode > 0) && ((mode & KROQ_OCL_MODE_STEP_SALT) != 0);
    const int base_mode = (mode > 0) ? (mode & ~KROQ_OCL_MODE_STEP_SALT) : mode;
    const char* senv = getenv("KROQ_OCL_STEP_SALT");
    const bool env_salt = (senv != nullptr && senv[0] != '\0' && senv[0] != '0');
    const int step_salt = (mode_salt || env_salt) ? 1 : 0;

    const int ki = resolve_k_index(base_mode);
    if (ki < 0) {
        set_err("unsupported mode=%d (use 256/7, 512/6, 1024/5, optional |0x10000 for kt=0 step_salt)", mode);
        return KROQ_OCL_ERR_MODE;
    }
    int n16 = 0, total_words = 0;
    if (!validate_ds(ds_in, &n16, &total_words)) return KROQ_OCL_ERR_DS;
    if (!init_device_state(device_index)) return KROQ_OCL_ERR_DEVICE;
    DevState& ds = g_rt.states[device_index];
    const int kbeam = kKBeamVals[ki];
    const size_t lws_req = static_cast<size_t>(kbeam / 2);
    if (lws_req > ds.max_wg) {
        set_err("K=%d (lws=%zu) exceeds device max work-group size %zu", kbeam, lws_req, ds.max_wg);
        return KROQ_OCL_ERR_DEVICE;
    }
    const size_t n_elems = static_cast<size_t>(n_tiles) * 256u;
    const char* fp32_env = getenv("KROQ_OCL_FORCE_FP32_P1");
    const bool force_fp32 = (fp32_env != nullptr && fp32_env[0] != '\0' && fp32_env[0] != '0');
    const bool allow_fp16_p1 = (lut != nullptr) && !force_fp32 && targets_safe_for_fp16_p1(targets, n_elems);
    int cb_kind = 0;
    if (!prepare_sorted_lut(ds, lut, &cb_kind, allow_fp16_p1)) return KROQ_OCL_ERR_LUT;
    int spec_kind = 0;
    if (ki < 2 && step_salt == 0) {
        if (n16 == 64) spec_kind = 1;
        else if (n16 == 48) spec_kind = 2;
        else if (n16 == 80) spec_kind = 3;
        else if (n16 == 96) spec_kind = 4;
    }
    cl_kernel kern = get_kernel(ds, ki, cb_kind, spec_kind, device_index);
    if (kern == nullptr) return KROQ_OCL_ERR_CL;

    int grid_wgs = kDefaultGrid[ki];
    const char* genv = getenv("KROQ_OCL_GRID_WGS");
    if (genv != nullptr && genv[0] != '\0') {
        int req = atoi(genv);
        if (req > 0) grid_wgs = req;
    }
    if (grid_wgs > n_tiles) grid_wgs = n_tiles;
    const size_t flt_bytes = n_elems * sizeof(float);
    const size_t st_bytes = n_elems * sizeof(uint16_t);
    const size_t pk_bytes = static_cast<size_t>(n_tiles) * static_cast<size_t>(total_words) * sizeof(uint16_t);
    const size_t scratch_bytes = static_cast<size_t>(grid_wgs) * 256u * static_cast<size_t>(kbeam) * sizeof(uint16_t);
    if (!ensure_buf(ds.ctx, ds.b_x, ds.cap_x, flt_bytes, "targets")) return KROQ_OCL_ERR_CL;
    if (!ensure_buf(ds.ctx, ds.b_scratch, ds.cap_scratch, scratch_bytes, "scratch_bp")) return KROQ_OCL_ERR_CL;
    if (out_packed != nullptr && !ensure_buf(ds.ctx, ds.b_pk, ds.cap_pk, pk_bytes, "out_packed"))
        return KROQ_OCL_ERR_CL;
    if (out_states != nullptr && !ensure_buf(ds.ctx, ds.b_st, ds.cap_st, st_bytes, "out_states"))
        return KROQ_OCL_ERR_CL;
    if (out_q != nullptr && !ensure_buf(ds.ctx, ds.b_q, ds.cap_q, flt_bytes, "out_q"))
        return KROQ_OCL_ERR_CL;

    cl_int err = clEnqueueWriteBuffer(ds.q, ds.b_x, CL_FALSE, 0, flt_bytes, targets, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) { set_err("write targets failed err=%d", static_cast<int>(err)); return KROQ_OCL_ERR_CL; }

    cl_mem m_x = ds.b_x;
    cl_mem m_lut = (cb_kind == 2) ? ds.lut.b_lut : nullptr;
    cl_mem m_sv = ds.lut.b_sv;
    cl_mem m_ss = ds.lut.b_ss;
    cl_mem m_scratch = ds.b_scratch;
    cl_mem m_pk = (out_packed != nullptr) ? ds.b_pk : nullptr;
    cl_mem m_st = (out_states != nullptr) ? ds.b_st : nullptr;
    cl_mem m_q = (out_q != nullptr) ? ds.b_q : nullptr;
    int a_n16 = n16, a_nt = n_tiles, a_tw = total_words, a_salt = step_salt;
    int arg = 0;
    auto setarg = [&](size_t sz, const void* p) -> bool {
        cl_int e = clSetKernelArg(kern, arg++, sz, p);
        if (e != CL_SUCCESS) { set_err("clSetKernelArg(%d) failed err=%d", arg - 1, static_cast<int>(e)); return false; }
        return true;
    };
    if (!setarg(sizeof(cl_mem), &m_x)) return KROQ_OCL_ERR_CL;
    if (!setarg(sizeof(cl_mem), &m_lut)) return KROQ_OCL_ERR_CL;
    if (!setarg(sizeof(cl_mem), &m_sv)) return KROQ_OCL_ERR_CL;
    if (!setarg(sizeof(cl_mem), &m_ss)) return KROQ_OCL_ERR_CL;
    if (!setarg(sizeof(int), &a_n16)) return KROQ_OCL_ERR_CL;
    if (!setarg(sizeof(int), &a_nt)) return KROQ_OCL_ERR_CL;
    if (!setarg(sizeof(int), &a_tw)) return KROQ_OCL_ERR_CL;
    if (!setarg(sizeof(cl_mem), &m_scratch)) return KROQ_OCL_ERR_CL;
    if (!setarg(sizeof(cl_mem), &m_pk)) return KROQ_OCL_ERR_CL;
    if (!setarg(sizeof(cl_mem), &m_st)) return KROQ_OCL_ERR_CL;
    if (!setarg(sizeof(cl_mem), &m_q)) return KROQ_OCL_ERR_CL;
    if (!setarg(sizeof(int), &a_salt)) return KROQ_OCL_ERR_CL;

    const size_t lws = lws_req;
    const size_t gws = static_cast<size_t>(grid_wgs) * lws;
    err = clEnqueueNDRangeKernel(ds.q, kern, 1, nullptr, &gws, &lws, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        set_err("clEnqueueNDRangeKernel(K=%d grid=%d lws=%zu) failed err=%d",
                kbeam, grid_wgs, lws, static_cast<int>(err));
        return KROQ_OCL_ERR_CL;
    }
    if (out_q != nullptr) {
        err = clEnqueueReadBuffer(ds.q, ds.b_q, CL_FALSE, 0, flt_bytes, out_q, 0, nullptr, nullptr);
        if (err != CL_SUCCESS) { set_err("read out_q failed err=%d", static_cast<int>(err)); return KROQ_OCL_ERR_CL; }
    }
    if (out_states != nullptr) {
        err = clEnqueueReadBuffer(ds.q, ds.b_st, CL_FALSE, 0, st_bytes, out_states, 0, nullptr, nullptr);
        if (err != CL_SUCCESS) { set_err("read out_states failed err=%d", static_cast<int>(err)); return KROQ_OCL_ERR_CL; }
    }
    if (out_packed != nullptr) {
        err = clEnqueueReadBuffer(ds.q, ds.b_pk, CL_FALSE, 0, pk_bytes, out_packed, 0, nullptr, nullptr);
        if (err != CL_SUCCESS) { set_err("read out_packed failed err=%d", static_cast<int>(err)); return KROQ_OCL_ERR_CL; }
    }
    err = clFinish(ds.q);
    if (err != CL_SUCCESS) { set_err("clFinish failed err=%d", static_cast<int>(err)); return KROQ_OCL_ERR_CL; }
    return KROQ_OCL_OK;
}

extern "C" int kroq_trellis_encode_batch_cuda(
    const float* targets, int n_tiles, const int* ds_in, const float* lut, int mode,
    float* out_q, uint16_t* out_states, uint16_t* out_packed
) {
    int dev = g_rt.current;
    if (dev < 0) {
        const char* e = getenv("KROQ_OCL_DEVICE_INDEX");
        dev = (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
        if (dev < 0) dev = 0;
        g_rt.current = dev;
    }
    return kroq_trellis_encode_batch_ocl(targets, n_tiles, ds_in, lut, mode, out_q, out_states, out_packed, dev);
}

extern "C" int kroq_trellis_quantize_v4_wava_ocl(
    const float* targets, const float* lut, const int* ds, int T, int L,
    int state_bits, int mode, int num_threads, float* out_q, uint32_t* out_states
) {
    (void)num_threads;
    if (T <= 0 || L != KROQ_TILE_LEN || state_bits != 16 || targets == nullptr || ds == nullptr) {
        set_err("quantize_v4_wava_states_batch_ocl: invalid args (T=%d L=%d B=%d)", T, L, state_bits);
        return KROQ_OCL_ERR_ARG;
    }
    int dev = g_rt.current;
    if (dev < 0) {
        const char* e = getenv("KROQ_OCL_DEVICE_INDEX");
        dev = (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
        if (dev < 0) dev = 0;
        g_rt.current = dev;
    }
    int use_mode = 512;
    {
        const char* e = getenv("KROQ_OCL_BEAM");
        int req = (e != nullptr && e[0] != '\0') ? atoi(e) : 512;
        int ki = resolve_k_index(req);
        if (ki < 0) ki = 1;
        use_mode = kKBeamVals[ki];
    }
    const int salt_bit = (mode > 0 && (mode & KROQ_OCL_MODE_STEP_SALT) != 0) ? KROQ_OCL_MODE_STEP_SALT : 0;
    const int base_m = (mode > 0) ? (mode & ~KROQ_OCL_MODE_STEP_SALT) : mode;
    if (base_m == 256 || base_m == 512 || base_m == 1024 || base_m == 5 || base_m == 6 || base_m == 7) {
        int ki = resolve_k_index(base_m);
        if (ki >= 0) use_mode = kKBeamVals[ki];
    }
    use_mode |= salt_bit;
    std::vector<uint16_t> st16;
    if (out_states != nullptr) st16.resize(static_cast<size_t>(T) * 256u);
    int rc = kroq_trellis_encode_batch_ocl(targets, T, ds, lut, use_mode, out_q,
                                           out_states ? st16.data() : nullptr, nullptr, dev);
    if (rc != KROQ_OCL_OK) return rc;
    if (out_states != nullptr) {
        const size_t n = static_cast<size_t>(T) * 256u;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (n >= 16384)
#endif
        for (long long i = 0; i < static_cast<long long>(n); ++i) {
            out_states[static_cast<size_t>(i)] = static_cast<uint32_t>(st16[static_cast<size_t>(i)]);
        }
    }
    return KROQ_OCL_OK;
}

extern "C" void quantize_v4_wava_states_batch_ocl(
    const float* targets, const float* lut, const int* ds, int T, int L,
    int state_bits, int mode, int num_threads, float* out_q, uint32_t* out_states
) {
    (void)kroq_trellis_quantize_v4_wava_ocl(targets, lut, ds, T, L, state_bits, mode,
                                            num_threads, out_q, out_states);
}

extern "C" void pack_frac_v4p1_states_c(
    const uint32_t* states_in, uint16_t* packed_out, int T, int L,
    const int* ds, int total_words
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (T >= 64)
#endif
    for (int ti = 0; ti < T; ++ti) {
        const uint32_t* st = states_in + static_cast<size_t>(ti) * static_cast<size_t>(L);
        uint16_t* pw = packed_out + static_cast<size_t>(ti) * static_cast<size_t>(total_words);
        memset(pw, 0, static_cast<size_t>(total_words) * sizeof(uint16_t));
        int bit_pos = 0;
        for (int t = 0; t < L; ++t) {
            const int kt = ds[t];
            const uint32_t u = st[t] & ((1u << kt) - 1u);
            for (int b = kt - 1; b >= 0; --b) {
                const uint16_t bit = static_cast<uint16_t>((u >> b) & 1u);
                const int wi = bit_pos >> 4;
                const int bi = 15 - (bit_pos & 15);
                pw[wi] = static_cast<uint16_t>(pw[wi] | static_cast<uint16_t>(bit << bi));
                bit_pos++;
            }
        }
    }
}

extern "C" void unpack_frac_v4p1_states_c(
    const uint16_t* packed_in, uint32_t* states_out, int T, int L,
    int state_bits, const int* ds, int total_words
) {
    const uint32_t state_mask = (1u << state_bits) - 1u;
    const int total_bits = total_words * 16;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (T >= 64)
#endif
    for (int ti = 0; ti < T; ++ti) {
        const uint16_t* pw = packed_in + static_cast<size_t>(ti) * static_cast<size_t>(total_words);
        uint32_t* st = states_out + static_cast<size_t>(ti) * static_cast<size_t>(L);
        uint32_t cur = 0u;
        for (int i = total_bits - state_bits; i < total_bits; ++i) {
            const int wi = i >> 4;
            const int bi = 15 - (i & 15);
            const uint32_t bit = static_cast<uint32_t>((pw[wi] >> bi) & 1u);
            cur = (cur << 1) | bit;
        }
        cur &= state_mask;
        int bit_pos = 0;
        for (int t = 0; t < L; ++t) {
            const int kt = ds[t];
            for (int b = 0; b < kt; ++b) {
                const int wi = bit_pos >> 4;
                const int bi = 15 - (bit_pos & 15);
                const uint32_t bit = static_cast<uint32_t>((pw[wi] >> bi) & 1u);
                cur = ((cur << 1) | bit) & state_mask;
                bit_pos++;
            }
            st[t] = cur;
        }
    }
}

extern "C" int kroq_trellis_build_lut_3600_f32(float* out_lut) {
    if (out_lut == nullptr) return KROQ_OCL_ERR_ARG;
    int8_t i8[65536];
    if (kroq_build_lut_3600_i8(16, i8) != KROQ_OK) return KROQ_OCL_ERR_LUT;
    for (int s = 0; s < 65536; ++s) out_lut[s] = static_cast<float>(i8[s]) * KROQ_SCALE_3600_F32;
    return KROQ_OCL_OK;
}

extern "C" const char* kroq_trellis_version(void) {
    return "kroq_trellis_xe2_ocl/4.1 (bmg_g31+g21 2-pass circular tail-biting + V4.1 kt>=5 packed-key Top-4 n16=[12..96] step_salt k3/k4/k5/k6 K=256/512/1024 0-SPILL 0-ULP)";
}

extern "C" int kroq_trellis_device_count(void) {
    if (!enumerate_devices()) return -1;
    return static_cast<int>(g_rt.dev_ids.size());
}

extern "C" int kroq_trellis_set_device(int device_index) {
    if (!enumerate_devices()) return KROQ_OCL_ERR_DEVICE;
    if (device_index < 0 || device_index >= static_cast<int>(g_rt.dev_ids.size())) {
        set_err("device_index %d out of range (visible GPUs=%zu)", device_index, g_rt.dev_ids.size());
        return KROQ_OCL_ERR_DEVICE;
    }
    if (!init_device_state(device_index)) return KROQ_OCL_ERR_DEVICE;
    g_rt.current = device_index;
    g_rt.explicit_device = true;
    return KROQ_OCL_OK;
}

extern "C" int kroq_trellis_get_device(void) {
    if (g_rt.current < 0) {
        const char* e = getenv("KROQ_OCL_DEVICE_INDEX");
        int dev = (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
        if (dev < 0) dev = 0;
        g_rt.current = dev;
    }
    return g_rt.current;
}

extern "C" const char* kroq_trellis_last_error(void) {
    return g_rt.last_error.c_str();
}
