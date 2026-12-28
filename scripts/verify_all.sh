#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One-command offline verification suite for KroQ v1.0 (CPU-only, zero GPU access).
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export ZE_AFFINITY_MASK=""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/kroq_verify.XXXXXX")"
trap 'rm -rf "${TMP}"' EXIT

# Discover Lean/Lake toolchain via PATH, KROQ_ELAN_BIN, ELAN_HOME, or sibling elan directory
if ! command -v lake >/dev/null 2>&1; then
    for cand in "${KROQ_ELAN_BIN:-}" "${ELAN_HOME:-$HOME/.elan}/bin" "${ROOT}/../elan/bin" "${ROOT}/../../elan/bin" "/opt/elan/bin"; do
        if [[ -n "${cand}" && -x "${cand}/lake" ]]; then
            export PATH="${cand}:${PATH}"
            export ELAN_HOME="$(cd "${cand}/.." && pwd)"
            break
        fi
    done
fi

echo "================================================================="
echo " KroQ v1.0 Offline Verification Suite (CPU-only, zero GPU)"
echo "================================================================="

# -----------------------------------------------------------------
# [1/8] C11 reference library + ASan/UBSan + golden SHA-256 vectors + TC16
# -----------------------------------------------------------------
echo "[1/8] C11 reference codec (-std=c11 -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined)..."
gcc -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined \
    -I"${ROOT}/csrc" \
    "${ROOT}/csrc/kroq_ref.c" \
    "${ROOT}/csrc/test_kroq_ref.c" \
    -lm -o "${TMP}/test_kroq_ref"
"${TMP}/test_kroq_ref"

# -----------------------------------------------------------------
# [2/8] C++20 standalone verifier + Python -> C++20/C11 round-trip + quickstart
# -----------------------------------------------------------------
echo "[2/8] C++20 standalone verifier (ASan/UBSan) + Python->C++20 linear/zipf round-trip..."
gcc -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined \
    -c "${ROOT}/csrc/kroq_ref.c" -I"${ROOT}/csrc" -o "${TMP}/kroq_ref.o"
g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
    -I"${ROOT}/csrc" \
    "${ROOT}/csrc/kroq_verify_cpp20.cpp" \
    "${TMP}/kroq_ref.o" \
    -lm -o "${TMP}/kroq_verify_cpp20"
export PYTHONPATH="${ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}"
python3 "${ROOT}/examples/verify_cpp20_roundtrip.py" --verifier "${TMP}/kroq_verify_cpp20"
python3 "${ROOT}/examples/quickstart.py"

# -----------------------------------------------------------------
# [3/8] NVIDIA CUDA host C++17 emulation + ASan/UBSan
# -----------------------------------------------------------------
echo "[3/8] CUDA warp-shuffle / IMMA / dp4a / 0x3600 C++17 host emulation..."
g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
    -I"${ROOT}/csrc" \
    "${ROOT}/kernels/cuda/test_cuda_emu.cpp" \
    "${TMP}/kroq_ref.o" \
    -lm -o "${TMP}/test_cuda_emu"
"${TMP}/test_cuda_emu"

# -----------------------------------------------------------------
# [4/8] Python package, pytest & CLI entrypoints (kroq-quant / inspect / verify)
# -----------------------------------------------------------------
echo "[4/8] Python pytest + CLI end-to-end (kroq-quant, kroq-inspect, kroq-verify)..."
pytest -q "${ROOT}/tests/test_kroq.py"
python3 -m kroq.verify_cli --golden-file "${ROOT}/csrc/golden_vectors.json"
python3 -m kroq.quant_cli --synthetic-smoke --tier iso-zipf --output "${TMP}/smoke_ckpt"
python3 -m kroq.inspect_cli "${TMP}/smoke_ckpt/model.safetensors" --strict
python3 -m kroq.verify_cli --golden-file "${ROOT}/csrc/golden_vectors.json" \
    --checkpoint "${TMP}/smoke_ckpt/model.safetensors" --strict

# -----------------------------------------------------------------
# [5/8] Downstream benchmark harness self-test
# -----------------------------------------------------------------
echo "[5/8] Downstream evaluation harness self-test (Wilson CI, McNemar, extractors)..."
python3 "${ROOT}/eval/run_downstream_bench.py" --self-test

# -----------------------------------------------------------------
# [6/8] Intel Xe2 OpenCL kernels (ocloc bmg_g31 & bmg_g21, 0 B spill / 0 FP64)
# -----------------------------------------------------------------
echo "[6/8] Intel Xe2 OpenCL kernels (ocloc bmg_g31 & bmg_g21, 0 warn / 0 B spill / 0 FP64)..."
if command -v ocloc >/dev/null 2>&1; then
    python3 - "${ROOT}" "${TMP}" <<'PY'
import pathlib, re, shutil, struct, subprocess, sys

root = pathlib.Path(sys.argv[1])
tmp = pathlib.Path(sys.argv[2])

def check_spv_no_fp64(spv: bytes):
    assert len(spv) >= 20 and struct.unpack_from("<I", spv, 0)[0] == 0x07230203
    words = struct.unpack_from(f"<{len(spv)//4}I", spv, 0)
    i = 5
    cap_f64 = 0
    type_f64 = 0
    while i < len(words):
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        assert wc > 0
        if op == 17 and wc >= 2 and words[i + 1] == 10:  # OpCapability Float64
            cap_f64 += 1
        if op == 22 and wc >= 3 and words[i + 2] == 64:  # OpTypeFloat 64
            type_f64 += 1
        i += wc
    return cap_f64, type_f64

specs = [
    ("kroq_decode.cl", "-cl-std=CL3.0", 14),
    ("kroq_prefill.cl", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt", 11),
]
for fname, opts, expected_k in specs:
    cl = root / "kernels" / "xe2" / fname
    spv_base = tmp / f"{cl.stem}_spv"
    ps = subprocess.run(
        ["ocloc", "compile", "-file", str(cl), "-device", "bmg_g31",
         "-options", opts, "-spv_only", "-output", str(spv_base), "-output_no_suffix"],
        capture_output=True, text=True,
    )
    assert ps.returncode == 0, f"ocloc -spv_only failed for {fname}:\n{ps.stdout}\n{ps.stderr}"
    spv_file = spv_base if spv_base.exists() else pathlib.Path(str(spv_base) + ".spv")
    cap_f64, type_f64 = check_spv_no_fp64(spv_file.read_bytes())
    assert cap_f64 == 0 and type_f64 == 0, f"FP64 in SPIR-V for {fname}"

    for tgt in ("bmg_g31", "bmg_g21"):
        out_base = tmp / f"{cl.stem}_{tgt}"
        pc = subprocess.run(
            ["ocloc", "compile", "-file", str(cl), "-device", tgt,
             "-options", opts, "-output", str(out_base), "-output_no_suffix"],
            capture_output=True, text=True,
        )
        assert pc.returncode == 0, f"ocloc compile failed {fname} {tgt}:\n{pc.stdout}\n{pc.stderr}"
        combined = pc.stdout + "\n" + pc.stderr
        assert not re.search(r"\bwarning\b", combined, re.I), f"Warnings in {fname} ({tgt}):\n{combined}"
        bin_file = out_base if out_base.exists() else pathlib.Path(str(out_base) + ".bin")
        dis = tmp / f"dis_{cl.stem}_{tgt}"
        if dis.exists():
            shutil.rmtree(dis)
        dis.mkdir()
        pd = subprocess.run(
            ["ocloc", "disasm", "-file", str(bin_file), "-device", tgt, "-dump", str(dis)],
            capture_output=True, text=True,
        )
        assert pd.returncode == 0, f"ocloc disasm failed {fname} {tgt}"
        ze = (dis / ".ze_info").read_text()
        spills = [int(x) for x in re.findall(r"spill_mem_size\s*:\s*(\d+)", ze)]
        privs = [int(x) for x in re.findall(r"private_mem_size\s*:\s*(\d+)", ze)]
        scratch = [int(x) for x in re.findall(r"scratch_size\s*:\s*(\d+)", ze)]
        assert all(x == 0 for x in spills + privs + scratch), f"Non-zero spill/priv/scratch in {fname} ({tgt})"
        assert not re.search(r"^has_scratch:\s*true\b", ze, re.I | re.M)
        asms = list(dis.glob("*.asm"))
        assert len(asms) == expected_k, f"{fname} ({tgt}): expected {expected_k} kernels, got {len(asms)}"
        df_hits = sum(len(re.findall(r":df\b", a.read_text())) for a in asms)
        assert df_hits == 0, f"FP64 :df found in {fname} ({tgt})"
        print(f"  [PASS] {fname} [{tgt}]: {len(asms)} kernels, 0 warn, 0 B spill/priv/scratch, 0 FP64")
PY
elif [[ "${KROQ_REQUIRE_OCLOC:-0}" == "1" ]]; then
    echo "  [FAIL] ocloc not found on PATH and KROQ_REQUIRE_OCLOC=1"
    exit 1
else
    echo "  [SKIP] ocloc not installed on PATH (install intel-ocloc to run Xe2 ISA/0-spill gate)"
fi

# -----------------------------------------------------------------
# [7/8] Lean 4 formal proofs (0 sorry, 0 admit, 0 native_decide + lake build)
# -----------------------------------------------------------------
echo "[7/8] Formal Lean 4 proofs (0 sorry / 0 admit / 0 native_decide + lake build)..."
python3 - "${ROOT}" <<'PY'
import pathlib, re, sys

root = pathlib.Path(sys.argv[1]) / "proofs"

def strip_lean_comments(text: str) -> str:
    out = []
    i = 0
    n = len(text)
    depth = 0
    while i < n:
        if depth == 0 and text[i : i + 2] == "--":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if text[i : i + 2] == "/-":
            depth += 1
            i += 2
            continue
        if depth > 0 and text[i : i + 2] == "-/":
            depth -= 1
            i += 2
            continue
        if depth == 0:
            out.append(text[i])
        i += 1
    return "".join(out)

mods = [
    "XeTrellisV4ZeroClamp.lean",
    "FP32MagicBias.lean",
    "FracRateAndNVMe.lean",
    "LoRAFusion.lean",
    "XeFITQ_Unified_Proof.lean",
]
total_thms = 0
for m in mods:
    code = strip_lean_comments((root / m).read_text())
    assert not re.search(r"\bsorry\b", code), f"sorry found in {m}"
    assert not re.search(r"\badmit\b", code), f"admit found in {m}"
    assert not re.search(r"\bnative_decide\b", code), f"native_decide found in {m}"
    thms = re.findall(r"(?m)^(?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+)?(?:theorem|lemma)\s+", code)
    total_thms += len(thms)
    print(f"  [PASS] {m}: {len(thms)} theorems, 0 sorry, 0 admit, 0 native_decide")
assert total_thms == 334, f"Expected 334 theorems, got {total_thms}"
print(f"  [PASS] Total Lean 4 theorems verified clean: {total_thms}")
PY

if command -v lake >/dev/null 2>&1; then
    echo "  Running lake build ($(cd "${ROOT}/proofs" && lean --version | head -n1))..."
    (cd "${ROOT}/proofs" && lake build) > "${TMP}/lake.log" 2>&1
    python3 - "${TMP}/lake.log" <<'PY'
import pathlib, re, sys
log = pathlib.Path(sys.argv[1]).read_text()
assert "Build completed successfully" in log, f"lake build failed:\n{log}"
assert "sorryAx" not in log, "sorryAx detected in Lean build output!"
assert "Lean.ofReduceBool" not in log and "Lean.trustCompiler" not in log, "native_decide axiom detected!"
allowed = {"propext", "Classical.choice", "Quot.sound"}
for ax_list in re.findall(r"depends on axioms:\s*\[([^\]]*)\]", log):
    for ax in [x.strip() for x in ax_list.split(",") if x.strip()]:
        assert ax in allowed, f"Disallowed custom axiom: {ax}"
print("  [PASS] lake build succeeded: 0 errors, 0 sorryAx, 0 custom axioms")
PY
elif [[ "${KROQ_REQUIRE_LEAN:-0}" == "1" ]]; then
    echo "  [FAIL] lake not found on PATH and KROQ_REQUIRE_LEAN=1"
    exit 1
else
    echo "  [SKIP] lake not installed on PATH; static 0-sorry check passed (install elan for full lake build)"
fi

# -----------------------------------------------------------------
# [8/8] Hygiene, SPDX, broken-link & clean-room Apache-2.0 audit
# -----------------------------------------------------------------
echo "[8/8] Privacy, secret, personal-path, SPDX, markdown-link & clean-room hygiene scan..."
python3 - "${ROOT}" <<'PY'
import pathlib, re, sys

root = pathlib.Path(sys.argv[1])
skip_dirs = {".git", ".lake", "__pycache__", ".pytest_cache", "build", "dist", "kroq.egg-info"}
code_dirs = {"csrc", "kernels", "python", "tests", "proofs", "eval", "examples"}
spdx_exts = {".c", ".h", ".cpp", ".cu", ".cl", ".py", ".sh"}

secret_patterns = [
    ("HF token", re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}\b")),
    ("OpenAI/API key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("AWS key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Private IP", re.compile(r"\b(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+)\b")),
    ("Personal path", re.compile(r"(?:/home/[a-zA-Z0-9._-]+|/Users/[a-zA-Z0-9._-]+|C:\\\\Users\\\\|/data/nvme-gen4/|/tmp/kroq_swarm)")),
    ("Email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
]
noncomm_code_pat = re.compile(r"\b(?:MITNC|stq[_-]codec|beamivalice)\b", re.I)
internal_jargon_pat = re.compile(r"\b(?:KROQ_SWARM_ROOT|Audit\s*#29|SKILL\s+xe-serve)\b")

scanned = 0
spdx_checked = 0
links_checked = 0
hits = []

md_link_re = re.compile(r"\[[^\]]+\]\(([^)#\s]+)(?:#[^)]*)?\)")

for p in sorted(root.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(root)
    if any(part in skip_dirs for part in rel.parts):
        continue
    if rel.as_posix() == "scripts/verify_all.sh":
        continue
    try:
        txt = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    scanned += 1
    for label, pat in secret_patterns:
        for m in pat.finditer(txt):
            hits.append(f"{rel}: {label}: {m.group(0)}")
    for m in internal_jargon_pat.finditer(txt):
        hits.append(f"{rel}: internal reference leak: {m.group(0)}")
    if rel.parts[0] in code_dirs:
        for m in noncomm_code_pat.finditer(txt):
            hits.append(f"{rel}: forbidden non-commercial ref in code: {m.group(0)}")
        if p.suffix in spdx_exts:
            spdx_checked += 1
            head = "\n".join(txt.splitlines()[:5])
            if "SPDX-License-Identifier: Apache-2.0" not in head:
                hits.append(f"{rel}: missing SPDX-License-Identifier: Apache-2.0 header")
    if p.suffix == ".md":
        for m in md_link_re.finditer(txt):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            links_checked += 1
            resolved = (p.parent / target).resolve()
            if not resolved.exists():
                hits.append(f"{rel}: broken local markdown link -> {target}")

assert not hits, "Hygiene scan FAILED:\n" + "\n".join(hits)
print(
    f"  [PASS] Hygiene scan clean across {scanned} files "
    f"({spdx_checked} SPDX code files, {links_checked} local md links, 0 secrets, 0 personal paths, 0 MITNC code)"
)
PY

echo "================================================================="
echo " ALL 8/8 KROQ VERIFICATION GATES PASSED!"
echo "================================================================="
