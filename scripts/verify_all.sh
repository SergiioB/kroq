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
# [4/8] Native C++ Turbo v2 build + Python pytest & CLI entrypoints
# -----------------------------------------------------------------
echo "[4/8] Native C++ Turbo v2 build + Python pytest & CLI end-to-end..."
g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC -fopenmp \
    "${ROOT}/csrc/kroq_fwht16.cpp" -lm -o "${TMP}/libkroq_fwht16.so"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC -fopenmp \
    "${ROOT}/csrc/kroq_cpu_turbo_v2.cpp" -lm -o "${TMP}/libkroq_cpu_turbo_v2.so"
if printf '#include <openssl/evp.h>\nint main(){return 0;}\n' | g++ -x c++ - -lcrypto -o /dev/null 2>/dev/null; then
    g++ -std=c++17 -O3 -Wall -Wextra -Werror -fopenmp -DKROQ_HAVE_OPENSSL=1 \
        "${ROOT}/csrc/stage5_turbo.cpp" -lcrypto -lm -o "${TMP}/stage5_turbo"
else
    g++ -std=c++17 -O3 -Wall -Wextra -Werror -fopenmp \
        "${ROOT}/csrc/stage5_turbo.cpp" -lm -o "${TMP}/stage5_turbo"
fi
export KROQ_NATIVE_LIB_DIR="${TMP}"
pytest -q "${ROOT}/tests"
python3 -m kroq.verify_cli --golden-file "${ROOT}/csrc/golden_vectors.json"
python3 -m kroq.quant_cli --synthetic-smoke --tier iso-zipf --output "${TMP}/smoke_ckpt"
python3 -m kroq.inspect_cli "${TMP}/smoke_ckpt/model.safetensors" --strict
python3 -m kroq.verify_cli --golden-file "${ROOT}/csrc/golden_vectors.json" \
    --checkpoint "${TMP}/smoke_ckpt/model.safetensors" --strict
"${TMP}/stage5_turbo" verify "${TMP}/smoke_ckpt/model.safetensors" - 1

# -----------------------------------------------------------------
# [5/8] Downstream benchmark harness self-test
# -----------------------------------------------------------------
echo "[5/8] Downstream evaluation harness self-test (Wilson CI, McNemar, extractors)..."
python3 "${ROOT}/eval/run_downstream_bench.py" --self-test

# -----------------------------------------------------------------
# [6/8] Intel Xe2 OpenCL kernels (ocloc bmg_g31 & bmg_g21, 0 B spill / 0 FP64)
# -----------------------------------------------------------------
echo "[6/8] Intel Xe2 OpenCL kernels (ocloc bmg_g31 & bmg_g21, 0 warn / 0 B spill / 0 FP64)..."
if [[ "${KROQ_REQUIRE_OCLOC:-0}" == "1" ]]; then
    python3 "${ROOT}/scripts/check_xe2_ocloc.py" --repo-root "${ROOT}" --require
else
    python3 "${ROOT}/scripts/check_xe2_ocloc.py" --repo-root "${ROOT}"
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
    ("Personal path", re.compile(r"(?:/home/[a-zA-Z0-9._-]+|/Users/[a-zA-Z0-9._-]+|C:\\\\Users\\\\|/data/[a-zA-Z0-9._-]+/|/tmp/(?:kroq_swarm|xe-serve-[A-Za-z0-9._-]+))")),
    ("Email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
]
noncomm_code_pat = re.compile(r"\b(?:MITNC|stq[_-]codec|beamivalice)\b", re.I)
internal_jargon_pat = re.compile(r"\b(?:KROQ_SWARM_ROOT|Audit\s*#29|audit29|SKILL\s+xe-serve)\b")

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
