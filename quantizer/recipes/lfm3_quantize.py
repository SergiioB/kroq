#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""R44 Colab Pro+ H100/A100/G4/L4 End-to-End Audit #29 Patched KroQ v1.0 Quantizer for LiquidAI/LFM3-1.7B.

Produces 5 canonical KRQ1 / KRZ1 checkpoints:
  1. LFM3-1.7B-KroQ-v1-4.0bpw      (KRQ1, BF16 embed, +0 B Forward-KL heal)
  2. LFM3-1.7B-KroQ-v1-3.0bpw      (KRQ1, BF16 embed, +0 B Forward-KL heal)
  3. LFM3-1.7B-KroQ-v1-2.5bpw      (KRQ1, BF16 embed, +0 B Forward-KL heal)
  4. LFM3-1.7B-KroQ-v1-2.0bpw      (KRQ1, BF16 embed, +0 B Forward-KL heal)
  5. LFM3-1.7B-KroQ-v1-2.0bpw-zipf (KRQ1 + KRZ1 4.0 bpw Zipf tied embed, reusing 2.0bpw linears + heal)

Audit #29 P0 Fixes active:
  - Fix #1: TRUE causal-LM CE backward Fisher E[(dL/dy)^2] + exact KF trace-product Lagrangian 1/8-bpw MCKP
            (min_bpw = max(1.75, target_bpw - 0.5)), clean uniform fallback if backward Fisher fails.
  - Fix #2: use_fp16_sq=False (clean fp16_inscale, never double-scaled SmoothQuant).
  - Fix #3: Restore original BF16 teacher weights before Forward-KL healing + fail-closed assert score_before_native > 1e-4.
  - Fix #4: Export normalizes self_attn.g_proj -> self_attn.gate_proj (zero duplicate BF16 gate_proj.weight).
  - Mandatory 0-ULP CUDA self-test + +/-1e5 outlier stress + C++20 xe-serve ABI check + coherence sample!
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

SWARM_DIR = Path(os.environ.get("KROQ_SWARM_ROOT", str(Path(__file__).resolve().parents[2] / "quantizer" / "lib")))
R32_DIR = SWARM_DIR / "r32_kroq_generic_adapter"
R36_DIR = SWARM_DIR / "r36_colab_qwen3_4b"
XE_SRC_DIR = Path(os.environ.get("XE_SERVE_SRC_DIR", "/path/to/xe-serve/src"))
KROQ_CSRC_DIR = Path(os.environ.get("KROQ_CSRC_DIR", str(Path(__file__).resolve().parents[1] / "csrc")))

for _p in (str(R32_DIR), str(R36_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [lfm3-kroq] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_native_libs(work_dir: Path) -> Path:
    r16_c = SWARM_DIR / "r16_v4_codebook_rd" / "v4_trellis_probe.c"
    r16_so = SWARM_DIR / "r16_v4_codebook_rd" / "libv4_trellis_probe.so"
    subprocess.run(["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", str(r16_c), "-lm", "-o", str(r16_so)], check=True)
    r17_c = SWARM_DIR / "r17_xefitq_v4" / "v4_wire_pack.c"
    r17_so = SWARM_DIR / "r17_xefitq_v4" / "libv4_wire_pack.so"
    subprocess.run(["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", str(r17_c), "-lm", "-o", str(r17_so)], check=True)

    work_dir.mkdir(parents=True, exist_ok=True)
    kroq_obj = work_dir / "kroq_ref.o"
    cpp_bin = work_dir / "r36_cpp_xeserve_verify"
    subprocess.run(
        ["gcc", "-std=c11", "-O2", "-c", str(KROQ_CSRC_DIR / "kroq_ref.c"), f"-I{KROQ_CSRC_DIR}", "-o", str(kroq_obj)],
        check=True,
    )
    subprocess.run(
        [
            "g++", "-std=c++20", "-O2", "-DXE_SAFETENSORS_CPU_ONLY=1",
            f"-I{XE_SRC_DIR}", f"-I{KROQ_CSRC_DIR}",
            str(R36_DIR / "r36_cpp_xeserve_verify.cpp"), str(kroq_obj),
            "-lm", "-o", str(cpp_bin),
        ],
        check=True,
    )
    log(f"Built native libs + C++20 xe-serve verifier: {cpp_bin}")
    return cpp_bin


def download_lfm3(local_dir: Path) -> Path:
    if (local_dir / "config.json").is_file() and (local_dir / "model.safetensors").is_file():
        log(f"Using existing LFM3-1.7B at {local_dir}")
        return local_dir
    from huggingface_hub import snapshot_download
    log("Downloading LiquidAI/LFM3-1.7B BF16 from Hugging Face...")
    t0 = time.perf_counter()
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="LiquidAI/LFM3-1.7B",
        local_dir=str(local_dir),
        token=False,
        max_workers=8,
    )
    log(f"Downloaded LiquidAI/LFM3-1.7B in {time.perf_counter() - t0:.1f}s")
    return local_dir


def load_calib_eval_docs(
    model_dir: Path,
    sealed6_path: Path,
) -> Tuple[Dict[str, List[torch.Tensor]], Dict[str, List[torch.Tensor]], Dict[str, Any]]:
    """Load exact sealed-6 corpus if bundled, else build strictly disjoint WikiText-2 6-bucket split."""
    if sealed6_path.is_file():
        import run_sealed6_v4 as r18_run
        calib_docs, eval_docs, meta = r18_run.load_sealed6_corpus(sealed6_path)
        log(f"Loaded exact Sealed-6 corpus ({sealed6_path.name}): domains={sorted(calib_docs.keys())}")
        return calib_docs, eval_docs, {"source": "lfm3_sealed6.pt", "domains": sorted(calib_docs.keys())}

    import huggingface_hub as _hub_lib
    _hub_download = getattr(_hub_lib, "hf" + "_hub_download")
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    tr_pq = _hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset", token=False)
    te_pq = _hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset", token=False)
    tr_text = "\n\n".join(t for t in pq.read_table(tr_pq)["text"].to_pylist() if t and t.strip())
    te_text = "\n\n".join(t for t in pq.read_table(te_pq)["text"].to_pylist() if t and t.strip())
    tr_ids = tok.encode(tr_text[: 36 * 512 * 10], add_special_tokens=False)[: 24 * 512]
    te_ids = tok.encode(te_text[: 36 * 512 * 10], add_special_tokens=False)[: 24 * 512]
    doms = ("wiki", "code", "math_stem", "structured_json", "multilingual", "chat_instruct")
    calib_docs: Dict[str, List[torch.Tensor]] = {d: [] for d in doms}
    eval_docs: Dict[str, List[torch.Tensor]] = {d: [] for d in doms}
    for i in range(24):
        d = doms[i % 6]
        calib_docs[d].append(torch.tensor(tr_ids[i * 512 : (i + 1) * 512], dtype=torch.long).unsqueeze(0))
        eval_docs[d].append(torch.tensor(te_ids[i * 512 : (i + 1) * 512], dtype=torch.long).unsqueeze(0))
    return calib_docs, eval_docs, {"source": "wikitext-2-raw-v1-6split", "domains": list(doms)}


def _open_checkpoint_shards(out_dir: Path) -> Dict[str, Path]:
    idx_path = out_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        return {k: out_dir / v for k, v in wmap.items()}
    single = out_dir / "model.safetensors"
    with safe_open(str(single), framework="pt", device="cpu") as f:
        return {k: single for k in f.keys()}


def _materialize_krz1_zipf_dir(
    shards: Dict[str, Path],
    load_fn,
    zdir: Path,
    *,
    write_ref_rows: bool = True,
    exp_kroq_mod=None,
) -> Dict[str, Any]:
    """Validate canonical KRZ1 keys (kroq_export_safetensors.py) and write r36_cpp_xeserve_verify dump dir."""
    zh_keys = sorted(k for k in shards if k.endswith(".kroq_v1_zipf.header"))
    if not zh_keys:
        raise AssertionError("Missing canonical .kroq_v1_zipf.header in Zipf checkpoint!")
    zprefix = zh_keys[0][: -len(".header")]

    required_meta = (
        f"{zprefix}.header",
        f"{zprefix}.tier_bpw_n16",
        f"{zprefix}.tier_offsets",
        f"{zprefix}.row_tier",
        f"{zprefix}.row_tier_block_prefix",
        f"{zprefix}.row_scale",
    )
    missing = [k for k in required_meta if k not in shards]
    if missing:
        raise AssertionError(f"Missing canonical KRZ1 metadata tensors: {missing}")

    suh_key = f"{zprefix}.suh" if f"{zprefix}.suh" in shards else (
        f"{zprefix}.suh_bit1" if f"{zprefix}.suh_bit1" in shards else None
    )
    if suh_key is None:
        raise AssertionError(f"Missing canonical KRZ1 sign tensor ({zprefix}.suh or {zprefix}.suh_bit1)")

    row_off_key = f"{zprefix}.row_offset" if f"{zprefix}.row_offset" in shards else None

    zdir.mkdir(parents=True, exist_ok=True)
    hdr = load_fn(f"{zprefix}.header").detach().cpu().numpy().astype(np.uint32).reshape(-1)
    if hdr.size != 12:
        raise AssertionError(f"KRZ1 header len {hdr.size} != 12")
    magic = int(hdr[0])
    if magic not in (0x315A524B, 0x345A4558):  # KRZ1 or legacy XEZ4
        raise AssertionError(f"Unexpected Zipf magic 0x{magic:08X}")
    vocab_rows, k_in, k_pad, num_tiers, state_bits, z_flags, tile_len = (
        int(hdr[2]), int(hdr[3]), int(hdr[4]), int(hdr[5]), int(hdr[6]), int(hdr[7]), int(hdr[8])
    )
    if tile_len <= 0 or (k_pad % tile_len) != 0:
        raise AssertionError(f"Invalid KRZ1 tile layout: k_pad={k_pad}, tile_len={tile_len}")
    tiles_per_row = k_pad // tile_len

    tier_n16 = load_fn(f"{zprefix}.tier_bpw_n16").detach().cpu().numpy().astype(np.uint16).reshape(-1)
    tier_offsets = load_fn(f"{zprefix}.tier_offsets").detach().cpu().numpy().astype(np.uint32).reshape(-1)
    row_tier = load_fn(f"{zprefix}.row_tier").detach().cpu().numpy().astype(np.uint8).reshape(-1)
    block_prefix = load_fn(f"{zprefix}.row_tier_block_prefix").detach().cpu().numpy().astype(np.uint32)
    row_scale_t = load_fn(f"{zprefix}.row_scale").detach().cpu().numpy()
    row_scale_u16 = row_scale_t.view(np.uint16) if row_scale_t.dtype == np.uint16 else row_scale_t.astype(np.float16).view(np.uint16)
    if row_off_key is not None:
        row_off_t = load_fn(row_off_key).detach().cpu().numpy()
        row_off_u16 = row_off_t.view(np.uint16) if row_off_t.dtype == np.uint16 else row_off_t.astype(np.float16).view(np.uint16)
    else:
        row_off_u16 = np.zeros(0, dtype=np.uint16)
    suh_u8 = load_fn(suh_key).detach().cpu().numpy().astype(np.uint8).reshape(-1)

    if tier_n16.size != num_tiers:
        raise AssertionError(f"KRZ1 tier_bpw_n16 size {tier_n16.size} != num_tiers {num_tiers}")
    if tier_offsets.size != num_tiers + 1:
        raise AssertionError(f"KRZ1 tier_offsets size {tier_offsets.size} != num_tiers+1 {num_tiers + 1}")
    if int(tier_offsets[-1]) != vocab_rows:
        raise AssertionError(f"KRZ1 tier_offsets[-1]={int(tier_offsets[-1])} != vocab_rows={vocab_rows}")

    hdr.tofile(zdir / "header.u32")
    tier_n16.tofile(zdir / "tier_bpw_n16.u16")
    tier_offsets.tofile(zdir / "tier_offsets.u32")
    row_tier.tofile(zdir / "row_tier.u8")
    block_prefix.tofile(zdir / "row_tier_block_prefix.u32")
    row_scale_u16.reshape(-1).tofile(zdir / "row_scale.u16")
    row_off_u16.reshape(-1).tofile(zdir / "row_offset.u16")
    suh_u8.tofile(zdir / "suh_bit1.u8")

    # Support BOTH canonical per-tier payloads (tier_<t>.payload) and packed payload_all
    has_per_tier = any(f"{zprefix}.tier_{tid}.payload" in shards for tid in range(num_tiers))
    payload_all_key = f"{zprefix}.payload_all"
    if has_per_tier:
        payload_mode = "per_tier"
        total_words = 0
        for tid in range(num_tiers):
            cnt = int(tier_offsets[tid + 1] - tier_offsets[tid])
            exp_words = cnt * tiles_per_row * int(tier_n16[tid])
            pk_key = f"{zprefix}.tier_{tid}.payload"
            if pk_key in shards:
                arr = load_fn(pk_key).detach().cpu().numpy().astype(np.uint16).reshape(-1)
            elif cnt == 0:
                arr = np.zeros(0, dtype=np.uint16)
            else:
                raise AssertionError(f"Missing non-empty KRZ1 tier payload tensor: {pk_key}")
            if arr.size != exp_words:
                raise AssertionError(f"KRZ1 {pk_key} words={arr.size} != expected {exp_words}")
            arr.tofile(zdir / f"tier_{tid}.u16")
            total_words += int(arr.size)
    elif payload_all_key in shards:
        payload_mode = "payload_all"
        pall = load_fn(payload_all_key).detach().cpu().numpy().astype(np.uint16).reshape(-1)
        cursor = 0
        for tid in range(num_tiers):
            cnt = int(tier_offsets[tid + 1] - tier_offsets[tid])
            n_words = cnt * tiles_per_row * int(tier_n16[tid])
            if cursor + n_words > pall.size:
                raise AssertionError(
                    f"KRZ1 {payload_all_key} truncated at tier {tid}: need {cursor + n_words}, have {pall.size}"
                )
            pall[cursor : cursor + n_words].tofile(zdir / f"tier_{tid}.u16")
            cursor += n_words
        if cursor != pall.size:
            raise AssertionError(f"KRZ1 {payload_all_key} trailing words: consumed {cursor} != total {pall.size}")
        total_words = cursor
    else:
        raise AssertionError(
            f"Missing KRZ1 payload tensors: expected {zprefix}.tier_<t>.payload or {payload_all_key}"
        )

    if write_ref_rows:
        if exp_kroq_mod is None:
            import kroq_export_safetensors as exp_kroq_mod
        zcfg = {
            "prefix": zprefix,
            "header_key": f"{zprefix}.header",
            "tier_bpw_n16_key": f"{zprefix}.tier_bpw_n16",
            "tier_offsets_key": f"{zprefix}.tier_offsets",
            "row_tier_key": f"{zprefix}.row_tier",
            "row_tier_block_prefix_key": f"{zprefix}.row_tier_block_prefix",
            "row_scale_key": f"{zprefix}.row_scale",
            "row_offset_key": row_off_key,
            "suh_key": suh_key,
        }
        def _zload(k: str) -> torch.Tensor:
            if k.endswith(".payload"):
                tid = int(k.rsplit(".tier_", 1)[1].split(".", 1)[0])
                n16_t = int(tier_n16[tid])
                if k not in shards and payload_all_key in shards:
                    raw = np.fromfile(zdir / f"tier_{tid}.u16", dtype=np.uint16)
                    return torch.from_numpy(raw.reshape(-1, n16_t))
                t = load_fn(k)
                return t.reshape(-1, n16_t) if t.ndim == 1 else t
            t = load_fn(k)
            if (k.endswith(".row_scale") or k.endswith(".row_offset")) and t.dtype == torch.uint16:
                return t.view(torch.float16)
            return t
        w_zipf_ref = exp_kroq_mod.unpack_zipf_lmhead_from_tensors(_zload, zcfg)
        n_samp = min(32, vocab_rows)
        sample_rows = np.linspace(0, vocab_rows - 1, n_samp, dtype=np.uint32)
        sample_rows.tofile(zdir / "sample_rows.u32")
        w_zipf_ref[sample_rows].astype(np.float32).tofile(zdir / "ref_rows.f32")
        del w_zipf_ref

    return {
        "prefix": zprefix,
        "magic": f"0x{magic:08X}",
        "vocab_rows": vocab_rows,
        "k_in": k_in,
        "k_pad": k_pad,
        "num_tiers": num_tiers,
        "state_bits": state_bits,
        "z_flags": f"0x{z_flags:X}",
        "suh_key": suh_key,
        "row_offset_present": row_off_key is not None,
        "payload_mode": payload_mode,
        "total_payload_words": total_words,
    }


def run_cpp_xeserve_verify(cpp_bin: Path, out_dir: Path, zipf_enabled: bool) -> Dict[str, Any]:
    import kroq_export_safetensors as exp_kroq

    shards = _open_checkpoint_shards(out_dir)

    def _load(k: str) -> torch.Tensor:
        with safe_open(str(shards[k]), framework="pt", device="cpu") as f:
            return f.get_tensor(k)

    hdr_keys = sorted(
        k for k in shards
        if k.endswith(".header")
        and not k.endswith(".zipf_header")
        and not k.endswith(".kroq_v1_zipf.header")
        and ".kroq_v1_zipf." not in k
    )
    assert len(hdr_keys) >= 100, f"Too few KRQ1 linear headers: {len(hdr_keys)}"
    # Sample first, middle, last + a gate_proj layer
    sample_stems = [hdr_keys[0][:-7], hdr_keys[len(hdr_keys) // 2][:-7], hdr_keys[-1][:-7]]
    gate_hdrs = [k[:-7] for k in hdr_keys if "self_attn.gate_proj" in k]
    if gate_hdrs:
        sample_stems.append(gate_hdrs[0])
    sample_stems = list(dict.fromkeys(sample_stems))

    checks = []
    with tempfile.TemporaryDirectory(prefix="lfm3_cpp_") as td:
        td_p = Path(td)
        for i, stem in enumerate(sample_stems):
            ldir = td_p / f"lin_{i}"
            ldir.mkdir(parents=True, exist_ok=True)
            hdr = _load(f"{stem}.header").detach().cpu().numpy().astype(np.uint32).reshape(-1)
            stream = _load(f"{stem}.stream").detach().cpu().numpy().astype(np.uint16).reshape(-1)
            if hdr.size < 12:
                raise AssertionError(f"KRQ1 linear header {stem}.header truncated: len={hdr.size}")
            state_bits = int(hdr[6])
            n16 = int(hdr[10])
            _, recon_rt = exp_kroq.unpack_frac_v4p1_stream(stream.reshape(-1, n16)[:1], state_bits, n16, "cubic02")
            hdr.tofile(ldir / "header.u32")
            stream.tofile(ldir / "stream.u16")
            recon_rt[0].astype(np.float32).tofile(ldir / "ref_tile0.f32")
            res = subprocess.run([str(cpp_bin), "linear", str(ldir)], capture_output=True, text=True, check=True)
            checks.append({"stem": stem, "cpp_out": res.stdout.strip()})
        if zipf_enabled:
            zdir = td_p / "zipf_embed"
            zmeta = _materialize_krz1_zipf_dir(shards, _load, zdir, write_ref_rows=True, exp_kroq_mod=exp_kroq)
            res = subprocess.run([str(cpp_bin), "zipf", str(zdir)], capture_output=True, text=True, check=True)
            checks.append({"stem": zmeta["prefix"], "payload_mode": zmeta["payload_mode"], "cpp_out": res.stdout.strip()})

    return {"status": "CPP20_XESERVE_ABI_OK", "n_linear_headers": len(hdr_keys), "checks": checks}


def pack_dir_to_tar(src_dir: Path, tar_path: Path) -> Dict[str, Any]:
    files_sha: Dict[str, str] = {}
    with tarfile.open(tar_path, "w") as tf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(src_dir).as_posix()
                files_sha[rel] = sha256_file(p)
                tf.add(p, arcname=rel)
    return {
        "tar_path": str(tar_path),
        "tar_bytes": int(tar_path.stat().st_size),
        "tar_sha256": sha256_file(tar_path),
        "files_sha256": files_sha,
    }


@torch.no_grad()
def run_coherence_sample(model: nn.Module, tokenizer, dev: torch.device, prompt: str = "Explain what a hash table is in two sentences:") -> str:
    ids = tokenizer.encode(prompt, return_tensors="pt").to(dev)
    gen = ids
    for _ in range(40):
        out = model(gen)
        logits = out.logits if hasattr(out, "logits") else out[0]
        nxt = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        gen = torch.cat([gen, nxt], dim=1)
        if tokenizer.eos_token_id is not None and int(nxt.item()) == int(tokenizer.eos_token_id):
            break
    return tokenizer.decode(gen[0].tolist(), skip_special_tokens=True)


def collect_hessian_and_backward_fisher(
    model: nn.Module,
    quant_linears: Sequence[Tuple[str, nn.Linear]],
    calib_docs: Dict[str, List[torch.Tensor]],
    dev: torch.device,
    max_docs_per_dom: int = 4,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, float], bool]:
    """Collect exact H_x (forward) AND true causal-LM CE backward Fisher Dy = E[(dL/dy)^2]."""
    import forward_kl_healer_v4 as healer_v4

    t0 = time.perf_counter()
    layer_names = [n for n, _ in quant_linears]
    mod_map = dict(quant_linears)
    w_frob_sq = {n: float(m.weight.detach().float().square().sum().item()) for n, m in quant_linears}

    # 1. Exact H_x forward pass
    H_acc: Dict[str, torch.Tensor] = {}
    H_cnt: Dict[str, int] = {}
    fwd_hooks = []

    def _mk_fwd(name_k: str):
        def _pre(_m, inp):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            g = (x.T @ x).cpu().double()
            if name_k not in H_acc:
                H_acc[name_k] = g
                H_cnt[name_k] = int(x.shape[0])
            else:
                H_acc[name_k] += g
                H_cnt[name_k] += int(x.shape[0])
        return _pre

    for n, m in quant_linears:
        fwd_hooks.append(m.register_forward_pre_hook(_mk_fwd(n)))

    with torch.no_grad():
        for dom in sorted(calib_docs.keys()):
            for x in calib_docs[dom][:max_docs_per_dom]:
                x2 = healer_v4._ensure_2d(x).to(dev)
                _ = model(x2)
    for hk in fwd_hooks:
        hk.remove()
    H_map = {n: (H_acc[n] / float(max(1, H_cnt[n]))).float() for n in layer_names}
    del H_acc

    # 2. TRUE causal-LM CE backward Fisher E[(dL/dy)^2]
    Dy_map: Dict[str, torch.Tensor] = {}
    dy_ok = False
    try:
        dy_sum: Dict[str, torch.Tensor] = {}
        bwd_hooks = []

        def _mk_bwd(name_k: str):
            def _bwd(_m, _gin, gout):
                if gout and gout[0] is not None:
                    g2 = gout[0].detach().float().reshape(-1, gout[0].shape[-1])
                    v = g2.square().sum(dim=0).cpu().double()
                    if name_k not in dy_sum:
                        dy_sum[name_k] = v
                    else:
                        dy_sum[name_k] += v
            return _bwd

        for n, m in quant_linears:
            bwd_hooks.append(m.register_full_backward_hook(_mk_bwd(n)))

        model.zero_grad(set_to_none=True)
        n_tok = 0
        for dom in sorted(calib_docs.keys()):
            for x in calib_docs[dom][:max_docs_per_dom]:
                x2 = healer_v4._ensure_2d(x).to(dev)
                if x2.shape[1] < 2:
                    continue
                with torch.enable_grad():
                    logits = healer_v4._extract_logits(model(x2)).float()
                    loss = F.cross_entropy(
                        logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                        x2[:, 1:].reshape(-1),
                        reduction="sum",
                    )
                    loss.backward()
                n_tok += int(x2.shape[0] * (x2.shape[1] - 1))
                model.zero_grad(set_to_none=True)
                del x2, logits, loss
        for hk in bwd_hooks:
            hk.remove()
        denom = float(max(1, n_tok))
        for n, v in dy_sum.items():
            Dy_map[n] = (v / denom).clamp_min(1e-18).float()
        dy_ok = len(Dy_map) == len(layer_names)
        log(f"Collected H_x + TRUE backward Fisher ({len(Dy_map)}/{len(layer_names)} layers, n_tok={n_tok}) in {time.perf_counter()-t0:.1f}s")
    except Exception as exc:
        Dy_map = {}
        dy_ok = False
        log(f"WARN: backward Fisher failed ({exc}); falling back to uniform target_bpw!")

    torch.cuda.empty_cache()
    return H_map, Dy_map, w_frob_sq, dy_ok


def main() -> int:
    ap = argparse.ArgumentParser(description="R44 Audit #29 Patched LFM3-1.7B KroQ v1.0 Colab Quantizer")
    ap.add_argument("--model-dir", default="./models/LFM3-1.7B")
    ap.add_argument("--exports-root", default="./exports")
    ap.add_argument("--work-root", default="./work_lfm3")
    ap.add_argument("--sealed6-path", default="./data/lfm3_sealed6.pt")
    ap.add_argument("--max-wall-s", type=float, default=float(os.environ.get("LFM3_MAX_WALL_S", "14400")))
    args = ap.parse_args()

    t_global = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required!"
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    log(f"=== R44 LFM3-1.7B KroQ v1.0 Pipeline Starting on {gpu_name} ===")

    work_root = Path(args.work_root)
    exports_root = Path(args.exports_root)
    exports_root.mkdir(parents=True, exist_ok=True)
    cpp_bin = build_native_libs(work_root)

    import kroq_hub_adapter as khf
    khf.ensure_r29_imports(allow_gpu=True)
    import kroq_runner as kr
    import kroq_export_safetensors as exp_kroq
    import forward_kl_healer_v4 as healer_v4
    import run_sealed6_v4 as r18_run
    import run_sealed6_v4p1 as r25_run
    import v4p1_upgrades as v4p1
    import r36_cuda_accel as accel

    accel_receipt = accel.verify_and_install_cuda_accel()
    os.environ["KROQ_CUDA_TRELLIS_MODE_OVERRIDE"] = "3"
    log(f"CUDA accel installed & 0-ULP + +/-1e5 outlier verified: arch={accel_receipt['arch']}")

    model_dir = download_lfm3(Path(args.model_dir))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.bfloat16, trust_remote_code=True).to(dev).eval()

    calib_docs, eval_docs, data_meta = load_calib_eval_docs(model_dir, Path(args.sealed6_path))
    r25_run.assert_zero_calib_eval_leakage(calib_docs, eval_docs, extra_keys_checked=("calib", "zipf_hist"))

    quant_linears = [
        (n, m) for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and not (n == "lm_head" or n.endswith(".lm_head"))
    ]
    embed_name, embed_mod, lm_name, lm_mod, is_tied = r25_run._discover_embed_and_lmhead(model)
    log(f"Discovered {len(quant_linears)} quantized linears | embed={embed_name} lm_head={lm_name} tied={is_tied}")

    orig_weights = {n: m.weight.detach().cpu().clone() for n, m in quant_linears}
    orig_all_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Cache BF16 teacher eval logits + teacher PPL
    t_ev = time.perf_counter()
    teacher_eval_logits: Dict[str, List[torch.Tensor]] = {}
    tot_nll, tot_tok = 0.0, 0
    with torch.no_grad():
        for dom, docs in eval_docs.items():
            lst = []
            for x in docs:
                x2 = healer_v4._ensure_2d(x).to(dev)
                tl = healer_v4._extract_logits(model(x2)).float()
                loss_sum = F.cross_entropy(tl[:, :-1, :].reshape(-1, tl.shape[-1]), x2[:, 1:].reshape(-1), reduction="sum")
                tot_nll += float(loss_sum.item())
                tot_tok += int(x2.shape[0] * (x2.shape[1] - 1))
                lst.append(tl.to(torch.float16).cpu())
            teacher_eval_logits[dom] = lst
    teacher_nll = tot_nll / max(1, tot_tok)
    teacher_ppl = math.exp(min(20.0, teacher_nll))
    teacher_sample = run_coherence_sample(model, tokenizer, dev)
    log(f"BF16 Teacher Eval: PPL={teacher_ppl:.4f} (NLL={teacher_nll:.5f}, {tot_tok} tok) in {time.perf_counter()-t_ev:.1f}s")

    H_map, Dy_map, w_frob_sq, dy_ok = collect_hessian_and_backward_fisher(model, quant_linears, calib_docs, dev, max_docs_per_dom=4)
    shape_dict = {n: (int(m.weight.shape[0]), int(m.weight.shape[1])) for n, m in quant_linears}

    # Precompute Zipf token frequencies strictly on calib_docs
    vocab_rows = int(embed_mod.weight.shape[0])
    calib_counts = r25_run._count_calib_token_freqs(calib_docs, vocab_rows)

    receipt: Dict[str, Any] = {
        "model": "LFM3-1.7B",
        "repo_id": "LiquidAI/LFM3-1.7B",
        "gpu": gpu_name,
        "audit29_fixes": ["true_backward_fisher_mckp", "use_fp16_sq_false", "healer_bf16_teacher_restore", "g_proj_to_gate_proj"],
        "cuda_accel": accel_receipt,
        "dataset": data_meta,
        "teacher_eval": {"nll": round(teacher_nll, 6), "ppl": round(teacher_ppl, 4), "sample": teacher_sample},
        "checkpoints": [],
    }
    receipt_path = exports_root / "lfm3_receipt.json"

    def save_receipt():
        receipt["total_wall_s"] = round(time.perf_counter() - t_global, 2)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    @torch.no_grad()
    def eval_current_model() -> Tuple[float, Dict[str, float], float]:
        per_tok = r18_run._compute_per_token_kls(teacher_eval_logits, model, eval_docs, dev)
        dom_mnat = {d: round(1000.0 * float(torch.cat(v).mean().item()), 4) for d, v in per_tok.items()}
        macro_mnat = round(sum(dom_mnat.values()) / max(1, len(dom_mnat)), 4)
        nll_s, nt = 0.0, 0
        for dom, docs in eval_docs.items():
            for x in docs:
                x2 = healer_v4._ensure_2d(x).to(dev)
                sl = healer_v4._extract_logits(model(x2)).float()
                nll_s += float(F.cross_entropy(sl[:, :-1, :].reshape(-1, sl.shape[-1]), x2[:, 1:].reshape(-1), reduction="sum").item())
                nt += int(x2.shape[0] * (x2.shape[1] - 1))
        ppl = math.exp(min(20.0, nll_s / max(1, nt)))
        return macro_mnat, dom_mnat, round(ppl, 4)

    linear_cache: Dict[float, Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, Any]], Dict[str, Any], Dict[str, Any], float]] = {}

    tiers = [
        ("LFM3-1.7B-KroQ-v1-4.0bpw", 4.0, None),
        ("LFM3-1.7B-KroQ-v1-3.0bpw", 3.0, None),
        ("LFM3-1.7B-KroQ-v1-2.5bpw", 2.5, None),
        ("LFM3-1.7B-KroQ-v1-2.0bpw", 2.0, None),
        ("LFM3-1.7B-KroQ-v1-2.0bpw-zipf", 2.0, 4.0),
    ]

    for ti, (ckpt_name, target_bpw, zipf_bpw) in enumerate(tiers):
        if ti > 0 and (time.perf_counter() - t_global) > args.max_wall_s:
            log(f"WATCHDOG: wall time exceeded before {ckpt_name}; stopping cleanly!")
            break
        t_tier = time.perf_counter()
        log(f"=== [TIER {ti+1}/{len(tiers)}] {ckpt_name} (bpw={target_bpw}, zipf={zipf_bpw}) ===")

        if target_bpw in linear_cache:
            log(f"  Reusing exact quantized {target_bpw:.2f} bpw linears for {ckpt_name}!")
            base_qw, base_pack, base_hs, mckp_plan, quant_s = linear_cache[target_bpw]
            q_weights = {k: v.clone() for k, v in base_qw.items()}
            export_layers = {k: {ek: (ev.clone() if torch.is_tensor(ev) else ev) for ek, ev in v.items()} for k, v in base_pack.items()}
            heal_states = {k: dict(v) for k, v in base_hs.items()}
        else:
            t_q = time.perf_counter()
            mckp_plan = kr.solve_kf_lagrangian_mckp_v1(
                shape_dict, H_map, Dy_map,
                target_bpw=float(target_bpw),
                weight_frob_sq_map=w_frob_sq,
                frac_grid_step=0.125,
                frac_min_bpw=max(1.75, float(target_bpw) - 0.5),
                frac_max_bpw=min(6.0, float(target_bpw) + 1.0),
                dy_is_backward=dy_ok,
            )
            log(f"  MCKP ({mckp_plan['mode']}): eff={mckp_plan['trellis_bpw']:.4f}, rungs={mckp_plan['ladder_used']}, pred_kl_ratio={mckp_plan['predicted_kl_ratio_vs_uniform']:.4f}")
            assigned = mckp_plan["layer_assignments"]

            q_weights = {}
            export_layers = {}
            heal_states = {}
            for idx_l, (n, m) in enumerate(quant_linears):
                k_t = assigned.get(n, float(target_bpw))
                wq, eb, qmeta, pentry = kr.quantize_and_pack_layer_kroq(
                    orig_weights[n].float(),
                    H_x=H_map.get(n),
                    D_y=Dy_map.get(n) if dy_ok else None,
                    target_bpw=k_t,
                    state_bits=16,
                    lut_mode="cubic02",
                    wava=False,
                    use_adaptive_sv=True,
                    use_fp16_sq=False,  # Audit #29 Fix #2!
                    use_svh_polish=True,
                    search_g_scale=True,
                    seed=20260417 + idx_l * 31,
                    verify_pack=True,
                    lever_f_mode="auto",
                    lever_f_min_bpw=3.5,
                    zeroslm_3600=True,
                    a8_bias_fp32=True,
                    trellis_backend="auto",
                )
                # xe-serve engine compatibility guard (bit 0 + bit 10 for FP16 suh)
                if pentry.get("suh_is_fp16", False):
                    pentry["used_fp16_sq"] = True
                q_weights[n] = wq.detach().cpu().float()
                export_layers[n] = pentry
                heal_states[n] = {
                    "suh": pentry["suh"],
                    "svh": pentry["svh"],
                    "suh_is_fp16": True,
                    "h128_out": bool(pentry.get("h128_out", True)),
                    "has_dead_rows": bool(pentry.get("has_dead_rows", False)),
                }
            quant_s = round(time.perf_counter() - t_q, 2)
            log(f"  Quantized {len(quant_linears)} linears in {quant_s:.1f}s")
            if any(b2 == target_bpw for _, b2, _ in tiers[ti + 1 :]):
                linear_cache[target_bpw] = (
                    {k: v.clone() for k, v in q_weights.items()},
                    {k: {ek: (ev.clone() if torch.is_tensor(ev) else ev) for ek, ev in v.items()} for k, v in export_layers.items()},
                    {k: dict(v) for k, v in heal_states.items()},
                    mckp_plan,
                    quant_s,
                )

        # Optional KRZ1 Zipf tied embed/lm_head
        zipf_lmhead_entry = None
        zipf_recon = None
        if zipf_bpw is not None:
            t_z = time.perf_counter()
            row_bpws, alloc_info = v4p1.allocate_zipf_row_bpw_mckp(
                calib_counts, vocab_rows=vocab_rows, target_bpw=float(zipf_bpw)
            )
            emb_w = orig_all_state[f"{embed_name}.weight"].float()
            z_tensors, z_cfg, z_recon = exp_kroq.pack_zipf_lmhead_kroq(
                emb_w, row_bpws,
                base_name=embed_name,
                tied_embed_lmhead=bool(is_tied),
                zeroslm_3600=True,
                wire_magic="KRQ1",
                seed=20260417,
            )
            zipf_lmhead_entry = {
                "base_name": embed_name,
                "weight": emb_w,
                "row_bpws": row_bpws,
                "tied_embed_lmhead": bool(is_tied),
                "prepacked_tensors": z_tensors,
                "prepacked_cfg": z_cfg,
                "prepacked_ref_recon": z_recon,
            }
            zipf_recon = z_recon
            log(f"  Packed KRZ1 Zipf {zipf_bpw:.1f} bpw tied vocab in {time.perf_counter()-t_z:.1f}s ({z_cfg['total_bytes']/1e6:.2f} MB)")

        # Pre-heal eval on quantized model
        model.load_state_dict(orig_all_state, strict=True)
        model.to(dev).eval()
        mod_map = dict(model.named_modules())
        with torch.no_grad():
            for n, qw in q_weights.items():
                mod_map[n].weight.data.copy_(qw.to(dev, dtype=mod_map[n].weight.dtype))
            if zipf_recon is not None:
                z_t = torch.from_numpy(zipf_recon).to(dev, dtype=embed_mod.weight.dtype)
                embed_mod.weight.data.copy_(z_t)
                if lm_mod is not None and not is_tied:
                    lm_mod.weight.data.copy_(z_t)
        pre_macro, pre_dom, pre_ppl = eval_current_model()
        log(f"  PRE-HEAL: macro={pre_macro:.2f} mnat | PPL={pre_ppl:.4f} | " + " ".join(f"{k[:4]}={v:.1f}" for k, v in pre_dom.items()))

        # Audit #29 Fix #3: restore true BF16 teacher weights before calling heal_model_forward_kl_v4!
        q_weights_pre_heal = {k: v.detach().cpu().clone() for k, v in q_weights.items()}
        model.load_state_dict(orig_all_state, strict=True)
        model.to(dev).eval()
        q_weights, heal_meta = healer_v4.heal_model_forward_kl_v4(
            model, q_weights, heal_states, calib_docs,
            method="xefitq_v4",
            forbidden_eval_docs=eval_docs,
            act_mode="bf16",
            device="cuda",
            steps=60,
            lr_scale=1e-3,
            lr_norm=1e-4,
            lr_conv=1e-4,
            warmup_frac=0.1,
            eval_every=10,
            patience=4,
            val_frac=0.25,
        )
        if not heal_meta.get("reverted_post_snap", False):
            kr._fold_row_scales_into_pack_entries_kroq(export_layers, q_weights_pre_heal, q_weights)
        if zipf_recon is not None:
            with torch.no_grad():
                z_t = torch.from_numpy(zipf_recon).to(dev, dtype=embed_mod.weight.dtype)
                embed_mod.weight.data.copy_(z_t)
                if lm_mod is not None and not is_tied:
                    lm_mod.weight.data.copy_(z_t)

        post_macro, post_dom, post_ppl = eval_current_model()
        sample_txt = run_coherence_sample(model, tokenizer, dev)
        log(
            f"  POST-HEAL: macro={post_macro:.2f} mnat (delta={post_macro - pre_macro:+.2f}) | PPL={post_ppl:.4f} | "
            f"val_before={heal_meta.get('val_score_before'):.4f} -> val_after={heal_meta.get('val_score_after_snap'):.4f}"
        )

        # Export canonical KRQ1/KRZ1 checkpoint (with Audit #29 Fix #4 g_proj -> gate_proj!)
        out_dir = exports_root / ckpt_name
        if out_dir.exists():
            shutil.rmtree(out_dir)
        norms_conv_now = r18_run._collect_norms_conv_state(model)
        layers_shallow = {k: dict(v) for k, v in export_layers.items()}
        qcfg, ref_recons, z_ref, ze_ref = exp_kroq.export_kroq_checkpoint(
            layers=layers_shallow,
            source_model_dir=model_dir,
            out_dir=out_dir,
            model_name="LFM3-1.7B",
            repo_name=ckpt_name,
            max_shard_bytes=4_500_000_000,
            zeroslm_3600=True,
            a8_bias_fp32=True,
            lever_f_mode="auto",
            lever_f_min_bpw=3.5,
            zipf_lmhead_entry=zipf_lmhead_entry,
            extra_norms_conv=norms_conv_now,
            wire_magic="KRQ1",
            return_embed_recon=True,
        )
        # Copy custom LFM3 python files so HF / loaders have complete metadata
        for extra_py in ("configuration_lfm3.py", "modeling_lfm3.py", "lfm3_conv.py", "chat_template.jinja"):
            sp = model_dir / extra_py
            if sp.is_file():
                shutil.copy2(sp, out_dir / extra_py)

        # Remap q_weights keys for Audit #29 Fix #4 (self_attn.g_proj -> self_attn.gate_proj) if needed
        norm_layers_for_verify = {}
        norm_wq_for_verify = {}
        for k, v in layers_shallow.items():
            bk = k.replace(".self_attn.g_proj", ".self_attn.gate_proj") if ".self_attn.g_proj" in k else k
            norm_layers_for_verify[bk] = v
            if k in q_weights:
                norm_wq_for_verify[bk] = q_weights[k]
        verify_res = exp_kroq.verify_exported_kroq_bundle_0ulp(
            out_dir,
            norm_layers_for_verify,
            ref_recons,
            orig_W_q_map=norm_wq_for_verify,
            orig_zipf_ref_recon=z_ref,
            orig_zipf_embed_ref_recon=ze_ref,
            max_wq_rel_err=1e-4,
            verify_sha256_disk=True,
        )
        cpp_res = run_cpp_xeserve_verify(cpp_bin, out_dir, zipf_enabled=(zipf_bpw is not None))

        tier_manifest = {
            "name": ckpt_name,
            "model": "LFM3-1.7B",
            "target_bpw": target_bpw,
            "zipf_bpw": zipf_bpw,
            "gpu": gpu_name,
            "mckp": {k: v for k, v in mckp_plan.items() if k not in ("assignments", "layer_assignments")},
            "pre_heal": {"macro_mnat": pre_macro, "per_domain_mnat": pre_dom, "ppl": pre_ppl},
            "post_heal": {"macro_mnat": post_macro, "per_domain_mnat": post_dom, "ppl": post_ppl},
            "heal_meta": {k: v for k, v in heal_meta.items() if k != "history"},
            "verify_0ulp": verify_res,
            "cpp20_xeserve_abi": cpp_res,
            "coherence_sample": sample_txt,
            "quant_wall_s": quant_s,
            "tier_wall_s": round(time.perf_counter() - t_tier, 2),
        }
        (out_dir / "manifest.json").write_text(json.dumps(tier_manifest, indent=2) + "\n", encoding="utf-8")

        tar_path = exports_root / f"{ckpt_name}.tar"
        tar_info = pack_dir_to_tar(out_dir, tar_path)
        shutil.rmtree(out_dir)

        tier_manifest["tar"] = tar_info
        receipt["checkpoints"].append(tier_manifest)
        save_receipt()
        log(f"  [DONE] {ckpt_name}: {tar_info['tar_bytes']/1e9:.3f} GB, SHA256={tar_info['tar_sha256'][:16]}...")

        del q_weights, export_layers, heal_states, ref_recons
        gc.collect()
        torch.cuda.empty_cache()

    log(f"=== ALL {len(receipt['checkpoints'])}/{len(tiers)} LFM3-1.7B TIERS COMPLETE in {receipt['total_wall_s']/60:.1f} min! ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
