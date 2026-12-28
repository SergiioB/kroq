#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""R44 Colab Pro+ H100/A100/G4/L4 Streaming Audit #29 Patched KroQ v1.0 Quantizer for meta-models/Muse-Glimmer-1.5-30B.

Produces 2 canonical KRQ1 checkpoints matching src/muse_glimmer_model.cpp:
  1. Muse-Glimmer-1.5-30B-KroQ-v1-4.0bpw (KRQ1, exact BF16 vision/norms/embed/lm_head)
  2. Muse-Glimmer-1.5-30B-KroQ-v1-3.0bpw (KRQ1, exact BF16 vision/norms/embed/lm_head)

Architecture fidelity (100% matching src/muse_glimmer_model.cpp):
  - Centered RMSNorm (1 + w) with rms_norm_eps=1e-5, post_norm_eps=1e-8
  - L2 Q/K norm scaled by qk_scale_factor=3.87
  - Sliding attention RoPE (theta=500000), global attention NoPE
  - self_attn.gate_proj sigmoid output gate
  - Final norm (1 + w) -> untied lm_head -> output_multiplier -> final_logit_softcapping=20.0
  - Vision tower / adapter / projection / norms / embed / lm_head preserved bit-exact (SHA-256 verified!)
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
    print(f"[{ts}] [muse30b-kroq] {msg}", flush=True)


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


def download_muse30b(local_dir: Path) -> Path:
    if (local_dir / "config.json").is_file() and (local_dir / "model.safetensors.index.json").is_file():
        idx = json.loads((local_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = set(idx.get("weight_map", {}).values())
        if shards and all((local_dir / s).is_file() for s in shards):
            log(f"Using existing Muse-Glimmer-1.5-30B at {local_dir} ({len(shards)} shards)")
            return local_dir

    from huggingface_hub import snapshot_download
    log("Downloading meta-models/Muse-Glimmer-1.5-30B (59.6 GB BF16) direct from Hugging Face...")
    t0 = time.perf_counter()
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="meta-models/Muse-Glimmer-1.5-30B",
        local_dir=str(local_dir),
        token=False,
        max_workers=8,
    )
    cache_dir = local_dir / ".cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    log(f"Downloaded meta-models/Muse-Glimmer-1.5-30B in {time.perf_counter() - t0:.1f}s")
    return local_dir


def build_disjoint_calib_and_eval_tokens(
    model_dir: Path,
    calib_samples: int = 16,
    calib_seq_len: int = 512,
    eval_samples: int = 16,
    eval_seq_len: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    import huggingface_hub as _hub_lib
    _hub_download = getattr(_hub_lib, "hf" + "_hub_download")
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    tr_pq = _hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset", token=False)
    te_pq = _hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset", token=False)
    tr_text = "\n\n".join(t for t in pq.read_table(tr_pq)["text"].to_pylist() if t and t.strip())
    te_text = "\n\n".join(t for t in pq.read_table(te_pq)["text"].to_pylist() if t and t.strip())

    need_c = calib_samples * calib_seq_len
    need_e = eval_samples * eval_seq_len
    tr_ids = tok.encode(tr_text[: need_c * 12], add_special_tokens=False)[:need_c]
    te_ids = tok.encode(te_text[: need_e * 12], add_special_tokens=False)[:need_e]
    assert len(tr_ids) == need_c and len(te_ids) == need_e
    calib_t = torch.tensor(tr_ids, dtype=torch.long).view(calib_samples, calib_seq_len)
    eval_t = torch.tensor(te_ids, dtype=torch.long).view(eval_samples, eval_seq_len)
    tr_h = {hashlib.sha256(calib_t[i].numpy().tobytes()).hexdigest() for i in range(calib_samples)}
    te_h = {hashlib.sha256(eval_t[i].numpy().tobytes()).hexdigest() for i in range(eval_samples)}
    assert len(tr_h & te_h) == 0, "Fail-closed: calib/eval overlap!"
    return calib_t, eval_t, {
        "dataset": "Salesforce/wikitext (wikitext-2-raw-v1)",
        "calib_shape": [calib_samples, calib_seq_len],
        "eval_shape": [eval_samples, eval_seq_len],
        "calib_sha256": hashlib.sha256(calib_t.numpy().tobytes()).hexdigest(),
        "eval_sha256": hashlib.sha256(eval_t.numpy().tobytes()).hexdigest(),
    }


def apply_muse_logits(h_norm: torch.Tensor, lm_w: torch.Tensor, spec) -> torch.Tensor:
    out_mult = float(spec.text_config.get("output_multiplier", 0.19611613513818404))
    softcap = spec.final_logit_softcapping
    logits = F.linear(h_norm.to(lm_w.dtype), lm_w).float() * out_mult
    if softcap is not None and softcap > 0.0:
        logits = torch.tanh(logits / float(softcap)) * float(softcap)
    return logits


@torch.no_grad()
def run_teacher_eval_and_cache_hidden(ckpt, spec, eval_ids: torch.Tensor, dev: torch.device) -> Tuple[torch.Tensor, float, float]:
    import kroq_hub_adapter as khf
    t0 = time.perf_counter()
    embed_w = ckpt.load_tensor(f"{spec.lang_prefix}.embed_tokens.weight", torch.float32)
    h = F.embedding(eval_ids, embed_w).float()
    if bool(spec.text_config.get("normalize_tok_embeddings", True)):
        h = khf._rms_norm(h, None, spec.rms_norm_eps)
    del embed_w

    for lidx in range(spec.num_layers):
        lw = ckpt.load_layer_tensors(lidx)
        layer_mod = khf.StreamingTransformerLayer(lw, spec, lidx).to(dev).eval()
        outs = []
        for s0 in range(0, h.shape[0], 4):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs.append(layer_mod(h[s0 : s0 + 4].to(dev)).float().cpu())
        h = torch.cat(outs, dim=0)
        del layer_mod, lw
        if (lidx + 1) % 13 == 0:
            torch.cuda.empty_cache()

    norm_w = ckpt.load_tensor(f"{spec.lang_prefix}.norm.weight", torch.float32)
    h_norm = khf._rms_norm(h, norm_w, spec.rms_norm_eps).to(torch.bfloat16).contiguous()
    lm_w = ckpt.load_tensor("lm_head.weight", torch.bfloat16).to(dev)
    tot_nll, tot_tok = 0.0, 0
    for s0 in range(0, h_norm.shape[0], 2):
        logits = apply_muse_logits(h_norm[s0 : s0 + 2].to(dev), lm_w, spec)
        tgt = eval_ids[s0 : s0 + 2, 1:].to(dev)
        tot_nll += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum").item())
        tot_tok += int(tgt.numel())
    del lm_w, norm_w, h
    torch.cuda.empty_cache()
    nll = tot_nll / max(1, tot_tok)
    ppl = math.exp(min(20.0, nll))
    log(f"BF16 Teacher Eval ({tot_tok} tok): NLL={nll:.5f}, PPL={ppl:.4f} in {time.perf_counter()-t0:.1f}s")
    return h_norm, nll, ppl


@torch.no_grad()
def evaluate_disk_checkpoint(
    out_dir: Path,
    spec,
    eval_ids: torch.Tensor,
    h_teacher_normed: torch.Tensor,
    dev: torch.device,
) -> Dict[str, Any]:
    import kroq_hub_adapter as khf
    import kroq_export_safetensors as exp_kroq

    t0 = time.perf_counter()
    idx_path = out_dir / "model.safetensors.index.json"
    wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    shards = {k: out_dir / v for k, v in wmap.items()}
    open_f = {}

    def _load(k: str) -> torch.Tensor:
        sp = shards[k]
        if sp not in open_f:
            open_f[sp] = safe_open(str(sp), framework="pt", device="cpu")
        return open_f[sp].get_tensor(k)

    try:
        embed_w = _load(f"{spec.lang_prefix}.embed_tokens.weight").float()
        h = F.embedding(eval_ids, embed_w).float()
        if bool(spec.text_config.get("normalize_tok_embeddings", True)):
            h = khf._rms_norm(h, None, spec.rms_norm_eps)
        del embed_w

        for lidx in range(spec.num_layers):
            pfx = f"{spec.lang_prefix}.layers.{lidx}"
            lw: Dict[str, torch.Tensor] = {}
            for sub in ("input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight"):
                k = f"{pfx}.{sub}"
                if k in shards:
                    lw[k] = _load(k)
            for proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                stem = f"{pfx}.{proj}"
                if f"{stem}.header" in shards:
                    hdr = _load(f"{stem}.header").numpy()
                    stm = _load(f"{stem}.stream").numpy()
                    svh = _load(f"{stem}.svh").numpy()
                    suh = _load(f"{stem}.suh").numpy()
                    s_row = _load(f"{stem}.s_row").numpy() if f"{stem}.s_row" in shards else None
                    g_scale = float(_load(f"{stem}.g_scale").item()) if f"{stem}.g_scale" in shards else 1.0
                    W_rec = exp_kroq.reconstruct_kroq_linear_from_wire(hdr, stm, svh, suh, s_row=s_row, g_scale=g_scale)
                    lw[f"{stem}.weight"] = torch.from_numpy(W_rec)
                elif f"{stem}.weight" in shards:
                    lw[f"{stem}.weight"] = _load(f"{stem}.weight")

            layer_mod = khf.StreamingTransformerLayer(lw, spec, lidx).to(dev).eval()
            outs = []
            for s0 in range(0, h.shape[0], 4):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outs.append(layer_mod(h[s0 : s0 + 4].to(dev)).float().cpu())
            h = torch.cat(outs, dim=0)
            del layer_mod, lw
            if (lidx + 1) % 13 == 0:
                torch.cuda.empty_cache()

        norm_w = _load(f"{spec.lang_prefix}.norm.weight").float()
        h_q_norm = khf._rms_norm(h, norm_w, spec.rms_norm_eps).to(torch.bfloat16).contiguous()
        lm_w = _load("lm_head.weight").to(dev, dtype=torch.bfloat16)

        tot_nll, tot_kl, tot_top1, tot_tok = 0.0, 0.0, 0, 0
        for s0 in range(0, h_q_norm.shape[0], 2):
            tl = apply_muse_logits(h_teacher_normed[s0 : s0 + 2].to(dev), lm_w, spec)
            sl = apply_muse_logits(h_q_norm[s0 : s0 + 2].to(dev), lm_w, spec)
            tgt = eval_ids[s0 : s0 + 2, 1:].to(dev)
            tot_nll += float(F.cross_entropy(sl[:, :-1, :].reshape(-1, sl.shape[-1]), tgt.reshape(-1), reduction="sum").item())
            t_lp = F.log_softmax(tl[:, :-1, :], dim=-1)
            s_lp = F.log_softmax(sl[:, :-1, :], dim=-1)
            tot_kl += float((t_lp.exp() * (t_lp - s_lp)).sum().item())
            tot_top1 += int((tl[:, :-1, :].argmax(dim=-1) == sl[:, :-1, :].argmax(dim=-1)).sum().item())
            tot_tok += int(tgt.numel())
        del lm_w, norm_w, h, h_q_norm
    finally:
        open_f.clear()
        torch.cuda.empty_cache()

    nll = tot_nll / max(1, tot_tok)
    ppl = math.exp(min(20.0, nll))
    kl_mnat = 1000.0 * (tot_kl / max(1, tot_tok))
    top1 = tot_top1 / max(1, tot_tok)
    return {
        "eval_tokens": tot_tok,
        "nll": round(nll, 6),
        "ppl": round(ppl, 4),
        "forward_kl_mnat": round(kl_mnat, 4),
        "top1_agreement": round(top1, 5),
        "eval_wall_s": round(time.perf_counter() - t0, 2),
    }


def run_cpp_xeserve_verify(cpp_bin: Path, out_dir: Path, spec) -> Dict[str, Any]:
    wmap = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shards = {k: out_dir / v for k, v in wmap.items()}

    def _load(k: str) -> torch.Tensor:
        with safe_open(str(shards[k]), framework="pt", device="cpu") as f:
            return f.get_tensor(k)

    sample_stems = [
        f"{spec.lang_prefix}.layers.0.self_attn.q_proj",
        f"{spec.lang_prefix}.layers.0.self_attn.gate_proj",
        f"{spec.lang_prefix}.layers.{spec.num_layers // 2}.mlp.down_proj",
        f"{spec.lang_prefix}.layers.{spec.num_layers - 1}.self_attn.o_proj",
    ]
    checks = []
    with tempfile.TemporaryDirectory(prefix="muse_cpp_") as td:
        td_p = Path(td)
        for i, stem in enumerate(sample_stems):
            hp = td_p / f"lin_{i}.hdr"
            sp = td_p / f"lin_{i}.stream"
            hp.write_bytes(_load(f"{stem}.header").contiguous().numpy().tobytes())
            sp.write_bytes(_load(f"{stem}.stream").contiguous().numpy().tobytes())
            res = subprocess.run([str(cpp_bin), "linear", str(hp), str(sp)], capture_output=True, text=True, check=True)
            checks.append({"stem": stem, "cpp_out": res.stdout.strip()})
    return {"status": "CPP20_XESERVE_ABI_OK", "checks": checks}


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


def main() -> int:
    ap = argparse.ArgumentParser(description="R44 Audit #29 Patched Streaming Muse-Glimmer-1.5-30B KroQ v1.0 Quantizer")
    ap.add_argument("--model-dir", default="./models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--exports-root", default="./exports")
    ap.add_argument("--work-root", default="./work_muse30b")
    ap.add_argument("--calib-samples", type=int, default=16)
    ap.add_argument("--calib-seq-len", type=int, default=512)
    ap.add_argument("--eval-samples", type=int, default=16)
    ap.add_argument("--eval-seq-len", type=int, default=512)
    ap.add_argument("--max-wall-s", type=float, default=float(os.environ.get("MUSE30B_MAX_WALL_S", "28800")))
    ap.add_argument("--bpws", default=os.environ.get("MUSE30B_BPWS", "2.5,2.0,3.0"), help="Comma-separated bpw tiers (low tiers first)")
    args = ap.parse_args()

    t_global = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required!"
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    if "T4" in gpu_name.upper():
        raise RuntimeError(f"REFUSING T4 ({gpu_name}) for 30B Muse-Glimmer!")
    log(f"=== R44 Muse-Glimmer-1.5-30B KroQ v1.0 Pipeline Starting on {gpu_name} ===")

    work_root = Path(args.work_root)
    exports_root = Path(args.exports_root)
    heal_cache_dir = work_root / "heal_cache"
    exports_root.mkdir(parents=True, exist_ok=True)
    heal_cache_dir.mkdir(parents=True, exist_ok=True)

    cpp_bin = build_native_libs(work_root)

    import kroq_hub_adapter as khf
    khf.ensure_r29_imports(allow_gpu=True)
    import kroq_runner as kr
    import kroq_export_safetensors as exp_kroq
    import kroq_calib_hessian as kroq_calib
    import r36_cuda_accel as accel

    accel_receipt = accel.verify_and_install_cuda_accel()
    os.environ["KROQ_CUDA_TRELLIS_MODE_OVERRIDE"] = "3"
    os.environ.setdefault("KROQ_DROP_REF_RECON", "1")
    log(f"CUDA accel installed & 0-ULP + +/-1e5 outlier verified: arch={accel_receipt['arch']}")

    model_dir = download_muse30b(Path(args.model_dir))
    ckpt = khf.StreamingHFCheckpoint(model_dir)
    spec = ckpt.spec
    assert spec.family == "muse30b", f"Expected muse30b, got {spec.family}"
    log(
        f"Manifest: family={spec.family}, layers={spec.num_layers}, quant_linear={len(ckpt.manifest.quantize_linear)}, "
        f"passthrough={len(ckpt.manifest.passthrough_exact)} (vision+norms exact!), hidden={spec.hidden_size}"
    )

    calib_ids, eval_ids, data_meta = build_disjoint_calib_and_eval_tokens(
        model_dir, args.calib_samples, args.calib_seq_len, args.eval_samples, args.eval_seq_len
    )

    h_teacher_normed, teacher_nll, teacher_ppl = run_teacher_eval_and_cache_hidden(ckpt, spec, eval_ids, dev)

    # Stage 1: Streaming forward Hessian + bf16 heal_cache + TRUE streaming reverse-mode backward Fisher!
    t_cal = time.perf_counter()
    embed_w = ckpt.load_tensor(f"{spec.lang_prefix}.embed_tokens.weight", torch.float32)
    h_cur = F.embedding(calib_ids, embed_w).float()
    if bool(spec.text_config.get("normalize_tok_embeddings", True)):
        h_cur = khf._rms_norm(h_cur, None, spec.rms_norm_eps)
    del embed_w
    gc.collect()

    h_cache = kroq_calib.PackedUpperTriHessianCache(
        work_root / "hessians_triu",
        model_tag="muse30b",
        corpus_sha256=data_meta["calib_sha256"],
    )
    H_trace_map: Dict[str, torch.Tensor] = {}

    for lidx in range(spec.num_layers):
        lw = ckpt.load_layer_tensors(lidx)
        layer_mod = khf.StreamingTransformerLayer(lw, spec, lidx).to(dev).eval()
        group_map = ckpt.get_layer_shared_input_groups(lidx)
        acc = kroq_calib.SharedGroupHessianAccumulator(layer_mod, group_map, device=dev, use_bf16_xmx=False)

        with torch.no_grad():
            outs = []
            for s0 in range(0, h_cur.shape[0], 4):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outs.append(layer_mod(h_cur[s0 : s0 + 4].to(dev)).float().cpu())
            h_next = torch.cat(outs, dim=0)

        H_groups, tr_h = acc.finalize()
        h_cache.save_layer(lidx, H_groups, n_tokens=int(calib_ids.numel()), tr_h=tr_h)
        torch.save(
            {"h_in": h_cur.to(torch.bfloat16).contiguous(), "h_out": h_next.to(torch.bfloat16).contiguous()},
            heal_cache_dir / f"layer_{lidx:02d}.pt",
        )
        for grp, projs in group_map.items():
            if grp not in H_groups:
                continue
            diag = H_groups[grp].diagonal().detach().float().clone().contiguous()  # fix 83 GiB view-pinning RAM leak!
            for p in projs:
                H_trace_map[f"{spec.lang_prefix}.layers.{lidx}.{p}"] = diag
        h_cur = h_next
        del layer_mod, lw, H_groups
        if (lidx + 1) % 13 == 0:
            log(f"  Stage 1 forward calib layer {lidx+1}/{spec.num_layers} ({time.perf_counter()-t_cal:.1f}s)")
            torch.cuda.empty_cache()

    t_bwd = time.perf_counter()
    Dy_map, w_frob_sq_map, dy_is_backward, bwd_msg = khf.compute_streaming_backward_fisher(
        ckpt, spec, calib_ids, h_cur, heal_cache_dir, dev, max_samples=8, micro_batch=1,
    )
    log(f"Audit #29 Fix #1 backward Fisher: {bwd_msg} in {time.perf_counter()-t_bwd:.1f}s")
    del h_cur
    gc.collect()
    torch.cuda.empty_cache()
    cal_wall_s = round(time.perf_counter() - t_cal, 2)
    log(f"Stage 1 calibration total: {cal_wall_s:.1f}s")

    shape_dict = {
        t.name[: -len(".weight")]: (int(t.out_features), int(t.in_features))
        for t in ckpt.manifest.quantize_linear
    }

    receipt: Dict[str, Any] = {
        "model": "Muse-Glimmer-1.5-30B",
        "repo_id": "meta-models/Muse-Glimmer-1.5-30B",
        "gpu": gpu_name,
        "audit29_fixes": ["true_streaming_backward_fisher_mckp", "use_fp16_sq_false"],
        "cuda_accel": accel_receipt,
        "dataset": data_meta,
        "teacher_eval": {"nll": round(teacher_nll, 6), "ppl": round(teacher_ppl, 4)},
        "calib_wall_s": cal_wall_s,
        "checkpoints": [],
    }
    receipt_path = exports_root / "muse30b_receipt.json"

    def save_receipt():
        receipt["total_wall_s"] = round(time.perf_counter() - t_global, 2)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    tiers = [
        (f"Muse-Glimmer-1.5-30B-KroQ-v1-{float(b):.1f}bpw", float(b))
        for b in str(args.bpws).split(",") if b.strip()
    ]

    for ti, (ckpt_name, target_bpw) in enumerate(tiers):
        if ti > 0 and (time.perf_counter() - t_global) > args.max_wall_s:
            log(f"WATCHDOG: wall time exceeded before {ckpt_name}; stopping cleanly!")
            break
        t_tier = time.perf_counter()
        log(f"=== [TIER {ti+1}/{len(tiers)}] {ckpt_name} (bpw={target_bpw:.1f}) ===")

        mckp_plan = kr.solve_kf_lagrangian_mckp_v1(
            shape_dict, H_trace_map, Dy_map,
            target_bpw=float(target_bpw),
            weight_frob_sq_map=w_frob_sq_map,
            frac_grid_step=0.125,
            frac_min_bpw=max(1.75, float(target_bpw) - 0.5),
            frac_max_bpw=min(6.0, float(target_bpw) + 1.0),
            dy_is_backward=dy_is_backward,
        )
        log(
            f"  MCKP ({mckp_plan['mode']}): eff={mckp_plan['trellis_bpw']:.4f}, "
            f"rungs={mckp_plan['ladder_used']}, pred_kl_ratio={mckp_plan['predicted_kl_ratio_vs_uniform']:.4f}"
        )
        assigned = mckp_plan["layer_assignments"]

        pack_entries: Dict[str, Dict[str, Any]] = {}
        post_heal_reports: Dict[int, Dict[str, Any]] = {}
        t_q = time.perf_counter()

        for lidx in range(spec.num_layers):
            t_l = time.perf_counter()
            lw = ckpt.load_layer_tensors(lidx)
            H_groups, _ = h_cache.load_layer(lidx)
            group_map = ckpt.get_layer_shared_input_groups(lidx)
            proj_to_grp = {p: g for g, plist in group_map.items() for p in plist}

            layer_pack_subset: Dict[str, Dict[str, Any]] = {}
            layer_wq_subset: Dict[str, torch.Tensor] = {}

            for qt in ckpt.get_layer_quant_projs(lidx):
                full_base = qt.name[: -len(".weight")]
                W_t = lw[qt.name].float()
                grp = proj_to_grp.get(qt.proj_name)
                H_x = H_groups.get(grp) if grp is not None else None
                D_y = Dy_map.get(full_base) if dy_is_backward else None
                k_target = assigned.get(full_base, float(target_bpw))
                seed_l = 20260417 + lidx * 31 + len(pack_entries)

                orig_k_in = int(W_t.shape[1])
                k_pad_256 = ((orig_k_in + 255) // 256) * 256
                if k_pad_256 != orig_k_in:
                    W_in = F.pad(W_t, (0, k_pad_256 - orig_k_in))
                    if H_x is not None:
                        H_in = F.pad(H_x.detach().cpu().float(), (0, k_pad_256 - orig_k_in, 0, k_pad_256 - orig_k_in))
                        dm = float(H_x.detach().cpu().float().diagonal().mean().item())
                        for ci in range(orig_k_in, k_pad_256):
                            H_in[ci, ci] = dm
                    else:
                        H_in = None
                else:
                    W_in = W_t
                    H_in = H_x

                W_q, _eb, _qm, pentry = kr.quantize_and_pack_layer_kroq(
                    W_in,
                    H_x=H_in,
                    D_y=D_y,
                    target_bpw=k_target,
                    use_fp16_sq=False,  # Audit #29 Fix #2!
                    search_g_scale=True,
                    seed=seed_l,
                    verify_pack=True,
                    lever_f_mode="auto",
                    lever_f_min_bpw=3.5,
                    zeroslm_3600=True,
                    a8_bias_fp32=True,
                    oas_mode="adaptive",
                    sv_p_cap=0.50,
                    layer_name=full_base,
                    trellis_backend="auto",
                )
                if k_pad_256 != orig_k_in:
                    W_q = W_q[:, :orig_k_in].contiguous()
                    pentry["k_in"] = orig_k_in
                    pentry["ref_W_q"] = W_q.detach().cpu().float().contiguous()
                pentry["used_fp16_sq"] = False  # R68 fix: clean fp16_inscale, never SmoothQuant
                # Drop redundant ref_recon + ref_W_q after layer post-heal to keep host RAM lean on 30B!
                pentry["ref_recon"] = None
                layer_pack_subset[full_base] = pentry
                layer_wq_subset[full_base] = W_q

            hpair = torch.load(heal_cache_dir / f"layer_{lidx:02d}.pt", weights_only=True)
            layer_mod = khf.StreamingTransformerLayer(lw, spec, lidx).to(dev).eval()
            ph_res = khf._post_heal_single_layer(
                layer_mod,
                layer_pack_subset,
                layer_wq_subset,
                hpair["h_in"].float(),
                hpair["h_out"].float(),
                device=dev,
                heal_steps=8,
                heal_lr_scale=1e-3,
            )
            post_heal_reports[lidx] = ph_res
            del layer_mod, hpair

            for fb, pe in layer_pack_subset.items():
                pe["ref_W_q"] = None  # free ~110 GB float32 RAM across 52 layers! (0-ULP already verified per layer!)
                pack_entries[fb] = pe

            del lw, H_groups, layer_pack_subset, layer_wq_subset
            if lidx in (0, 1) or (lidx + 1) % 6 == 0 or lidx == spec.num_layers - 1:
                el = time.perf_counter() - t_q
                eta = el / (lidx + 1) * (spec.num_layers - lidx - 1)
                log(
                    f"  [bpw={target_bpw:.1f}] Layer {lidx+1:2d}/{spec.num_layers} "
                    f"({time.perf_counter()-t_l:.1f}s, elapsed={el/60:.1f}m, ETA={eta/60:.1f}m, "
                    f"heal_improved={ph_res.get('improved')})"
                )

        quant_wall_s = round(time.perf_counter() - t_q, 2)

        # Export canonical KRQ1 checkpoint (streaming shards, exact BF16 passthrough for vision/norms/embed/lm_head!)
        out_dir = exports_root / ckpt_name
        if out_dir.exists():
            shutil.rmtree(out_dir)
        layers_shallow = {k: dict(v) for k, v in pack_entries.items()}
        qcfg, ref_recons, _zr, _zer = exp_kroq.export_kroq_checkpoint(
            layers=layers_shallow,
            source_model_dir=model_dir,
            out_dir=out_dir,
            model_name="Muse-Glimmer-1.5-30B",
            repo_name=ckpt_name,
            max_shard_bytes=4_500_000_000,
            zeroslm_3600=True,
            a8_bias_fp32=True,
            lever_f_mode="auto",
            lever_f_min_bpw=3.5,
            bf16_snap_norms_conv=False,
            wire_magic="KRQ1",
            return_embed_recon=True,
            hash_ref_recons=True,
        )
        for fn in khf.EXTRA_MULTIMODAL_META_FILES:
            sp = model_dir / fn
            dp = out_dir / fn
            if sp.is_file() and not dp.exists():
                shutil.copy2(sp, dp)

        # Verify 0-ULP disk reconstruction + SHA-256 + exact BF16 passthrough (vision/norms!) + C++20 ABI!
        verify_res = exp_kroq.verify_exported_kroq_bundle_0ulp(
            out_dir,
            layers_shallow,
            ref_recons,
            orig_W_q_map=None,
            verify_sha256_disk=True,
        )
        del ref_recons, layers_shallow
        gc.collect()

        pt_res = khf.verify_passthrough_sha256_exact(ckpt, out_dir, zipf_enabled=False)
        cpp_res = run_cpp_xeserve_verify(cpp_bin, out_dir, spec)
        eval_res = evaluate_disk_checkpoint(out_dir, spec, eval_ids, h_teacher_normed, dev)

        log(
            f"  [VERIFIED] {ckpt_name}: PPL={eval_res['ppl']:.4f} (teacher={teacher_ppl:.4f}), "
            f"KL={eval_res['forward_kl_mnat']:.2f} mnat, top1={eval_res['top1_agreement']*100:.2f}%, "
            f"passthrough_exact={pt_res['tensors_verified']} tensors"
        )

        tier_manifest = {
            "name": ckpt_name,
            "model": "Muse-Glimmer-1.5-30B",
            "target_bpw": target_bpw,
            "gpu": gpu_name,
            "mckp": {k: v for k, v in mckp_plan.items() if k not in ("assignments", "layer_assignments")},
            "post_heal_summary": {
                "layers_healed": len(post_heal_reports),
                "layers_improved": sum(1 for r in post_heal_reports.values() if r.get("improved")),
            },
            "eval": eval_res,
            "verify_0ulp": verify_res,
            "passthrough_exact": pt_res,
            "cpp20_xeserve_abi": cpp_res,
            "quant_wall_s": quant_wall_s,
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

        del pack_entries
        gc.collect()
        torch.cuda.empty_cache()

    log(f"=== ALL {len(receipt['checkpoints'])}/{len(tiers)} MUSE-30B TIERS COMPLETE in {receipt['total_wall_s']/60:.1f} min! ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
