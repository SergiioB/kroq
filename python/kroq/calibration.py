# SPDX-License-Identifier: Apache-2.0
"""Leak-free multi-domain 64K H_x / H_lmhead calibration collector, 8-gram guard, and OAS/EB helpers."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

DEFAULT_SIGMA_REG = 0.025
DEFAULT_HDOWN_EB_PRIOR = 1536.0
DEFAULT_CALIB_SEQ_LEN = 512

# Balanced 64K-token (128 x 512) Wiki+Multilingual-boosted 6-domain calibration allocation.
V52_64K_DOMAIN_SEQ_COUNTS: Dict[str, int] = {
    "wiki": 36,          # 18,432 tokens (28.125%)
    "multilingual": 24,  # 12,288 tokens (18.75%: e.g. 12 es + 4 de + 4 ja + 4 zh)
    "code": 20,          # 10,240 tokens (15.625%)
    "math": 16,          #  8,192 tokens (12.5%)
    "json": 16,          #  8,192 tokens (12.5%)
    "chat": 16,          #  8,192 tokens (12.5%)
}


def extract_ngrams(token_rows: np.ndarray | Sequence[Sequence[int]], n: int = 8) -> Set[Tuple[int, ...]]:
    """Extract all contiguous n-grams from a 2D array or sequence of token ID sequences."""
    n = int(n)
    if n <= 0:
        raise ValueError(f"ngram width n must be > 0, got {n}")
    out: Set[Tuple[int, ...]] = set()
    for row in token_rows:
        seq = [int(x) for x in row]
        lim = len(seq) - n + 1
        for i in range(max(0, lim)):
            out.add(tuple(seq[i : i + n]))
    return out


def verify_zero_ngram_overlap(
    calib_ids: np.ndarray,
    forbidden_packs: Mapping[str, np.ndarray | Set[Tuple[int, ...]]],
    *,
    n: int = 8,
) -> Dict[str, int]:
    """Fail-closed 0/0 n-gram overlap guard against one or more evaluation / OOD token packs."""
    calib_ngrams = extract_ngrams(calib_ids, n=n)
    overlaps: Dict[str, int] = {}
    for pack_name, ref in forbidden_packs.items():
        ref_ngrams = ref if isinstance(ref, set) else extract_ngrams(ref, n=n)
        hit = len(calib_ngrams & ref_ngrams)
        overlaps[str(pack_name)] = hit
        if hit != 0:
            raise ValueError(
                f"Fail-closed zero-leakage guard: {hit} overlapping {n}-grams with forbidden pack {pack_name!r}"
            )
    return overlaps


def validate_source_split_metadata(
    filename: str,
    meta_obj: Optional[Mapping[str, Any]] = None,
    *,
    forbidden_filenames: Iterable[str] = (),
) -> None:
    """Fail-closed check that a calibration source file comes strictly from a non-eval train split."""
    forbidden = set(forbidden_filenames)
    if filename in forbidden or "__test__" in filename or "_test." in filename:
        raise ValueError(f"Fail-closed zero-leakage guard: forbidden calibration source file {filename!r}")
    if meta_obj is not None and "split" in meta_obj:
        sp = str(meta_obj["split"]).strip().lower()
        if sp != "train":
            raise ValueError(
                f"Fail-closed zero-leakage guard: expected split='train' in {filename!r}, got {sp!r}"
            )


def pack_leak_free_sequences(
    docs: Sequence[str],
    encode_fn: Callable[[str], Sequence[int]],
    n_seqs: int,
    forbidden_ngrams: Set[Tuple[int, ...]],
    *,
    tag: str,
    seq_len: int = DEFAULT_CALIB_SEQ_LEN,
    max_tok_per_doc: int = DEFAULT_CALIB_SEQ_LEN,
    min_doc_tokens: int = 24,
    ngram_n: int = 8,
    salt: str = "kroq_v52_calib",
) -> List[List[int]]:
    """Deterministically hash-order docs, reject any doc/window hitting forbidden n-grams, and pack sequences."""
    ordered = sorted(
        docs,
        key=lambda s: hashlib.sha256(f"{salt}:{tag}:{s}".encode("utf-8")).hexdigest(),
    )
    seqs: List[List[int]] = []
    buf: List[int] = []
    n = int(ngram_n)
    for txt in ordered:
        ids = [int(x) for x in encode_fn(txt)][: int(max_tok_per_doc)]
        if len(ids) < int(min_doc_tokens):
            continue
        if forbidden_ngrams and len(ids) >= n:
            g_doc = {tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)}
            if g_doc & forbidden_ngrams:
                continue
        buf.extend(ids)
        while len(buf) >= seq_len and len(seqs) < n_seqs:
            cand = buf[:seq_len]
            buf = buf[seq_len:]
            if forbidden_ngrams and seq_len >= n:
                g_c = {tuple(cand[i : i + n]) for i in range(seq_len - n + 1)}
                if g_c & forbidden_ngrams:
                    continue
            seqs.append(cand)
        if len(seqs) >= n_seqs:
            break
    if len(seqs) < n_seqs:
        raise RuntimeError(f"Calibration bucket {tag!r} produced only {len(seqs)} < {n_seqs} clean sequences")
    return seqs


def build_multidomain_calib_pack(
    domain_docs: Mapping[str, Sequence[str]],
    encode_fn: Callable[[str], Sequence[int]],
    domain_seq_counts: Mapping[str, int] = V52_64K_DOMAIN_SEQ_COUNTS,
    *,
    forbidden_packs: Optional[Mapping[str, np.ndarray]] = None,
    seq_len: int = DEFAULT_CALIB_SEQ_LEN,
    min_doc_tokens: int = 24,
    ngram_n: int = 8,
    salt: str = "kroq_v52_calib",
) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
    """Build a round-robin multi-domain calibration token pack with automated 0/0 8-gram overlap guard."""
    forbid_sets: Dict[str, Set[Tuple[int, ...]]] = {}
    union_forbid: Set[Tuple[int, ...]] = set()
    if forbidden_packs:
        for name, arr in forbidden_packs.items():
            s = extract_ngrams(arr, n=ngram_n)
            forbid_sets[str(name)] = s
            union_forbid |= s

    buckets: List[Tuple[str, List[List[int]]]] = []
    for dom, n_seqs in domain_seq_counts.items():
        if int(n_seqs) <= 0:
            continue
        if dom not in domain_docs:
            raise KeyError(f"Missing calibration documents for domain {dom!r}")
        seqs = pack_leak_free_sequences(
            domain_docs[dom],
            encode_fn,
            int(n_seqs),
            union_forbid,
            tag=dom,
            seq_len=seq_len,
            max_tok_per_doc=seq_len,
            min_doc_tokens=min_doc_tokens,
            ngram_n=ngram_n,
            salt=salt,
        )
        buckets.append((dom, seqs))

    rr_seqs: List[List[int]] = []
    rr_doms: List[str] = []
    max_len = max((len(b) for _, b in buckets), default=0)
    for i in range(max_len):
        for dom, b in buckets:
            if i < len(b):
                rr_seqs.append(b[i])
                rr_doms.append(dom)

    ids_np = np.asarray(rr_seqs, dtype=np.int32)
    overlaps = verify_zero_ngram_overlap(ids_np, forbid_sets, n=ngram_n) if forbid_sets else {}
    total_seqs = int(ids_np.shape[0])
    calib_sha = hashlib.sha256(ids_np.tobytes()).hexdigest()
    provenance = {
        "schema": "kroq.v52.multidomain_calib_provenance.v1",
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_seqs": total_seqs,
        "seq_len": int(seq_len),
        "n_tokens": int(ids_np.size),
        "calib_sha256": calib_sha,
        "order": "round_robin_multidomain",
        "domain_seq_counts": {dn: len(b) for dn, b in buckets},
        "domain_token_counts": {dn: len(b) * int(seq_len) for dn, b in buckets},
        "domain_share_pct": {
            dn: round(100.0 * len(b) / float(max(1, total_seqs)), 2) for dn, b in buckets
        },
        "ngram_width": int(ngram_n),
        "forbidden_pack_overlaps": overlaps,
    }
    return ids_np, rr_doms, provenance


def compute_hessian_cond_diag(h_x: Optional[np.ndarray], *, min_diag: float = 1e-12) -> float:
    """Calibration-only diagonal condition ratio max(diag(H)) / min_live(diag(H)) with d > 1e-12 guard."""
    if h_x is None:
        return 1.0
    arr = np.asarray(h_x, dtype=np.float64)
    d = np.diag(arr) if arr.ndim == 2 else arr.reshape(-1)
    pos = d[np.isfinite(d) & (d > float(min_diag))]
    if pos.size == 0:
        return 1.0
    mn = float(np.min(pos))
    mx = float(np.max(pos))
    if mn <= 1e-30:
        return 1.0
    return float(mx / mn)


def adaptive_oas_params(
    m_tokens: Optional[float],
    k_dim: int,
    layer_name: str = "",
    *,
    oas_mode: str = "calibrated",
    min_alpha_override: Optional[float] = None,
    ridge_rel_override: Optional[float] = None,
) -> Tuple[bool, float, float]:
    """Calibrated diagonal-preserving OAS shrinkage floor (matches native C++ batch_prep_hdown_eb_oas_c).

    Returns (use_oas_diag, oas_alpha, ridge_rel).
    """
    mode = str(oas_mode).strip().lower()
    if mode == "none":
        return False, 0.0, 1e-4
    if mode == "oas_only":
        return True, 0.0, float(ridge_rel_override if ridge_rel_override is not None else 1e-4)
    if mode == "fixed":
        ma = float(min_alpha_override if min_alpha_override is not None else 0.55)
        rr = float(ridge_rel_override if ridge_rel_override is not None else 1e-4)
        return True, ma, rr
    if mode == "calibrated":
        m = float(m_tokens) if (m_tokens is not None and m_tokens > 0) else 8192.0
        ratio = m / float(max(int(k_dim), 1))
        min_alpha = float(min(0.08, max(0.005, 0.06 / max(ratio, 0.25))))
        ridge_rel = 1e-4
        if min_alpha_override is not None:
            min_alpha = float(min_alpha_override)
        if ridge_rel_override is not None:
            ridge_rel = float(ridge_rel_override)
        return True, float(min(1.0, max(0.0, min_alpha))), float(max(ridge_rel, 1e-8))
    if mode == "adaptive":
        m = float(m_tokens) if (m_tokens is not None and m_tokens > 0) else 4096.0
        ratio = m / float(max(int(k_dim), 1))
        is_oproj = ("o_proj" in layer_name) or ("out_proj" in layer_name)
        if is_oproj and ratio >= 1.5:
            min_alpha = float(np.interp(ratio, [1.5, 3.0, 6.0, 12.0], [0.25, 0.20, 0.12, 0.05]))
            ridge_rel = 0.05 if ratio < 4.0 else 0.01
        else:
            min_alpha = float(np.interp(ratio, [0.5, 2.0, 6.0, 16.0], [0.35, 0.20, 0.10, 0.04]))
            ridge_rel = 0.025 if ratio < 4.0 else 0.005
        return True, float(min(1.0, max(0.0, min_alpha))), float(ridge_rel)
    raise ValueError(f"Unsupported oas_mode={oas_mode!r}")


def apply_oas_shrinkage_and_cond_guard(
    h_x: Optional[np.ndarray],
    *,
    oas_mode: str = "calibrated",
    oas_n_tokens: int = 65536,
    k_in: Optional[int] = None,
    layer_name: str = "",
    sigma_reg: float = DEFAULT_SIGMA_REG,
    cond_diag_thresh: float = 5000.0,
    ill_cond_damp: float = 0.05,
) -> Tuple[Optional[np.ndarray], float, Dict[str, Any]]:
    """Apply diagonal-preserving OAS shrinkage and cond_diag guard (v5.1/v5.2 default sigma_reg=0.025)."""
    mode = str(oas_mode or "none").strip().lower()
    if mode not in ("none", "adaptive", "calibrated"):
        raise ValueError(f"Unsupported oas_mode={oas_mode!r}; expected 'none', 'adaptive', or 'calibrated'")
    eff_sigma = float(sigma_reg)
    if h_x is None or mode == "none":
        return h_x, eff_sigma, {
            "oas_mode": mode,
            "oas_alpha": 0.0,
            "cond_diag": None,
            "cond_diag_guard_triggered": False,
            "sigma_reg_eff": eff_sigma,
        }

    h_arr = np.asarray(h_x, dtype=np.float32)
    h_sym = 0.5 * (h_arr + h_arr.T)
    k_eff = int(k_in) if (k_in is not None and int(k_in) > 0) else int(h_sym.shape[0])
    _, oas_alpha, _ = adaptive_oas_params(float(oas_n_tokens), k_eff, layer_name=layer_name, oas_mode=mode)
    cond_diag = compute_hessian_cond_diag(h_sym)
    triggered = bool(cond_diag > float(cond_diag_thresh))
    if mode == "calibrated":
        eff_sigma = min(eff_sigma, 0.005)
        if cond_diag > 1e5:
            eff_sigma = max(eff_sigma, 0.010)
            triggered = True
        else:
            triggered = False
    elif triggered:
        eff_sigma = max(eff_sigma, float(ill_cond_damp))

    d = np.diag(h_sym).copy()
    h_out = (1.0 - float(oas_alpha)) * h_sym
    np.fill_diagonal(h_out, d)
    return h_out.astype(np.float32), float(eff_sigma), {
        "oas_mode": mode,
        "oas_alpha": float(oas_alpha),
        "cond_diag": float(cond_diag),
        "cond_diag_guard_triggered": triggered,
        "sigma_reg_eff": float(eff_sigma),
    }


def pack_upper_tri_fp16(h_mat: np.ndarray) -> Tuple[np.ndarray, float]:
    """Pack a symmetric [D, D] matrix into normalized FP16 upper triangle + float32 scale."""
    h = np.asarray(h_mat, dtype=np.float32)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValueError(f"pack_upper_tri_fp16 expected square 2D matrix, got shape {h.shape}")
    if not np.all(np.isfinite(h)):
        raise ValueError("pack_upper_tri_fp16 rejected non-finite (NaN/Inf) matrix")
    h = 0.5 * (h + h.T)
    amax = float(np.max(np.abs(h))) if h.size else 0.0
    scale = max(amax / 32768.0, 1e-12)
    tri_idx = np.triu_indices(h.shape[0])
    tri_u16 = (h[tri_idx] / np.float32(scale)).astype(np.float16).view(np.uint16).copy()
    return tri_u16, float(scale)


def unpack_upper_tri_fp16(triu_u16: np.ndarray, scale: float, dim: int) -> np.ndarray:
    """Reconstruct a symmetric [D, D] float32 matrix from packed FP16 upper triangle + scale."""
    tri_f32 = np.asarray(triu_u16, dtype=np.uint16).view(np.float16).astype(np.float32) * np.float32(scale)
    out = np.zeros((int(dim), int(dim)), dtype=np.float32)
    tri_idx = np.triu_indices(int(dim))
    out[tri_idx] = tri_f32
    out = out + np.triu(out, 1).T
    return out


class UpperTriHessianAccumulator:
    """Streaming FP64 H_x / H_lmhead accumulator exporting compact FP16 upper-tri caches."""

    def __init__(self, dim: int) -> None:
        self.dim = int(dim)
        if self.dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        self._gram = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.n_tokens = 0

    def update(self, activations: np.ndarray) -> None:
        x = np.asarray(activations, dtype=np.float64).reshape(-1, self.dim)
        if x.shape[0] == 0:
            return
        if not np.all(np.isfinite(x)):
            raise ValueError("Non-finite calibration activations rejected fail-closed")
        self._gram += x.T @ x
        self.n_tokens += int(x.shape[0])

    def finalize(self) -> Dict[str, Any]:
        if self.n_tokens <= 0:
            raise ValueError("Cannot finalize empty UpperTriHessianAccumulator (0 tokens observed)")
        h_f64 = 0.5 * (self._gram + self._gram.T) / float(self.n_tokens)
        h_f32 = h_f64.astype(np.float32)
        triu_u16, scale = pack_upper_tri_fp16(h_f32)
        return {
            "H": h_f32,
            "n_tokens": self.n_tokens,
            "trace": float(np.trace(h_f64)),
            "cond_diag": compute_hessian_cond_diag(h_f32),
            "triu_u16": triu_u16,
            "scale": scale,
        }
