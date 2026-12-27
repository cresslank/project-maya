"""tools/ds4/dspine2_ref.py - Pure PyTorch/NumPy reference oracle for DeepSeek-V4.1 DSpine2 (B=8).

Mirrors Tencent/DSpine `sglang_dspine/deepseek_v4/runtime.py` and `deepseek_v4_dspine2.py` exactly:
  1. `aux_hidden_fusion(h_l40, aux_taps[4])` (eps=1e-20)
  2. `project_hybrid_swa_stage(fused_hidden, pos, freqs_comp)` (eps=1e-20, residual, BF16 sum with kKvFp8 L37..39.win)
  3. `union_l32_l36(l36, l32, target_k=768)`
  4. `slot0_entry(raw_slot0, mask_embed, anchor_prev_hidden, anchor_pos)`
     (mtp_fusion eps=1e-20 -> slot_conv rms(slot0_fused) -> ctx_slot_init eps=1e-20 rms(raw_slot0) -> 4-stream expand)
  5. `attend_shared_kv(q, swa_ring, glob_kv, draft_kv, sinks, causal=True)` + inverse freqs_comp RoPE
  6. `spine_hop(h_pre, anchor_id, hop, ...)` (eps=1e-6, Top-16 sharp softmax, 8-head causal ALiBi, recurrence,
     protect_slot0=True, mHC 4-stream lift)
  7. `tail_walk(h_base, p1_cands, s0_cands, s0_vals, embed, lm_head)` (eps=1e-6, hoisted h_base[:, 1:],
     tail_scales[1], RMS align clamp_min(1e-8))

Can be imported for synthetic unit-test fixture generation or run directly on a packed/HF checkpoint.
"""
from __future__ import annotations

import numpy as np

ALIBI_8_SLOPES = np.array([0.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0], dtype=np.float32)

E4M3_LUT = np.zeros(256, dtype=np.float32)
for _c in range(256):
    _s, _e, _m = _c >> 7, (_c >> 3) & 15, _c & 7
    _v = np.nan if (_e == 15 and _m == 7) else ((_m / 8.0) * 2.0 ** -6 if _e == 0 else (1.0 + _m / 8.0) * 2.0 ** (_e - 7))
    E4M3_LUT[_c] = -_v if _s else _v

E2M1_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def round_bf16(x: np.ndarray) -> np.ndarray:
    """Float32 -> nearest-even BF16 -> Float32."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)) << np.uint32(16)
    return r.view(np.float32)


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    xf = x.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(eps))
    return (xf * inv * w.astype(np.float32)).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    return (1.0 / (1.0 + np.exp(-np.clip(xf, -88.0, 88.0)))).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    return xf * sigmoid(xf)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xf = x.astype(np.float32)
    m = np.max(xf, axis=axis, keepdims=True)
    e = np.exp(xf - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def build_alibi_slopes(num_heads: int) -> np.ndarray:
    if num_heads == 8:
        return ALIBI_8_SLOPES.copy()
    if num_heads <= 1:
        return np.array([0.5], dtype=np.float32)
    return np.linspace(0.0, 4.0, num_heads, dtype=np.float32)


def rope_apply(x: np.ndarray, freqs_row: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Apply complex RoPE (matching Maya Finish convention: trailing rd dims, interleaved pairs)."""
    rd = freqs_row.shape[-1] * 2
    out = x.astype(np.float32).copy()
    xr = out[..., -rd:]
    x0 = xr[..., 0::2]
    x1 = xr[..., 1::2]
    c = np.cos(freqs_row).astype(np.float32)
    s = np.sin(freqs_row).astype(np.float32)
    if inverse:
        s = -s
    out[..., -rd::2] = x0 * c - x1 * s
    out[..., -rd + 1::2] = x0 * s + x1 * c
    return out


def dequant_kv_fp8_row(row: np.ndarray, hd: int) -> np.ndarray:
    """Decode Maya kKvFp8 row: [hd E4M3 bytes][hd/32 UE8M0 scale bytes]."""
    q = row[:hd]
    sc = row[hd:hd + hd // 32].astype(np.int32)
    s = np.ldexp(np.float32(1.0), sc - 127)
    s = np.repeat(s, 32)
    return E4M3_LUT[q] * s


def dequant_kv_fp4_row(row: np.ndarray, hd: int) -> np.ndarray:
    """Decode Maya kKvFp4 row: [hd/2 packed E2M1 bytes][hd/16 E4M3 scale bytes]."""
    q = row[:hd // 2]
    sb = row[hd // 2:hd // 2 + hd // 16]
    lo = E2M1_LUT[q & 0xF]
    hi = E2M1_LUT[q >> 4]
    vals = np.empty(hd, dtype=np.float32)
    vals[0::2] = lo
    vals[1::2] = hi
    sc = np.repeat(E4M3_LUT[sb], 16)
    return vals * sc


def quant_row_fp8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rowwise E4M3 FP8 quantization matching ds4_dspine2.cu (max_abs / 448.0)."""
    wf = w.astype(np.float32)
    amax = np.max(np.abs(wf), axis=-1, keepdims=True)
    scale = np.maximum(amax, 1e-12) / np.float32(448.0)
    q_f = np.clip(wf / scale, -448.0, 448.0)
    # Nearest E4M3 LUT lookup (256 entries, skip NaNs 0x7F/0xFF)
    valid = np.isfinite(E4M3_LUT)
    lut_v = E4M3_LUT[valid]
    lut_i = np.nonzero(valid)[0].astype(np.uint8)
    out = np.empty(wf.shape, dtype=np.uint8)
    for r in range(wf.shape[0]):
        idx = np.argmin(np.abs(q_f[r, :, None] - lut_v[None, :]), axis=-1)
        out[r] = lut_i[idx]
    return out, scale.squeeze(-1).astype(np.float32)


def aux_hidden_fusion(h_l40: np.ndarray, aux_taps: np.ndarray, aux_norms: list[np.ndarray],
                      l40_norm: np.ndarray, down_w: np.ndarray, gate_w: np.ndarray,
                      gate_b: np.ndarray, up_w: np.ndarray, eps: float = 1e-20) -> np.ndarray:
    """aux_taps: [n, 4, D], h_l40: [n, D] -> fused_h [n, D] BF16-rounded F32."""
    aux_cat = np.concatenate([rms_norm(aux_taps[:, i, :], aux_norms[i], eps) for i in range(len(aux_norms))], axis=-1)
    a_lat = silu(aux_cat @ down_w.T)
    l40_n = rms_norm(h_l40, l40_norm, eps)
    g = sigmoid(l40_n @ gate_w.T + gate_b)
    delta = (a_lat * g) @ up_w.T
    return round_bf16(h_l40.astype(np.float32) + delta)


def project_hybrid_swa_stage(fused_h: np.ndarray, target_k_bf16: np.ndarray, pos: np.ndarray,
                             freqs_comp: np.ndarray, swa_in_norm: np.ndarray, swa_wkv: np.ndarray,
                             swa_kv_norm: np.ndarray, swa_gate: np.ndarray, eps: float = 1e-20) -> np.ndarray:
    """Residual Hybrid Own-SWA-128 stage commit (no FP8 re-quantization; 1D freqs_comp [rd/2])."""
    x = rms_norm(fused_h, swa_in_norm, eps)
    k = rms_norm(x @ swa_wkv.T, swa_kv_norm, eps) * swa_gate.astype(np.float32)
    out = np.empty_like(k, dtype=np.float32)
    for i in range(fused_h.shape[0]):
        p = float(max(0, int(pos[i])))
        fr = (p * freqs_comp.astype(np.float32)) if freqs_comp.ndim == 1 else freqs_comp[int(p)]
        out[i] = rope_apply(k[i], fr, inverse=False)
    return round_bf16(target_k_bf16.astype(np.float32) + out)


def union_l32_l36(l36: np.ndarray, l32: np.ndarray, target_k: int = 768) -> np.ndarray:
    """Order-preserving union of L36 slots followed by novel L32 slots up to target_k, padded with -1."""
    bs, base_k = l36.shape
    out = np.full((bs, target_k), -1, dtype=np.int32)
    for b in range(bs):
        seen = set()
        k_copy = min(base_k, target_k)
        for i in range(k_copy):
            v = int(l36[b, i])
            out[b, i] = v
            if v >= 0:
                seen.add(v)
        w = base_k
        for i in range(l32.shape[1]):
            if w >= target_k:
                break
            v = int(l32[b, i])
            if v >= 0 and v not in seen:
                seen.add(v)
                out[b, w] = v
                w += 1
    return out


def slot0_entry(raw_slot0: np.ndarray, mask_embed: np.ndarray, anchor_prev_h: np.ndarray,
                anchor_pos: np.ndarray, block_size: int, hc_mult: int,
                mtp_enorm: np.ndarray, mtp_hnorm: np.ndarray, mtp_eh_proj: np.ndarray, mtp_gate: np.ndarray,
                slot_embed: np.ndarray,
                ctx_enorm: np.ndarray, ctx_hnorm: np.ndarray, ctx_down: np.ndarray, ctx_up: list[np.ndarray],
                eps: float = 1e-20) -> np.ndarray:
    """Returns 4-stream expanded entry [bs, block_size, hc_mult, D] float32 (BF16-rounded)."""
    bs, D = raw_slot0.shape
    valid = (anchor_pos > 0).astype(np.float32)[:, None]

    # 1. MTPFusionSlot0
    e = rms_norm(raw_slot0, mtp_enorm, eps)
    h = rms_norm(anchor_prev_h, mtp_hnorm, eps)
    eh = np.concatenate([e, h], axis=-1)
    delta_mtp = (eh @ mtp_eh_proj.T) * mtp_gate.astype(np.float32) * valid
    s0 = round_bf16(raw_slot0.astype(np.float32) + delta_mtp)

    # 2. SlotEmbedOnlyInference (uses fused slot-0 RMS!)
    fused_rms = np.sqrt(np.maximum(np.mean(s0 * s0, axis=-1, keepdims=True), 1e-6))
    slots = np.empty((bs, block_size, D), dtype=np.float32)
    slots[:, 0, :] = s0
    for s in range(1, block_size):
        slots[:, s, :] = round_bf16(mask_embed.astype(np.float32)[None, :] +
                                    fused_rms * slot_embed[:, s - 1].astype(np.float32)[None, :])

    # 3. ContextAwareSlotInitInference (uses RAW slot-0 RMS!)
    raw_rms = np.sqrt(np.maximum(np.mean(raw_slot0.astype(np.float32) ** 2, axis=-1, keepdims=True), 1e-6))
    ce = rms_norm(raw_slot0, ctx_enorm, eps)
    ch = rms_norm(anchor_prev_h, ctx_hnorm, eps) * valid
    ceh = np.concatenate([ce, ch], axis=-1)
    lat = silu(ceh @ ctx_down.T)
    rank = ctx_up[0].shape[1]
    lat = lat.reshape(bs, len(ctx_up), rank)
    for s in range(1, block_size):
        cd = round_bf16(lat[:, s - 1, :]) @ ctx_up[s - 1].T
        slots[:, s, :] = round_bf16(slots[:, s, :] + raw_rms * cd)

    # 4. Expand to hc_mult streams
    return np.repeat(slots[:, :, None, :], hc_mult, axis=2)


def attend_shared_kv(q: np.ndarray, win_kv: np.ndarray, win_vis: np.ndarray,
                     glob_kv: np.ndarray, glob_vis: np.ndarray,
                     draft_kv: np.ndarray, sinks: np.ndarray, causal: bool = True) -> np.ndarray:
    """q: [bs, B, heads, HD], win_kv: [bs, W, HD], glob_kv: [bs, K, HD], draft_kv: [bs, B, HD], sinks: [heads]."""
    bs, B, nh, hd = q.shape
    W = win_kv.shape[1]
    K = glob_kv.shape[1]
    keys = np.concatenate([win_kv, glob_kv, draft_kv], axis=1).astype(np.float32)  # [bs, W+K+B, HD]
    scale = np.float32(1.0 / np.sqrt(float(hd)))
    out = np.zeros_like(q, dtype=np.float32)
    for b in range(bs):
        for i in range(B):
            for h in range(nh):
                sc = (keys[b] @ q[b, i, h].astype(np.float32)) * scale
                sc[:W] = np.where(win_vis[b], sc[:W], -np.inf)
                sc[W:W + K] = np.where(glob_vis[b], sc[W:W + K], -np.inf)
                if causal:
                    for j in range(i + 1, B):
                        sc[W + K + j] = -np.inf
                full = np.concatenate([sc, np.array([sinks[h]], dtype=np.float32)])
                p = softmax(full)[:-1]
                out[b, i, h] = p @ keys[b]
    return out


def spine_hop(h_pre: np.ndarray, anchor_ids: np.ndarray, hop: int,
              full_embed: np.ndarray, emb_core: np.ndarray, lm_core: np.ndarray,
              read_norm: np.ndarray, read_gate: np.ndarray, read_down: np.ndarray, read_up: np.ndarray,
              emb_norm: np.ndarray, state_norm: np.ndarray,
              spine_q: np.ndarray, spine_k: np.ndarray, spine_v: np.ndarray,
              write_proj: np.ndarray, read_res_scale: float, raw_inv_temp: float, write_scale: float,
              rec_gate_bias: np.ndarray | None, u_prev: np.ndarray | None,
              top_m: int = 16, spine_heads: int = 8, eps: float = 1e-6,
              protect_slot0: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Reference for Pre-MoE 2-Hop Top-16 Sharp Soft-Token Spine hop."""
    bs, B, D = h_pre.shape
    spine_dim = spine_q.shape[0]
    hdim = spine_dim // spine_heads

    # 1. Layer-to-lexical SwiGLU translator on sender slots 0..B-2
    h_snd = h_pre[:, :-1, :]
    hn_s = rms_norm(h_snd, read_norm, eps)
    g = hn_s @ read_gate.T
    d = hn_s @ read_down.T
    act = round_bf16(silu(g) * d)
    up_out = act @ read_up.T
    h_q = round_bf16(hn_s + np.float32(read_res_scale) * up_out)

    # 2. Core shortlist + Top-16 sharp softmax (smaller index wins ties)
    logits = h_q @ lm_core.T  # [bs, B-1, core_k]
    m = min(top_m, logits.shape[-1])
    beta = float(0.5 + 11.5 * float(sigmoid(np.array(raw_inv_temp, dtype=np.float32))))
    e_pred = np.empty((bs, B - 1, D), dtype=np.float32)
    for b in range(bs):
        for s in range(B - 1):
            row = logits[b, s]
            # Stable argsort with smaller index winning ties
            idx = np.argsort(-row, kind="stable")[:m]
            p = softmax(row[idx] * np.float32(beta))
            e_pred[b, s] = round_bf16(p @ emb_core[idx].astype(np.float32))

    e_slot0 = full_embed[np.clip(anchor_ids, 0, full_embed.shape[0] - 1)].astype(np.float32)[:, None, :]
    e_in = np.concatenate([e_slot0, e_pred], axis=1)
    en = rms_norm(e_in, emb_norm, eps)

    # 3. 8-head causal ALiBi prefix attention + recurrence
    sn = rms_norm(h_pre, state_norm, eps)
    q = (sn @ spine_q.T).reshape(bs, B, spine_heads, hdim)
    k = (en @ spine_k.T).reshape(bs, B, spine_heads, hdim)
    v = (en @ spine_v.T).reshape(bs, B, spine_heads, hdim)
    slopes = build_alibi_slopes(spine_heads)
    scale = np.float32(1.0 / np.sqrt(float(hdim)))
    msg = np.zeros((bs, B, spine_dim), dtype=np.float32)
    for b in range(bs):
        for h in range(spine_heads):
            for i in range(B):
                sc = np.full(B, -np.inf, dtype=np.float32)
                for j in range(i + 1):
                    sc[j] = np.dot(q[b, i, h], k[b, j, h]) * scale - slopes[h] * float(i - j)
                p = softmax(sc)
                msg[b, i, h * hdim:(h + 1) * hdim] = p[:i + 1] @ v[b, :i + 1, h]

    if hop >= 1:
        rg = sigmoid(rec_gate_bias)[None, None, :]
        u_next = rg * u_prev.astype(np.float32) + msg
    else:
        u_next = msg

    # 4. RMS-scaled write (slot 0 protected)
    h_post = h_pre.astype(np.float32).copy()
    if protect_slot0:
        u_w = round_bf16(u_next[:, 1:, :])
        w_out = u_w @ write_proj.T
        rms_h = np.sqrt(np.maximum(np.mean(h_pre[:, 1:, :].astype(np.float32) ** 2, axis=-1, keepdims=True), 1e-6))
        delta = round_bf16(rms_h * np.float32(write_scale) * w_out)
        h_post[:, 1:, :] = round_bf16(h_pre[:, 1:, :].astype(np.float32) + delta)
    else:
        u_w = round_bf16(u_next)
        w_out = u_w @ write_proj.T
        rms_h = np.sqrt(np.maximum(np.mean(h_pre.astype(np.float32) ** 2, axis=-1, keepdims=True), 1e-6))
        delta = round_bf16(rms_h * np.float32(write_scale) * w_out)
        h_post = round_bf16(h_pre.astype(np.float32) + delta)
    return h_post, u_next


def tail_walk(h_base: np.ndarray, p1_cands: np.ndarray, s0_cands: np.ndarray, s0_vals: np.ndarray,
              full_embed: np.ndarray, lm_head: np.ndarray,
              tail_h_norm: np.ndarray, tail_embed_norm: np.ndarray,
              tail_gate_proj: np.ndarray, tail_up_proj: np.ndarray, tail_down_proj: np.ndarray,
              tail_scale_1: float, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Autoregressive 7-step hoisted Single-Vocab E 1-Hop SwiGLU Tail walk (greedy)."""
    bs, B, D = h_base.shape
    K = p1_cands.shape[-1]
    out_toks = np.empty((bs, B), dtype=np.int32)
    out_scores = np.empty((bs, B, K), dtype=np.float32)

    out_scores[:, 0, :] = s0_vals.astype(np.float32)
    y_prev = s0_cands[:, 0].astype(np.int32)
    out_toks[:, 0] = y_prev

    h_slots = h_base[:, 1:, :].astype(np.float32)
    rms_base = np.sqrt(np.maximum(np.mean(h_slots * h_slots, axis=-1, keepdims=True), 1e-8))
    hn = rms_norm(h_slots, tail_h_norm, eps)
    wg_h, wg_e = tail_gate_proj[:, :D], tail_gate_proj[:, D:]
    wu_h, wu_e = tail_up_proj[:, :D], tail_up_proj[:, D:]
    g_h_all = hn @ wg_h.T
    u_h_all = hn @ wu_h.T

    for j in range(1, B):
        e_prev = full_embed[np.clip(y_prev, 0, full_embed.shape[0] - 1)].astype(np.float32)
        en = rms_norm(e_prev, tail_embed_norm, eps)
        g = round_bf16(g_h_all[:, j - 1, :] + en @ wg_e.T)
        u = round_bf16(u_h_all[:, j - 1, :] + en @ wu_e.T)
        act = round_bf16(silu(g) * u)
        down_out = act @ tail_down_proj.T
        m = round_bf16(h_base[:, j, :].astype(np.float32) + np.float32(tail_scale_1) * down_out)
        rms_corr = np.sqrt(np.maximum(np.mean(m * m, axis=-1, keepdims=True), 1e-8))
        h_corr = round_bf16(m * (rms_base[:, j - 1, :] / rms_corr))
        next_y = np.empty(bs, dtype=np.int32)
        for b in range(bs):
            cands = p1_cands[b, j - 1]
            sc = lm_head[cands].astype(np.float32) @ h_corr[b]
            out_scores[b, j] = sc
            pick = int(np.argmax(sc))
            next_y[b] = int(cands[pick])
        y_prev = next_y
        out_toks[:, j] = y_prev
    return out_toks, out_scores
