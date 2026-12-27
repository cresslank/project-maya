#!/usr/bin/env python3
# Project Maya - qwen4moe
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Pure-NumPy oracle for Qwen4-35B-A3B DSpine2 (tencent/Qwen4-35B-A3B-DSpine2-b8).

Follows dspine_mlx/qwen4/drafter.py verbatim using NumPy only (no PyTorch/MLX required).
Supports verifying real checkpoint tensors on deterministic synthetic target inputs and
emitting a compact binary fixture for tests/qwen4moe/test_dspine2.cpp.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

H = 2048
B = 7
FFN = 6144
NQ = 16
NKV = 2
HD = 256
RD = 64
GHK = 16
GHV = 32
GD = 128
GKD = GHK * GD
GVD = GHV * GD
KC = 8192
TOPM = 16
SD = 512
SH = 8
TFFN = 4096
EPS = 1e-6
THETA = 10_000_000.0


def f32_to_bf16_f32(x: np.ndarray) -> np.ndarray:
    """Round FP32 array to BF16 (round-to-nearest-even) and return as FP32."""
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    # NaN safety: keep quiet NaN payload if exponent all 1s and mantissa nonzero
    is_nan = ((u & np.uint32(0x7F800000)) == np.uint32(0x7F800000)) & ((u & np.uint32(0x007FFFFF)) != 0)
    out = np.where(is_nan, (u | np.uint32(0x00400000)) & np.uint32(0xFFFF0000), rounded & np.uint32(0xFFFF0000))
    return out.view(np.float32)


def load_safetensors(path: Path) -> Dict[str, np.ndarray]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        hdr.pop("__metadata__", None)
        raw = np.memmap(path, dtype=np.uint8, mode="r")
        out: Dict[str, np.ndarray] = {}
        for k, v in hdr.items():
            name = k[6:] if k.startswith("model.") else k
            a0, a1 = v["data_offsets"]
            dt = v["dtype"]
            sh = tuple(v["shape"])
            buf = raw[base + a0 : base + a1]
            if dt == "BF16":
                arr = (buf.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(sh)
            elif dt == "F32":
                arr = buf.view(np.float32).reshape(sh)
            elif dt == "I64":
                arr = buf.view(np.int64).reshape(sh)
            else:
                raise ValueError(f"Unsupported dtype {dt} for {k}")
            out[name] = np.array(arr, copy=False)
        return out


def rms(x: np.ndarray, w: np.ndarray | None, eps: float = EPS, one_plus: bool = False) -> np.ndarray:
    xf = x.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(eps))
    y = xf * inv
    if w is not None:
        ww = (1.0 + w.astype(np.float32)) if one_plus else w.astype(np.float32)
        y = y * ww
    return f32_to_bf16_f32(y)


def lin(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return f32_to_bf16_f32(x.astype(np.float32) @ w.astype(np.float32).T)


def sigmoid(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    return (1.0 / (1.0 + np.exp(-np.clip(xf, -80.0, 80.0)))).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    return xf * sigmoid(xf)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xf = x.astype(np.float32)
    m = np.max(xf, axis=axis, keepdims=True)
    e = np.exp(xf - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def conv2(x: np.ndarray, a0: np.ndarray, a1: np.ndarray, base: np.ndarray) -> np.ndarray:
    rows, h = x.shape
    xb = x.reshape(rows, 128, h // 128).astype(np.float32)
    prev = np.concatenate([np.zeros_like(xb[:1]), xb[:-1]], axis=0)
    b0 = base[0].reshape(1, 128, -1).astype(np.float32)
    b1 = base[1].reshape(1, 128, -1).astype(np.float32)
    y = (b0 + a0[..., None].astype(np.float32)) * xb + (b1 + a1[..., None].astype(np.float32)) * prev
    return f32_to_bf16_f32(y).reshape(rows, h)


def run_oracle(
    sd: Dict[str, np.ndarray],
    anchor: int,
    anc_pos: int,
    h_prev: np.ndarray,
    aux_prev: np.ndarray,
    qsa_kv: list[Tuple[np.ndarray, np.ndarray]],
    gdn_state: Dict[int, np.ndarray],
    gdn_bnd_x: Dict[int, np.ndarray],
    embed_fn,
    head_fn,
    k_cand: int = 1024,
) -> Dict[str, np.ndarray]:
    def W(k: str) -> np.ndarray:
        return sd[k].astype(np.float32)

    raw_e = f32_to_bf16_f32(embed_fn(anchor))
    hp = f32_to_bf16_f32(h_prev.reshape(H))
    aux = f32_to_bf16_f32(aux_prev.reshape(5, H))
    aux_cat = np.concatenate([rms(aux[i], W(f"aux_fusion.norms.{i}.weight")) for i in range(5)], axis=-1)
    aux_lat = f32_to_bf16_f32(silu(lin(aux_cat, W("aux_fusion.down.weight"))))
    h_fused = f32_to_bf16_f32(hp + lin(aux_lat, W("aux_fusion.up.weight")))

    e_sq = float(np.mean(raw_e * raw_e))
    anc_rms = np.float32(math.sqrt(max(e_sq, 1e-6)))
    e_inv = np.float32(1.0 / math.sqrt(e_sq + EPS))
    e_n_mtp = f32_to_bf16_f32(raw_e * e_inv * W("mtp_slot0.enorm.weight"))
    e_n_si = f32_to_bf16_f32(raw_e * e_inv * W("slot_init.enorm.weight"))
    h_n_mtp = rms(h_fused, W("mtp_slot0.hnorm.weight"))
    h_n_si = rms(h_fused, W("slot_init.hnorm.weight"))

    mtp_eh = f32_to_bf16_f32(W("mtp_slot0.eh_proj.weight") * W("mtp_slot0.gate")[:, None])
    mtp_delta = lin(np.concatenate([e_n_mtp, h_n_mtp]), mtp_eh)
    si_lat = f32_to_bf16_f32(silu(lin(np.concatenate([e_n_si, h_n_si]), W("slot_init.down.weight")))).reshape(6, -1)
    tail_delta = f32_to_bf16_f32(np.einsum("jr,jrh->jh", si_lat, W("slot_init.up")))

    taps6 = np.concatenate([aux, hp[None]], axis=0)
    base_ctx = lin(taps6.reshape(6 * H), W("context_proj.weight"))
    probs_5x6 = softmax(W("layer_fusion_weights"), axis=-1)
    res_ctx = f32_to_bf16_f32(probs_5x6 @ taps6)
    ctx5 = rms(f32_to_bf16_f32(base_ctx[None] + res_ctx), W("context_norm.weight"))
    ctx_delta = [
        lin(ctx5[l], f32_to_bf16_f32(W(f"layers.{l}.ctx_inject_proj.weight") * W(f"layers.{l}.ctx_inject_gate")[:, None]))
        for l in range(5)
    ]

    h0 = f32_to_bf16_f32(raw_e + mtp_delta)
    hs = f32_to_bf16_f32(anc_rms * (W("slot_init.slot_embed") + tail_delta))
    h = np.concatenate([h0[None], hs], axis=0)
    h = f32_to_bf16_f32(h + ctx_delta[0][None])
    trace: Dict[str, np.ndarray] = {"h0": h.copy()}
    hn = rms(h, W("layers.0.input_layernorm.weight"))

    inv_freq = 1.0 / (THETA ** (np.arange(0, RD, 2, dtype=np.float32) / float(RD)))
    ang = (anc_pos + np.arange(B, dtype=np.float32))[:, None] * inv_freq[None, :]
    cos_t, sin_t = np.cos(ang), np.sin(ang)

    def qk_prep(x, nw, sc):
        xn = rms(x, nw, one_plus=True)
        half = RD // 2
        x1, x2 = xn[..., :half], xn[..., half : 2 * half]
        c, s = cos_t[:, None, :], sin_t[:, None, :]
        r1 = f32_to_bf16_f32(x1 * c - x2 * s)
        r2 = f32_to_bf16_f32(x2 * c + x1 * s)
        rest = xn[..., 2 * half :]
        if sc is not None:
            sc16 = f32_to_bf16_f32(1.0 + sc)
            r1 = f32_to_bf16_f32(r1 * sc16[None, :, :half])
            r2 = f32_to_bf16_f32(r2 * sc16[None, :, half : 2 * half])
            rest = f32_to_bf16_f32(rest * sc16[None, :, 2 * half :])
        return np.concatenate([r1, r2, rest], axis=-1)

    core_ids = sd["bridge.core_ids"].astype(np.int32)
    emb_core = np.stack([f32_to_bf16_f32(embed_fn(int(i))) for i in core_ids], axis=0)
    slopes = np.array([-0.25 * (2.0 ** (i / (SH - 1))) for i in range(SH)], dtype=np.float32)
    ar_b = np.arange(B)
    qsp_alibi = slopes[:, None, None] * np.maximum(ar_b[:, None] - ar_b[None, :], 0).astype(np.float32)[None]
    causal_b = ar_b[None, :] <= ar_b[:, None]
    gdn_map = [None, None, 34, 34, 38]
    gdn_modes = ["none", "none", "readonly", "inblock_wy", "inblock_wy"]

    for li in range(5):
        p = f"layers.{li}"
        res_attn = h
        ak = lin(hn, W(f"{p}.attn_conv.kernel_projection.weight"))
        ab = W(f"{p}.attn_conv.base_kernel")
        hn_conv = conv2(hn, ak[:, 0:128], ak[:, 128:256], ab[0])

        qg = lin(hn_conv, W(f"{p}.qsa_reader.q_proj.weight")).reshape(B, NQ, 2 * HD)
        q_raw, gate = qg[..., :HD], qg[..., HD:]
        k_blk = qk_prep(lin(hn_conv, W(f"{p}.qsa_reader.k_proj.weight")).reshape(B, NKV, HD), W(f"{p}.qsa_reader.k_norm.weight"), None)
        v_blk = lin(hn_conv, W(f"{p}.qsa_reader.v_proj.weight")).reshape(B, NKV, HD)
        q = qk_prep(q_raw, W(f"{p}.qsa_reader.q_norm.weight"), W(f"{p}.qsa_reader.q_scale"))
        gqa = NQ // NKV
        qf = q.reshape(B, NKV, gqa, HD)
        scale = np.float32(1.0 / math.sqrt(HD))
        s_blk = np.einsum("ikgd,jkd->kgij", qf, k_blk) * scale
        s_blk = np.where(causal_b[None, None], s_blk, -np.inf)
        m_blk = np.max(s_blk, axis=-1, keepdims=True)
        lse_blk = m_blk[..., 0] + np.log(np.sum(np.exp(s_blk - m_blk), axis=-1))
        o_blk = np.einsum("kgij,jkd->kgid", np.exp(s_blk - lse_blk[..., None]), v_blk)

        kp, vp = qsa_kv[li]
        qb = f32_to_bf16_f32(q * scale).reshape(B, NKV, gqa, HD)
        s_pre = np.einsum("ikgd,knd->kgin", qb, f32_to_bf16_f32(kp))
        m_pre = np.max(s_pre, axis=-1, keepdims=True)
        lse_pre = m_pre[..., 0] + np.log(np.sum(np.exp(s_pre - m_pre), axis=-1))
        p_pre = f32_to_bf16_f32(np.exp(s_pre - lse_pre[..., None]))
        o_pre = np.einsum("kgin,knd->kgid", p_pre, f32_to_bf16_f32(vp))
        lse_kv = np.logaddexp(lse_pre, lse_blk)
        sink = W(f"{p}.qsa_reader.sink_logits").reshape(NKV, gqa)[..., None]
        lse_all = np.logaddexp(lse_kv, sink)
        o = np.exp(lse_blk - lse_all)[..., None] * o_blk + np.exp(lse_pre - lse_all)[..., None] * o_pre
        ao_heads = f32_to_bf16_f32(o.transpose(2, 0, 1, 3).reshape(B, NQ, HD) * sigmoid(gate)).reshape(B, NQ * HD)
        ao = lin(ao_heads, W(f"{p}.qsa_reader.o_proj.weight"))
        ao = f32_to_bf16_f32(ao + lin(f32_to_bf16_f32(silu(lin(ao, W(f"{p}.qsa_reader.o_adapt_down.weight")))), W(f"{p}.qsa_reader.o_adapt_up.weight")))

        if gdn_map[li] is not None:
            tl = gdn_map[li]
            gp = f"{p}.gdn_reader"
            wq = W(f"{gp}.q_proj.weight")
            wz = W(f"{gp}.in_proj_z.weight")
            out_w = f32_to_bf16_f32(W(f"{gp}.out_proj.weight") * W(f"{p}.clsm_gate.base_scale")[:, None])
            q_d = lin(hn_conv, wq)
            z = lin(hn_conv, wz)
            bx = f32_to_bf16_f32(gdn_bnd_x[tl])
            S = f32_to_bf16_f32(gdn_state[tl])  # [Hv, Dv, Dk] in HF head order
            gscale = np.float32(GD ** -0.5)
            def l2n(x):
                return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + np.float32(1e-6))
            def c4(cur, bnd, cw):
                seq = np.concatenate([bnd, cur], axis=0)
                return cw[:, 3] * seq[3:3+B] + cw[:, 2] * seq[2:2+B] + cw[:, 1] * seq[1:1+B] + cw[:, 0] * seq[0:B]
            if gdn_modes[li] == "readonly":
                qc = c4(q_d, lin(bx, wq), W(f"{gp}.conv_q_weight"))
                q_g = np.repeat(l2n(silu(qc).reshape(B, GHK, GD)), 2, axis=1)
                og_raw = np.einsum("bhk,hvk->bhv", f32_to_bf16_f32(q_g), S) * gscale
            else:
                wkv = W(f"{gp}.kv_proj.weight")
                kv = lin(hn_conv, wkv)
                a = lin(hn_conv, W(f"{gp}.in_proj_a.weight"))
                b = lin(hn_conv, W(f"{gp}.in_proj_b.weight"))
                cw = np.concatenate([W(f"{gp}.conv_q_weight"), W(f"{gp}.conv_kv_weight")], axis=0)
                c = c4(np.concatenate([q_d, kv], axis=-1), lin(bx, np.concatenate([wq, wkv], axis=0)), cw)
                q_g = np.repeat(l2n(silu(c[:, :GKD]).reshape(B, GHK, GD)), 2, axis=1)
                k_g = np.repeat(l2n(silu(c[:, GKD:2*GKD]).reshape(B, GHK, GD)), 2, axis=1)
                v_g = silu(c[:, 2*GKD:]).reshape(B, GHV, GD)
                xsp = a + W(f"{gp}.dt_bias")
                sp = np.where(xsp > 20.0, xsp, np.log1p(np.exp(np.minimum(xsp, 20.0))))
                gg = -np.exp(W(f"{gp}.A_log")) * sp
                beta = sigmoid(b)
                qh, kh, vh = q_g.transpose(1, 0, 2), k_g.transpose(1, 0, 2), v_g.transpose(1, 0, 2)
                cg = np.cumsum(gg.T, axis=-1)
                strict = ar_b[:, None] > ar_b[None, :]
                pd = np.where(strict[None], np.exp(cg[:, :, None] - cg[:, None, :]), 0.0)
                eye = np.eye(B, dtype=np.float32)[None]
                Lm = (kh @ kh.transpose(0, 2, 1)) * beta.T[:, :, None] * pd
                L2 = Lm @ Lm
                L4 = L2 @ L2
                inv = ((eye - Lm) @ (eye + L2)) @ (eye + L4)
                Skv = S.transpose(0, 2, 1)
                rq = f32_to_bf16_f32(qh) @ Skv
                rk = f32_to_bf16_f32(kh) @ Skv
                ecg = np.exp(cg)[..., None]
                delta = inv @ ((vh - rk * ecg) * beta.T[..., None])
                intra = (((qh * gscale) @ kh.transpose(0, 2, 1)) * (pd + eye)) @ delta
                og_raw = (rq * gscale * ecg + intra).transpose(1, 0, 2)
            inv_o = 1.0 / np.sqrt(np.mean(og_raw * og_raw, axis=-1, keepdims=True) + np.float32(EPS))
            og = f32_to_bf16_f32(og_raw * inv_o * W(f"{gp}.norm.weight") * sigmoid(z.reshape(B, GHV, GD))).reshape(B, GVD)
            ao = f32_to_bf16_f32(ao + lin(og, out_w))

        h = f32_to_bf16_f32(res_attn + conv2(ao, ak[:, 256:384], ak[:, 384:512], ab[1]))
        if li in (3, 4):
            hop = 0 if li == 3 else 1
            hq = rms(h[:B-1], W(f"bridge.read_norms.{hop}.weight"))
            gd = lin(hq, W(f"bridge.read_gate.{hop}.weight"))
            dn = lin(hq, W(f"bridge.read_down.{hop}.weight"))
            ru = f32_to_bf16_f32(W(f"bridge.read_up.{hop}.weight") * W("bridge.read_res_scales")[hop])
            h_q = f32_to_bf16_f32(hq + lin(f32_to_bf16_f32(silu(gd) * dn), ru))
            beta_h = float(0.5 + 11.5 * sigmoid(W("bridge.raw_inv_temp")[hop]))
            logits_q = head_fn(h_q)[:, core_ids]
            ids = np.argsort(-logits_q, axis=-1, kind="stable")[:, :TOPM]
            ep = []
            for r in range(B - 1):
                pw = f32_to_bf16_f32(softmax(logits_q[r, ids[r]] * beta_h))
                ep.append(f32_to_bf16_f32((pw[None] @ emb_core[ids[r]])[0]))
            e_in = np.concatenate([raw_e[None], np.stack(ep, axis=0)], axis=0)
            qsp = lin(rms(h, W(f"bridge.state_norms.{hop}.weight")), W("bridge.pfx_q.weight"))
            ksp = lin(rms(e_in, W(f"bridge.emb_norms.{hop}.weight")), W("bridge.pfx_k.weight"))
            vsp = lin(rms(e_in, W(f"bridge.emb_norms.{hop}.weight")), W("bridge.pfx_v.weight"))
            qh, kh, vh = (x.reshape(B, SH, SD // SH).transpose(1, 0, 2) for x in (qsp, ksp, vsp))
            sc = (qh @ kh.transpose(0, 2, 1)) * np.float32((SD // SH) ** -0.5) + qsp_alibi
            sc = np.where(causal_b[None], sc, -np.inf)
            u = f32_to_bf16_f32((softmax(sc, axis=-1) @ vh).transpose(1, 0, 2).reshape(B, SD))
            delta = lin(u, W(f"bridge.write_projs.{hop}.weight"))
            hr = np.sqrt(np.maximum(np.mean(h * h, axis=-1, keepdims=True), 1e-30))
            h = f32_to_bf16_f32(h + hr * W("bridge.write_scales")[hop] * delta)
        trace[f"h_mid{li}"] = h.copy()

        hn = rms(h, W(f"{p}.post_attention_layernorm.weight"))
        res_mlp = h
        mk = lin(hn, W(f"{p}.mlp_conv.kernel_projection.weight"))
        mb = W(f"{p}.mlp_conv.base_kernel")
        hn_conv = conv2(hn, mk[:, 0:128], mk[:, 128:256], mb[0])
        mg = lin(hn_conv, W(f"{p}.mlp.gate_proj.weight"))
        mu = lin(hn_conv, W(f"{p}.mlp.up_proj.weight"))
        mo = lin(f32_to_bf16_f32(silu(mg) * mu), W(f"{p}.mlp.down_proj.weight"))
        h = f32_to_bf16_f32(res_mlp + conv2(mo, mk[:, 256:384], mk[:, 384:512], mb[1]))
        trace[f"h_mlp{li}"] = h.copy()
        if li == 4:
            hn = rms(h, W("norm.weight"))
        else:
            h = f32_to_bf16_f32(h + ctx_delta[li + 1][None])
            hn = rms(h, W(f"layers.{li+1}.input_layernorm.weight"))

    trace["h_raw"] = hn.copy()
    p1 = head_fn(hn)
    k = min(k_cand, p1.shape[-1])
    cand = np.argsort(-p1, axis=-1, kind="stable")[:, :k].astype(np.int32)
    h_tail = rms(hn, W("tail_corrector.h_norm.weight"))
    cur = anchor
    toks, confs, scores_all = [], [], []
    for s in range(B):
        ec = f32_to_bf16_f32(embed_fn(cur))
        cat = np.concatenate([h_tail[s], rms(ec, W("tail_corrector.embed_norm.weight"))])
        tg = lin(cat, W("tail_corrector.gate_proj.weight"))
        tu = lin(cat, W("tail_corrector.up_proj.weight"))
        sw = lin(f32_to_bf16_f32(silu(tg) * tu), W("tail_corrector.down_proj.weight"))
        x = f32_to_bf16_f32(hn[s] + sw)
        sc = head_fn(x[None])[0, cand[s]]
        scores_all.append(sc)
        pr = softmax(sc)
        bi = int(np.argmax(sc))
        cur = int(cand[s, bi])
        toks.append(cur)
        confs.append(float(pr[bi]))
    trace["tokens"] = np.array(toks, dtype=np.int32)
    trace["conf"] = np.array(confs, dtype=np.float32)
    trace["cand"] = cand
    trace["scores"] = np.stack(scores_all, axis=0)
    return trace


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Path to Qwen4-35B-A3B-DSpine2-b8/model.safetensors")
    ap.add_argument("--dump-fixture", default="", help="Write compact binary oracle fixture for C++ parity test")
    ap.add_argument("--vocab", type=int, default=1024, help="Synthetic vocab size for standalone fixture")
    args = ap.parse_args()

    sd = load_safetensors(Path(args.weights))
    rng = np.random.default_rng(12345)
    V_syn = max(args.vocab, 16)
    # Remap core_ids into synthetic vocab only when running standalone fixture
    sd_run = dict(sd)
    orig_core = sd["bridge.core_ids"].astype(np.int32)
    sd_run["bridge.core_ids"] = (orig_core % V_syn).astype(np.int64)
    emb_w = f32_to_bf16_f32(rng.standard_normal((V_syn, H)).astype(np.float32) * 0.05)
    head_w = f32_to_bf16_f32(rng.standard_normal((V_syn, H)).astype(np.float32) * 0.05)
    h_prev = f32_to_bf16_f32(rng.standard_normal((H,)).astype(np.float32) * 0.2)
    aux_prev = f32_to_bf16_f32(rng.standard_normal((5, H)).astype(np.float32) * 0.2)
    n_pre = 16
    qsa_kv = [
        (
            f32_to_bf16_f32(rng.standard_normal((NKV, n_pre, HD)).astype(np.float32) * 0.2),
            f32_to_bf16_f32(rng.standard_normal((NKV, n_pre, HD)).astype(np.float32) * 0.2),
        )
        for _ in range(5)
    ]
    gdn_state = {
        34: f32_to_bf16_f32(rng.standard_normal((GHV, GD, GD)).astype(np.float32) * 0.1),
        38: f32_to_bf16_f32(rng.standard_normal((GHV, GD, GD)).astype(np.float32) * 0.1),
    }
    gdn_bnd_x = {
        34: f32_to_bf16_f32(rng.standard_normal((3, H)).astype(np.float32) * 0.2),
        38: f32_to_bf16_f32(rng.standard_normal((3, H)).astype(np.float32) * 0.2),
    }
    anchor = 7 % V_syn
    anc_pos = 37
    tr = run_oracle(
        sd_run, anchor, anc_pos, h_prev, aux_prev, qsa_kv, gdn_state, gdn_bnd_x,
        lambda i: emb_w[i],
        lambda x: x.astype(np.float32) @ head_w.astype(np.float32).T,
        k_cand=min(1024, V_syn),
    )
    print(f"Oracle OK: tokens={tr['tokens'].tolist()} conf={np.round(tr['conf'], 4).tolist()} h_raw_norm={np.linalg.norm(tr['h_raw']):.4f}")
    if args.dump_fixture:
        out = Path(args.dump_fixture)
        with out.open("wb") as f:
            f.write(struct.pack("<4sIIII", b"QD2O", V_syn, anchor, anc_pos, n_pre))
            for arr in (emb_w, head_w, h_prev, aux_prev):
                f.write(arr.astype(np.float32).tobytes())
            for k, v in qsa_kv:
                f.write(k.astype(np.float32).tobytes())
                f.write(v.astype(np.float32).tobytes())
            for l in (34, 38):
                f.write(gdn_state[l].astype(np.float32).tobytes())
                f.write(gdn_bnd_x[l].astype(np.float32).tobytes())
            for k in ("h0", "h_mid0", "h_mlp0", "h_mid2", "h_mlp2", "h_mid3", "h_mlp3", "h_mid4", "h_mlp4", "h_raw"):
                f.write(tr[k].astype(np.float32).tobytes())
            f.write(tr["tokens"].astype(np.int32).tobytes())
            f.write(tr["conf"].astype(np.float32).tobytes())
        print(f"Wrote fixture {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
