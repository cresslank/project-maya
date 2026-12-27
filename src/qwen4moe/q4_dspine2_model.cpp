// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// Qwen4-35B-A3B DSpine2 safetensors + config loader implementation.

#include "q4_dspine2_model.h"

#include "q4_gguf.h"
#include "q4_quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <sstream>

namespace q4 {
namespace {

namespace fs = std::filesystem;

// Minimal strict JSON subset reader (objects, arrays, strings, numbers, bools, null) for config.json and
// safetensors headers. Zero external dependencies.
struct json_val {
    enum kind_t { null_k, bool_k, num_k, str_k, arr_k, obj_k } kind = null_k;
    bool                                        b = false;
    double                                      n = 0.0;
    std::string                                 s;
    std::vector<json_val>                       a;
    std::unordered_map<std::string, json_val>   o;

    const json_val * get(const char * k) const {
        if (kind != obj_k) {
            return nullptr;
        }
        auto it = o.find(k);
        return it == o.end() ? nullptr : &it->second;
    }
};

struct json_parser {
    const char * p = nullptr;
    const char * e = nullptr;

    void ws() {
        while (p < e && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) {
            ++p;
        }
    }
    char peek() {
        ws();
        return p < e ? *p : '\0';
    }
    void expect(char c) {
        if (peek() != c) {
            throw error(std::string("DSpine2 JSON: expected '") + c + "'");
        }
        ++p;
    }
    std::string parse_str() {
        expect('"');
        std::string out;
        while (p < e && *p != '"') {
            char c = *p++;
            if (c == '\\') {
                if (p >= e) {
                    throw error("DSpine2 JSON: truncated escape");
                }
                char esc = *p++;
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (e - p < 4) {
                            throw error("DSpine2 JSON: truncated \\u escape");
                        }
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = *p++;
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (uint32_t) (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (uint32_t) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (uint32_t) (h - 'A' + 10);
                            else throw error("DSpine2 JSON: bad hex in \\u escape");
                        }
                        if (cp < 0x80u) {
                            out.push_back((char) cp);
                        } else if (cp < 0x800u) {
                            out.push_back((char) (0xc0u | (cp >> 6)));
                            out.push_back((char) (0x80u | (cp & 0x3fu)));
                        } else {
                            out.push_back((char) (0xe0u | (cp >> 12)));
                            out.push_back((char) (0x80u | ((cp >> 6) & 0x3fu)));
                            out.push_back((char) (0x80u | (cp & 0x3fu)));
                        }
                        break;
                    }
                    default: throw error("DSpine2 JSON: unknown escape");
                }
            } else {
                out.push_back(c);
            }
        }
        if (p >= e) {
            throw error("DSpine2 JSON: unterminated string");
        }
        ++p;
        return out;
    }
    json_val parse_val(int depth = 0) {
        if (depth > 32) {
            throw error("DSpine2 JSON: nesting too deep");
        }
        const char c = peek();
        if (c == '{') {
            ++p;
            json_val v;
            v.kind = json_val::obj_k;
            if (peek() == '}') {
                ++p;
                return v;
            }
            for (;;) {
                std::string k = parse_str();
                expect(':');
                v.o[std::move(k)] = parse_val(depth + 1);
                if (peek() == ',') {
                    ++p;
                    continue;
                }
                expect('}');
                return v;
            }
        }
        if (c == '[') {
            ++p;
            json_val v;
            v.kind = json_val::arr_k;
            if (peek() == ']') {
                ++p;
                return v;
            }
            for (;;) {
                v.a.push_back(parse_val(depth + 1));
                if (peek() == ',') {
                    ++p;
                    continue;
                }
                expect(']');
                return v;
            }
        }
        if (c == '"') {
            json_val v;
            v.kind = json_val::str_k;
            v.s    = parse_str();
            return v;
        }
        if (c == 't' && e - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4;
            json_val v;
            v.kind = json_val::bool_k;
            v.b    = true;
            return v;
        }
        if (c == 'f' && e - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5;
            json_val v;
            v.kind = json_val::bool_k;
            v.b    = false;
            return v;
        }
        if (c == 'n' && e - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4;
            return json_val{};
        }
        const char * start = p;
        char *       end   = nullptr;
        std::string  tmp(start, (size_t) std::min<ptrdiff_t>(e - start, 64));
        const double num = std::strtod(tmp.c_str(), &end);
        if (end == tmp.c_str()) {
            throw error("DSpine2 JSON: invalid token");
        }
        p += (end - tmp.c_str());
        json_val v;
        v.kind = json_val::num_k;
        v.n    = num;
        return v;
    }
};

json_val parse_json(const char * data, size_t len) {
    json_parser jp{data, data + len};
    json_val    v = jp.parse_val();
    jp.ws();
    if (jp.p != jp.e) {
        throw error("DSpine2 JSON: trailing bytes");
    }
    return v;
}

std::string read_text_file(const fs::path & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw error("DSpine2: cannot open " + path.u8string());
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int64_t dtype_bytes(const std::string & dt) {
    if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2;
    if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
    if (dt == "I64" || dt == "U64" || dt == "F64") return 8;
    if (dt == "I8" || dt == "U8" || dt == "BOOL") return 1;
    throw error("DSpine2: unsupported safetensors dtype " + dt);
}

void require_i(const json_val * obj, const char * key, int32_t expected) {
    const json_val * v = obj ? obj->get(key) : nullptr;
    if (!v || v->kind != json_val::num_k || (int64_t) std::llround(v->n) != expected) {
        throw error(std::string("DSpine2 config.json: expected ") + key + " == " + std::to_string(expected));
    }
}

void require_s(const json_val * obj, const char * key, const std::string & expected) {
    const json_val * v = obj ? obj->get(key) : nullptr;
    if (!v || v->kind != json_val::str_k || v->s != expected) {
        throw error(std::string("DSpine2 config.json: expected ") + key + " == \"" + expected + "\"");
    }
}

void require_b(const json_val * obj, const char * key, bool expected) {
    const json_val * v = obj ? obj->get(key) : nullptr;
    if (v && (v->kind != json_val::bool_k || v->b != expected)) {
        throw error(std::string("DSpine2 config.json: expected ") + key + " == " + (expected ? "true" : "false"));
    }
}

template <size_t N>
void require_iarr(const json_val * obj, const char * key, const std::array<int32_t, N> & expected) {
    const json_val * v = obj ? obj->get(key) : nullptr;
    if (!v || v->kind != json_val::arr_k || v->a.size() != N) {
        throw error(std::string("DSpine2 config.json: unexpected array length for ") + key);
    }
    for (size_t i = 0; i < N; ++i) {
        if (v->a[i].kind != json_val::num_k || (int32_t) std::llround(v->a[i].n) != expected[i]) {
            throw error(std::string("DSpine2 config.json: unexpected value in ") + key);
        }
    }
}

void fold_row_scale(const uint16_t * w, const uint16_t * s, int64_t n_out, int64_t n_in, std::vector<uint16_t> & out) {
    out.resize((size_t) (n_out * n_in));
    for (int64_t r = 0; r < n_out; ++r) {
        const float sr = bf16_to_fp32(s[r]);
        for (int64_t c = 0; c < n_in; ++c) {
            const size_t idx = (size_t) (r * n_in + c);
            out[idx]         = fp32_to_bf16(bf16_to_fp32(w[idx]) * sr);
        }
    }
}

void fold_row_scale_f32(const uint16_t * w, const float * s, int64_t n_out, int64_t n_in, std::vector<uint16_t> & out) {
    out.resize((size_t) (n_out * n_in));
    for (int64_t r = 0; r < n_out; ++r) {
        const float sr = s[r];
        for (int64_t c = 0; c < n_in; ++c) {
            const size_t idx = (size_t) (r * n_in + c);
            out[idx]         = fp32_to_bf16(bf16_to_fp32(w[idx]) * sr);
        }
    }
}

void fold_tensor_scale_f32(const uint16_t * w, float s, int64_t n, std::vector<uint16_t> & out) {
    out.resize((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        out[(size_t) i] = fp32_to_bf16(bf16_to_fp32(w[i]) * s);
    }
}

}  // namespace

const dspine2_tensor * dspine2_model::find(const std::string & name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

dspine2_model::dspine2_model(const std::string & path) {
    const fs::path p = fs::u8path(path);
    fs::path       dir, sf;
    if (fs::is_directory(p)) {
        dir = p;
        sf  = p / "model.safetensors";
    } else {
        dir = p.parent_path();
        sf  = p;
    }
    const fs::path cfg_path = dir / "config.json";
    if (!fs::is_regular_file(cfg_path)) {
        throw error("DSpine2: missing config.json beside " + sf.u8string());
    }
    if (!fs::is_regular_file(sf)) {
        throw error("DSpine2: missing weights file " + sf.u8string());
    }
    dir_          = dir.u8string();
    weights_path_ = sf.u8string();

    // Parse and validate config.json
    const std::string cfg_txt = read_text_file(cfg_path);
    const json_val    cfg_j   = parse_json(cfg_txt.data(), cfg_txt.size());
    if (const json_val * arch = cfg_j.get("architectures")) {
        if (arch->kind != json_val::arr_k || arch->a.empty() || arch->a[0].s != "Qwen4DSpine2DraftModel") {
            throw error("DSpine2 config.json: expected architecture Qwen4DSpine2DraftModel");
        }
    }
    require_i(&cfg_j, "hidden_size", H);
    require_i(&cfg_j, "vocab_size", V);
    require_i(&cfg_j, "num_hidden_layers", NL);
    require_i(&cfg_j, "intermediate_size", FFN);
    require_i(&cfg_j, "num_proposals", B);
    require_i(&cfg_j, "block_size", B + 1);
    require_i(&cfg_j, "num_attention_heads", NQ);
    require_i(&cfg_j, "num_key_value_heads", NKV);
    require_i(&cfg_j, "head_dim", HD);
    if (const json_val * eps = cfg_j.get("rms_norm_eps")) {
        cfg_.rms_norm_eps = (float) eps->n;
    }
    if (const json_val * rt = cfg_j.get("rope_theta")) {
        cfg_.rope_theta = (float) rt->n;
    }
    const json_val * d2 = cfg_j.get("dspine2_config");
    if (!d2 || d2->kind != json_val::obj_k) {
        throw error("DSpine2 config.json: missing dspine2_config");
    }
    if (d2->get("qsp_num_clusters") || d2->get("qsp_cluster_cap")) {
        throw error("DSpine2 config.json: unsupported first-release checkpoint layout");
    }
    require_s(d2, "clsm_gate_mode", "static");
    require_s(d2, "qsp_inject_pos", "pre_mlp");
    require_b(d2, "qsp_minimal_spine", true);
    require_b(d2, "tail_use_self_attn", false);
    require_b(d2, "tail_use_lm_head_emb", false);
    require_b(d2, "use_per_layer_ctx_inject", true);
    require_iarr(d2, "target_layer_ids", cfg_.target_layer_ids);
    require_iarr(d2, "qsa_target_layers", cfg_.qsa_target_layers);
    require_i(d2, "qsa_head_dim", HD);
    require_i(d2, "qsa_rotary_dim", RD);
    require_i(d2, "qsa_num_heads", NQ);
    require_i(d2, "qsa_num_kv_heads", NKV);
    require_i(d2, "qsp_core_k", CORE_K);
    require_i(d2, "qsp_top_m", TOP_M);
    require_iarr(d2, "qsp_hop_layers", cfg_.qsp_hop_layers);
    require_i(d2, "qsp_translator_rank", QSP_RANK);
    require_i(d2, "qsp_spine_dim", SPINE_DIM);
    require_i(d2, "qsp_num_heads", SPINE_H);
    require_i(d2, "tail_intermediate_size", TAIL_FFN);
    require_i(d2, "k_sel", K_SEL);
    require_i(d2, "w_loc", W_LOC);
    require_i(d2, "pass1_topk_cand", K_CAND);
    if (const json_val * dfl = cfg_j.get("dflash_config")) {
        if (const json_val * mt = dfl->get("mask_token_id")) {
            cfg_.mask_token_id = (int32_t) std::llround(mt->n);
        }
    }
    const json_val * gm = d2->get("gdn_layer_map");
    const json_val * gmo = d2->get("gdn_modes");
    if (!gm || gm->kind != json_val::arr_k || gm->a.size() != NL ||
        !gmo || gmo->kind != json_val::arr_k || gmo->a.size() != NL) {
        throw error("DSpine2 config.json: invalid gdn_layer_map/gdn_modes");
    }
    for (int i = 0; i < NL; ++i) {
        const int32_t exp_l = cfg_.gdn_layer_map[(size_t) i];
        if (exp_l < 0) {
            if (gm->a[(size_t) i].kind != json_val::null_k || gmo->a[(size_t) i].s != "none") {
                throw error("DSpine2 config.json: unexpected GDN mapping at layer " + std::to_string(i));
            }
        } else {
            if (gm->a[(size_t) i].kind != json_val::num_k ||
                (int32_t) std::llround(gm->a[(size_t) i].n) != exp_l) {
                throw error("DSpine2 config.json: unexpected GDN target layer at " + std::to_string(i));
            }
            const std::string exp_m =
                cfg_.gdn_modes[(size_t) i] == dspine2_gdn_mode::readonly ? "readonly" : "inblock_wy";
            if (gmo->a[(size_t) i].s != exp_m) {
                throw error("DSpine2 config.json: unexpected GDN mode at layer " + std::to_string(i));
            }
        }
    }

    // Map safetensors file and parse header
    file_.reset(new os::mapped_file(weights_path_, os::access_hint::willneed));
    const uint8_t * base = file_->data();
    const uint64_t  fsize = file_->size();
    if (fsize < 8) {
        throw error("DSpine2: truncated safetensors file");
    }
    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    if (hlen > fsize - 8 || hlen > (64ull << 20)) {
        throw error("DSpine2: invalid safetensors header length");
    }
    const uint64_t data_base = 8 + hlen;
    const json_val hdr       = parse_json(reinterpret_cast<const char *>(base + 8), (size_t) hlen);
    if (hdr.kind != json_val::obj_k) {
        throw error("DSpine2: safetensors header is not an object");
    }
    for (const auto & kv : hdr.o) {
        if (kv.first == "__metadata__") {
            continue;
        }
        const json_val & e = kv.second;
        const json_val * dt = e.get("dtype");
        const json_val * sh = e.get("shape");
        const json_val * off = e.get("data_offsets");
        if (!dt || dt->kind != json_val::str_k || !sh || sh->kind != json_val::arr_k ||
            !off || off->kind != json_val::arr_k || off->a.size() != 2) {
            throw error("DSpine2: malformed safetensors entry " + kv.first);
        }
        dspine2_tensor t;
        t.name  = kv.first;
        if (t.name.rfind("model.", 0) == 0) {
            t.name = t.name.substr(6);
        }
        t.dtype = dt->s;
        int64_t expected_b = dtype_bytes(t.dtype);
        for (const json_val & dv : sh->a) {
            const int64_t d = (int64_t) std::llround(dv.n);
            if (d < 0) {
                throw error("DSpine2: negative shape in " + t.name);
            }
            t.shape.push_back(d);
            expected_b *= d;
        }
        const uint64_t a0 = (uint64_t) std::llround(off->a[0].n);
        const uint64_t a1 = (uint64_t) std::llround(off->a[1].n);
        if (a1 < a0 || a1 - a0 != (uint64_t) expected_b || data_base + a1 > fsize) {
            throw error("DSpine2: out-of-bounds data_offsets in " + t.name);
        }
        t.data  = base + data_base + a0;
        t.bytes = a1 - a0;
        tensors_[t.name] = std::move(t);
    }

    auto req = [&](const std::string & name, const std::string & dt,
                   std::initializer_list<int64_t> shape) -> const dspine2_tensor & {
        const dspine2_tensor * t = find(name);
        if (!t) {
            throw error("DSpine2: missing tensor " + name);
        }
        if (t->dtype != dt) {
            throw error("DSpine2: tensor " + name + " has dtype " + t->dtype + ", expected " + dt);
        }
        if (t->shape.size() != shape.size() || !std::equal(shape.begin(), shape.end(), t->shape.begin())) {
            throw error("DSpine2: unexpected shape for " + name);
        }
        return *t;
    };

    // Bind entry tensors
    for (int i = 0; i < N_AUX; ++i) {
        aux_norms[(size_t) i] = req("aux_fusion.norms." + std::to_string(i) + ".weight", "BF16", {H}).bf16();
    }
    aux_down    = req("aux_fusion.down.weight", "BF16", {AUX_RANK, N_AUX * H}).bf16();
    aux_up      = req("aux_fusion.up.weight", "BF16", {H, AUX_RANK}).bf16();
    mtp_enorm   = req("mtp_slot0.enorm.weight", "BF16", {H}).bf16();
    mtp_hnorm   = req("mtp_slot0.hnorm.weight", "BF16", {H}).bf16();
    mtp_eh_proj = req("mtp_slot0.eh_proj.weight", "BF16", {H, 2 * H}).bf16();
    mtp_gate    = req("mtp_slot0.gate", "BF16", {H}).bf16();
    si_enorm    = req("slot_init.enorm.weight", "BF16", {H}).bf16();
    si_hnorm    = req("slot_init.hnorm.weight", "BF16", {H}).bf16();
    si_down     = req("slot_init.down.weight", "BF16", {6 * SLOT_RANK, 2 * H}).bf16();
    si_up       = req("slot_init.up", "BF16", {6, SLOT_RANK, H}).bf16();
    si_embed    = req("slot_init.slot_embed", "BF16", {6, H}).bf16();
    ctx_proj    = req("context_proj.weight", "BF16", {H, 6 * H}).bf16();
    ctx_norm    = req("context_norm.weight", "BF16", {H}).bf16();
    layer_fusion_weights = req("layer_fusion_weights", "F32", {NL, 6}).f32();
    final_norm  = req("norm.weight", "BF16", {H}).bf16();

    // Fold mtp_slot0.eh_proj * gate[:, None]
    fold_row_scale(mtp_eh_proj, mtp_gate, H, 2 * H, mtp_eh_folded);

    // Precompute probs_5x6 = softmax(layer_fusion_weights, axis=-1)
    probs_5x6.resize((size_t) (NL * 6));
    for (int l = 0; l < NL; ++l) {
        const float * row = layer_fusion_weights + l * 6;
        float         mx  = row[0];
        for (int j = 1; j < 6; ++j) mx = std::max(mx, row[j]);
        float sum = 0.0f;
        for (int j = 0; j < 6; ++j) {
            const float e = std::exp(row[j] - mx);
            probs_5x6[(size_t) (l * 6 + j)] = e;
            sum += e;
        }
        for (int j = 0; j < 6; ++j) {
            probs_5x6[(size_t) (l * 6 + j)] /= sum;
        }
    }

    // Bind transformer layers
    for (int li = 0; li < NL; ++li) {
        const std::string p = "layers." + std::to_string(li) + ".";
        layer_tensors &   L = layers[(size_t) li];
        L.qsa_lid           = cfg_.qsa_target_layers[(size_t) li];
        L.in_norm           = req(p + "input_layernorm.weight", "BF16", {H}).bf16();
        L.post_norm         = req(p + "post_attention_layernorm.weight", "BF16", {H}).bf16();
        L.attn_base         = req(p + "attn_conv.base_kernel", "BF16", {2, 2, H}).bf16();
        L.attn_proj         = req(p + "attn_conv.kernel_projection.weight", "BF16", {CONV_PROJ, H}).bf16();
        L.mlp_base          = req(p + "mlp_conv.base_kernel", "BF16", {2, 2, H}).bf16();
        L.mlp_proj          = req(p + "mlp_conv.kernel_projection.weight", "BF16", {CONV_PROJ, H}).bf16();
        L.ctx_proj          = req(p + "ctx_inject_proj.weight", "BF16", {H, H}).bf16();
        L.ctx_gate          = req(p + "ctx_inject_gate", "BF16", {H}).bf16();
        fold_row_scale(L.ctx_proj, L.ctx_gate, H, H, ctx_inject_folded[(size_t) li]);

        L.wq           = req(p + "qsa_reader.q_proj.weight", "BF16", {NQ * 2 * HD, H}).bf16();
        L.wk           = req(p + "qsa_reader.k_proj.weight", "BF16", {NKV * HD, H}).bf16();
        L.wv           = req(p + "qsa_reader.v_proj.weight", "BF16", {NKV * HD, H}).bf16();
        L.wo           = req(p + "qsa_reader.o_proj.weight", "BF16", {H, NQ * HD}).bf16();
        L.q_norm       = req(p + "qsa_reader.q_norm.weight", "BF16", {HD}).bf16();
        L.k_norm       = req(p + "qsa_reader.k_norm.weight", "BF16", {HD}).bf16();
        L.q_scale      = req(p + "qsa_reader.q_scale", "BF16", {NQ, HD}).bf16();
        L.sink_logits  = req(p + "qsa_reader.sink_logits", "F32", {NQ}).f32();
        L.o_adapt_down = req(p + "qsa_reader.o_adapt_down.weight", "BF16", {256, H}).bf16();
        L.o_adapt_up   = req(p + "qsa_reader.o_adapt_up.weight", "BF16", {H, 256}).bf16();

        L.mlp_gate = req(p + "mlp.gate_proj.weight", "BF16", {FFN, H}).bf16();
        L.mlp_up   = req(p + "mlp.up_proj.weight", "BF16", {FFN, H}).bf16();
        L.mlp_down = req(p + "mlp.down_proj.weight", "BF16", {H, FFN}).bf16();

        const dspine2_gdn_mode gm_li = cfg_.gdn_modes[(size_t) li];
        if (gm_li != dspine2_gdn_mode::none) {
            L.gdn.mode       = gm_li;
            L.gdn.target_lid = cfg_.gdn_layer_map[(size_t) li];
            L.gdn.cap_idx    = L.gdn.target_lid == 34 ? 0 : 1;
            L.gdn.wq         = req(p + "gdn_reader.q_proj.weight", "BF16", {GDN_KD, H}).bf16();
            L.gdn.wz         = req(p + "gdn_reader.in_proj_z.weight", "BF16", {GDN_VD, H}).bf16();
            L.gdn.conv_q     = req(p + "gdn_reader.conv_q_weight", "BF16", {GDN_KD, 4}).bf16();
            L.gdn.norm_w     = req(p + "gdn_reader.norm.weight", "BF16", {GDN_HD}).bf16();
            L.gdn.out_proj   = req(p + "gdn_reader.out_proj.weight", "BF16", {H, GDN_VD}).bf16();
            L.gdn.base_scale = req(p + "clsm_gate.base_scale", "F32", {H}).f32();
            fold_row_scale_f32(L.gdn.out_proj, L.gdn.base_scale, H, GDN_VD, gdn_out_folded[(size_t) li]);
            if (gm_li == dspine2_gdn_mode::inblock_wy) {
                L.gdn.wkv     = req(p + "gdn_reader.kv_proj.weight", "BF16", {GDN_KD + GDN_VD, H}).bf16();
                L.gdn.wa      = req(p + "gdn_reader.in_proj_a.weight", "BF16", {GDN_HV, H}).bf16();
                L.gdn.wb      = req(p + "gdn_reader.in_proj_b.weight", "BF16", {GDN_HV, H}).bf16();
                L.gdn.conv_kv = req(p + "gdn_reader.conv_kv_weight", "BF16", {GDN_KD + GDN_VD, 4}).bf16();
                L.gdn.dt_bias = req(p + "gdn_reader.dt_bias", "F32", {GDN_HV}).f32();
                L.gdn.a_log   = req(p + "gdn_reader.A_log", "F32", {GDN_HV}).f32();
            }
        }
    }

    // Bind QSP bridge
    const int64_t * cids64 = req("bridge.core_ids", "I64", {CORE_K}).i64();
    core_ids_.resize(CORE_K);
    for (int i = 0; i < CORE_K; ++i) {
        if (cids64[i] < 0 || cids64[i] >= V) {
            throw error("DSpine2: bridge.core_ids entry out of vocab range");
        }
        core_ids_[(size_t) i] = (int32_t) cids64[i];
    }
    spine_q = req("bridge.pfx_q.weight", "BF16", {SPINE_DIM, H}).bf16();
    spine_k = req("bridge.pfx_k.weight", "BF16", {SPINE_DIM, H}).bf16();
    spine_v = req("bridge.pfx_v.weight", "BF16", {SPINE_DIM, H}).bf16();
    const float * raw_inv_temp    = req("bridge.raw_inv_temp", "F32", {2}).f32();
    const float * read_res_scales = req("bridge.read_res_scales", "F32", {2}).f32();
    const float * write_scales    = req("bridge.write_scales", "F32", {2}).f32();
    for (int hop = 0; hop < 2; ++hop) {
        const std::string hs = std::to_string(hop);
        hop_tensors &     hp = hops[(size_t) hop];
        hp.read_norm         = req("bridge.read_norms." + hs + ".weight", "BF16", {H}).bf16();
        hp.read_gate         = req("bridge.read_gate." + hs + ".weight", "BF16", {QSP_RANK, H}).bf16();
        hp.read_down         = req("bridge.read_down." + hs + ".weight", "BF16", {QSP_RANK, H}).bf16();
        hp.read_up           = req("bridge.read_up." + hs + ".weight", "BF16", {H, QSP_RANK}).bf16();
        hp.emb_norm          = req("bridge.emb_norms." + hs + ".weight", "BF16", {H}).bf16();
        hp.state_norm        = req("bridge.state_norms." + hs + ".weight", "BF16", {H}).bf16();
        hp.write_proj        = req("bridge.write_projs." + hs + ".weight", "BF16", {H, SPINE_DIM}).bf16();
        hp.read_res_scale    = read_res_scales[hop];
        hp.write_scale       = write_scales[hop];
        const float sig      = 1.0f / (1.0f + std::exp(-raw_inv_temp[hop]));
        hp.beta              = 0.5f + 11.5f * sig;
        fold_tensor_scale_f32(hp.read_up, hp.read_res_scale, H * QSP_RANK, bridge_read_up_folded[(size_t) hop]);
    }

    // Bind tail corrector
    tail_h_norm     = req("tail_corrector.h_norm.weight", "BF16", {H}).bf16();
    tail_embed_norm = req("tail_corrector.embed_norm.weight", "BF16", {H}).bf16();
    tail_gate_proj  = req("tail_corrector.gate_proj.weight", "BF16", {TAIL_FFN, 2 * H}).bf16();
    tail_up_proj    = req("tail_corrector.up_proj.weight", "BF16", {TAIL_FFN, 2 * H}).bf16();
    tail_down_proj  = req("tail_corrector.down_proj.weight", "BF16", {H, TAIL_FFN}).bf16();
}

}  // namespace q4
