// Exact PufferLib 5.0 rollout prep, action sampling (discrete, multi-discrete, continuous Gaussian),
// transpose, cache_imp_and_v, puff_advantage (GAE/V-trace), fused ppo_loss_compute + ppo_loss_reduce.

const HALF_LOG_2PI: f32 = 0.9189385332046727;
const HALF_1_PLUS_LOG_2PI: f32 = 1.4189385332046727;
const TWO_PI: f32 = 6.283185307179586;

fn safe_mean(x: f32) -> f32 {
    return select(0.0, clamp(x, -1.0e6, 1.0e6), x == x);
}

fn safe_logstd(x: f32) -> f32 {
    return select(0.0, clamp(x, -20.0, 2.0), x == x);
}

fn get_act_size(v: vec4<u32>, h: u32) -> u32 {
    if (h == 0u) { return v.x; }
    if (h == 1u) { return v.y; }
    if (h == 2u) { return v.z; }
    return v.w;
}

// =========================================================================
// 1. rollout_prep: copy env obs/rew/term -> rollout[t], zero RNN state on terminal,
//    snapshot state -> init_state at t == 0.
// =========================================================================
struct PrepParams {
    B: u32,
    obs_dim: u32,
    L: u32,
    H: u32,
    t: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<storage, read> p_env_obs: array<f32>;
@group(0) @binding(1) var<storage, read> p_env_rew: array<f32>;
@group(0) @binding(2) var<storage, read> p_env_term: array<f32>;
@group(0) @binding(3) var<storage, read_write> p_r_obs: array<f32>;
@group(0) @binding(4) var<storage, read_write> p_r_rew: array<f32>;
@group(0) @binding(5) var<storage, read_write> p_r_term: array<f32>;
@group(0) @binding(6) var<storage, read_write> p_state: array<f32>;
@group(0) @binding(7) var<storage, read_write> p_init_state: array<f32>;
@group(1) @binding(0) var<uniform> pp: PrepParams;

@compute @workgroup_size(256, 1, 1)
fn rollout_prep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= pp.B) { return; }

    let obs_d = pp.obs_dim;
    let src_base = b * obs_d;
    let dst_base = (pp.t * pp.B + b) * obs_d;
    for (var i = 0u; i < obs_d; i = i + 1u) {
        p_r_obs[dst_base + i] = p_env_obs[src_base + i];
    }

    let term = p_env_term[b];
    p_r_rew[pp.t * pp.B + b] = p_env_rew[b];
    p_r_term[pp.t * pp.B + b] = term;

    let is_term = term != 0.0;
    let snap = pp.t == 0u;
    if (is_term || snap) {
        for (var l = 0u; l < pp.L; l = l + 1u) {
            let sbase = (l * pp.B + b) * pp.H;
            for (var h = 0u; h < pp.H; h = h + 1u) {
                var sv = p_state[sbase + h];
                if (is_term) {
                    sv = 0.0;
                    p_state[sbase + h] = 0.0;
                }
                if (snap) {
                    p_init_state[sbase + h] = sv;
                }
            }
        }
    }
}

// =========================================================================
// 2. sample_logits: discrete, multi-discrete, and continuous Gaussian sampling
// =========================================================================
struct SampleParams {
    B: u32,
    logits_dim: u32,
    t: u32,
    num_atns: u32,
    is_continuous: u32,
    logstd_off: u32,
    _p0: u32,
    _p1: u32,
    act_sizes: vec4<u32>,
};

@group(0) @binding(0) var<storage, read> sm_dec: array<f32>;
@group(0) @binding(1) var<storage, read_write> sm_rng: array<u32>;
@group(0) @binding(2) var<storage, read_write> sm_r_act: array<f32>;
@group(0) @binding(3) var<storage, read_write> sm_env_act: array<f32>;
@group(0) @binding(4) var<storage, read_write> sm_r_lp: array<f32>;
@group(0) @binding(5) var<storage, read_write> sm_r_val: array<f32>;
@group(0) @binding(6) var<storage, read> sm_weights: array<f32>;
@group(1) @binding(0) var<uniform> smp: SampleParams;

fn xorshift32_u(s: u32) -> u32 {
    var x = select(0xA341316Cu, s, s != 0u);
    x = x ^ (x << 13u);
    x = x ^ (x >> 17u);
    x = x ^ (x << 5u);
    return select(0xA341316Cu, x, x != 0u);
}

@compute @workgroup_size(256, 1, 1)
fn sample_logits(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= smp.B) { return; }

    let ld = smp.logits_dim;
    let fused = ld + 1u;
    let base = b * fused;
    let na = smp.num_atns;
    let out_i = smp.t * smp.B + b;
    var rng = sm_rng[b];
    var total_lp = 0.0;

    if (smp.is_continuous != 0u) {
        for (var h = 0u; h < na; h = h + 1u) {
            let mean = safe_mean(sm_dec[base + h]);
            let ls = safe_logstd(sm_weights[smp.logstd_off + h]);
            let sd = exp(ls);
            rng = xorshift32_u(rng);
            let u1 = max(1e-7, f32(rng & 0x00FFFFFFu) / 16777216.0);
            rng = xorshift32_u(rng);
            let u2 = f32(rng & 0x00FFFFFFu) / 16777216.0;
            let z = sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
            let act = clamp(mean + sd * z, -1.0e6, 1.0e6);
            let norm = (act - mean) / sd;
            total_lp = total_lp + (-0.5 * norm * norm - HALF_LOG_2PI - ls);
            sm_r_act[out_i * na + h] = act;
            sm_env_act[b * na + h] = act;
        }
    } else {
        var loff = 0u;
        for (var h = 0u; h < na; h = h + 1u) {
            let A = get_act_size(smp.act_sizes, h);
            var max_l = sm_dec[base + loff];
            for (var a = 1u; a < A; a = a + 1u) {
                max_l = max(max_l, sm_dec[base + loff + a]);
            }
            var sum_e = 0.0;
            for (var a = 0u; a < A; a = a + 1u) {
                sum_e = sum_e + exp(sm_dec[base + loff + a] - max_l);
            }
            let lse = max_l + log(sum_e);

            rng = xorshift32_u(rng);
            let u = f32(rng & 0x00FFFFFFu) / 16777216.0;

            var cum = 0.0;
            var sampled = A - 1u;
            for (var a = 0u; a < A; a = a + 1u) {
                cum = cum + exp(sm_dec[base + loff + a] - lse);
                if (u < cum) {
                    sampled = a;
                    break;
                }
            }
            let act_f = f32(sampled);
            sm_r_act[out_i * na + h] = act_f;
            sm_env_act[b * na + h] = act_f;
            total_lp = total_lp + (sm_dec[base + loff + sampled] - lse);
            loff = loff + A;
        }
    }

    sm_rng[b] = rng;
    sm_r_lp[out_i] = total_lp;
    sm_r_val[out_i] = sm_dec[base + ld];
}

// =========================================================================
// 3. transpose_102: (T, B, C) -> (B, T, C), optional reward clamp [-1, 1]
// =========================================================================
struct TransposeParams {
    T: u32,
    B: u32,
    C: u32,
    clamp_flag: u32,
};

@group(0) @binding(0) var<storage, read> tr_src: array<f32>;
@group(0) @binding(1) var<storage, read_write> tr_dst: array<f32>;
@group(1) @binding(0) var<uniform> trp: TransposeParams;

@compute @workgroup_size(256, 1, 1)
fn transpose_102(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = trp.T * trp.B * trp.C;
    if (idx >= total) { return; }

    let bc = trp.B * trp.C;
    let t = idx / bc;
    let rem = idx - t * bc;
    let b = rem / trp.C;
    let c = rem - b * trp.C;

    var v = tr_src[idx];
    if (trp.clamp_flag != 0u) {
        v = clamp(v, -1.0, 1.0);
    }
    tr_dst[(b * trp.T + t) * trp.C + c] = v;
}

// =========================================================================
// 4. cache_imp_and_v: extract live V, logps -> grad_dec[0..ld), new_lp -> grad_dec[ld], imp
// =========================================================================
struct CacheParams {
    NT: u32,
    logits_dim: u32,
    mb_off: u32,
    num_atns: u32,
    is_continuous: u32,
    logstd_off: u32,
    _p0: u32,
    _p1: u32,
    act_sizes: vec4<u32>,
};

@group(0) @binding(0) var<storage, read> ci_dec: array<f32>;
@group(0) @binding(1) var<storage, read> ci_act: array<f32>;
@group(0) @binding(2) var<storage, read> ci_old_lp: array<f32>;
@group(0) @binding(3) var<storage, read_write> ci_imp: array<f32>;
@group(0) @binding(4) var<storage, read_write> ci_gae_v: array<f32>;
@group(0) @binding(5) var<storage, read_write> ci_grad_dec: array<f32>;
@group(0) @binding(6) var<storage, read> ci_weights: array<f32>;
@group(1) @binding(0) var<uniform> cip: CacheParams;

@compute @workgroup_size(256, 1, 1)
fn cache_imp_and_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= cip.NT) { return; }

    let ld = cip.logits_dim;
    let fused = ld + 1u;
    let dbase = i * fused;
    let na = cip.num_atns;
    let midx = cip.mb_off + i;

    ci_gae_v[i] = ci_dec[dbase + ld];

    var new_lp = 0.0;
    if (cip.is_continuous != 0u) {
        for (var h = 0u; h < na; h = h + 1u) {
            let mean = safe_mean(ci_dec[dbase + h]);
            let ls = safe_logstd(ci_weights[cip.logstd_off + h]);
            ci_grad_dec[dbase + h] = ls;
            let sd = exp(ls);
            let act = clamp(ci_act[midx * na + h], -1.0e6, 1.0e6);
            let norm = (act - mean) / sd;
            new_lp = new_lp + (-0.5 * norm * norm - HALF_LOG_2PI - ls);
        }
    } else {
        var loff = 0u;
        for (var h = 0u; h < na; h = h + 1u) {
            let A = get_act_size(cip.act_sizes, h);
            var max_l = ci_dec[dbase + loff];
            for (var a = 1u; a < A; a = a + 1u) {
                max_l = max(max_l, ci_dec[dbase + loff + a]);
            }
            var sum_e = 0.0;
            for (var a = 0u; a < A; a = a + 1u) {
                sum_e = sum_e + exp(ci_dec[dbase + loff + a] - max_l);
            }
            let lse = max_l + log(sum_e);
            for (var a = 0u; a < A; a = a + 1u) {
                ci_grad_dec[dbase + loff + a] = ci_dec[dbase + loff + a] - lse;
            }
            let act = u32(ci_act[midx * na + h]);
            new_lp = new_lp + (ci_dec[dbase + loff + act] - lse);
            loff = loff + A;
        }
    }

    ci_grad_dec[dbase + ld] = new_lp;
    ci_imp[i] = exp(new_lp - ci_old_lp[midx]);
}

// =========================================================================
// 5. puff_advantage: exact GAE + optional V-trace (matching algo.cu lines 1637-1686)
// =========================================================================
struct AdvParams {
    N: u32,
    T: u32,
    mb_off: u32,
    vtrace: u32,
    gamma: f32,
    gae_lambda: f32,
    rho_clip: f32,
    c_clip: f32,
};

@group(0) @binding(0) var<storage, read_write> av_gae_v: array<f32>; // live V in, returns out
@group(0) @binding(1) var<storage, read> av_rew: array<f32>;
@group(0) @binding(2) var<storage, read> av_term: array<f32>;
@group(0) @binding(3) var<storage, read> av_imp: array<f32>;
@group(0) @binding(4) var<storage, read_write> av_adv: array<f32>;
@group(1) @binding(0) var<uniform> avp: AdvParams;

@compute @workgroup_size(64, 1, 1)
fn puff_advantage(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= avp.N) { return; }

    let T = avp.T;
    let off = row * T;
    let moff = avp.mb_off + off;

    var lastlam = 0.0;
    var next_v = av_gae_v[off + T - 1u];
    var next_d = av_term[moff + T - 1u];
    var next_r = av_rew[moff + T - 1u];

    av_adv[off + T - 1u] = 0.0;

    for (var ti = i32(T) - 2; ti >= 0; ti = ti - 1) {
        let t = u32(ti);
        let nnt = 1.0 - next_d;
        var imp_t = 1.0;
        if (avp.vtrace != 0u) {
            imp_t = av_imp[off + t];
        }
        let rho_t = min(imp_t, avp.rho_clip);
        let c_t = min(imp_t, avp.c_clip);
        let v = av_gae_v[off + t];
        let delta = rho_t * (next_r + avp.gamma * next_v * nnt - v);
        lastlam = delta + avp.gamma * avp.gae_lambda * c_t * lastlam * nnt;
        av_adv[off + t] = lastlam;
        av_gae_v[off + t] = v + lastlam;

        next_v = v;
        next_d = av_term[moff + t];
        next_r = av_rew[moff + t];
    }
}

// =========================================================================
// 6. ppo_loss_compute + ppo_loss_reduce (discrete, multi-discrete, continuous Gaussian)
//    Reduces 8 loss scalars + 4 continuous grad_logstd scalars in one pass.
// =========================================================================
struct PpoParams {
    NT: u32,
    logits_dim: u32,
    mb_off: u32,
    num_blocks: u32,
    clip_coef: f32,
    vf_clip_coef: f32,
    vf_coef: f32,
    ent_coef: f32,
    num_atns: u32,
    is_continuous: u32,
    logstd_off: u32,
    _p0: u32,
    act_sizes: vec4<u32>,
};

@group(0) @binding(0) var<storage, read> pl_dec: array<f32>;
@group(0) @binding(1) var<storage, read> pl_act: array<f32>;
@group(0) @binding(2) var<storage, read> pl_old_lp: array<f32>;
@group(0) @binding(3) var<storage, read> pl_adv: array<f32>;
@group(0) @binding(4) var<storage, read> pl_val_old: array<f32>;
@group(0) @binding(5) var<storage, read> pl_ret: array<f32>;
@group(0) @binding(6) var<storage, read_write> pl_grad_dec: array<f32>;
@group(0) @binding(7) var<storage, read_write> pl_partials: array<f32>;
@group(1) @binding(0) var<uniform> plp: PpoParams;

var<workgroup> wg_losses: array<f32, 12 * 256>;

@compute @workgroup_size(256, 1, 1)
fn ppo_loss_compute(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let idx = wg.x * 256u + tid;

    var l_pg = 0.0;
    var l_vf = 0.0;
    var l_ent = 0.0;
    var l_tot = 0.0;
    var l_okl = 0.0;
    var l_kl = 0.0;
    var l_cf = 0.0;
    var l_imp = 0.0;
    var gls0 = 0.0;
    var gls1 = 0.0;
    var gls2 = 0.0;
    var gls3 = 0.0;

    if (idx < plp.NT) {
        let ld = plp.logits_dim;
        let fused = ld + 1u;
        let na = plp.num_atns;
        let inv_NT = 1.0 / f32(plp.NT);
        let d_ent_term = inv_NT * (-plp.ent_coef);
        let midx = plp.mb_off + idx;

        let adv = pl_adv[idx];
        let val_old = pl_val_old[midx];
        let ret = pl_ret[idx];
        let dbase = idx * fused;
        let val_pred = pl_dec[dbase + ld];
        let new_lp = pl_grad_dec[dbase + ld];
        let old_lp = pl_old_lp[midx];
        let logratio = new_lp - old_lp;
        let ratio = exp(logratio);

        // Value loss + grad
        let v_err = val_pred - val_old;
        let v_clipped_flag = abs(v_err) > plp.vf_clip_coef;
        let v_clip = select(val_pred, val_old + clamp(v_err, -plp.vf_clip_coef, plp.vf_clip_coef), v_clipped_flag);
        let vl_un = (val_pred - ret) * (val_pred - ret);
        let vl_cl = (v_clip - ret) * (v_clip - ret);
        let v_loss = 0.5 * max(vl_un, vl_cl);
        let d_val = select(val_pred - ret, 0.0, v_clipped_flag && (vl_cl > vl_un));
        pl_grad_dec[dbase + ld] = inv_NT * plp.vf_coef * d_val;

        // Policy loss + grad
        let lo = 1.0 - plp.clip_coef;
        let hi = 1.0 + plp.clip_coef;
        let ratio_c = clamp(ratio, lo, hi);
        let wa = -adv;
        let pg1 = wa * ratio;
        let pg2 = wa * ratio_c;
        let pg_loss = max(pg1, pg2);
        var d_ratio = wa * inv_NT;
        if (pg2 > pg1 && (ratio <= lo || ratio >= hi)) {
            d_ratio = 0.0;
        }
        let d_nlp = d_ratio * ratio;

        var total_ent = 0.0;
        if (plp.is_continuous != 0u) {
            for (var h = 0u; h < na; h = h + 1u) {
                let mean = safe_mean(pl_dec[dbase + h]);
                let ls = pl_grad_dec[dbase + h];
                let sd = exp(ls);
                let v = sd * sd;
                let act = clamp(pl_act[midx * na + h], -1.0e6, 1.0e6);
                let diff = act - mean;
                let ent = HALF_1_PLUS_LOG_2PI + ls;
                total_ent = total_ent + ent;
                pl_grad_dec[dbase + h] = d_nlp * diff / v;
                let g_ls = d_nlp * (diff * diff / v - 1.0) + d_ent_term;
                if (h == 0u) { gls0 = g_ls; }
                else if (h == 1u) { gls1 = g_ls; }
                else if (h == 2u) { gls2 = g_ls; }
                else if (h == 3u) { gls3 = g_ls; }
            }
        } else {
            var loff = 0u;
            for (var h = 0u; h < na; h = h + 1u) {
                let A = get_act_size(plp.act_sizes, h);
                let act = u32(pl_act[midx * na + h]);
                var ent = 0.0;
                for (var j = 0u; j < A; j = j + 1u) {
                    let lp = pl_grad_dec[dbase + loff + j];
                    ent = ent - exp(lp) * lp;
                }
                total_ent = total_ent + ent;
                for (var j = 0u; j < A; j = j + 1u) {
                    let lp = pl_grad_dec[dbase + loff + j];
                    let p = exp(lp);
                    let ind = select(0.0, 1.0, j == act);
                    pl_grad_dec[dbase + loff + j] = (ind - p) * d_nlp + d_ent_term * p * (-ent - lp);
                }
                loff = loff + A;
            }
        }

        l_pg = pg_loss * inv_NT;
        l_vf = v_loss * inv_NT;
        l_ent = total_ent * inv_NT;
        l_tot = (pg_loss + plp.vf_coef * v_loss - plp.ent_coef * total_ent) * inv_NT;
        l_okl = (-logratio) * inv_NT;
        l_kl = ((ratio - 1.0) - logratio) * inv_NT;
        l_cf = select(0.0, 1.0, abs(ratio - 1.0) > plp.clip_coef) * inv_NT;
        l_imp = ratio * inv_NT;
    }

    wg_losses[0u * 256u + tid] = l_pg;
    wg_losses[1u * 256u + tid] = l_vf;
    wg_losses[2u * 256u + tid] = l_ent;
    wg_losses[3u * 256u + tid] = l_tot;
    wg_losses[4u * 256u + tid] = l_okl;
    wg_losses[5u * 256u + tid] = l_kl;
    wg_losses[6u * 256u + tid] = l_cf;
    wg_losses[7u * 256u + tid] = l_imp;
    wg_losses[8u * 256u + tid] = gls0;
    wg_losses[9u * 256u + tid] = gls1;
    wg_losses[10u * 256u + tid] = gls2;
    wg_losses[11u * 256u + tid] = gls3;
    workgroupBarrier();

    var stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            for (var c = 0u; c < 12u; c = c + 1u) {
                let base = c * 256u;
                wg_losses[base + tid] = wg_losses[base + tid] + wg_losses[base + tid + stride];
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid < 12u) {
        pl_partials[wg.x * 12u + tid] = wg_losses[tid * 256u];
    }
}

@group(0) @binding(0) var<storage, read> pr_partials: array<f32>;
@group(0) @binding(1) var<storage, read_write> pr_acc: array<f32>;
@group(0) @binding(2) var<storage, read_write> pr_grads: array<f32>;

@compute @workgroup_size(12, 1, 1)
fn ppo_loss_reduce(@builtin(local_invocation_id) lid: vec3<u32>) {
    let c = lid.x;
    var s = 0.0;
    for (var b = 0u; b < plp.num_blocks; b = b + 1u) {
        s = s + pr_partials[b * 12u + c];
    }
    if (c < 8u) {
        pr_acc[c] = pr_acc[c] + s;
        if (c == 0u) {
            pr_acc[8u] = pr_acc[8u] + 1.0;
        }
    } else if (plp.is_continuous != 0u) {
        let h = c - 8u;
        if (h < plp.num_atns) {
            pr_grads[plp.logstd_off + h] = s;
        }
    }
}

// =========================================================================
// 7. assemble_decoder_grad: pack [grad_logits, grad_values] -> grad_dec
// =========================================================================
struct AsmParams {
    NT: u32,
    A: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read> as_gl: array<f32>;
@group(0) @binding(1) var<storage, read> as_gv: array<f32>;
@group(0) @binding(2) var<storage, read_write> as_dst: array<f32>;
@group(1) @binding(0) var<uniform> asp: AsmParams;

@compute @workgroup_size(256, 1, 1)
fn assemble_decoder_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let od1 = asp.A + 1u;
    let idx = gid.x;
    if (idx >= asp.NT * od1) { return; }
    let row = idx / od1;
    let col = idx - row * od1;
    if (col < asp.A) {
        as_dst[idx] = as_gl[row * asp.A + col];
    } else {
        as_dst[idx] = as_gv[row];
    }
}
