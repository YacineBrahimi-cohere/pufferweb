// Exact PufferLib 5.0 Muon optimizer kernels (matching algo.cu lines 939-1150).

struct MuonParams {
    n: u32,
    offset: u32,
    num_blocks: u32,
    M: u32,
    p0: f32, // max_grad_norm / eps / a / lr
    p1: f32, // mu / b / wd
    p2: f32, // unused
    p3: f32, // unused
};

@group(0) @binding(0) var<storage, read> m_src: array<f32>;
@group(0) @binding(1) var<storage, read_write> m_dst: array<f32>;
@group(0) @binding(2) var<storage, read_write> m_aux: array<f32>;
@group(0) @binding(3) var<storage, read> m_meta: array<u32>;
@group(0) @binding(4) var<storage, read_write> m_weights: array<f32>;
@group(1) @binding(0) var<uniform> mp: MuonParams;

var<workgroup> wg_sum: array<f32, 256>;
var<workgroup> wg_G: array<f32, 32 * 33>;
var<workgroup> wg_G2: array<f32, 32 * 33>;
var<workgroup> wg_M64: array<f32, 4096>;

const NS_A = array<f32, 5>(4.0848, 3.9505, 3.7418, 2.8769, 2.8366);
const NS_B = array<f32, 5>(-6.8946, -6.3029, -5.5913, -3.1427, -3.0525);
const NS_C = array<f32, 5>(2.9270, 2.6377, 2.3037, 1.2046, 1.2012);

// 1. Sum of squares partials over m_src[offset .. offset+n) -> m_dst[wg.x]
@compute @workgroup_size(256, 1, 1)
fn muon_sum_sq_partials(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = lid.x;
    let stride = 256u * nwg.x;
    var s = 0.0;
    var i = wg.x * 256u + tid;
    while (i < mp.n) {
        let v = m_src[mp.offset + i];
        s = fma(v, v, s);
        i = i + stride;
    }
    wg_sum[tid] = s;
    workgroupBarrier();

    var k = 128u;
    while (k > 0u) {
        if (tid < k) { wg_sum[tid] = wg_sum[tid] + wg_sum[tid + k]; }
        workgroupBarrier();
        k = k >> 1u;
    }
    if (tid == 0u) {
        m_dst[wg.x] = wg_sum[0u];
    }
}

// 2. Reduce m_src[0 .. num_blocks) -> m_dst[0]
@compute @workgroup_size(256, 1, 1)
fn muon_sum_sq_reduce(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var s = 0.0;
    if (tid < mp.num_blocks) {
        s = m_src[tid];
    }
    wg_sum[tid] = s;
    workgroupBarrier();

    var k = 128u;
    while (k > 0u) {
        if (tid < k) { wg_sum[tid] = wg_sum[tid] + wg_sum[tid + k]; }
        workgroupBarrier();
        k = k >> 1u;
    }
    if (tid == 0u) {
        m_dst[0u] = wg_sum[0u];
    }
}

// 3. Global L2 grad clip + Nesterov momentum:
//    m_src = sum_sq_scalar[0], m_dst = mb, m_aux = grads
@compute @workgroup_size(256, 1, 1)
fn muon_clip_nesterov(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= mp.n) { return; }
    let clip_coef = min(mp.p0 / (sqrt(m_src[0u]) + 1e-6), 1.0);
    let g = m_aux[idx] * clip_coef;
    let m = mp.p1 * m_dst[idx] + g;
    m_dst[idx] = m;
    m_aux[idx] = g + mp.p1 * m;
}

// 3b. Fused 1-workgroup global L2 grad norm + clip + Nesterov momentum (for n <= 65536):
//     m_dst = mb, m_aux = grads
@compute @workgroup_size(256, 1, 1)
fn muon_clip_nesterov_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var s = 0.0;
    var i = tid;
    while (i < mp.n) {
        let v = m_aux[i];
        s = fma(v, v, s);
        i = i + 256u;
    }
    wg_sum[tid] = s;
    workgroupBarrier();

    var k = 128u;
    while (k > 0u) {
        if (tid < k) { wg_sum[tid] = wg_sum[tid] + wg_sum[tid + k]; }
        workgroupBarrier();
        k = k >> 1u;
    }
    let clip_coef = min(mp.p0 / (sqrt(wg_sum[0u]) + 1e-6), 1.0);
    let mu = mp.p1;
    i = tid;
    while (i < mp.n) {
        let g = m_aux[i] * clip_coef;
        let m = fma(mu, m_dst[i], g);
        m_dst[i] = m;
        m_aux[i] = fma(mu, m, g);
        i = i + 256u;
    }
}

// 4. L2 normalize matrix slice:
//    m_src = grads, m_dst = x_buf, m_aux = ns_norm_scalar[0]
@compute @workgroup_size(256, 1, 1)
fn muon_l2_normalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= mp.n) { return; }
    let inv_norm = 1.0 / max(sqrt(m_aux[0u]), 1e-7);
    m_dst[idx] = m_src[mp.offset + idx] * inv_norm;
}

// 5. Fold a*I + b*gram into gram_buf (which holds c*gram^2):
//    m_src = gram, m_dst = gram_buf
@compute @workgroup_size(256, 1, 1)
fn muon_gram_poly(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let mm = mp.M * mp.M;
    if (idx >= mm) { return; }
    var v = fma(mp.p1, m_src[idx], m_dst[idx]);
    if (idx % (mp.M + 1u) == 0u) {
        v = v + mp.p0;
    }
    m_dst[idx] = v;
}

// 6. Weight update: m_dst = weights, m_src = grads (supports slice offset)
@compute @workgroup_size(256, 1, 1)
fn muon_weight_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= mp.n) { return; }
    let p = mp.offset + idx;
    m_dst[p] = m_dst[p] - mp.p0 * m_src[p];
}

// 7. Fused single-workgroup-per-matrix parallel 5-step Newton-Schulz + weight update
//    Handles all matrices with min(R, C) <= 32 in ONE dispatch (wg.x = matrix index).
//    Workgroup storage: 2*(32*33) + 256 = 2368 f32 = 9.25 KiB (<= 16 KiB portable limit).
//    Bindings: m_dst = grads, m_aux = muonX (>= nParams), m_meta = matDescs [off,R,C,0], m_weights = weights.
@compute @workgroup_size(256, 1, 1)
fn muon_ns5_batch_fused(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let base_desc = wg.x * 4u;
    let off = m_meta[base_desc + 0u];
    let R = m_meta[base_desc + 1u];
    let C = m_meta[base_desc + 2u];
    let ne = R * C;
    let tall = R > C;
    let M = select(R, C, tall); // min(R, C) <= 32
    let K = select(C, R, tall); // max(R, C)

    // A. L2 norm of grads[off..off+ne) -> normalize into muonX[off..off+ne)
    var sq = 0.0;
    var idx = tid;
    while (idx < ne) {
        let v = m_dst[off + idx];
        sq = fma(v, v, sq);
        idx = idx + 256u;
    }
    wg_sum[tid] = sq;
    workgroupBarrier();

    var red = 128u;
    while (red > 0u) {
        if (tid < red) { wg_sum[tid] = wg_sum[tid] + wg_sum[tid + red]; }
        workgroupBarrier();
        red = red >> 1u;
    }
    let inv_norm = 1.0 / max(sqrt(wg_sum[0u]), 1e-7);

    idx = tid;
    while (idx < ne) {
        m_aux[off + idx] = m_dst[off + idx] * inv_norm;
        idx = idx + 256u;
    }
    storageBarrier();

    let scale = sqrt(max(1.0, f32(R) / f32(C)));
    let lr = mp.p0;
    let warp = tid >> 5u; // 0..7
    let lane = tid & 31u; // 0..31
    let i0 = warp;
    let i1 = warp + 8u;
    let i2 = warp + 16u;
    let i3 = warp + 24u;

    // B. 5 Newton-Schulz iterations (ping-pong muonX <-> grads, final step writes directly to weights)
    for (var s = 0u; s < 5u; s = s + 1u) {
        let even = (s & 1u) == 0u;
        let a_c = NS_A[s];
        let b_c = NS_B[s];
        let c_c = NS_C[s];
        let sc = select(1.0, scale, s == 4u);

        // 1. Gram matrix G (M x M) into wg_G[i * 33 + j]
        if (lane < M) {
            var g0 = 0.0;
            var g1 = 0.0;
            var g2 = 0.0;
            var g3 = 0.0;
            if (tall) {
                if (even) {
                    for (var k = 0u; k < K; k = k + 1u) {
                        let row = off + k * M;
                        let xj = m_aux[row + lane];
                        if (i0 < M) { g0 = fma(m_aux[row + i0], xj, g0); }
                        if (i1 < M) { g1 = fma(m_aux[row + i1], xj, g1); }
                        if (i2 < M) { g2 = fma(m_aux[row + i2], xj, g2); }
                        if (i3 < M) { g3 = fma(m_aux[row + i3], xj, g3); }
                    }
                } else {
                    for (var k = 0u; k < K; k = k + 1u) {
                        let row = off + k * M;
                        let xj = m_dst[row + lane];
                        if (i0 < M) { g0 = fma(m_dst[row + i0], xj, g0); }
                        if (i1 < M) { g1 = fma(m_dst[row + i1], xj, g1); }
                        if (i2 < M) { g2 = fma(m_dst[row + i2], xj, g2); }
                        if (i3 < M) { g3 = fma(m_dst[row + i3], xj, g3); }
                    }
                }
            } else {
                let rj = off + lane * K;
                let r0 = off + i0 * K;
                let r1 = off + i1 * K;
                let r2 = off + i2 * K;
                let r3 = off + i3 * K;
                if (even) {
                    for (var k = 0u; k < K; k = k + 1u) {
                        let xj = m_aux[rj + k];
                        if (i0 < M) { g0 = fma(m_aux[r0 + k], xj, g0); }
                        if (i1 < M) { g1 = fma(m_aux[r1 + k], xj, g1); }
                        if (i2 < M) { g2 = fma(m_aux[r2 + k], xj, g2); }
                        if (i3 < M) { g3 = fma(m_aux[r3 + k], xj, g3); }
                    }
                } else {
                    for (var k = 0u; k < K; k = k + 1u) {
                        let xj = m_dst[rj + k];
                        if (i0 < M) { g0 = fma(m_dst[r0 + k], xj, g0); }
                        if (i1 < M) { g1 = fma(m_dst[r1 + k], xj, g1); }
                        if (i2 < M) { g2 = fma(m_dst[r2 + k], xj, g2); }
                        if (i3 < M) { g3 = fma(m_dst[r3 + k], xj, g3); }
                    }
                }
            }
            if (i0 < M) { wg_G[i0 * 33u + lane] = g0; }
            if (i1 < M) { wg_G[i1 * 33u + lane] = g1; }
            if (i2 < M) { wg_G[i2 * 33u + lane] = g2; }
            if (i3 < M) { wg_G[i3 * 33u + lane] = g3; }
        }
        workgroupBarrier();

        // 2. Polynomial G2 = a*I + b*G + c*(G @ G) into wg_G2[i * 33 + j]
        if (lane < M) {
            var i = warp;
            while (i < M) {
                let row_g = i * 33u;
                var dot = 0.0;
                for (var k = 0u; k < M; k = k + 1u) {
                    dot = fma(wg_G[row_g + k], wg_G[k * 33u + lane], dot);
                }
                var v = fma(b_c, wg_G[row_g + lane], c_c * dot);
                if (i == lane) { v = v + a_c; }
                wg_G2[row_g + lane] = v;
                i = i + 8u;
            }
        }
        workgroupBarrier();

        // 3. Apply dst = sc * (tall ? src @ G2 : G2 @ src); on s == 4 fuse W -= lr * dst
        if (tall) {
            if (lane < M) {
                var r = warp;
                while (r < R) {
                    let row = off + r * M;
                    var acc = 0.0;
                    if (even) {
                        for (var k = 0u; k < M; k = k + 1u) {
                            acc = fma(m_aux[row + k], wg_G2[k * 33u + lane], acc);
                        }
                        let out_v = acc * sc;
                        if (s == 4u) {
                            m_weights[row + lane] = m_weights[row + lane] - lr * out_v;
                        } else {
                            m_dst[row + lane] = out_v;
                        }
                    } else {
                        for (var k = 0u; k < M; k = k + 1u) {
                            acc = fma(m_dst[row + k], wg_G2[k * 33u + lane], acc);
                        }
                        m_aux[row + lane] = acc * sc;
                    }
                    r = r + 8u;
                }
            }
        } else {
            var idx2 = tid;
            while (idx2 < ne) {
                let r = idx2 / C;
                let c = idx2 % C;
                let g2_row = r * 33u;
                var acc = 0.0;
                if (even) {
                    for (var k = 0u; k < M; k = k + 1u) {
                        acc = fma(wg_G2[g2_row + k], m_aux[off + k * C + c], acc);
                    }
                    let out_v = acc * sc;
                    if (s == 4u) {
                        m_weights[off + idx2] = m_weights[off + idx2] - lr * out_v;
                    } else {
                        m_dst[off + idx2] = out_v;
                    }
                } else {
                    for (var k = 0u; k < M; k = k + 1u) {
                        acc = fma(wg_G2[g2_row + k], m_dst[off + k * C + c], acc);
                    }
                    m_aux[off + idx2] = acc * sc;
                }
                idx2 = idx2 + 256u;
            }
        }
        if (s < 4u) {
            storageBarrier();
        }
    }
}

// 8. Fused single-workgroup-per-matrix NS5 + weight update for 32 < min(R, C) <= 64 (e.g. Pong H=64).
//    Uses exactly 4096 f32 = 16 KiB shared memory (wg_M64) so it stays within portable WebGPU limits.
@compute @workgroup_size(256, 1, 1)
fn muon_ns5_m64_fused(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let base_desc = wg.x * 4u;
    let off = m_meta[base_desc + 0u];
    let R = m_meta[base_desc + 1u];
    let C = m_meta[base_desc + 2u];
    let ne = R * C;
    let tall = R > C;
    let M = select(R, C, tall); // 33..64
    let K = select(C, R, tall);

    // A. L2 norm using wg_M64[0..255]
    var sq = 0.0;
    var idx = tid;
    while (idx < ne) {
        let v = m_dst[off + idx];
        sq = fma(v, v, sq);
        idx = idx + 256u;
    }
    wg_M64[tid] = sq;
    workgroupBarrier();

    var red = 128u;
    while (red > 0u) {
        if (tid < red) { wg_M64[tid] = wg_M64[tid] + wg_M64[tid + red]; }
        workgroupBarrier();
        red = red >> 1u;
    }
    let inv_norm = 1.0 / max(sqrt(wg_M64[0u]), 1e-7);

    idx = tid;
    while (idx < ne) {
        m_aux[off + idx] = m_dst[off + idx] * inv_norm;
        idx = idx + 256u;
    }
    storageBarrier();

    let scale = sqrt(max(1.0, f32(R) / f32(C)));
    let lr = mp.p0;
    let tx = tid & 63u; // 0..63
    let ty = tid >> 6u; // 0..3

    for (var s = 0u; s < 5u; s = s + 1u) {
        let even = (s & 1u) == 0u;
        let a_c = NS_A[s];
        let b_c = NS_B[s];
        let c_c = NS_C[s];
        let sc = select(1.0, scale, s == 4u);

        // 1. Gram matrix G (M x M) into wg_M64[i * 64 + tx]
        if (tx < M) {
            for (var rb = 0u; rb < 4u; rb = rb + 1u) {
                let i0 = rb * 16u + ty;
                let i1 = i0 + 4u;
                let i2 = i0 + 8u;
                let i3 = i0 + 12u;
                if (i0 < M) {
                    var g0 = 0.0; var g1 = 0.0; var g2 = 0.0; var g3 = 0.0;
                    if (tall) {
                        if (even) {
                            for (var k = 0u; k < K; k = k + 1u) {
                                let row = off + k * M;
                                let xj = m_aux[row + tx];
                                g0 = fma(m_aux[row + i0], xj, g0);
                                if (i1 < M) { g1 = fma(m_aux[row + i1], xj, g1); }
                                if (i2 < M) { g2 = fma(m_aux[row + i2], xj, g2); }
                                if (i3 < M) { g3 = fma(m_aux[row + i3], xj, g3); }
                            }
                        } else {
                            for (var k = 0u; k < K; k = k + 1u) {
                                let row = off + k * M;
                                let xj = m_dst[row + tx];
                                g0 = fma(m_dst[row + i0], xj, g0);
                                if (i1 < M) { g1 = fma(m_dst[row + i1], xj, g1); }
                                if (i2 < M) { g2 = fma(m_dst[row + i2], xj, g2); }
                                if (i3 < M) { g3 = fma(m_dst[row + i3], xj, g3); }
                            }
                        }
                    } else {
                        let rj = off + tx * K;
                        let r0 = off + i0 * K;
                        let r1 = off + i1 * K;
                        let r2 = off + i2 * K;
                        let r3 = off + i3 * K;
                        if (even) {
                            for (var k = 0u; k < K; k = k + 1u) {
                                let xj = m_aux[rj + k];
                                g0 = fma(m_aux[r0 + k], xj, g0);
                                if (i1 < M) { g1 = fma(m_aux[r1 + k], xj, g1); }
                                if (i2 < M) { g2 = fma(m_aux[r2 + k], xj, g2); }
                                if (i3 < M) { g3 = fma(m_aux[r3 + k], xj, g3); }
                            }
                        } else {
                            for (var k = 0u; k < K; k = k + 1u) {
                                let xj = m_dst[rj + k];
                                g0 = fma(m_dst[r0 + k], xj, g0);
                                if (i1 < M) { g1 = fma(m_dst[r1 + k], xj, g1); }
                                if (i2 < M) { g2 = fma(m_dst[r2 + k], xj, g2); }
                                if (i3 < M) { g3 = fma(m_dst[r3 + k], xj, g3); }
                            }
                        }
                    }
                    wg_M64[i0 * 64u + tx] = g0;
                    if (i1 < M) { wg_M64[i1 * 64u + tx] = g1; }
                    if (i2 < M) { wg_M64[i2 * 64u + tx] = g2; }
                    if (i3 < M) { wg_M64[i3 * 64u + tx] = g3; }
                }
            }
        }
        workgroupBarrier();

        // 2. Polynomial G2 = a*I + b*G + c*(G @ G) into thread registers, then write back into wg_M64
        var g2_reg: array<f32, 16>;
        if (tx < M) {
            for (var u = 0u; u < 16u; u = u + 1u) {
                let i = ty + u * 4u;
                if (i < M) {
                    let row_g = i * 64u;
                    var dot = 0.0;
                    for (var k = 0u; k < M; k = k + 1u) {
                        dot = fma(wg_M64[row_g + k], wg_M64[k * 64u + tx], dot);
                    }
                    var v = fma(b_c, wg_M64[row_g + tx], c_c * dot);
                    if (i == tx) { v = v + a_c; }
                    g2_reg[u] = v;
                }
            }
        }
        workgroupBarrier();

        if (tx < M) {
            for (var u = 0u; u < 16u; u = u + 1u) {
                let i = ty + u * 4u;
                if (i < M) {
                    wg_M64[i * 64u + tx] = g2_reg[u];
                }
            }
        }
        workgroupBarrier();

        // 3. Apply dst = sc * (tall ? src @ G2 : G2 @ src); on s == 4 fuse W -= lr * dst
        if (tall) {
            if (tx < M) {
                var r = ty;
                while (r < R) {
                    let row = off + r * M;
                    var acc = 0.0;
                    if (even) {
                        for (var k = 0u; k < M; k = k + 1u) {
                            acc = fma(m_aux[row + k], wg_M64[k * 64u + tx], acc);
                        }
                        let out_v = acc * sc;
                        if (s == 4u) {
                            m_weights[row + tx] = m_weights[row + tx] - lr * out_v;
                        } else {
                            m_dst[row + tx] = out_v;
                        }
                    } else {
                        for (var k = 0u; k < M; k = k + 1u) {
                            acc = fma(m_dst[row + k], wg_M64[k * 64u + tx], acc);
                        }
                        m_aux[row + tx] = acc * sc;
                    }
                    r = r + 4u;
                }
            }
        } else {
            var idx2 = tid;
            while (idx2 < ne) {
                let r = idx2 / C;
                let c = idx2 % C;
                let g2_row = r * 64u;
                var acc = 0.0;
                if (even) {
                    for (var k = 0u; k < M; k = k + 1u) {
                        acc = fma(wg_M64[g2_row + k], m_aux[off + k * C + c], acc);
                    }
                    let out_v = acc * sc;
                    if (s == 4u) {
                        m_weights[off + idx2] = m_weights[off + idx2] - lr * out_v;
                    } else {
                        m_dst[off + idx2] = out_v;
                    }
                } else {
                    for (var k = 0u; k < M; k = k + 1u) {
                        acc = fma(wg_M64[g2_row + k], m_dst[off + k * C + c], acc);
                    }
                    m_aux[off + idx2] = acc * sc;
                }
                idx2 = idx2 + 256u;
            }
        }
        if (s < 4u) {
            storageBarrier();
        }
    }
}
