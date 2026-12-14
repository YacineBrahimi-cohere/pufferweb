// Optional shader-f16 accelerated GEMM kernels (compiled only when device supports shader-f16).
// Uses f16 shared-memory tiles + native vec4<f16> inner FMA with f32 outer tile accumulation.
// Used exclusively for O(1) forward & rollout GEMMs (never tiny 1/mbSize gradients).
enable f16;

struct GemmParams {
    M: u32,
    N: u32,
    K: u32,
    op_a: u32,
    op_b: u32,
    a_off: u32,
    b_off: u32,
    c_off: u32,
    alpha: f32,
    beta: f32,
    split_k: u32,
    k_chunk: u32,
};

@group(0) @binding(0) var<storage, read> A_buf: array<f32>;
@group(0) @binding(1) var<storage, read> B_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> C_buf: array<f32>;
@group(1) @binding(0) var<uniform> p: GemmParams;

// 1. 64x32 output tile (8x16 = 128 threads, 4x4/thread), TILE_K = 32, shared mem: 6.5 KiB
var<workgroup> As64x32h: array<f16, 32 * 68>;
var<workgroup> Bs32x32h: array<f16, 32 * 36>;

@compute @workgroup_size(8, 16, 1)
fn gemm_64x32_f16(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x; // 0..7
    let ty = lid.y; // 0..15
    let tid = ty * 8u + tx; // 0..127
    let row_base = wg.y * 64u;
    let col_base = wg.x * 32u;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let num_tiles = (p.K + 31u) / 32u;
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k_base = t * 32u;

        // Load 64x32 A tile (2048 elems / 128 threads = 16/thread) -> As64x32h[ak * 68 + am]
        if (p.op_a == 0u) {
            for (var i = 0u; i < 16u; i = i + 1u) {
                let idx = tid + i * 128u;
                let am = idx >> 5u;
                let ak = idx & 31u;
                let gm = row_base + am;
                let gk = k_base + ak;
                var val = 0.0h;
                if (gm < p.M && gk < p.K) {
                    val = f16(A_buf[p.a_off + gm * p.K + gk]);
                }
                As64x32h[ak * 68u + am] = val;
            }
        } else {
            for (var i = 0u; i < 16u; i = i + 1u) {
                let idx = tid + i * 128u;
                let ak = idx >> 6u;
                let am = idx & 63u;
                let gk = k_base + ak;
                let gm = row_base + am;
                var val = 0.0h;
                if (gk < p.K && gm < p.M) {
                    val = f16(A_buf[p.a_off + gk * p.M + gm]);
                }
                As64x32h[ak * 68u + am] = val;
            }
        }

        // Load 32x32 B tile (1024 elems / 128 threads = 8/thread) -> Bs32x32h[bk * 36 + bn]
        if (p.op_b == 0u) {
            for (var i = 0u; i < 8u; i = i + 1u) {
                let idx = tid + i * 128u;
                let bk = idx >> 5u;
                let bn = idx & 31u;
                let gk = k_base + bk;
                let gn = col_base + bn;
                var val = 0.0h;
                if (gk < p.K && gn < p.N) {
                    val = f16(B_buf[p.b_off + gk * p.N + gn]);
                }
                Bs32x32h[bk * 36u + bn] = val;
            }
        } else {
            for (var i = 0u; i < 8u; i = i + 1u) {
                let idx = tid + i * 128u;
                let bn = idx >> 5u;
                let bk = idx & 31u;
                let gn = col_base + bn;
                let gk = k_base + bk;
                var val = 0.0h;
                if (gn < p.N && gk < p.K) {
                    val = f16(B_buf[p.b_off + gn * p.K + gk]);
                }
                Bs32x32h[bk * 36u + bn] = val;
            }
        }

        workgroupBarrier();

        let r0 = ty * 4u;
        let c0 = tx * 4u;
        var t0 = vec4<f16>(0.0h);
        var t1 = vec4<f16>(0.0h);
        var t2 = vec4<f16>(0.0h);
        var t3 = vec4<f16>(0.0h);
        for (var k = 0u; k < 32u; k = k + 1u) {
            let ab = k * 68u + r0;
            let bb = k * 36u + c0;
            let bv = vec4<f16>(Bs32x32h[bb], Bs32x32h[bb + 1u], Bs32x32h[bb + 2u], Bs32x32h[bb + 3u]);
            t0 = fma(vec4<f16>(As64x32h[ab]), bv, t0);
            t1 = fma(vec4<f16>(As64x32h[ab + 1u]), bv, t1);
            t2 = fma(vec4<f16>(As64x32h[ab + 2u]), bv, t2);
            t3 = fma(vec4<f16>(As64x32h[ab + 3u]), bv, t3);
        }
        acc0 = acc0 + vec4<f32>(t0);
        acc1 = acc1 + vec4<f32>(t1);
        acc2 = acc2 + vec4<f32>(t2);
        acc3 = acc3 + vec4<f32>(t3);

        workgroupBarrier();
    }

    let r0 = row_base + ty * 4u;
    let c0 = col_base + tx * 4u;
    let accs = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
    for (var dr = 0u; dr < 4u; dr = dr + 1u) {
        let gm = r0 + dr;
        if (gm < p.M) {
            let v = accs[dr] * p.alpha;
            for (var dc = 0u; dc < 4u; dc = dc + 1u) {
                let gn = c0 + dc;
                if (gn < p.N) {
                    let c_idx = p.c_off + gm * p.N + gn;
                    if (p.beta == 0.0) {
                        C_buf[c_idx] = v[dc];
                    } else {
                        C_buf[c_idx] = v[dc] + p.beta * C_buf[c_idx];
                    }
                }
            }
        }
    }
}

// 2. 64x64 output tile (16x16 = 256 threads, 4x4/thread), TILE_K = 32, shared mem: 8.5 KiB
var<workgroup> As64h: array<f16, 32 * 68>;
var<workgroup> Bs64h: array<f16, 32 * 68>;

@compute @workgroup_size(16, 16, 1)
fn gemm_64x64_f16(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;
    let row_base = wg.y * 64u;
    let col_base = wg.x * 64u;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let num_tiles = (p.K + 31u) / 32u;
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k_base = t * 32u;

        if (p.op_a == 0u) {
            for (var i = 0u; i < 8u; i = i + 1u) {
                let idx = tid + i * 256u;
                let am = idx >> 5u;
                let ak = idx & 31u;
                let gm = row_base + am;
                let gk = k_base + ak;
                var val = 0.0h;
                if (gm < p.M && gk < p.K) {
                    val = f16(A_buf[p.a_off + gm * p.K + gk]);
                }
                As64h[ak * 68u + am] = val;
            }
        } else {
            for (var i = 0u; i < 8u; i = i + 1u) {
                let idx = tid + i * 256u;
                let ak = idx >> 6u;
                let am = idx & 63u;
                let gk = k_base + ak;
                let gm = row_base + am;
                var val = 0.0h;
                if (gk < p.K && gm < p.M) {
                    val = f16(A_buf[p.a_off + gk * p.M + gm]);
                }
                As64h[ak * 68u + am] = val;
            }
        }

        if (p.op_b == 0u) {
            for (var i = 0u; i < 8u; i = i + 1u) {
                let idx = tid + i * 256u;
                let bk = idx >> 6u;
                let bn = idx & 63u;
                let gk = k_base + bk;
                let gn = col_base + bn;
                var val = 0.0h;
                if (gk < p.K && gn < p.N) {
                    val = f16(B_buf[p.b_off + gk * p.N + gn]);
                }
                Bs64h[bk * 68u + bn] = val;
            }
        } else {
            for (var i = 0u; i < 8u; i = i + 1u) {
                let idx = tid + i * 256u;
                let bn = idx >> 5u;
                let bk = idx & 31u;
                let gn = col_base + bn;
                let gk = k_base + bk;
                var val = 0.0h;
                if (gn < p.N && gk < p.K) {
                    val = f16(B_buf[p.b_off + gn * p.K + gk]);
                }
                Bs64h[bk * 68u + bn] = val;
            }
        }

        workgroupBarrier();

        let r0 = ty * 4u;
        let c0 = tx * 4u;
        var t0 = vec4<f16>(0.0h);
        var t1 = vec4<f16>(0.0h);
        var t2 = vec4<f16>(0.0h);
        var t3 = vec4<f16>(0.0h);
        for (var k = 0u; k < 32u; k = k + 1u) {
            let ab = k * 68u + r0;
            let bb = k * 68u + c0;
            let bv = vec4<f16>(Bs64h[bb], Bs64h[bb + 1u], Bs64h[bb + 2u], Bs64h[bb + 3u]);
            t0 = fma(vec4<f16>(As64h[ab]), bv, t0);
            t1 = fma(vec4<f16>(As64h[ab + 1u]), bv, t1);
            t2 = fma(vec4<f16>(As64h[ab + 2u]), bv, t2);
            t3 = fma(vec4<f16>(As64h[ab + 3u]), bv, t3);
        }
        acc0 = acc0 + vec4<f32>(t0);
        acc1 = acc1 + vec4<f32>(t1);
        acc2 = acc2 + vec4<f32>(t2);
        acc3 = acc3 + vec4<f32>(t3);

        workgroupBarrier();
    }

    let r0 = row_base + ty * 4u;
    let c0 = col_base + tx * 4u;
    let accs = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
    for (var dr = 0u; dr < 4u; dr = dr + 1u) {
        let gm = r0 + dr;
        if (gm < p.M) {
            let v = accs[dr] * p.alpha;
            for (var dc = 0u; dc < 4u; dc = dc + 1u) {
                let gn = c0 + dc;
                if (gn < p.N) {
                    let c_idx = p.c_off + gm * p.N + gn;
                    if (p.beta == 0.0) {
                        C_buf[c_idx] = v[dc];
                    } else {
                        C_buf[c_idx] = v[dc] + p.beta * C_buf[c_idx];
                    }
                }
            }
        }
    }
}

// 3. 32x32 output tile (16x16 = 256 threads, 2x2/thread), TILE_K = 32, shared mem: 4.5 KiB
var<workgroup> As32h: array<f16, 32 * 36>;
var<workgroup> Bs32h: array<f16, 32 * 36>;

@compute @workgroup_size(16, 16, 1)
fn gemm_32x32_f16(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;
    let row_base = wg.y * 32u;
    let col_base = wg.x * 32u;

    var acc00 = 0.0;
    var acc01 = 0.0;
    var acc10 = 0.0;
    var acc11 = 0.0;

    let num_tiles = (p.K + 31u) / 32u;
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k_base = t * 32u;

        if (p.op_a == 1u) {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let ak = idx >> 5u;
                let am = idx & 31u;
                let gk = k_base + ak;
                let gm = row_base + am;
                var val = 0.0h;
                if (gk < p.K && gm < p.M) {
                    val = f16(A_buf[p.a_off + gk * p.M + gm]);
                }
                As32h[ak * 36u + am] = val;
            }
        } else {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let am = idx >> 5u;
                let ak = idx & 31u;
                let gm = row_base + am;
                let gk = k_base + ak;
                var val = 0.0h;
                if (gm < p.M && gk < p.K) {
                    val = f16(A_buf[p.a_off + gm * p.K + gk]);
                }
                As32h[ak * 36u + am] = val;
            }
        }

        if (p.op_b == 0u) {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let bk = idx >> 5u;
                let bn = idx & 31u;
                let gk = k_base + bk;
                let gn = col_base + bn;
                var val = 0.0h;
                if (gk < p.K && gn < p.N) {
                    val = f16(B_buf[p.b_off + gk * p.N + gn]);
                }
                Bs32h[bk * 36u + bn] = val;
            }
        } else {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let bn = idx >> 5u;
                let bk = idx & 31u;
                let gn = col_base + bn;
                let gk = k_base + bk;
                var val = 0.0h;
                if (gn < p.N && gk < p.K) {
                    val = f16(B_buf[p.b_off + gn * p.K + gk]);
                }
                Bs32h[bk * 36u + bn] = val;
            }
        }

        workgroupBarrier();

        var t00 = 0.0h; var t01 = 0.0h; var t10 = 0.0h; var t11 = 0.0h;
        for (var k = 0u; k < 32u; k = k + 1u) {
            let base_k = k * 36u;
            let a0 = As32h[base_k + ty];
            let a1 = As32h[base_k + ty + 16u];
            let b0 = Bs32h[base_k + tx];
            let b1 = Bs32h[base_k + tx + 16u];
            t00 = fma(a0, b0, t00);
            t01 = fma(a0, b1, t01);
            t10 = fma(a1, b0, t10);
            t11 = fma(a1, b1, t11);
        }
        acc00 = acc00 + f32(t00);
        acc01 = acc01 + f32(t01);
        acc10 = acc10 + f32(t10);
        acc11 = acc11 + f32(t11);

        workgroupBarrier();
    }

    let r0 = row_base + ty;
    let r1 = r0 + 16u;
    let c0 = col_base + tx;
    let c1 = c0 + 16u;
    if (r0 < p.M) {
        if (c0 < p.N) {
            let ci = p.c_off + r0 * p.N + c0;
            if (p.beta == 0.0) { C_buf[ci] = acc00 * p.alpha; } else { C_buf[ci] = acc00 * p.alpha + p.beta * C_buf[ci]; }
        }
        if (c1 < p.N) {
            let ci = p.c_off + r0 * p.N + c1;
            if (p.beta == 0.0) { C_buf[ci] = acc01 * p.alpha; } else { C_buf[ci] = acc01 * p.alpha + p.beta * C_buf[ci]; }
        }
    }
    if (r1 < p.M) {
        if (c0 < p.N) {
            let ci = p.c_off + r1 * p.N + c0;
            if (p.beta == 0.0) { C_buf[ci] = acc10 * p.alpha; } else { C_buf[ci] = acc10 * p.alpha + p.beta * C_buf[ci]; }
        }
        if (c1 < p.N) {
            let ci = p.c_off + r1 * p.N + c1;
            if (p.beta == 0.0) { C_buf[ci] = acc11 * p.alpha; } else { C_buf[ci] = acc11 * p.alpha + p.beta * C_buf[ci]; }
        }
    }
}
