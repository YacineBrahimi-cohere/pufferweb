// High-performance shape-matched tiled GEMM for WebGPU compute (f32).
// Row-major layout:
//   op_a == 0 (N): A is (M, K), A[m, k] = a[a_off + m*K + k]
//   op_a == 1 (T): A is (K, M), A[m, k] = a[a_off + k*M + m]
//   op_b == 0 (N): B is (K, N), B[k, n] = b[b_off + k*N + n]
//   op_b == 1 (T): B is (N, K), B[k, n] = b[b_off + n*K + k]
//   C is (M, N): C[m, n] = alpha * sum_k A[m,k]*B[k,n] + beta * C[m,n]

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

// -----------------------------------------------------------------------------
// 1. 64x64 output tile (16x16 threads, 4x4/thread), TILE_K = 16
//    Coalesced unit-stride global loads for all (op_a, op_b) + 65-stride padded shared mem (8.1 KiB)
// -----------------------------------------------------------------------------
var<workgroup> As64: array<f32, 16 * 65>;
var<workgroup> Bs64: array<f32, 16 * 65>;

@compute @workgroup_size(16, 16, 1)
fn gemm_tiled(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x; // 0..15 (along N)
    let ty = lid.y; // 0..15 (along M)
    let tid = ty * 16u + tx; // 0..255
    let row_base = wg.y * 64u;
    let col_base = wg.x * 64u;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let num_tiles = (p.K + 15u) / 16u;
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k_base = t * 16u;

        // Load 64x16 A tile -> As64[ak * 65 + am]
        if (p.op_a == 0u) {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let am = idx >> 4u;
                let ak = idx & 15u;
                let gm = row_base + am;
                let gk = k_base + ak;
                var val = 0.0;
                if (gm < p.M && gk < p.K) {
                    val = A_buf[p.a_off + gm * p.K + gk];
                }
                As64[ak * 65u + am] = val;
            }
        } else {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let ak = idx >> 6u;
                let am = idx & 63u;
                let gk = k_base + ak;
                let gm = row_base + am;
                var val = 0.0;
                if (gk < p.K && gm < p.M) {
                    val = A_buf[p.a_off + gk * p.M + gm];
                }
                As64[ak * 65u + am] = val;
            }
        }

        // Load 16x64 B tile -> Bs64[bk * 65 + bn]
        if (p.op_b == 0u) {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let bk = idx >> 6u;
                let bn = idx & 63u;
                let gk = k_base + bk;
                let gn = col_base + bn;
                var val = 0.0;
                if (gk < p.K && gn < p.N) {
                    val = B_buf[p.b_off + gk * p.N + gn];
                }
                Bs64[bk * 65u + bn] = val;
            }
        } else {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let bn = idx >> 4u;
                let bk = idx & 15u;
                let gn = col_base + bn;
                let gk = k_base + bk;
                var val = 0.0;
                if (gn < p.N && gk < p.K) {
                    val = B_buf[p.b_off + gn * p.K + gk];
                }
                Bs64[bk * 65u + bn] = val;
            }
        }

        workgroupBarrier();

        let r0 = ty * 4u;
        let c0 = tx * 4u;
        for (var k = 0u; k < 16u; k = k + 1u) {
            let ab = k * 65u + r0;
            let bb = k * 65u + c0;
            let bv = vec4<f32>(Bs64[bb], Bs64[bb + 1u], Bs64[bb + 2u], Bs64[bb + 3u]);
            acc0 = fma(vec4<f32>(As64[ab]), bv, acc0);
            acc1 = fma(vec4<f32>(As64[ab + 1u]), bv, acc1);
            acc2 = fma(vec4<f32>(As64[ab + 2u]), bv, acc2);
            acc3 = fma(vec4<f32>(As64[ab + 3u]), bv, acc3);
        }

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

// -----------------------------------------------------------------------------
// 2. 64x32 output tile (8x16 = 128 threads, 4x4/thread), TILE_K = 16
//    Exact fit for N = 32, 64, 96, 192 (zero wasted threads!). Shared mem: 6.1 KiB.
// -----------------------------------------------------------------------------
var<workgroup> As64x16: array<f32, 16 * 65>;
var<workgroup> Bs16x32: array<f32, 16 * 33>;

@compute @workgroup_size(8, 16, 1)
fn gemm_64x32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x; // 0..7  (along N -> 32 cols)
    let ty = lid.y; // 0..15 (along M -> 64 rows)
    let tid = ty * 8u + tx; // 0..127
    let row_base = wg.y * 64u;
    let col_base = wg.x * 32u;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let num_tiles = (p.K + 15u) / 16u;
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k_base = t * 16u;

        // Load 64x16 A tile (1024 elems / 128 threads = 8/thread) -> As64x16[ak * 65 + am]
        if (p.op_a == 0u) {
            for (var i = 0u; i < 8u; i = i + 1u) {
                let idx = tid + i * 128u;
                let am = idx >> 4u;
                let ak = idx & 15u;
                let gm = row_base + am;
                let gk = k_base + ak;
                var val = 0.0;
                if (gm < p.M && gk < p.K) {
                    val = A_buf[p.a_off + gm * p.K + gk];
                }
                As64x16[ak * 65u + am] = val;
            }
        } else {
            for (var i = 0u; i < 8u; i = i + 1u) {
                let idx = tid + i * 128u;
                let ak = idx >> 6u;
                let am = idx & 63u;
                let gk = k_base + ak;
                let gm = row_base + am;
                var val = 0.0;
                if (gk < p.K && gm < p.M) {
                    val = A_buf[p.a_off + gk * p.M + gm];
                }
                As64x16[ak * 65u + am] = val;
            }
        }

        // Load 16x32 B tile (512 elems / 128 threads = 4/thread) -> Bs16x32[bk * 33 + bn]
        if (p.op_b == 0u) {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 128u;
                let bk = idx >> 5u;
                let bn = idx & 31u;
                let gk = k_base + bk;
                let gn = col_base + bn;
                var val = 0.0;
                if (gk < p.K && gn < p.N) {
                    val = B_buf[p.b_off + gk * p.N + gn];
                }
                Bs16x32[bk * 33u + bn] = val;
            }
        } else {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 128u;
                let bn = idx >> 4u;
                let bk = idx & 15u;
                let gn = col_base + bn;
                let gk = k_base + bk;
                var val = 0.0;
                if (gn < p.N && gk < p.K) {
                    val = B_buf[p.b_off + gn * p.K + gk];
                }
                Bs16x32[bk * 33u + bn] = val;
            }
        }

        workgroupBarrier();

        let r0 = ty * 4u;
        let c0 = tx * 4u;
        for (var k = 0u; k < 16u; k = k + 1u) {
            let ab = k * 65u + r0;
            let bb = k * 33u + c0;
            let bv = vec4<f32>(Bs16x32[bb], Bs16x32[bb + 1u], Bs16x32[bb + 2u], Bs16x32[bb + 3u]);
            acc0 = fma(vec4<f32>(As64x16[ab]), bv, acc0);
            acc1 = fma(vec4<f32>(As64x16[ab + 1u]), bv, acc1);
            acc2 = fma(vec4<f32>(As64x16[ab + 2u]), bv, acc2);
            acc3 = fma(vec4<f32>(As64x16[ab + 3u]), bv, acc3);
        }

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

// -----------------------------------------------------------------------------
// 3. 32x32 output tile (16x16 threads, 2x2/thread), TILE_K = 32 (direct output)
//    High workgroup parallelism for moderate-M rollout GEMMs. Shared mem: 8.25 KiB.
// -----------------------------------------------------------------------------
var<workgroup> As32: array<f32, 32 * 33>;
var<workgroup> Bs32: array<f32, 32 * 33>;

@compute @workgroup_size(16, 16, 1)
fn gemm_32x32(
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
                var val = 0.0;
                if (gk < p.K && gm < p.M) {
                    val = A_buf[p.a_off + gk * p.M + gm];
                }
                As32[ak * 33u + am] = val;
            }
        } else {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let am = idx >> 5u;
                let ak = idx & 31u;
                let gm = row_base + am;
                let gk = k_base + ak;
                var val = 0.0;
                if (gm < p.M && gk < p.K) {
                    val = A_buf[p.a_off + gm * p.K + gk];
                }
                As32[ak * 33u + am] = val;
            }
        }

        if (p.op_b == 0u) {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let bk = idx >> 5u;
                let bn = idx & 31u;
                let gk = k_base + bk;
                let gn = col_base + bn;
                var val = 0.0;
                if (gk < p.K && gn < p.N) {
                    val = B_buf[p.b_off + gk * p.N + gn];
                }
                Bs32[bk * 33u + bn] = val;
            }
        } else {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let bn = idx >> 5u;
                let bk = idx & 31u;
                let gn = col_base + bn;
                let gk = k_base + bk;
                var val = 0.0;
                if (gn < p.N && gk < p.K) {
                    val = B_buf[p.b_off + gn * p.K + gk];
                }
                Bs32[bk * 33u + bn] = val;
            }
        }

        workgroupBarrier();

        for (var k = 0u; k < 32u; k = k + 1u) {
            let base_k = k * 33u;
            let a0 = As32[base_k + ty];
            let a1 = As32[base_k + ty + 16u];
            let b0 = Bs32[base_k + tx];
            let b1 = Bs32[base_k + tx + 16u];
            acc00 = fma(a0, b0, acc00);
            acc01 = fma(a0, b1, acc01);
            acc10 = fma(a1, b0, acc10);
            acc11 = fma(a1, b1, acc11);
        }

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

// -----------------------------------------------------------------------------
// 4. Narrow-N 32x8 output tile (32x4 = 128 threads, 1x2/thread), TILE_K = 32
//    Tailored for decoder GEMMs (N = 3..8, large M): 100% active threads, coalesced loads.
// -----------------------------------------------------------------------------
var<workgroup> AsN: array<f32, 32 * 33>;
var<workgroup> BsN: array<f32, 8 * 33>;

@compute @workgroup_size(32, 4, 1)
fn gemm_narrow(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x; // 0..31 (along M)
    let ty = lid.y; // 0..3  (along N)
    let tid = ty * 32u + tx; // 0..127
    let row_base = wg.y * 32u;
    let col_base = wg.x * 8u;

    var acc0 = 0.0;
    var acc1 = 0.0;

    let num_tiles = (p.K + 31u) / 32u;
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k_base = t * 32u;

        // Load 32x32 A tile -> AsN[am * 33 + ak]
        if (p.op_a == 0u) {
            for (var i = 0u; i < 8u; i = i + 1u) {
                let idx = tid + i * 128u;
                let am = idx >> 5u;
                let ak = idx & 31u;
                let gm = row_base + am;
                let gk = k_base + ak;
                var val = 0.0;
                if (gm < p.M && gk < p.K) {
                    val = A_buf[p.a_off + gm * p.K + gk];
                }
                AsN[am * 33u + ak] = val;
            }
        } else {
            for (var i = 0u; i < 8u; i = i + 1u) {
                let idx = tid + i * 128u;
                let ak = idx >> 5u;
                let am = idx & 31u;
                let gk = k_base + ak;
                let gm = row_base + am;
                var val = 0.0;
                if (gk < p.K && gm < p.M) {
                    val = A_buf[p.a_off + gk * p.M + gm];
                }
                AsN[am * 33u + ak] = val;
            }
        }

        // Load 8x32 B tile -> BsN[bn * 33 + bk]
        if (p.op_b == 1u) {
            for (var i = 0u; i < 2u; i = i + 1u) {
                let idx = tid + i * 128u;
                let bn = idx >> 5u;
                let bk = idx & 31u;
                let gn = col_base + bn;
                let gk = k_base + bk;
                var val = 0.0;
                if (gn < p.N && gk < p.K) {
                    val = B_buf[p.b_off + gn * p.K + gk];
                }
                BsN[bn * 33u + bk] = val;
            }
        } else {
            for (var i = 0u; i < 2u; i = i + 1u) {
                let idx = tid + i * 128u;
                let bk = idx >> 3u;
                let bn = idx & 7u;
                let gk = k_base + bk;
                let gn = col_base + bn;
                var val = 0.0;
                if (gk < p.K && gn < p.N) {
                    val = B_buf[p.b_off + gk * p.N + gn];
                }
                BsN[bn * 33u + bk] = val;
            }
        }

        workgroupBarrier();

        let a_row = tx * 33u;
        let b0_row = ty * 33u;
        let b1_row = (ty + 4u) * 33u;
        for (var k = 0u; k < 32u; k = k + 1u) {
            let av = AsN[a_row + k];
            acc0 = fma(av, BsN[b0_row + k], acc0);
            acc1 = fma(av, BsN[b1_row + k], acc1);
        }

        workgroupBarrier();
    }

    let gm = row_base + tx;
    if (gm < p.M) {
        let gn0 = col_base + ty;
        if (gn0 < p.N) {
            let ci = p.c_off + gm * p.N + gn0;
            if (p.beta == 0.0) { C_buf[ci] = acc0 * p.alpha; } else { C_buf[ci] = acc0 * p.alpha + p.beta * C_buf[ci]; }
        }
        let gn1 = gn0 + 4u;
        if (gn1 < p.N) {
            let ci = p.c_off + gm * p.N + gn1;
            if (p.beta == 0.0) { C_buf[ci] = acc1 * p.alpha; } else { C_buf[ci] = acc1 * p.alpha + p.beta * C_buf[ci]; }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. 16x16 output tile (16x16 threads, 1x1/thread) for tiny M and N
// -----------------------------------------------------------------------------
var<workgroup> As16: array<f32, 16 * 16>;
var<workgroup> Bs16: array<f32, 16 * 16>;

@compute @workgroup_size(16, 16, 1)
fn gemm_small(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let gm = wg.y * 16u + ty;
    let gn = wg.x * 16u + tx;

    var acc = 0.0;
    let num_tiles = (p.K + 15u) / 16u;
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k_a = t * 16u + tx;
        let k_b = t * 16u + ty;

        var av = 0.0;
        if (gm < p.M && k_a < p.K) {
            if (p.op_a == 0u) {
                av = A_buf[p.a_off + gm * p.K + k_a];
            } else {
                av = A_buf[p.a_off + k_a * p.M + gm];
            }
        }
        As16[ty * 16u + tx] = av;

        var bv = 0.0;
        if (k_b < p.K && gn < p.N) {
            if (p.op_b == 0u) {
                bv = B_buf[p.b_off + k_b * p.N + gn];
            } else {
                bv = B_buf[p.b_off + gn * p.K + k_b];
            }
        }
        Bs16[ty * 16u + tx] = bv;

        workgroupBarrier();

        for (var k = 0u; k < 16u; k = k + 1u) {
            acc = fma(As16[ty * 16u + k], Bs16[k * 16u + tx], acc);
        }

        workgroupBarrier();
    }

    if (gm < p.M && gn < p.N) {
        let c_idx = p.c_off + gm * p.N + gn;
        if (p.beta == 0.0) {
            C_buf[c_idx] = acc * p.alpha;
        } else {
            C_buf[c_idx] = acc * p.alpha + p.beta * C_buf[c_idx];
        }
    }
}

// -----------------------------------------------------------------------------
// 6. Split-K 32x32 output tile (16x16 threads, 2x2/thread), TILE_K = 32
// -----------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn gemm_splitk(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;
    let row_base = wg.y * 32u;
    let col_base = wg.x * 32u;
    let split_id = wg.z;

    let k_start = split_id * p.k_chunk;
    let k_end = min(p.K, k_start + p.k_chunk);

    var acc00 = 0.0;
    var acc01 = 0.0;
    var acc10 = 0.0;
    var acc11 = 0.0;

    for (var k_base = k_start; k_base < k_end; k_base = k_base + 32u) {
        if (p.op_a == 1u) {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let ak = idx >> 5u;
                let am = idx & 31u;
                let gk = k_base + ak;
                let gm = row_base + am;
                var val = 0.0;
                if (gk < k_end && gm < p.M) {
                    val = A_buf[p.a_off + gk * p.M + gm];
                }
                As32[ak * 33u + am] = val;
            }
        } else {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let am = idx >> 5u;
                let ak = idx & 31u;
                let gm = row_base + am;
                let gk = k_base + ak;
                var val = 0.0;
                if (gm < p.M && gk < k_end) {
                    val = A_buf[p.a_off + gm * p.K + gk];
                }
                As32[ak * 33u + am] = val;
            }
        }

        if (p.op_b == 0u) {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let bk = idx >> 5u;
                let bn = idx & 31u;
                let gk = k_base + bk;
                let gn = col_base + bn;
                var val = 0.0;
                if (gk < k_end && gn < p.N) {
                    val = B_buf[p.b_off + gk * p.N + gn];
                }
                Bs32[bk * 33u + bn] = val;
            }
        } else {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 256u;
                let bn = idx >> 5u;
                let bk = idx & 31u;
                let gn = col_base + bn;
                let gk = k_base + bk;
                var val = 0.0;
                if (gn < p.N && gk < k_end) {
                    val = B_buf[p.b_off + gn * p.K + gk];
                }
                Bs32[bk * 33u + bn] = val;
            }
        }

        workgroupBarrier();

        for (var k = 0u; k < 32u; k = k + 1u) {
            let base_k = k * 33u;
            let a0 = As32[base_k + ty];
            let a1 = As32[base_k + ty + 16u];
            let b0 = Bs32[base_k + tx];
            let b1 = Bs32[base_k + tx + 16u];
            acc00 = fma(a0, b0, acc00);
            acc01 = fma(a0, b1, acc01);
            acc10 = fma(a1, b0, acc10);
            acc11 = fma(a1, b1, acc11);
        }

        workgroupBarrier();
    }

    let slice_off = split_id * (p.M * p.N);
    let r0 = row_base + ty;
    let r1 = r0 + 16u;
    let c0 = col_base + tx;
    let c1 = c0 + 16u;
    if (r0 < p.M) {
        if (c0 < p.N) { C_buf[slice_off + r0 * p.N + c0] = acc00; }
        if (c1 < p.N) { C_buf[slice_off + r0 * p.N + c1] = acc01; }
    }
    if (r1 < p.M) {
        if (c0 < p.N) { C_buf[slice_off + r1 * p.N + c0] = acc10; }
        if (c1 < p.N) { C_buf[slice_off + r1 * p.N + c1] = acc11; }
    }
}

// -----------------------------------------------------------------------------
// 7. Split-K 64x32 output tile (8x16 = 128 threads, 4x4/thread), TILE_K = 16
//    2x higher arithmetic intensity than 32x32 Split-K, 6.1 KiB shared mem.
// -----------------------------------------------------------------------------
@compute @workgroup_size(8, 16, 1)
fn gemm_splitk_64x32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 8u + tx;
    let row_base = wg.y * 64u;
    let col_base = wg.x * 32u;
    let split_id = wg.z;

    let k_start = split_id * p.k_chunk;
    let k_end = min(p.K, k_start + p.k_chunk);

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    for (var k_base = k_start; k_base < k_end; k_base = k_base + 16u) {
        if (p.op_a == 1u) {
            for (var i = 0u; i < 8u; i = i + 1u) {
                let idx = tid + i * 128u;
                let ak = idx >> 6u;
                let am = idx & 63u;
                let gk = k_base + ak;
                let gm = row_base + am;
                var val = 0.0;
                if (gk < k_end && gm < p.M) {
                    val = A_buf[p.a_off + gk * p.M + gm];
                }
                As64x16[ak * 65u + am] = val;
            }
        } else {
            for (var i = 0u; i < 8u; i = i + 1u) {
                let idx = tid + i * 128u;
                let am = idx >> 4u;
                let ak = idx & 15u;
                let gm = row_base + am;
                let gk = k_base + ak;
                var val = 0.0;
                if (gm < p.M && gk < k_end) {
                    val = A_buf[p.a_off + gm * p.K + gk];
                }
                As64x16[ak * 65u + am] = val;
            }
        }

        if (p.op_b == 0u) {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 128u;
                let bk = idx >> 5u;
                let bn = idx & 31u;
                let gk = k_base + bk;
                let gn = col_base + bn;
                var val = 0.0;
                if (gk < k_end && gn < p.N) {
                    val = B_buf[p.b_off + gk * p.N + gn];
                }
                Bs16x32[bk * 33u + bn] = val;
            }
        } else {
            for (var i = 0u; i < 4u; i = i + 1u) {
                let idx = tid + i * 128u;
                let bn = idx >> 4u;
                let bk = idx & 15u;
                let gn = col_base + bn;
                let gk = k_base + bk;
                var val = 0.0;
                if (gn < p.N && gk < k_end) {
                    val = B_buf[p.b_off + gn * p.K + gk];
                }
                Bs16x32[bk * 33u + bn] = val;
            }
        }

        workgroupBarrier();

        let r0 = ty * 4u;
        let c0 = tx * 4u;
        for (var k = 0u; k < 16u; k = k + 1u) {
            let ab = k * 65u + r0;
            let bb = k * 33u + c0;
            let bv = vec4<f32>(Bs16x32[bb], Bs16x32[bb + 1u], Bs16x32[bb + 2u], Bs16x32[bb + 3u]);
            acc0 = fma(vec4<f32>(As64x16[ab]), bv, acc0);
            acc1 = fma(vec4<f32>(As64x16[ab + 1u]), bv, acc1);
            acc2 = fma(vec4<f32>(As64x16[ab + 2u]), bv, acc2);
            acc3 = fma(vec4<f32>(As64x16[ab + 3u]), bv, acc3);
        }

        workgroupBarrier();
    }

    let slice_off = split_id * (p.M * p.N);
    let r0 = row_base + ty * 4u;
    let c0 = col_base + tx * 4u;
    let accs = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
    for (var dr = 0u; dr < 4u; dr = dr + 1u) {
        let gm = r0 + dr;
        if (gm < p.M) {
            let v = accs[dr];
            for (var dc = 0u; dc < 4u; dc = dc + 1u) {
                let gn = c0 + dc;
                if (gn < p.N) {
                    C_buf[slice_off + gm * p.N + gn] = v[dc];
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 8. Coalesced reduction across split_k partial slices into C_buf[c_off + 0..M*N)
// -----------------------------------------------------------------------------
@compute @workgroup_size(256, 1, 1)
fn gemm_splitk_reduce(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let mn = p.M * p.N;
    if (idx >= mn) { return; }
    var acc = 0.0;
    for (var s = 0u; s < p.split_k; s = s + 1u) {
        acc = acc + A_buf[s * mn + idx];
    }
    let out_idx = p.c_off + idx;
    if (p.beta == 0.0) {
        C_buf[out_idx] = acc * p.alpha;
    } else {
        C_buf[out_idx] = acc * p.alpha + p.beta * C_buf[out_idx];
    }
}
