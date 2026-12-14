// Exact PufferLib 5.0 minGRU rollout gate + training forward/backward scans (matching algo.cu).

fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

fn lerp_f(a: f32, b: f32, w: f32) -> f32 {
    return fma(w, b - a, a);
}

struct GateParams {
    B: u32,
    H: u32,
    state_off: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read_write> g_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> g_state: array<f32>;
@group(0) @binding(2) var<storage, read> g_combined: array<f32>;
@group(1) @binding(0) var<uniform> gp: GateParams;

@compute @workgroup_size(256, 1, 1)
fn mingru_gate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = gp.B * gp.H;
    if (idx >= total) { return; }
    let b = idx / gp.H;
    let h = idx - b * gp.H;
    let cb = b * 3u * gp.H;
    let hidden = g_combined[cb + h];
    let gate = g_combined[cb + gp.H + h];
    let proj = g_combined[cb + 2u * gp.H + h];
    let sv = g_state[gp.state_off + idx];
    let xv = g_x[idx];

    let z = sigmoid(gate);
    let h_tilde = select(sigmoid(hidden), hidden + 0.5, hidden >= 0.0);
    let h_out = lerp_f(sv, h_tilde, z);
    g_state[gp.state_off + idx] = h_out;
    g_x[idx] = lerp_f(xv, h_out, sigmoid(proj));
}

struct ScanParams {
    B: u32,
    T: u32,
    H: u32,
    state_off: u32,
    term_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<storage, read_write> s_combined: array<f32>;
@group(0) @binding(1) var<storage, read> s_state: array<f32>;
@group(0) @binding(2) var<storage, read> s_input: array<f32>;
@group(0) @binding(3) var<storage, read> s_terminals: array<f32>;
@group(0) @binding(4) var<storage, read_write> s_scan_h: array<f32>;
@group(0) @binding(5) var<storage, read_write> s_out: array<f32>;
@group(1) @binding(0) var<uniform> sp: ScanParams;

@compute @workgroup_size(64, 1, 1)
fn mingru_scan_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= sp.B * sp.H) { return; }
    let b = idx / sp.H;
    let h = idx - b * sp.H;
    let H = sp.H;
    let H3 = 3u * H;
    let T = sp.T;
    let bHT = b * T * H;
    let cbase = 3u * bHT + h;
    let xbase = bHT + h;
    let tbase = sp.term_off + b * T;

    var ht = s_state[sp.state_off + idx];
    var cur = 0u;
    var toff = 0u;
    for (var t = 0u; t < T; t = t + 1u) {
        if (s_terminals[tbase + t] != 0.0) {
            ht = 0.0;
        }
        s_scan_h[xbase + cur] = ht;

        let hv = s_combined[cbase + toff];
        let gv = s_combined[cbase + toff + H];
        let pv = s_combined[cbase + toff + 2u * H];
        let xv = s_input[xbase + cur];

        let h_tilde = select(sigmoid(hv), hv + 0.5, hv >= 0.0);
        ht = lerp_f(ht, h_tilde, sigmoid(gv));
        s_out[xbase + cur] = lerp_f(xv, ht, sigmoid(pv));

        cur = cur + H;
        toff = toff + H3;
    }
}

// In backward: s_out holds grad_out (read-only), s_combined is overwritten with grad_combined,
// and s_scan_h is overwritten with grad_in = go * (1 - s).
@compute @workgroup_size(64, 1, 1)
fn mingru_scan_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= sp.B * sp.H) { return; }
    let b = idx / sp.H;
    let h = idx - b * sp.H;
    let H = sp.H;
    let H3 = 3u * H;
    let T = sp.T;
    let bHT = b * T * H;
    let cbase = 3u * bHT + h;
    let xbase = bHT + h;
    let tbase = sp.term_off + b * T;

    var dh = 0.0;
    for (var ti = i32(T) - 1; ti >= 0; ti = ti - 1) {
        let t = u32(ti);
        let cur = t * H;
        let toff = t * H3;

        let hp = s_scan_h[xbase + cur];
        let hv = s_combined[cbase + toff];
        let gv = s_combined[cbase + toff + H];
        let pv = s_combined[cbase + toff + 2u * H];
        let xv = s_input[xbase + cur];
        let go = s_out[xbase + cur];

        let z = sigmoid(gv);
        let ht = select(sigmoid(hv), hv + 0.5, hv >= 0.0);
        let h_t = lerp_f(hp, ht, z);
        let s = sigmoid(pv);

        s_scan_h[xbase + cur] = go * (1.0 - s);
        s_combined[cbase + toff + 2u * H] = go * (h_t - xv) * s * (1.0 - s);

        let dht = fma(go, s, dh);
        let d = dht * z;
        s_combined[cbase + toff] = select(d * ht * (1.0 - ht), d, hv >= 0.0);
        s_combined[cbase + toff + H] = dht * (ht - hp) * z * (1.0 - z);

        if (s_terminals[tbase + t] != 0.0) {
            dh = 0.0;
        } else {
            dh = dht * (1.0 - z);
        }
    }
}
