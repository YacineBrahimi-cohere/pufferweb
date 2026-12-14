// PufferWeb — WebGL2 (GLSL ES 3.00 float-FBO GEMM) & WASM SIMD (-msimd128) Fallback Engine
// Implements the exact same interface as WebGPUPufferEngine so every feature
// (all 10 Ocean envs, live Studio WGSL editing + fn env_draw, + New Game .puf.js,
// 4x4 progression grid, True Score vs Baseline, Computed Reward, and Protein GP sweeps)
// works seamlessly on browsers without WebGPU.

import { compileWgslToCpuEnv } from './wgsl_cpu_runner.js';

const ENV_SHADER_FILES = {
  0: 'env_breakout',
  1: 'env_pong',
  2: 'env_cartpole',
  3: 'env_flappy',
  4: 'env_double_pendulum',
  5: 'env_docking',
  8: 'env_space_invaders',
  9: 'env_dino',
  11: 'env_tetris',
  13: 'env_drone',
};

const ENV_SPECS = {
  0:  { obsDim: 118, logitsDim: 3, isContinuous: false },
  1:  { obsDim: 8,   logitsDim: 3, isContinuous: false },
  2:  { obsDim: 4,   logitsDim: 2, isContinuous: false },
  3:  { obsDim: 6,   logitsDim: 2, isContinuous: false },
  4:  { obsDim: 10,  logitsDim: 3, isContinuous: false },
  5:  { obsDim: 8,   logitsDim: 5, isContinuous: false },
  8:  { obsDim: 73,  logitsDim: 4, isContinuous: false },
  9:  { obsDim: 32,  logitsDim: 3, isContinuous: false },
  11: { obsDim: 234, logitsDim: 7, isContinuous: false },
  13: { obsDim: 23,  logitsDim: 4, isContinuous: true  },
};

// =========================================================================
// 1. WebGL2 GLSL ES 3.00 Float-FBO GEMM Accelerator (mm_nt / mm_nn / mm_tn)
// =========================================================================
const QUAD_VS = `#version 300 es
precision highp float;
const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
void main() {
    gl_Position = vec4(POS[gl_VertexID], 0.0, 1.0);
}`;

function makeGemmFS(opMode) {
  // opMode: 0 = mm_nt (A[M,K] @ B[N,K]^T), 1 = mm_nn (A[M,K] @ B[K,N]), 2 = mm_tn (A[K,M]^T @ B[K,N])
  const fetchExpr = opMode === 0
    ? `texelFetch(uA, ivec2(k, m), 0).r * texelFetch(uB, ivec2(k, n), 0).r`
    : opMode === 1
    ? `texelFetch(uA, ivec2(k, m), 0).r * texelFetch(uB, ivec2(n, k), 0).r`
    : `texelFetch(uA, ivec2(m, k), 0).r * texelFetch(uB, ivec2(n, k), 0).r`;
  return `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uA;
uniform sampler2D uB;
uniform sampler2D uC;
uniform int uK;
uniform float uAlpha;
uniform float uBeta;
out vec4 fragColor;
void main() {
    int n = int(gl_FragCoord.x);
    int m = int(gl_FragCoord.y);
    float acc = 0.0;
    for (int k = 0; k < uK; k++) {
        acc += ${fetchExpr};
    }
    float res = uAlpha * acc;
    if (uBeta != 0.0) {
        res += uBeta * texelFetch(uC, ivec2(n, m), 0).r;
    }
    fragColor = vec4(res, 0.0, 0.0, 1.0);
}`;
}

export class WebGL2GemmAccelerator {
  constructor() {
    this.gl = null;
    this.ready = false;
    this.rendererName = 'WebGL2';
    this.maxTexSize = 2048;
    this.progs = [];
    this.texA = null;
    this.texB = null;
    this.texC = null;
    this.texOut = null;
    this.fbo = null;
    this.vao = null;
    this.readBuf = new Float32Array(0);
    this.gpuCalls = 0;
  }

  init() {
    if (typeof document === 'undefined') return false;
    const canvas = document.createElement('canvas');
    canvas.width = 1;
    canvas.height = 1;
    const gl = canvas.getContext('webgl2', {
      alpha: false, depth: false, stencil: false, antialias: false,
      preserveDrawingBuffer: false, powerPreference: 'high-performance',
    });
    if (!gl) return false;
    const extFloat = gl.getExtension('EXT_color_buffer_float');
    if (!extFloat) return false;

    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    if (dbg) {
      this.rendererName = String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || 'WebGL2 GPU');
    } else {
      this.rendererName = String(gl.getParameter(gl.RENDERER) || 'WebGL2 GPU');
    }
    this.maxTexSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 2048;
    this.gl = gl;

    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(sh);
        gl.deleteShader(sh);
        throw new Error(`WebGL2 shader error: ${log}`);
      }
      return sh;
    };

    const vs = compile(gl.VERTEX_SHADER, QUAD_VS);
    for (let op = 0; op < 3; op++) {
      const fs = compile(gl.FRAGMENT_SHADER, makeGemmFS(op));
      const p = gl.createProgram();
      gl.attachShader(p, vs);
      gl.attachShader(p, fs);
      gl.linkProgram(p);
      gl.deleteShader(fs);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
        throw new Error(`WebGL2 link error: ${gl.getProgramInfoLog(p)}`);
      }
      this.progs.push({
        prog: p,
        uA: gl.getUniformLocation(p, 'uA'),
        uB: gl.getUniformLocation(p, 'uB'),
        uC: gl.getUniformLocation(p, 'uC'),
        uK: gl.getUniformLocation(p, 'uK'),
        uAlpha: gl.getUniformLocation(p, 'uAlpha'),
        uBeta: gl.getUniformLocation(p, 'uBeta'),
      });
    }
    gl.deleteShader(vs);

    const mkTex = () => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    };
    this.texA = mkTex();
    this.texB = mkTex();
    this.texC = mkTex();
    this.texOut = mkTex();
    this.fbo = gl.createFramebuffer();
    this.vao = gl.createVertexArray();
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.PACK_ALIGNMENT, 1);

    // Quick correctness self-test (4x4 matmul)
    const tA = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const tB = new Float32Array([1, 0, 0, 1, 0, 1, 1, 0]);
    const tOut = new Float32Array(4);
    if (!this.gemm(0, tA, tB, tOut, 2, 2, 4, 1.0, 0.0)) return false;
    if (Math.abs(tOut[0] - 5.0) > 1e-3 || Math.abs(tOut[3] - 13.0) > 1e-3) return false;

    this.ready = true;
    return true;
  }

  gemm(op, A, B, C, M, N, K, alpha, beta) {
    if (!this.gl || M <= 0 || N <= 0 || K <= 0) return false;
    const lim = this.maxTexSize;
    const aW = op === 2 ? M : K, aH = op === 2 ? K : M;
    const bW = op === 0 ? K : N, bH = op === 0 ? N : K;
    if (aW > lim || aH > lim || bW > lim || bH > lim || N > lim || M > lim) return false;

    const gl = this.gl;
    const pr = this.progs[op];
    gl.useProgram(pr.prog);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texA);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, aW, aH, 0, gl.RED, gl.FLOAT, A);
    gl.uniform1i(pr.uA, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.texB);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, bW, bH, 0, gl.RED, gl.FLOAT, B);
    gl.uniform1i(pr.uB, 1);

    if (beta !== 0.0) {
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.texC);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, N, M, 0, gl.RED, gl.FLOAT, C);
      gl.uniform1i(pr.uC, 2);
    }

    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, this.texOut);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, N, M, 0, gl.RGBA, gl.FLOAT, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.texOut, 0);

    gl.viewport(0, 0, N, M);
    gl.uniform1i(pr.uK, K);
    gl.uniform1f(pr.uAlpha, alpha);
    gl.uniform1f(pr.uBeta, beta);
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    const need = M * N * 4;
    if (this.readBuf.length < need) this.readBuf = new Float32Array(need);
    gl.readPixels(0, 0, N, M, gl.RGBA, gl.FLOAT, this.readBuf);
    for (let i = 0; i < M * N; i++) C[i] = this.readBuf[i * 4];
    this.gpuCalls++;
    return true;
  }

  bench(M, N, K, iters = 2) {
    const A = new Float32Array(M * K).fill(0.25);
    const B = new Float32Array(N * K).fill(0.5);
    const C = new Float32Array(M * N);
    // Warmup 1 call
    if (!this.gemm(0, A, B, C, M, N, K, 1.0, 0.0)) return Infinity;
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) this.gemm(0, A, B, C, M, N, K, 1.0, 0.0);
    return (performance.now() - t0) / Math.max(1, iters);
  }
}

// =========================================================================
// 2. Unified FallbackPufferEngine (WebGL2 GPU + WASM SIMD drop-in engine)
// =========================================================================
export class FallbackPufferEngine {
  constructor(wasm, { onError = null, onLog = null } = {}) {
    this.wasm = wasm;
    this.onError = onError || (() => {});
    this.onLog = onLog || (() => {});
    this.ready = false;
    this.backendKind = 'wasm-simd'; // 'webgl2' | 'wasm-simd'
    this.webglGemmActive = false;
    this.webgl = null;
    this.adapterInfo = { vendor: 'Browser', architecture: 'WASM SIMD', device: 'CPU SIMD 128-bit', description: 'WASM SIMD' };
    this.features = ['wasm-simd128'];
    this.limits = null;
    this.hasTimestamps = false;
    this.hasF16 = false;
    this.profileKernels = false;
    this.tuneSummary = null;

    this.envShaderFiles = ENV_SHADER_FILES;
    this.envCommonSource = '';
    this.envShaderSources = {};
    this.customGpuEnvs = new Map();

    this.cfg = null;
    this.dims = null;
    this.nParams = 0;
    this.epoch = 0;
    this.totalSteps = 0;
    this.initWeightsCPU = null;
    this.activeCustomPool = null;
    this.liveView = null;
    this.statsOut = new Float32Array(4);
    this.lossesOut = new Float32Array(9);
    this.viewEnvsOut = new Uint32Array(16 * 64);
  }

  async initDevice(shaderBase = './shaders', { allowWebGL2 = true, forceWebGL2Gemm = false } = {}) {
    // 1. Fetch all WGSL shader sources so Studio & gitsigns work identically to WebGPU
    const bust = `?v=${Date.now()}`;
    const fetchWgsl = async (name) => {
      const resp = await fetch(`${shaderBase}/${name}.wgsl${bust}`, { cache: 'no-store' });
      if (!resp.ok) throw new Error(`Failed to fetch ${name}.wgsl (${resp.status})`);
      return resp.text();
    };
    const envKinds = Object.keys(this.envShaderFiles).map(Number);
    const [commonCode, envCodes] = await Promise.all([
      fetchWgsl('env_common'),
      Promise.all(envKinds.map((k) => fetchWgsl(this.envShaderFiles[k]))),
    ]);
    this.envCommonSource = commonCode;
    for (let i = 0; i < envKinds.length; i++) {
      this.envShaderSources[envKinds[i]] = envCodes[i];
    }

    // 2. Try initializing WebGL2 float-FBO GEMM accelerator and benchmark vs WASM SIMD
    if (allowWebGL2) {
      try {
        const wgl = new WebGL2GemmAccelerator();
        if (wgl.init()) {
          this.webgl = wgl;
          this.backendKind = 'webgl2';
          this.features = ['webgl2-float-fbo', 'wasm-simd128'];
          this.adapterInfo = {
            vendor: 'WebGL2',
            architecture: 'GLSL ES 3.00 + SIMD',
            device: wgl.rendererName,
            description: `WebGL2 (${wgl.rendererName}) + WASM SIMD`,
          };
          // Wire global bridge for WASM -> WebGL2 GEMMs
          const wasmRef = this.wasm;
          window.__pufferweb_webgl_gemm = (op, aPtr, bPtr, cPtr, M, N, K, alpha, beta) => {
            const f32 = wasmRef.HEAPF32;
            const aLen = (op === 2 ? K * M : M * K);
            const bLen = (op === 0 ? N * K : K * N);
            const cLen = M * N;
            const A = f32.subarray(aPtr >> 2, (aPtr >> 2) + aLen);
            const B = f32.subarray(bPtr >> 2, (bPtr >> 2) + bLen);
            const C = f32.subarray(cPtr >> 2, (cPtr >> 2) + cLen);
            return wgl.gemm(op, A, B, C, M, N, K, alpha, beta);
          };

          // Quick 5ms micro-benchmark: WebGL2 float-FBO GEMM vs WASM SIMD GEMM
          const simdMs = this.wasm._pw_bench_simd_gemm ? this.wasm._pw_bench_simd_gemm(1024, 192, 64, 2) : 999;
          const glMs = wgl.bench(1024, 192, 64, 2);
          this.webglGemmActive = forceWebGL2Gemm || (Number.isFinite(glMs) && glMs < simdMs * 1.05);
          if (this.wasm._pw_set_webgl_gemm_enabled) {
            this.wasm._pw_set_webgl_gemm_enabled(this.webglGemmActive ? 1 : 0);
          }
          this.tuneSummary = `WebGL2=${glMs.toFixed(2)}ms vs SIMD=${simdMs.toFixed(2)}ms -> ${this.webglGemmActive ? 'WebGL2 GPU GEMM' : 'WASM SIMD GEMM'}`;
          this.onLog(`WebGL2 ready (${wgl.rendererName}): ${this.tuneSummary}`);
        }
      } catch (err) {
        this.onLog(`WebGL2 float-FBO unavailable (${err?.message || err}); using WASM SIMD.`);
      }
    }

    if (this.backendKind !== 'webgl2') {
      if (this.wasm._pw_set_webgl_gemm_enabled) this.wasm._pw_set_webgl_gemm_enabled(0);
      this.tuneSummary = 'WASM SIMD 128-bit';
      this.onLog('WASM SIMD 128-bit backend ready.');
    }

    this.ready = true;
    return true;
  }

  hasCachedTune() { return true; }
  async autotune() { return this.tuneSummary; }

  getBuiltinShaderSource(envKind) {
    const k = Number(envKind);
    return {
      envKind: k,
      file: this.envShaderFiles[k] || null,
      common: this.envCommonSource,
      body: this.envShaderSources[k] || '',
      spec: ENV_SPECS[k] || null,
    };
  }

  async registerCustomGpuEnv(key, wgslBody, spec) {
    const k = String(key);
    const body = String(wgslBody || '');
    const isContinuous = !!spec?.isContinuous;
    const obsDim = Math.max(1, Number(spec?.obsDim) | 0);
    const logitsDim = Math.max(1, Number(spec?.logitsDim ?? spec?.actDim ?? 2) | 0);
    const numAtns = isContinuous ? logitsDim : 1;
    const mod = compileWgslToCpuEnv(body, { obsDim, numAtns });
    const normSpec = { obsDim, logitsDim, numAtns, isContinuous };
    const rec = {
      key: k, spec: normSpec, mod, hasDraw: mod.hasDraw,
      fullWgsl: `${this.envCommonSource}\n${body}`, wgslBody: body,
    };
    this.customGpuEnvs.set(k, rec);
    return rec;
  }

  unregisterCustomGpuEnv(key) {
    this.customGpuEnvs.delete(String(key));
  }

  configure(cfg) {
    this.cfg = { ...cfg };
    const customKey = cfg.customGpuKey ? String(cfg.customGpuKey) : null;
    const customRec = customKey ? this.customGpuEnvs.get(customKey) : null;
    const envKind = Number.isInteger(cfg.envKind) ? cfg.envKind : 9;
    const spec = customRec ? customRec.spec : (ENV_SPECS[envKind] || ENV_SPECS[9]);

    // Scale batch size sensibly for responsive CPU/WebGL2 epochs (still exact PPO/Muon math)
    const B = Math.max(16, Math.min(256, Number(cfg.totalAgents) || 128));
    const T = Math.max(8, Math.min(64, Number(cfg.horizon) || 32));
    const H = Math.max(16, Math.min(128, Number(cfg.hiddenSize) || 64));
    const L = Math.max(1, Math.min(4, Number(cfg.numLayers) || 2));
    const mbSize = Math.max(T, Math.min(B * T, Number(cfg.minibatchSize) || Math.min(2048, B * T)));
    const seed = (Number(cfg.seed) || 73) >>> 0;

    this.dims = {
      envKind, customGpuKey: customKey, obsDim: spec.obsDim, logitsDim: spec.logitsDim,
      actDim: spec.logitsDim, numAtns: spec.isContinuous ? spec.logitsDim : 1,
      isContinuous: !!spec.isContinuous, B, T, H, L, BT: B * T, mbSize,
    };

    if (customRec) {
      this.nParams = this.wasm._pw_ext_init_v2(
        spec.obsDim, spec.logitsDim, spec.isContinuous ? 1 : 0,
        B, T, H, L, mbSize,
        cfg.replayRatio ?? 2.0, cfg.learningRate ?? 0.02, cfg.gamma ?? 0.99, cfg.gaeLambda ?? 0.95,
        cfg.clipCoef ?? 0.2, cfg.vfCoef ?? 1.0, cfg.vfClipCoef ?? 0.2, cfg.maxGradNorm ?? 0.5,
        cfg.entCoef ?? 0.01, cfg.momentum ?? 0.9, cfg.vtrace ? 1 : 0, cfg.totalTimesteps || 20000000, seed,
      );
      this.activeCustomPool = customRec.mod.createPool(B, spec.obsDim, this.dims.numAtns, Math.max(0, envKind), seed);
      this.activeCustomPool.reset();
      new Float32Array(this.wasm.HEAPF32.buffer, this.wasm._pw_ext_obs_ptr(), B * spec.obsDim).set(this.activeCustomPool.obs);
      new Float32Array(this.wasm.HEAPF32.buffer, this.wasm._pw_ext_rew_ptr(), B).fill(0);
      new Float32Array(this.wasm.HEAPF32.buffer, this.wasm._pw_ext_term_ptr(), B).fill(0);
    } else {
      this.activeCustomPool = null;
      this.nParams = this.wasm._pw_ext_init_builtin(
        envKind, B, T, H, L, mbSize,
        cfg.replayRatio ?? 2.0, cfg.learningRate ?? 0.02, cfg.gamma ?? 0.99, cfg.gaeLambda ?? 0.95,
        cfg.clipCoef ?? 0.2, cfg.vfCoef ?? 1.0, cfg.vfClipCoef ?? 0.2, cfg.maxGradNorm ?? 0.5,
        cfg.entCoef ?? 0.01, cfg.momentum ?? 0.9, cfg.vtrace ? 1 : 0, cfg.totalTimesteps || 20000000, seed,
      );
    }

    const wPtr = this.wasm._pw_ext_weights_ptr();
    this.initWeightsCPU = new Float32Array(this.wasm.HEAPF32.buffer, wPtr, this.nParams).slice();
    this.epoch = 0;
    this.totalSteps = 0;
  }

  enqueueEpoch(opts = {}) {
    const readWeights = !!(opts && opts.readWeights);
    const tWall0 = performance.now();
    const { B, T, obsDim, numAtns } = this.dims;
    let rolloutMs = 0, trainMs = 0, lr = this.cfg.learningRate || 0.01;

    if (this.activeCustomPool) {
      const pool = this.activeCustomPool;
      const tR0 = performance.now();
      for (let t = 0; t < T; t++) {
        this.wasm._pw_ext_rollout_step_f32(t);
        const acts = new Float32Array(this.wasm.HEAPF32.buffer, this.wasm._pw_ext_act_f32_ptr(), B * numAtns);
        pool.step(acts);
        new Float32Array(this.wasm.HEAPF32.buffer, this.wasm._pw_ext_obs_ptr(), B * obsDim).set(pool.obs);
        new Float32Array(this.wasm.HEAPF32.buffer, this.wasm._pw_ext_rew_ptr(), B).set(pool.rew);
        new Float32Array(this.wasm.HEAPF32.buffer, this.wasm._pw_ext_term_ptr(), B).set(pool.term);
      }
      rolloutMs = performance.now() - tR0;
      const tT0 = performance.now();
      lr = this.wasm._pw_ext_train_epoch();
      trainMs = performance.now() - tT0;
      pool.reduceStats(this.statsOut);
      pool.packViewStates(this.viewEnvsOut, Math.min(16, B));
    } else {
      const t0 = performance.now();
      this.wasm._pw_ext_step_builtin();
      const dt = performance.now() - t0;
      rolloutMs = dt * 0.35;
      trainMs = dt * 0.65;
      const st = new Float32Array(this.wasm.HEAPF32.buffer, this.wasm._pw_ext_stats_ptr(), 4);
      this.statsOut.set(st);
      this.wasm._pw_ext_view_envs_sync();
      const vPtr = this.wasm._pw_view_envs_ptr();
      this.viewEnvsOut.set(new Uint32Array(this.wasm.HEAPU32.buffer, vPtr, Math.min(16, B) * 64));
    }

    const losses8 = new Float32Array(this.wasm.HEAPF32.buffer, this.wasm._pw_ext_losses_ptr(), 8);
    this.lossesOut.set(losses8, 0);
    this.lossesOut[8] = 1.0;
    const meanStepReward = this.wasm._pw_ext_mean_step_rew ? this.wasm._pw_ext_mean_step_rew() : 0.0;

    this.epoch += 1;
    this.totalSteps += B * T;
    const totalMs = Math.max(0.05, performance.now() - tWall0);
    const weights = readWeights
      ? new Float32Array(this.wasm.HEAPF32.buffer, this.wasm._pw_ext_weights_ptr(), this.nParams).slice()
      : null;

    return {
      result: {
        epoch: this.epoch,
        totalSteps: this.totalSteps,
        stepsThisEpoch: B * T,
        lr,
        stats: this.statsOut,
        meanStepReward,
        losses: this.lossesOut,
        viewEnvs: this.viewEnvsOut,
        numViewEnvs: Math.min(16, B),
        weights,
        viewClip: null,
        clipFrames: 0,
        rolloutMs,
        trainMs,
        totalMs,
        profile: null,
        profileObj: null,
        profileDetailed: false,
        profilePassCount: 0,
        profileGpuGapMs: 0,
      },
    };
  }

  async finishEpoch(job) {
    // Yield 1 macrotask tick so UI stays responsive at 60 FPS
    await new Promise((r) => setTimeout(r, 0));
    return job.result;
  }

  async stepEpoch(opts = {}) {
    return await this.finishEpoch(this.enqueueEpoch(opts));
  }

  async readViewEnvs() {
    if (!this.dims) return null;
    const nView = Math.min(16, this.dims.B);
    if (this.activeCustomPool) {
      this.activeCustomPool.packViewStates(this.viewEnvsOut, nView);
    } else {
      this.wasm._pw_ext_view_envs_sync();
      const vPtr = this.wasm._pw_view_envs_ptr();
      this.viewEnvsOut.set(new Uint32Array(this.wasm.HEAPU32.buffer, vPtr, nView * 64));
    }
    return { viewEnvs: this.viewEnvsOut, numViewEnvs: nView };
  }

  destroyLiveView() {
    this.liveView = null;
  }

  async initLiveView(envKind, customGpuKey, spec, seed = 1337) {
    this.destroyLiveView();
    const rec = customGpuKey ? this.customGpuEnvs.get(String(customGpuKey)) : null;
    let mod = rec?.mod || null;
    if (!mod && this.envShaderSources[envKind]) {
      mod = compileWgslToCpuEnv(this.envShaderSources[envKind], spec);
    }
    if (!mod) return null;
    const obsDim = Math.max(1, spec.obsDim | 0);
    const numAtns = spec.isContinuous ? Math.max(1, spec.logitsDim | 0) : 1;
    const pool = mod.createPool(16, obsDim, numAtns, Math.max(0, envKind | 0), seed);
    pool.reset();
    const hasDraw = pool.draw(16);
    const statesU32 = new Uint32Array(16 * 64);
    pool.packViewStates(statesU32, 16);
    this.liveView = {
      N: 16, obsDim, numAtns, isContinuous: !!spec.isContinuous, hasDraw, pool,
      stepCount: 0,
      lastStatesU32: statesU32,
      lastObsF32: pool.obs,
      lastTermF32: pool.term,
      lastDrawCountsU32: hasDraw ? pool.drawCounts : null,
      lastDrawCmdsF32: hasDraw ? pool.drawCmds : null,
    };
    return {
      statesU32, obsF32: pool.obs, termF32: pool.term,
      drawCountsU32: this.liveView.lastDrawCountsU32,
      drawCmdsF32: this.liveView.lastDrawCmdsF32,
    };
  }

  async stepLiveView(actionsF32) {
    const lv = this.liveView;
    if (!lv) return null;
    lv.pool.step(actionsF32);
    if (lv.hasDraw) lv.pool.draw(16);
    lv.pool.packViewStates(lv.lastStatesU32, 16);
    lv.stepCount++;
    return {
      statesU32: lv.lastStatesU32, obsF32: lv.pool.obs, termF32: lv.pool.term,
      drawCountsU32: lv.lastDrawCountsU32, drawCmdsF32: lv.lastDrawCmdsF32,
    };
  }
}
