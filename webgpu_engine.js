// Raw WebGPU Compute Engine for PufferLib 5.0 (minGRU + PuffeRL PPO + Muon + GPU Envs).
// Zero external dependencies. Encodes full rollout horizons and train epochs in single command buffers.

const NS_COEFFS = [
  [4.0848, -6.8946, 2.9270],
  [3.9505, -6.3029, 2.6377],
  [3.7418, -5.5913, 2.3037],
  [2.8769, -3.1427, 1.2046],
  [2.8366, -3.0525, 1.2012],
];

const ENV_STATE_WORDS = 64;
const ENV_STATE_BYTES = ENV_STATE_WORDS * 4; // 256 bytes
const MAX_VIEW_ENVS = 16;
const MAX_CLIP_FRAMES = 64;
const MAX_TS_QUERIES = 2048;

export const PROFILE_KEYS = [
  'rollout',   // 0
  'transpose', // 1
  'fwdGemm',   // 2
  'fwdScan',   // 3
  'ppoAdv',    // 4
  'bwdScan',   // 5
  'bwdDx',     // 6
  'bwdDw',     // 7
  'muon',      // 8
  'other',     // 9
];


export const ENV_SPECS = [
  { id: 0,  name: 'Breakout',        obsDim: 118, numAtns: 1, actSizes: [3, 0, 0, 0], logitsDim: 3, isContinuous: false, milestones: [0, 60, 220] },
  { id: 1,  name: 'Pong',            obsDim: 8,   numAtns: 1, actSizes: [3, 0, 0, 0], logitsDim: 3, isContinuous: false, milestones: [0, 15, 50] },
  { id: 2,  name: 'CartPole',        obsDim: 4,   numAtns: 1, actSizes: [2, 0, 0, 0], logitsDim: 2, isContinuous: false, milestones: [0, 15, 60] },
  { id: 3,  name: 'Flappy',          obsDim: 6,   numAtns: 1, actSizes: [2, 0, 0, 0], logitsDim: 2, isContinuous: false, milestones: [0, 20, 80] },
  { id: 4,  name: 'Double Pendulum', obsDim: 10,  numAtns: 1, actSizes: [3, 0, 0, 0], logitsDim: 3, isContinuous: false, milestones: [0, 25, 100] },
  { id: 5,  name: 'Docking',         obsDim: 8,   numAtns: 1, actSizes: [5, 0, 0, 0], logitsDim: 5, isContinuous: false, milestones: [0, 25, 100] },
  { id: 6,  name: 'T-Maze',          obsDim: 4,   numAtns: 1, actSizes: [3, 0, 0, 0], logitsDim: 3, isContinuous: false, milestones: [0, 15, 60] },
  { id: 7,  name: 'Boss Fight',      obsDim: 12,  numAtns: 1, actSizes: [7, 0, 0, 0], logitsDim: 7, isContinuous: false, milestones: [0, 25, 100] },
  { id: 8,  name: 'Space Invaders',  obsDim: 73,  numAtns: 1, actSizes: [4, 0, 0, 0], logitsDim: 4, isContinuous: false, milestones: [0, 25, 100] },
  { id: 9,  name: 'Dino',            obsDim: 32,  numAtns: 1, actSizes: [3, 0, 0, 0], logitsDim: 3, isContinuous: false, milestones: [0, 25, 100] },
  { id: 10, name: '2048',            obsDim: 16,  numAtns: 1, actSizes: [4, 0, 0, 0], logitsDim: 4, isContinuous: false, milestones: [0, 20, 80] },
  { id: 11, name: 'Tetris',          obsDim: 234, numAtns: 1, actSizes: [7, 0, 0, 0], logitsDim: 7, isContinuous: false, milestones: [0, 20, 80] },
  { id: 12, name: 'SlimeVolley',     obsDim: 12,  numAtns: 3, actSizes: [2, 2, 2, 0], logitsDim: 6, isContinuous: false, milestones: [0, 25, 100] },
  { id: 13, name: 'Drone',           obsDim: 23,  numAtns: 4, actSizes: [1, 1, 1, 1], logitsDim: 4, isContinuous: true,  milestones: [0, 25, 100] },
];

function ceilDiv(a, b) {
  return Math.ceil(a / b);
}

function xorshift32(s) {
  let x = (s >>> 0) || 0xA341316C;
  x ^= (x << 13) >>> 0;
  x ^= x >>> 17;
  x ^= (x << 5) >>> 0;
  return (x >>> 0) || 0xA341316C;
}

function cosineAnnealing(base, minV, t, T) {
  if (T <= 0) return base;
  const u = Math.min(1.0, t / T);
  return minV + 0.5 * (base - minV) * (1.0 + Math.cos(Math.PI * u));
}

export class WebGPUPufferEngine {
  constructor(onError) {
    this.onError = onError || ((src, msg) => console.error(`[${src}]`, msg));
    this.adapter = null;
    this.device = null;
    this.adapterInfo = {};
    this.features = [];
    this.limits = {};
    this.hasTimestamps = false;
    this.hasF16 = false;
    this.allowF16Gemm = true;
    this.gemmPlans = new Map();
    this.tuneSummary = null;
    this.profileKernels = true;
    this.pipelines = {};
    this.customGpuEnvs = new Map();
    this.paramBGL = null;
    this.paramsBufs = [null, null];
    this.paramsCPU = null;
    this.paramsU32 = null;
    this.paramsF32 = null;
    this.paramAlign = 256;
    this.maxUniformSlots = 16384;
    this.uniformSlot = 0;
    this.paramBGs = [null, null];
    this._curParamBG = null;
    this.pipeSlot = 0;
    this.bgCache = new Map();
    this.bufIdMap = new WeakMap();
    this.nextBufId = 1;
    this.cfg = null;
    this.bufs = {};
    this.splitKScratchElems = 0;
    this.mats = [];
    this.nParams = 0;
    this.epoch = 0;
    this.totalSteps = 0;
    this.ready = false;
    this.busy = false;
    this.lastReadback = {
      stats: new Float32Array(4),
      losses: new Float32Array(9),
      viewEnvs: new Uint32Array(MAX_VIEW_ENVS * ENV_STATE_WORDS),
      viewClip: new Uint32Array(MAX_CLIP_FRAMES * MAX_VIEW_ENVS * ENV_STATE_WORDS),
      rolloutMs: 0,
      trainMs: 0,
      totalMs: 0,
      profile: new Float32Array(PROFILE_KEYS.length),
    };
  }

  _bufId(b) {
    let id = this.bufIdMap.get(b);
    if (!id) {
      id = this.nextBufId++;
      this.bufIdMap.set(b, id);
    }
    return id;
  }

  async initDevice(shaderBase = './shaders') {
    if (!navigator.gpu) {
      throw new Error('WebGPU not supported in this browser (navigator.gpu is undefined).');
    }
    this.adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!this.adapter) {
      throw new Error('WebGPU requestAdapter returned null.');
    }

    // Gather adapter info
    try {
      const info = this.adapter.info || (this.adapter.requestAdapterInfo ? await this.adapter.requestAdapterInfo() : {});
      this.adapterInfo = {
        vendor: info.vendor || 'unknown',
        architecture: info.architecture || '',
        device: info.device || '',
        description: info.description || '',
        isFallbackAdapter: !!this.adapter.isFallbackAdapter,
      };
    } catch (_) {
      this.adapterInfo = { vendor: 'unknown' };
    }

    this.features = Array.from(this.adapter.features || []);
    const reqFeatures = [];
    if (this.adapter.features.has('timestamp-query')) {
      reqFeatures.push('timestamp-query');
      this.hasTimestamps = true;
    }
    if (this.adapter.features.has('shader-f16')) {
      reqFeatures.push('shader-f16');
      this.hasF16 = true;
    }

    const lim = this.adapter.limits;
    const reqLimits = {
      maxStorageBufferBindingSize: Math.min(lim.maxStorageBufferBindingSize, 512 * 1024 * 1024),
      maxBufferSize: Math.min(lim.maxBufferSize, 512 * 1024 * 1024),
    };
    try {
      this.device = await this.adapter.requestDevice({
        requiredFeatures: reqFeatures,
        requiredLimits: reqLimits,
      });
    } catch (_) {
      this.hasF16 = false;
      const fallbackFeats = reqFeatures.filter((f) => f !== 'shader-f16');
      this.device = await this.adapter.requestDevice({
        requiredFeatures: fallbackFeats,
        requiredLimits: reqLimits,
      });
    }
    this.limits = {
      maxWorkgroupSizeX: this.device.limits.maxComputeWorkgroupSizeX,
      maxWorkgroupsPerDim: this.device.limits.maxComputeWorkgroupsPerDimension,
      maxStorageBufferBindingSize: this.device.limits.maxStorageBufferBindingSize,
      minUniformBufferOffsetAlignment: this.device.limits.minUniformBufferOffsetAlignment,
    };
    this.paramAlign = Math.max(256, this.device.limits.minUniformBufferOffsetAlignment || 256);

    this.fatalGpuError = null;
    this.device.addEventListener('uncapturederror', (ev) => {
      const msg = ev.error ? ev.error.message : String(ev);
      if (!this.fatalGpuError && /Invalid ComputePipeline|Invalid CommandBuffer|CreateComputePipelines failed|VK_ERROR/.test(msg)) {
        this.fatalGpuError = msg;
      }
      this.onError('webgpu-uncaptured', msg);
    });
    this.device.lost.then((info) => {
      this.onError('webgpu-lost', `${info.reason}: ${info.message}`);
    });

    // Dynamic uniform buffer layout (@group(1) @binding(0))
    this.paramBGL = this.device.createBindGroupLayout({
      entries: [{
        binding: 0,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 0 },
      }],
    });
    const totalUniformBytes = this.maxUniformSlots * this.paramAlign;
    this.paramsCPU = new ArrayBuffer(totalUniformBytes);
    this.paramsU32 = new Uint32Array(this.paramsCPU);
    this.paramsF32 = new Float32Array(this.paramsCPU);
    this.paramsBufs = [0, 1].map((i) => this.device.createBuffer({
      label: `params_${i}`,
      size: totalUniformBytes,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }));
    this.paramBGs = this.paramsBufs.map((buf) => this.device.createBindGroup({
      layout: this.paramBGL,
      entries: [{ binding: 0, resource: { buffer: buf, offset: 0, size: 128 } }],
    }));
    this._curParamBG = this.paramBGs[0];

    await this._compileShaders(shaderBase);
    this.ready = true;
  }

  async _compileShaders(shaderBase) {
    const coreNames = ['gemm', 'mingru', 'ppo', 'muon'];
    this.envShaderFiles = {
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
    const bust = `?v=${Date.now()}`;
    const fetchWgsl = async (name) => {
      const resp = await fetch(`${shaderBase}/${name}.wgsl${bust}`, { cache: 'no-store' });
      if (!resp.ok) throw new Error(`Failed to fetch ${name}.wgsl (${resp.status})`);
      return resp.text();
    };
    const envKinds = Object.keys(this.envShaderFiles).map((k) => Number(k));
    const [coreCodes, envCommonCode, envLogReduceCode, envCodes] = await Promise.all([
      Promise.all(coreNames.map(fetchWgsl)),
      fetchWgsl('env_common'),
      fetchWgsl('env_log_reduce'),
      Promise.all(envKinds.map((k) => fetchWgsl(this.envShaderFiles[k]))),
    ]);
    this.envCommonSource = envCommonCode;
    this.envShaderSources = {};
    this.envModules = {};
    for (let i = 0; i < envKinds.length; i++) {
      this.envShaderSources[envKinds[i]] = envCodes[i];
    }

    const modules = {};
    const compileMod = async (label, code) => {
      const mod = this.device.createShaderModule({ label, code });
      const info = await mod.getCompilationInfo();
      for (const m of info.messages) {
        if (m.type === 'error') {
          const errMsg = `${label}.wgsl:${m.lineNum}:${m.linePos}: ${m.message}`;
          this.onError('wgsl-compile', errMsg);
          throw new Error(errMsg);
        }
      }
      return mod;
    };
    for (let i = 0; i < coreNames.length; i++) {
      modules[coreNames[i]] = await compileMod(coreNames[i], coreCodes[i]);
    }
    modules.env_log_reduce = await compileMod('env_log_reduce', `${envCommonCode}
${envLogReduceCode}`);

    const mkPipe = (modName, entry, storageBindings) => {
      const bgl0 = this.device.createBindGroupLayout({
        entries: storageBindings.map((ro, idx) => ({
          binding: idx,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: ro ? 'read-only-storage' : 'storage' },
        })),
      });
      const layout = this.device.createPipelineLayout({ bindGroupLayouts: [bgl0, this.paramBGL] });
      const pipe = this.device.createComputePipeline({
        label: `${modName}:${entry}`,
        layout,
        compute: { module: modules[modName], entryPoint: entry },
      });
      return { pipe, bgl0 };
    };

    const mkPipeSparse = (modName, entry, bindingSpecs) => {
      const bgl0 = this.device.createBindGroupLayout({
        entries: bindingSpecs.map(([binding, ro]) => ({
          binding,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: ro ? 'read-only-storage' : 'storage' },
        })),
      });
      const layout = this.device.createPipelineLayout({ bindGroupLayouts: [bgl0, this.paramBGL] });
      const pipe = this.device.createComputePipeline({
        label: `${modName}:${entry}`,
        layout,
        compute: { module: modules[modName], entryPoint: entry },
      });
      return { pipe, bgl0 };
    };

    this.pipelines = {
      gemm_tiled: mkPipe('gemm', 'gemm_tiled', [true, true, false]),
      gemm_64x32: mkPipe('gemm', 'gemm_64x32', [true, true, false]),
      gemm_32x32: mkPipe('gemm', 'gemm_32x32', [true, true, false]),
      gemm_narrow: mkPipe('gemm', 'gemm_narrow', [true, true, false]),
      gemm_small: mkPipe('gemm', 'gemm_small', [true, true, false]),
      gemm_splitk: mkPipe('gemm', 'gemm_splitk', [true, true, false]),
      gemm_splitk_64x32: mkPipe('gemm', 'gemm_splitk_64x32', [true, true, false]),
      gemm_splitk_reduce: mkPipeSparse('gemm', 'gemm_splitk_reduce', [[0, true], [2, false]]),
      mingru_gate: mkPipe('mingru', 'mingru_gate', [false, false, true]),
      mingru_scan_forward: mkPipe('mingru', 'mingru_scan_forward', [false, true, true, true, false, false]),
      mingru_scan_backward: mkPipe('mingru', 'mingru_scan_backward', [false, true, true, true, false, false]),
      rollout_prep: mkPipe('ppo', 'rollout_prep', [true, true, true, false, false, false, false, false]),
      sample_logits: mkPipe('ppo', 'sample_logits', [true, false, false, false, false, false, true]),
      transpose_102: mkPipe('ppo', 'transpose_102', [true, false]),
      cache_imp_and_v: mkPipe('ppo', 'cache_imp_and_v', [true, true, true, false, false, false, true]),
      puff_advantage: mkPipe('ppo', 'puff_advantage', [false, true, true, true, false]),
      ppo_loss_compute: mkPipe('ppo', 'ppo_loss_compute', [true, true, true, true, true, true, false, false]),
      ppo_loss_reduce: mkPipe('ppo', 'ppo_loss_reduce', [true, false, false]),
      assemble_decoder_grad: mkPipe('ppo', 'assemble_decoder_grad', [true, true, false]),
      muon_sum_sq_partials: mkPipe('muon', 'muon_sum_sq_partials', [true, false]),
      muon_sum_sq_reduce: mkPipe('muon', 'muon_sum_sq_reduce', [true, false]),
      muon_clip_nesterov: mkPipe('muon', 'muon_clip_nesterov', [true, false, false]),
      muon_clip_nesterov_fused: mkPipeSparse('muon', 'muon_clip_nesterov_fused', [[1, false], [2, false]]),
      muon_ns5_batch_fused: mkPipeSparse('muon', 'muon_ns5_batch_fused', [[1, false], [2, false], [3, true], [4, false]]),
      muon_ns5_m64_fused: mkPipeSparse('muon', 'muon_ns5_m64_fused', [[1, false], [2, false], [3, true], [4, false]]),
      muon_l2_normalize: mkPipe('muon', 'muon_l2_normalize', [true, false, false]),
      muon_gram_poly: mkPipe('muon', 'muon_gram_poly', [true, false]),
      muon_weight_update: mkPipe('muon', 'muon_weight_update', [true, false]),
      env_log_reduce: mkPipeSparse('env_log_reduce', 'env_log_reduce', [[0, false], [5, false], [7, true]]),
      record_view_frame: mkPipeSparse('env_log_reduce', 'record_view_frame', [[0, false], [6, false]]),
    };
    this.modules = modules;
    this.envResetBGL = this.device.createBindGroupLayout({
      entries: [[0, false], [2, false], [3, false], [4, false]].map(([binding, ro]) => ({
        binding, visibility: GPUShaderStage.COMPUTE,
        buffer: { type: ro ? 'read-only-storage' : 'storage' },
      })),
    });
    this.envStepBGL = this.device.createBindGroupLayout({
      entries: [[0, false], [1, true], [2, false], [3, false], [4, false]].map(([binding, ro]) => ({
        binding, visibility: GPUShaderStage.COMPUTE,
        buffer: { type: ro ? 'read-only-storage' : 'storage' },
      })),
    });
    this.envDrawBGL = this.device.createBindGroupLayout({
      entries: [[0, false], [8, false], [9, false]].map(([binding, ro]) => ({
        binding, visibility: GPUShaderStage.COMPUTE,
        buffer: { type: ro ? 'read-only-storage' : 'storage' },
      })),
    });

    if (this.hasF16) {
      try {
        const resp = await fetch(`${shaderBase}/gemm_f16.wgsl${bust}`, { cache: 'no-store' });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const code = await resp.text();
        const mod = this.device.createShaderModule({ label: 'gemm_f16', code });
        const info = await mod.getCompilationInfo();
        for (const m of info.messages) {
          if (m.type === 'error') throw new Error(`gemm_f16.wgsl:${m.lineNum}:${m.linePos}: ${m.message}`);
        }
        modules.gemm_f16 = mod;
        this.pipelines.gemm_64x32_f16 = mkPipe('gemm_f16', 'gemm_64x32_f16', [true, true, false]);
        this.pipelines.gemm_64x64_f16 = mkPipe('gemm_f16', 'gemm_64x64_f16', [true, true, false]);
        this.pipelines.gemm_32x32_f16 = mkPipe('gemm_f16', 'gemm_32x32_f16', [true, true, false]);
      } catch (err) {
        this.hasF16 = false;
        this.onError('wgsl-f16-fallback', `Falling back to f32 GEMMs: ${err?.message || err}`);
      }
    }
  }

  getBuiltinShaderSource(envKind) {
    const k = Number(envKind);
    const file = this.envShaderFiles?.[k] || null;
    return {
      envKind: k,
      file,
      common: this.envCommonSource || '',
      body: this.envShaderSources?.[k] || '',
      spec: ENV_SPECS[k] || null,
    };
  }

  async registerCustomGpuEnv(key, wgslBody, spec) {
    if (!this.device || !this.ready) {
      throw new Error('WebGPU device is not initialized');
    }
    const k = String(key);
    const common = this.envCommonSource || '';
    const commonLines = common.split('\n').length;
    const body = String(wgslBody || '');
    const fullWgsl = `${common}\n${body}`;

    const mod = this.device.createShaderModule({ label: `custom:${k}`, code: fullWgsl });
    const info = await mod.getCompilationInfo();
    const errs = [];
    for (const m of info.messages) {
      if (m.type === 'error') {
        const bodyLine = Math.max(1, (m.lineNum || 1) - commonLines);
        errs.push(`line ${bodyLine}:${m.linePos || 1}: ${m.message}`);
      }
    }
    if (errs.length > 0) {
      throw new Error(`WGSL compile error:\n${errs.slice(0, 6).join('\n')}`);
    }

    const resetLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.envResetBGL, this.paramBGL] });
    const stepLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.envStepBGL, this.paramBGL] });
    const hasDraw = /\bfn\s+env_draw\b/.test(body);
    const resetKey = `custom:${k}:env_reset`;
    const stepKey = `custom:${k}:env_step`;
    const drawKey = `custom:${k}:env_draw`;

    this.device.pushErrorScope('validation');
    let resetPipe, stepPipe, drawPipe = null;
    try {
      const pipePromises = [
        this.device.createComputePipelineAsync({
          label: resetKey,
          layout: resetLayout,
          compute: { module: mod, entryPoint: 'env_reset' },
        }),
        this.device.createComputePipelineAsync({
          label: stepKey,
          layout: stepLayout,
          compute: { module: mod, entryPoint: 'env_step' },
        }),
      ];
      if (hasDraw) {
        const drawLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.envDrawBGL, this.paramBGL] });
        pipePromises.push(
          this.device.createComputePipelineAsync({
            label: drawKey,
            layout: drawLayout,
            compute: { module: mod, entryPoint: 'env_draw' },
          })
        );
      }
      const builtPipes = await Promise.all(pipePromises);
      resetPipe = builtPipes[0];
      stepPipe = builtPipes[1];
      drawPipe = builtPipes[2] || null;
    } catch (err) {
      await this.device.popErrorScope().catch(() => null);
      throw new Error(`WGSL pipeline error: ${err?.message || err}`);
    }
    const valErr = await this.device.popErrorScope();
    if (valErr) {
      throw new Error(`WGSL validation error: ${valErr.message}`);
    }

    const isContinuous = !!spec?.isContinuous;
    const logitsDim = Math.max(1, Number(spec?.logitsDim ?? spec?.actDim ?? 2) | 0);
    const numAtns = isContinuous ? logitsDim : Math.max(1, Number(spec?.numAtns ?? 1) | 0);
    const actSizes = Array.isArray(spec?.actSizes) && spec.actSizes.length >= 4
      ? spec.actSizes.slice(0, 4)
      : (isContinuous
          ? [0, 1, 2, 3].map((i) => (i < logitsDim ? 1 : 0))
          : [logitsDim, 0, 0, 0]);
    const normSpec = {
      id: Number.isInteger(spec?.id) ? spec.id : -1,
      name: spec?.name || k,
      obsDim: Math.max(1, Number(spec?.obsDim ?? 4) | 0),
      numAtns,
      actSizes,
      logitsDim,
      isContinuous,
      milestones: Array.isArray(spec?.milestones) ? spec.milestones : [0, 20, 80],
    };

    this.pipelines[resetKey] = { pipe: resetPipe, bgl0: this.envResetBGL };
    this.pipelines[stepKey] = { pipe: stepPipe, bgl0: this.envStepBGL };
    if (drawPipe) this.pipelines[drawKey] = { pipe: drawPipe, bgl0: this.envDrawBGL };
    const rec = { key: k, spec: normSpec, resetKey, stepKey, drawKey: drawPipe ? drawKey : null, resetPipe, stepPipe, drawPipe, hasDraw: !!drawPipe, fullWgsl, wgslBody: body };
    this.customGpuEnvs.set(k, rec);
    return rec;
  }

  unregisterCustomGpuEnv(key) {
    const k = String(key);
    const rec = this.customGpuEnvs.get(k);
    if (rec) {
      delete this.pipelines[rec.resetKey];
      delete this.pipelines[rec.stepKey];
      if (rec.drawKey) delete this.pipelines[rec.drawKey];
      this.customGpuEnvs.delete(k);
    }
  }

  _ensureEnvPipelines(envKind, customGpuKey = null) {
    if (customGpuKey) {
      const rec = this.customGpuEnvs.get(String(customGpuKey));
      if (!rec) throw new Error(`Custom GPU shader not registered: ${customGpuKey}`);
      return { resetKey: rec.resetKey, stepKey: rec.stepKey, drawKey: rec.drawKey, resetPipe: rec.resetPipe, stepPipe: rec.stepPipe, drawPipe: rec.drawPipe || null };
    }
    const k = this.envShaderFiles[envKind] ? envKind : 5;
    const shaderName = this.envShaderFiles[k];
    const resetKey = `${shaderName}:env_reset`;
    const stepKey = `${shaderName}:env_step`;
    if (!this.envModules[k]) {
      const code = `${this.envCommonSource}
${this.envShaderSources[k]}`;
      this.envModules[k] = this.device.createShaderModule({ label: shaderName, code });
    }
    const mod = this.envModules[k];
    if (!this.pipelines[resetKey]) {
      const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.envResetBGL, this.paramBGL] });
      const pipe = this.device.createComputePipeline({
        label: resetKey,
        layout,
        compute: { module: mod, entryPoint: 'env_reset' },
      });
      this.pipelines[resetKey] = { pipe, bgl0: this.envResetBGL };
    }
    if (!this.pipelines[stepKey]) {
      const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.envStepBGL, this.paramBGL] });
      const pipe = this.device.createComputePipeline({
        label: stepKey,
        layout,
        compute: { module: mod, entryPoint: 'env_step' },
      });
      this.pipelines[stepKey] = { pipe, bgl0: this.envStepBGL };
    }
    const hasBuiltinDraw = /\bfn\s+env_draw\b/.test(this.envShaderSources[k] || '');
    const drawKey = `${shaderName}:env_draw`;
    if (hasBuiltinDraw && !this.pipelines[drawKey]) {
      const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.envDrawBGL, this.paramBGL] });
      const pipe = this.device.createComputePipeline({
        label: drawKey,
        layout,
        compute: { module: mod, entryPoint: 'env_draw' },
      });
      this.pipelines[drawKey] = { pipe, bgl0: this.envDrawBGL };
    }
    return {
      resetKey, stepKey, drawKey: hasBuiltinDraw ? drawKey : null,
      resetPipe: this.pipelines[resetKey].pipe,
      stepPipe: this.pipelines[stepKey].pipe,
      drawPipe: hasBuiltinDraw ? this.pipelines[drawKey].pipe : null,
    };
  }

  _mkBuf(bytes, extraUsage = 0, label = '') {
    const aligned = Math.max(16, Math.ceil(bytes / 4) * 4);
    return this.device.createBuffer({
      label,
      size: aligned,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | extraUsage,
    });
  }

  _getBG(pipeName, bufs, bindingIndices = null) {
    let key = pipeName;
    for (let i = 0; i < bufs.length; i++) key += ':' + this._bufId(bufs[i]);
    let bg = this.bgCache.get(key);
    if (!bg) {
      const p = this.pipelines[pipeName];
      bg = this.device.createBindGroup({
        layout: p.bgl0,
        entries: bufs.map((b, i) => ({
          binding: bindingIndices ? bindingIndices[i] : i,
          resource: { buffer: b },
        })),
      });
      this.bgCache.set(key, bg);
    }
    return bg;
  }

  _pushParams(u32Vals, f32Pairs = []) {
    if (this.uniformSlot >= this.maxUniformSlots) {
      throw new Error(`Exceeded maxUniformSlots (${this.maxUniformSlots})`);
    }
    const slot = this.uniformSlot++;
    const base = (slot * this.paramAlign) >>> 2;
    for (let i = 0; i < u32Vals.length; i++) this.paramsU32[base + i] = u32Vals[i] >>> 0;
    for (const [idx, val] of f32Pairs) this.paramsF32[base + idx] = val;
    return slot * this.paramAlign;
  }

  _destroyBuffers() {
    for (const k of Object.keys(this.bufs)) {
      const v = this.bufs[k];
      if (Array.isArray(v)) v.forEach((b) => b && b.destroy && b.destroy());
      else if (v && v.destroy) v.destroy();
    }
    this.bufs = {};
    this.bgCache.clear();
  }

  configure(cfg, initWeightsF32 = null) {
    this._destroyBuffers();
    this.cfg = { ...cfg };
    const customGpuKey = cfg.customGpuKey ? String(cfg.customGpuKey) : null;
    const envKind = Number.isInteger(cfg.envKind) ? cfg.envKind : 0;
    const customRec = customGpuKey ? this.customGpuEnvs.get(customGpuKey) : null;
    if (customGpuKey && !customRec) {
      throw new Error(`Custom GPU shader not registered: ${customGpuKey}`);
    }
    const spec = customRec ? customRec.spec : (ENV_SPECS[envKind] || ENV_SPECS[0]);
    const obsDim = spec.obsDim;
    const logitsDim = spec.logitsDim;
    const numAtns = spec.numAtns;
    const actSizes = spec.actSizes;
    const isContinuous = spec.isContinuous;
    const actDim = logitsDim;
    const B = cfg.totalAgents;
    const T = cfg.horizon;
    const H = cfg.hiddenSize;
    const L = cfg.numLayers;
    const BT = B * T;

    const mbSizeRaw = Math.min(cfg.minibatchSize, BT);
    const Nmb = Math.max(1, Math.floor(mbSizeRaw / T));
    const mbSize = Nmb * T;

    // Parameter layout (exact match to ref_pufferl.hpp)
    this.mats = [];
    let off = 0;
    this.mats.push({ offset: off, R: H, C: obsDim }); off += H * obsDim;
    for (let l = 0; l < L; l++) {
      this.mats.push({ offset: off, R: 3 * H, C: H }); off += 3 * H * H;
    }
    this.mats.push({ offset: off, R: logitsDim + 1, C: H }); off += (logitsDim + 1) * H;
    let logstdOff = 0;
    if (isContinuous) {
      logstdOff = off;
      this.mats.push({ offset: off, R: 1, C: logitsDim, isLogstd: true });
      off += logitsDim;
    }
    this.nParams = off;

    this.dims = { envKind, customGpuKey, obsDim, actDim, logitsDim, numAtns, actSizes, isContinuous, logstdOff, B, T, H, L, BT, Nmb, mbSize };

    // Kaiming uniform init matching ref_pufferl.hpp
    let weightsCPU;
    if (initWeightsF32) {
      weightsCPU = new Float32Array(initWeightsF32);
    } else {
      weightsCPU = new Float32Array(this.nParams);
      let s = (cfg.seed >>> 0) || 73;
      const kaiming = (md, gain) => {
        const bound = gain / Math.sqrt(md.C);
        const ne = md.R * md.C;
        for (let i = 0; i < ne; i++) {
          s = xorshift32(s);
          const u = (s & 0x00FFFFFF) / 16777216.0;
          weightsCPU[md.offset + i] = u * 2.0 * bound - bound;
        }
      };
      kaiming(this.mats[0], Math.sqrt(2.0));
      for (let l = 0; l < L; l++) kaiming(this.mats[1 + l], 1.0);
      kaiming(this.mats[1 + L], 1.0);
    }

    // RNG states per agent
    const rngCPU = new Uint32Array(B);
    const seedU = (cfg.seed >>> 0) || 73;
    for (let i = 0; i < B; i++) {
      rngCPU[i] = (Math.imul(seedU, 2654435761) + Math.imul(i, 747796405) + 1) >>> 0;
    }

    // Max Muon & Split-K workspace sizes
    let maxGram = 1, maxX = 1, maxSplitKScratch = 1024;
    for (const md of this.mats) {
      const M = Math.min(md.R, md.C), K = Math.max(md.R, md.C);
      maxGram = Math.max(maxGram, M * M);
      maxX = Math.max(maxX, md.R * md.C);
      for (const pn of ['gemm_splitk', 'gemm_splitk_64x32']) {
        const pDw = this._planSplitK(md.R, md.C, mbSize, 384, pn);
        if (pDw) maxSplitKScratch = Math.max(maxSplitKScratch, pDw.scratchElems);
        const pGr = this._planSplitK(M, M, K, 384, pn);
        if (pGr) maxSplitKScratch = Math.max(maxSplitKScratch, pGr.scratchElems);
      }
    }
    this.splitKScratchElems = maxSplitKScratch;

    const ppoBlocks = ceilDiv(mbSize, 256);

    const b = {};
    b.weights = this._mkBuf(this.nParams * 4, 0, 'weights');
    b.grads = this._mkBuf(this.nParams * 4, 0, 'grads');
    b.mb = this._mkBuf(this.nParams * 4, 0, 'muon_mb');
    b.gradNorm = this._mkBuf(16, 0, 'grad_norm');
    b.nsNorm = this._mkBuf(16, 0, 'ns_norm');
    b.normPartials = this._mkBuf(256 * 4, 0, 'norm_partials');
    this.fusedMats = [];
    this.fusedMats64 = [];
    this.fallbackMats = [];
    for (const md of this.mats) {
      const mMin = Math.min(md.R, md.C);
      if (mMin <= 32) this.fusedMats.push(md);
      else if (mMin <= 64) this.fusedMats64.push(md);
      else this.fallbackMats.push(md);
    }
    const mkDescBuf = (arr) => {
      const u = new Uint32Array(Math.max(4, arr.length * 4));
      for (let i = 0; i < arr.length; i++) {
        u[i * 4 + 0] = arr[i].offset;
        u[i * 4 + 1] = arr[i].R;
        u[i * 4 + 2] = arr[i].C;
        u[i * 4 + 3] = 0;
      }
      return u;
    };
    const matDescCPU = mkDescBuf(this.fusedMats);
    const matDesc64CPU = mkDescBuf(this.fusedMats64);
    b.muonX = this._mkBuf(Math.max(maxX, this.nParams) * 4, 0, 'muon_x');
    b.muonMatDescs = this._mkBuf(matDescCPU.byteLength, 0, 'muon_mat_descs');
    b.muonMatDescs64 = this._mkBuf(matDesc64CPU.byteLength, 0, 'muon_mat_descs64');
    b.muonGram = this._mkBuf(maxGram * 4, 0, 'muon_gram');
    b.muonGramBuf = this._mkBuf(maxGram * 4, 0, 'muon_gram_buf');
    b.splitKScratch = this._mkBuf(maxSplitKScratch * 4, 0, 'splitk_scratch');

    // Envs + Rollout state
    b.envStates = this._mkBuf(B * ENV_STATE_BYTES, 0, 'env_states');
    b.envObs = this._mkBuf(B * obsDim * 4, 0, 'env_obs');
    b.envAct = this._mkBuf(B * numAtns * 4, 0, 'env_act');
    b.envRew = this._mkBuf(B * 4, 0, 'env_rew');
    b.envTerm = this._mkBuf(B * 4, 0, 'env_term');
    b.rng = this._mkBuf(B * 4, 0, 'rng');
    b.statsOut = this._mkBuf(20, 0, 'stats_out');

    b.rolloutState = this._mkBuf(L * B * H * 4, 0, 'rollout_state');
    b.initState = this._mkBuf(L * B * H * 4, 0, 'init_state');
    b.trainState = this._mkBuf(L * B * H * 4, 0, 'train_state');

    // Rollout activations
    b.rollX = this._mkBuf(B * H * 4, 0, 'roll_x');
    b.rollComb = this._mkBuf(B * 3 * H * 4, 0, 'roll_comb');
    b.rollDec = this._mkBuf(B * (actDim + 1) * 4, 0, 'roll_dec');

    // Rollout trajectories (T, B, *)
    b.rObs = this._mkBuf(BT * obsDim * 4, 0, 'r_obs');
    b.rAct = this._mkBuf(BT * numAtns * 4, 0, 'r_act');
    b.rLp = this._mkBuf(BT * 4, 0, 'r_lp');
    b.rRew = this._mkBuf(BT * 4, 0, 'r_rew');
    b.rTerm = this._mkBuf(BT * 4, 0, 'r_term');
    b.rVal = this._mkBuf(BT * 4, 0, 'r_val');

    // Transposed trajectories (B, T, *)
    b.tObs = this._mkBuf(BT * obsDim * 4, 0, 't_obs');
    b.tAct = this._mkBuf(BT * numAtns * 4, 0, 't_act');
    b.tLp = this._mkBuf(BT * 4, 0, 't_lp');
    b.tRew = this._mkBuf(BT * 4, 0, 't_rew');
    b.tTerm = this._mkBuf(BT * 4, 0, 't_term');
    b.tVal = this._mkBuf(BT * 4, 0, 't_val');

    // Training activations (mbSize)
    b.encOut = this._mkBuf(mbSize * H * 4, 0, 'enc_out');
    b.combL = [];
    b.scanHL = [];
    b.outL = [];
    for (let l = 0; l < L; l++) {
      b.combL.push(this._mkBuf(mbSize * 3 * H * 4, 0, `comb_${l}`));
      b.scanHL.push(this._mkBuf(mbSize * H * 4, 0, `scanh_${l}`));
      b.outL.push(this._mkBuf(mbSize * H * 4, 0, `out_${l}`));
    }
    b.decOut = this._mkBuf(mbSize * (actDim + 1) * 4, 0, 'dec_out');
    b.gradLogits = this._mkBuf(mbSize * actDim * 4, 0, 'grad_logits');
    b.gradValues = this._mkBuf(mbSize * 4, 0, 'grad_values');
    b.gradDec = this._mkBuf(mbSize * (actDim + 1) * 4, 0, 'grad_dec');
    b.gradH = this._mkBuf(mbSize * H * 4, 0, 'grad_h');
    b.imp = this._mkBuf(mbSize * 4, 0, 'imp');
    b.gaeV = this._mkBuf(mbSize * 4, 0, 'gae_v');
    b.adv = this._mkBuf(mbSize * 4, 0, 'adv');
    b.ppoPartials = this._mkBuf(ppoBlocks * 12 * 4, 0, 'ppo_partials');
    b.lossesAcc = this._mkBuf(9 * 4, 0, 'losses_acc');

    // Double-buffered staging readback buffers for zero-bubble async pipelining
    this.readbackViewBytes = Math.min(B, MAX_VIEW_ENVS) * ENV_STATE_BYTES;
    this.readbackBytes = 64 + this.readbackViewBytes;
    this.clipFramesCap = Math.min(T, MAX_CLIP_FRAMES);
    this.viewClipBytes = Math.max(ENV_STATE_BYTES, this.clipFramesCap * this.readbackViewBytes);
    b.viewClip = this._mkBuf(this.viewClipBytes, 0, 'view_clip');
    b.viewClipReadback = [0, 1].map((i) => this.device.createBuffer({
      label: `view_clip_rb_${i}`,
      size: this.viewClipBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    }));
    b.readback = [0, 1].map((i) => this.device.createBuffer({
      label: `readback_${i}`,
      size: this.readbackBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    }));
    b.weightReadback = [0, 1].map((i) => this.device.createBuffer({
      label: `weight_readback_${i}`,
      size: this.nParams * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    }));
    this.initWeightsCPU = new Float32Array(weightsCPU);
    this.lastReadback.weights = new Float32Array(this.nParams);

    // Double-buffered GPU timestamp query sets (up to MAX_TS_QUERIES each)
    if (this.hasTimestamps) {
      b.tsQuery = [0, 1].map(() => this.device.createQuerySet({ type: 'timestamp', count: MAX_TS_QUERIES }));
      b.tsResolve = [0, 1].map((i) => this.device.createBuffer({
        label: `ts_resolve_${i}`,
        size: MAX_TS_QUERIES * 8,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      }));
      b.tsRead = [0, 1].map((i) => this.device.createBuffer({
        label: `ts_read_${i}`,
        size: MAX_TS_QUERIES * 8,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }));
    }

    this.bufs = b;

    // Upload initial weights, rng, zero momentum/state, and reset envs
    this.device.queue.writeBuffer(b.weights, 0, weightsCPU);
    this.device.queue.writeBuffer(b.muonMatDescs, 0, matDescCPU);
    this.device.queue.writeBuffer(b.muonMatDescs64, 0, matDesc64CPU);
    this.device.queue.writeBuffer(b.rng, 0, rngCPU);
    this.device.queue.writeBuffer(b.mb, 0, new Float32Array(this.nParams));
    this.device.queue.writeBuffer(b.rolloutState, 0, new Float32Array(L * B * H));
    this.device.queue.writeBuffer(b.initState, 0, new Float32Array(L * B * H));

    this.uniformSlot = 0;
    this.pipeSlot = 0;
    this._curParamBG = this.paramBGs[0];
    const offReset = this._pushParams([B, Math.max(0, envKind | 0), seedU, 0]);
    this.device.queue.writeBuffer(this.paramsBufs[0], 0, this.paramsCPU, 0, this.uniformSlot * this.paramAlign);

    this.fatalGpuError = null;
    const envPipes = this._ensureEnvPipelines(envKind, customGpuKey);
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(envPipes.resetPipe);
    pass.setBindGroup(0, this._getBG(envPipes.resetKey, [b.envStates, b.envObs, b.envRew, b.envTerm], [0, 2, 3, 4]));
    pass.setBindGroup(1, this.paramBGs[0], [offReset]);
    pass.dispatchWorkgroups(ceilDiv(B, 64));
    pass.end();
    this.device.queue.submit([enc.finish()]);

    this.epoch = 0;
    this.totalSteps = 0;
    this.gemmPlans.clear();
    this.tuneSummary = null;
    this.loadCachedTune();
  }

  _planSplitK(M, N, K, targetWgs = 384, pipeName = 'gemm_splitk') {
    const tm = pipeName === 'gemm_splitk_64x32' ? 64 : 32;
    const tn = 32;
    const tilesMN = ceilDiv(M, tm) * ceilDiv(N, tn);
    if (K < 256 || tilesMN >= 64) return null;
    const minKChunk = K >= 2048 ? 128 : 64;
    const maxSplitsByK = Math.floor(K / minKChunk);
    if (maxSplitsByK < 2) return null;
    const desiredSplits = Math.max(2, Math.ceil(targetWgs / tilesMN));
    const maxSplitsByMem = Math.max(1, Math.floor((8 * 1024 * 1024) / Math.max(1, M * N)));
    const rawSplits = Math.min(256, maxSplitsByK, desiredSplits, maxSplitsByMem);
    if (rawSplits < 2) return null;
    const kAlign = tm === 64 ? 16 : 32;
    const kChunk = Math.max(kAlign, Math.ceil(K / rawSplits / kAlign) * kAlign);
    const splitK = ceilDiv(K, kChunk);
    if (splitK < 2) return null;
    return { kind: 'splitk', pipe: pipeName, tm, tn, splitK, kChunk, scratchElems: splitK * M * N };
  }

  _defaultGemmPlan(M, N, K, opA, opB, useF16 = false) {
    const sk = this._planSplitK(M, N, K, 384, 'gemm_splitk');
    if (sk && sk.scratchElems <= this.splitKScratchElems && this.bufs.splitKScratch) return sk;
    if (N <= 8 && M >= 64) return { kind: 'std', pipe: 'gemm_narrow', tm: 32, tn: 8 };
    if ((M <= 64 && N <= 64) || M <= 16 || N <= 16) return { kind: 'std', pipe: 'gemm_small', tm: 16, tn: 16 };
    const f16Ok = useF16 && this.hasF16 && this.allowF16Gemm && K >= 32;
    if (N <= 48 || (N % 64 !== 0 && N % 32 === 0)) {
      return { kind: 'std', pipe: f16Ok ? 'gemm_64x32_f16' : 'gemm_64x32', tm: 64, tn: 32 };
    }
    return { kind: 'std', pipe: f16Ok ? 'gemm_64x64_f16' : 'gemm_tiled', tm: 64, tn: 64 };
  }

  _execGemmPlan(pass, plan, bufA, bufB, bufC, M, N, K, opA, opB, aOff, bOff, cOff, alpha, beta) {
    if (plan.kind === 'splitk') {
      const dynOff = this._pushParams(
        [M, N, K, opA, opB, aOff, bOff, cOff, 0, 0, plan.splitK, plan.kChunk],
        [[8, alpha], [9, beta]]
      );
      pass.setPipeline(this.pipelines[plan.pipe].pipe);
      pass.setBindGroup(0, this._getBG(plan.pipe, [bufA, bufB, this.bufs.splitKScratch]));
      pass.setBindGroup(1, this._curParamBG, [dynOff]);
      pass.dispatchWorkgroups(ceilDiv(N, plan.tn), ceilDiv(M, plan.tm), plan.splitK);

      pass.setPipeline(this.pipelines.gemm_splitk_reduce.pipe);
      pass.setBindGroup(0, this._getBG('gemm_splitk_reduce', [this.bufs.splitKScratch, bufC], [0, 2]));
      pass.setBindGroup(1, this._curParamBG, [dynOff]);
      pass.dispatchWorkgroups(ceilDiv(M * N, 256));
      return;
    }

    const dynOff = this._pushParams(
      [M, N, K, opA, opB, aOff, bOff, cOff, 0, 0, 0, 0],
      [[8, alpha], [9, beta]]
    );
    pass.setPipeline(this.pipelines[plan.pipe].pipe);
    pass.setBindGroup(0, this._getBG(plan.pipe, [bufA, bufB, bufC]));
    pass.setBindGroup(1, this._curParamBG, [dynOff]);
    pass.dispatchWorkgroups(ceilDiv(N, plan.tn), ceilDiv(M, plan.tm));
  }

  _dispatchGemm(pass, bufA, bufB, bufC, M, N, K, opA, opB, aOff = 0, bOff = 0, cOff = 0, alpha = 1.0, beta = 0.0, allowF16 = false) {
    const key = `${M}_${N}_${K}_${opA}_${opB}`;
    const cached = this.gemmPlans.get(key);
    let plan;
    if (cached) {
      plan = (allowF16 && this.allowF16Gemm && this.hasF16 && cached.any) ? cached.any : cached.f32;
    } else {
      plan = this._defaultGemmPlan(M, N, K, opA, opB, allowF16);
    }
    this._execGemmPlan(pass, plan, bufA, bufB, bufC, M, N, K, opA, opB, aOff, bOff, cOff, alpha, beta);
  }

  _tuneCacheKey() {
    if (!this.dims) return null;
    const ai = this.adapterInfo || {};
    const d = this.dims;
    return `pw_tune_v3|${ai.vendor || ''}|${ai.architecture || ''}|${ai.device || ''}|f16:${this.hasF16 ? 1 : 0}|o${d.obsDim}_a${d.logitsDim}_c${d.isContinuous ? 1 : 0}_B${d.B}_T${d.T}_H${d.H}_L${d.L}_mb${d.mbSize}`;
  }

  loadCachedTune() {
    const k = this._tuneCacheKey();
    if (!k) return false;
    try {
      const raw = globalThis.localStorage?.getItem(k);
      if (!raw) return false;
      const parsed = JSON.parse(raw);
      if (!parsed || !parsed.plans) return false;
      for (const [sk, entry] of Object.entries(parsed.plans)) {
        if (!entry?.f32?.pipe || !this.pipelines[entry.f32.pipe]) return false;
        if (entry.any?.pipe && !this.pipelines[entry.any.pipe]) return false;
        if (entry.f32.kind === 'splitk' && entry.f32.scratchElems > this.splitKScratchElems) return false;
        if (entry.any?.kind === 'splitk' && entry.any.scratchElems > this.splitKScratchElems) return false;
      }
      this.gemmPlans.clear();
      for (const [sk, entry] of Object.entries(parsed.plans)) this.gemmPlans.set(sk, entry);
      this.tuneSummary = { ...(parsed.summary || {}), cached: true };
      return true;
    } catch (_) {
      return false;
    }
  }

  hasCachedTune() {
    return this.gemmPlans.size > 0 && !!this.tuneSummary;
  }

  async autotune(force = false) {
    if (!this.ready || !this.dims) return null;
    if (!force && this.hasCachedTune()) return this.tuneSummary;
    const ai = this.adapterInfo || {};
    const archStr = `${ai.vendor || ''} ${ai.architecture || ''} ${ai.description || ''}`;
    if (ai.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test(archStr)) {
      this.tuneSummary = { skipped: 'software-adapter', hasF16: this.hasF16, shapes: {} };
      return this.tuneSummary;
    }

    const t0 = performance.now();
    const { obsDim, actDim, B, H, mbSize } = this.dims;
    const rawShapes = [
      { tag: 'roll_enc', M: B, N: H, K: obsDim, opA: 0, opB: 1, allowF16: true },
      { tag: 'roll_gru', M: B, N: 3 * H, K: H, opA: 0, opB: 1, allowF16: true },
      { tag: 'roll_dec', M: B, N: actDim + 1, K: H, opA: 0, opB: 1, allowF16: true },
      { tag: 'fwd_enc', M: mbSize, N: H, K: obsDim, opA: 0, opB: 1, allowF16: true },
      { tag: 'fwd_gru', M: mbSize, N: 3 * H, K: H, opA: 0, opB: 1, allowF16: true },
      { tag: 'fwd_dec', M: mbSize, N: actDim + 1, K: H, opA: 0, opB: 1, allowF16: true },
      { tag: 'dx_dec', M: mbSize, N: H, K: actDim + 1, opA: 0, opB: 0, allowF16: false },
      { tag: 'dx_gru', M: mbSize, N: H, K: 3 * H, opA: 0, opB: 0, allowF16: false },
      { tag: 'dw_dec', M: actDim + 1, N: H, K: mbSize, opA: 1, opB: 0, allowF16: false },
      { tag: 'dw_gru', M: 3 * H, N: H, K: mbSize, opA: 1, opB: 0, allowF16: false },
      { tag: 'dw_enc', M: H, N: obsDim, K: mbSize, opA: 1, opB: 0, allowF16: false },
    ];

    // Deduplicate shapes by (M, N, K, opA, opB), merging allowF16
    const shapeMap = new Map();
    for (const s of rawShapes) {
      const key = `${s.M}_${s.N}_${s.K}_${s.opA}_${s.opB}`;
      const prev = shapeMap.get(key);
      if (prev) {
        prev.allowF16 = prev.allowF16 || s.allowF16;
      } else {
        shapeMap.set(key, { ...s, key });
      }
    }
    const shapes = Array.from(shapeMap.values());

    // Build candidate list per shape
    let maxA = 64, maxB = 64, maxC = 64;
    for (const s of shapes) {
      maxA = Math.max(maxA, s.M * s.K);
      maxB = Math.max(maxB, s.K * s.N);
      maxC = Math.max(maxC, s.M * s.N);
      const cands = [];
      const seen = new Set();
      const pushCand = (c) => {
        if (!c || !this.pipelines[c.pipe]) return;
        const ck = c.kind === 'splitk' ? `${c.pipe}:${c.splitK}:${c.kChunk}` : c.pipe;
        if (seen.has(ck)) return;
        seen.add(ck);
        cands.push(c);
      };

      const isSplitK = s.K >= 256 && ceilDiv(s.M, 32) * ceilDiv(s.N, 32) < 64;
      if (isSplitK) {
        for (const pn of ['gemm_splitk', 'gemm_splitk_64x32']) {
          for (const tw of [64, 128, 256, 384]) {
            const p = this._planSplitK(s.M, s.N, s.K, tw, pn);
            if (p && p.scratchElems <= this.splitKScratchElems) pushCand(p);
          }
        }
      } else if (s.N <= 8) {
        pushCand({ kind: 'std', pipe: 'gemm_narrow', tm: 32, tn: 8 });
        pushCand({ kind: 'std', pipe: 'gemm_small', tm: 16, tn: 16 });
        pushCand({ kind: 'std', pipe: 'gemm_32x32', tm: 32, tn: 32 });
      } else {
        pushCand({ kind: 'std', pipe: 'gemm_64x32', tm: 64, tn: 32 });
        pushCand({ kind: 'std', pipe: 'gemm_32x32', tm: 32, tn: 32 });
        pushCand({ kind: 'std', pipe: 'gemm_tiled', tm: 64, tn: 64 });
        if (s.allowF16 && this.hasF16 && s.K >= 32) {
          pushCand({ kind: 'std', pipe: 'gemm_64x32_f16', tm: 64, tn: 32, isF16: true });
          pushCand({ kind: 'std', pipe: 'gemm_32x32_f16', tm: 32, tn: 32, isF16: true });
          pushCand({ kind: 'std', pipe: 'gemm_64x64_f16', tm: 64, tn: 64, isF16: true });
        }
      }
      s.cands = cands;
    }

    // Allocate temporary non-zero scratch buffers so autotune never mutates engine state
    const benchA = this._mkBuf(maxA * 4, 0, 'tune_a');
    const benchB = this._mkBuf(maxB * 4, 0, 'tune_b');
    const benchC = this._mkBuf(maxC * 4, 0, 'tune_c');
    const seedChunk = new Float32Array(Math.min(maxA, 65536));
    for (let i = 0; i < seedChunk.length; i++) seedChunk[i] = ((i * 2654435761) & 1023) * 0.0002 - 0.1;
    this.device.queue.writeBuffer(benchA, 0, seedChunk, 0, Math.min(maxA, seedChunk.length));
    this.device.queue.writeBuffer(benchB, 0, seedChunk, 0, Math.min(maxB, seedChunk.length));

    const REPS = 3;
    const results = new Map(); // shapeKey -> [{ cand, us }]
    const savedParamBG = this._curParamBG;
    this._curParamBG = this.paramBGs[0];

    try {
      if (this.hasTimestamps && this.bufs.tsQuery?.[0]) {
        const tsQuery = this.bufs.tsQuery[0];
        const tsResolve = this.bufs.tsResolve[0];
        const tsRead = this.bufs.tsRead[0];
        this.uniformSlot = 0;
        let tsCursor = 0;
        const records = [];
        const enc = this.device.createCommandEncoder();

        for (const s of shapes) {
          for (const cand of s.cands) {
            // 1 untimed warmup pass
            const wPass = enc.beginComputePass();
            this._execGemmPlan(wPass, cand, benchA, benchB, benchC, s.M, s.N, s.K, s.opA, s.opB, 0, 0, 0, 1.0, 0.0);
            wPass.end();

            // REPS timed passes (batch INNER dispatches per pass for coarse GPU timestamp ticks)
            const inner = (s.M * s.N * s.K < 262144) ? 8 : 4;
            const pairs = [];
            for (let r = 0; r < REPS; r++) {
              if (tsCursor + 2 > MAX_TS_QUERIES) break;
              const qs = tsCursor;
              const qe = tsCursor + 1;
              tsCursor += 2;
              const p = enc.beginComputePass({
                timestampWrites: { querySet: tsQuery, beginningOfPassWriteIndex: qs, endOfPassWriteIndex: qe },
              });
              for (let k = 0; k < inner; k++) {
                this._execGemmPlan(p, cand, benchA, benchB, benchC, s.M, s.N, s.K, s.opA, s.opB, 0, 0, 0, 1.0, 0.0);
              }
              p.end();
              pairs.push([qs, qe]);
            }
            records.push({ key: s.key, cand, pairs, inner });
          }
        }

        if (tsCursor > 0) {
          enc.resolveQuerySet(tsQuery, 0, tsCursor, tsResolve, 0);
          enc.copyBufferToBuffer(tsResolve, 0, tsRead, 0, tsCursor * 8);
        }
        this.device.queue.writeBuffer(this.paramsBufs[0], 0, this.paramsCPU, 0, this.uniformSlot * this.paramAlign);
        this.device.queue.submit([enc.finish()]);

        if (tsCursor > 0) {
          await tsRead.mapAsync(GPUMapMode.READ);
          const ts = new BigUint64Array(tsRead.getMappedRange(), 0, tsCursor);
          for (const rec of records) {
            const inv = 1.0 / (rec.inner || 1);
            const dts = rec.pairs.map(([qs, qe]) => (ts[qe] >= ts[qs] ? Number(ts[qe] - ts[qs]) * 1e-3 * inv : 1e9));
            dts.sort((a, b) => a - b);
            const medUs = dts[dts.length >> 1] ?? 1e9;
            if (!results.has(rec.key)) results.set(rec.key, []);
            results.get(rec.key).push({ cand: rec.cand, us: medUs });
          }
          tsRead.unmap();
        }
      } else {
        // Wall-clock fallback when timestamp-query is unavailable
        for (const s of shapes) {
          const list = [];
          for (const cand of s.cands) {
            this.uniformSlot = 0;
            const enc = this.device.createCommandEncoder();
            const p = enc.beginComputePass();
            for (let r = 0; r < 4; r++) {
              this._execGemmPlan(p, cand, benchA, benchB, benchC, s.M, s.N, s.K, s.opA, s.opB, 0, 0, 0, 1.0, 0.0);
            }
            p.end();
            this.device.queue.writeBuffer(this.paramsBufs[0], 0, this.paramsCPU, 0, this.uniformSlot * this.paramAlign);
            const st = performance.now();
            this.device.queue.submit([enc.finish()]);
            await this.device.queue.onSubmittedWorkDone();
            const us = ((performance.now() - st) * 1000) / 4;
            list.push({ cand, us });
          }
          results.set(s.key, list);
        }
      }
    } finally {
      this._curParamBG = savedParamBG;
      benchA.destroy();
      benchB.destroy();
      benchC.destroy();
      this.bgCache.clear();
    }

    const plansObj = {};
    const summaryShapes = {};
    this.gemmPlans.clear();

    for (const s of shapes) {
      const list = results.get(s.key) || [];
      if (!list.length) continue;
      const f32List = list.filter((x) => !x.cand.isF16).sort((a, b) => a.us - b.us);
      const anyList = [...list].sort((a, b) => a.us - b.us);
      const bestF32 = f32List[0] || anyList[0];
      // Require >= 5% speedup to prefer f16 over f32
      let bestAny = bestF32;
      if (anyList[0].cand.isF16 && anyList[0].us < bestF32.us * 0.95) {
        bestAny = anyList[0];
      }
      const entry = { f32: bestF32.cand, any: bestAny.cand };
      this.gemmPlans.set(s.key, entry);
      plansObj[s.key] = entry;
      const chosen = s.allowF16 ? bestAny : bestF32;
      const label = chosen.cand.kind === 'splitk'
        ? `${chosen.cand.pipe}(sk=${chosen.cand.splitK})`
        : chosen.cand.pipe;
      summaryShapes[s.tag] = {
        shape: `${s.M}x${s.N}x${s.K}`,
        kernel: label,
        us: Math.round(chosen.us * 10) / 10,
        f32Kernel: bestF32.cand.kind === 'splitk' ? `${bestF32.cand.pipe}(sk=${bestF32.cand.splitK})` : bestF32.cand.pipe,
        f32Us: Math.round(bestF32.us * 10) / 10,
      };
    }

    const elapsedMs = Math.round((performance.now() - t0) * 10) / 10;
    this.tuneSummary = { elapsedMs, hasF16: this.hasF16, cached: false, shapes: summaryShapes };
    const cacheKey = this._tuneCacheKey();
    if (cacheKey) {
      try {
        globalThis.localStorage?.setItem(cacheKey, JSON.stringify({ plans: plansObj, summary: this.tuneSummary }));
      } catch (_) {}
    }
    return this.tuneSummary;
  }

  // Encode & submit 1 complete rollout + train epoch into slot 0 or 1 (non-blocking for 2-deep pipelining!)
  enqueueEpoch(opts = {}) {
    const readWeights = !!(opts && opts.readWeights);
    const recordClip = !!(opts && opts.recordClip);
    if (!this.ready || !this.cfg) throw new Error('Engine not configured');
    const slot = this.pipeSlot;
    this.pipeSlot = slot ^ 1;
    this._curParamBG = this.paramBGs[slot];

    const tWall0 = performance.now();
    const { envKind, customGpuKey, obsDim, actDim, logitsDim, numAtns, actSizes, isContinuous, logstdOff, B, T, H, L, BT, Nmb, mbSize } = this.dims;
    const b = this.bufs;
    const c = this.cfg;

    const totalMbs = Math.max(1, Math.floor(c.replayRatio * BT / mbSize));
    const totalEpochs = Math.max(1, Math.floor(c.totalTimesteps / BT));
    const lr = c.annealLr
      ? cosineAnnealing(c.learningRate, c.minLrRatio * c.learningRate, this.epoch, totalEpochs)
      : c.learningRate;

    this.uniformSlot = 0;
    const enc = this.device.createCommandEncoder();

    // Clear losses_acc inside the command encoder so consecutive pipelined epochs stay strictly ordered
    enc.clearBuffer(b.lossesAcc, 0, 36);

    const estPasses = 2 + totalMbs * (5 * L + 6);
    const detailedProfile = this.hasTimestamps && this.profileKernels && (estPasses * 2 <= MAX_TS_QUERIES);
    const passRanges = [];
    let tsCursor = 0;
    const tsQuery = this.hasTimestamps ? b.tsQuery[slot] : null;

    const beginTimedPass = (bucketIdx) => {
      if (tsQuery && (tsCursor + 2 <= MAX_TS_QUERIES)) {
        const s = tsCursor;
        const e = tsCursor + 1;
        tsCursor += 2;
        passRanges.push({ bucket: bucketIdx, s, e });
        return enc.beginComputePass({
          timestampWrites: { querySet: tsQuery, beginningOfPassWriteIndex: s, endOfPassWriteIndex: e },
        });
      }
      return enc.beginComputePass();
    };

    // ---- PHASE 1: ROLLOUT (T steps) ----
    const rPass = beginTimedPass(0);

    const bgPrep = this._getBG('rollout_prep', [
      b.envObs, b.envRew, b.envTerm, b.rObs, b.rRew, b.rTerm, b.rolloutState, b.initState
    ]);
    const bgGate = this._getBG('mingru_gate', [b.rollX, b.rolloutState, b.rollComb]);
    const bgSample = this._getBG('sample_logits', [b.rollDec, b.rng, b.rAct, b.envAct, b.rLp, b.rVal, b.weights]);
    if (this.fatalGpuError) {
      throw new Error(`WebGPU pipeline error: ${this.fatalGpuError}`);
    }
    const envPipes = this._ensureEnvPipelines(envKind, customGpuKey);
    const bgStep = this._getBG(envPipes.stepKey, [b.envStates, b.envAct, b.envObs, b.envRew, b.envTerm], [0, 1, 2, 3, 4]);
    const stepOff = this._pushParams([B, Math.max(0, envKind | 0), c.seed >>> 0, 0]);
    const numView = Math.min(B, MAX_VIEW_ENVS);
    const clipFrames = recordClip ? Math.min(T, this.clipFramesCap || MAX_CLIP_FRAMES) : 0;
    const bgRec = recordClip ? this._getBG('record_view_frame', [b.envStates, b.viewClip], [0, 6]) : null;

    for (let t = 0; t < T; t++) {
      // 1. rollout_prep
      const prepOff = this._pushParams([B, obsDim, L, H, t, 0, 0, 0]);
      rPass.setPipeline(this.pipelines.rollout_prep.pipe);
      rPass.setBindGroup(0, bgPrep);
      rPass.setBindGroup(1, this._curParamBG, [prepOff]);
      rPass.dispatchWorkgroups(ceilDiv(B, 256));

      // 2. Encoder GEMM: rollX(B, H) = envObs(B, obsDim) @ W_enc(H, obsDim)^T
      this._dispatchGemm(rPass, b.envObs, b.weights, b.rollX, B, H, obsDim, 0, 1, 0, this.mats[0].offset, 0, 1.0, 0.0, true);

      // 3. L layers of minGRU: rollComb(B, 3H) = rollX(B, H) @ W_l(3H, H)^T -> mingru_gate
      for (let l = 0; l < L; l++) {
        this._dispatchGemm(rPass, b.rollX, b.weights, b.rollComb, B, 3 * H, H, 0, 1, 0, this.mats[1 + l].offset, 0, 1.0, 0.0, true);
        const gateOff = this._pushParams([B, H, l * B * H, 0]);
        rPass.setPipeline(this.pipelines.mingru_gate.pipe);
        rPass.setBindGroup(0, bgGate);
        rPass.setBindGroup(1, this._curParamBG, [gateOff]);
        rPass.dispatchWorkgroups(ceilDiv(B * H, 256));
      }

      // 4. Decoder GEMM: rollDec(B, A+1) = rollX(B, H) @ W_dec(A+1, H)^T
      this._dispatchGemm(rPass, b.rollX, b.weights, b.rollDec, B, actDim + 1, H, 0, 1, 0, this.mats[1 + L].offset, 0, 1.0, 0.0, true);

      // 5. sample_logits
      const sampOff = this._pushParams([B, logitsDim, t, numAtns, isContinuous ? 1 : 0, logstdOff, 0, 0, actSizes[0], actSizes[1], actSizes[2], actSizes[3]]);
      rPass.setPipeline(this.pipelines.sample_logits.pipe);
      rPass.setBindGroup(0, bgSample);
      rPass.setBindGroup(1, this._curParamBG, [sampOff]);
      rPass.dispatchWorkgroups(ceilDiv(B, 256));

      // 6. env_step
      rPass.setPipeline(envPipes.stepPipe);
      rPass.setBindGroup(0, bgStep);
      rPass.setBindGroup(1, this._curParamBG, [stepOff]);
      rPass.dispatchWorkgroups(ceilDiv(B, 64));

      // 7. Optional 1-workgroup trajectory snapshot for smooth 60 FPS live GPU playback
      if (recordClip && t < clipFrames) {
        const recOff = this._pushParams([numView, t, 0, 0]);
        rPass.setPipeline(this.pipelines.record_view_frame.pipe);
        rPass.setBindGroup(0, bgRec);
        rPass.setBindGroup(1, this._curParamBG, [recOff]);
        rPass.dispatchWorkgroups(1);
      }
    }

    // Reduce env logs + mean rollout step reward
    const logOff = this._pushParams([B, Math.max(0, envKind | 0), c.seed >>> 0, BT]);
    const bgLog = this._getBG('env_log_reduce', [b.envStates, b.statsOut, b.rRew], [0, 5, 7]);
    rPass.setPipeline(this.pipelines.env_log_reduce.pipe);
    rPass.setBindGroup(0, bgLog);
    rPass.setBindGroup(1, this._curParamBG, [logOff]);
    rPass.dispatchWorkgroups(1);
    rPass.end();

    // Copy initState -> trainState (or zero if resetEveryHorizon)
    if (c.resetEveryHorizon) {
      enc.clearBuffer(b.trainState);
    } else {
      enc.copyBufferToBuffer(b.initState, 0, b.trainState, 0, L * B * H * 4);
    }

    // ---- PHASE 2: TRAIN (Transpose + totalMbs * (Fwd + GAE + PPO + Bwd + Muon)) ----
    let tPass = null;
    let curBucket = -1;
    const trainFirstTsIdx = tsCursor;
    const useBucket = (bucketIdx) => {
      if (!detailedProfile) {
        if (!tPass) tPass = beginTimedPass(1);
        return tPass;
      }
      if (curBucket !== bucketIdx) {
        if (tPass) tPass.end();
        tPass = beginTimedPass(bucketIdx);
        curBucket = bucketIdx;
      }
      return tPass;
    };

    const doTranspose = (src, dst, C, clampFlag) => {
      const p = useBucket(1);
      const off = this._pushParams([T, B, C, clampFlag]);
      p.setPipeline(this.pipelines.transpose_102.pipe);
      p.setBindGroup(0, this._getBG('transpose_102', [src, dst]));
      p.setBindGroup(1, this._curParamBG, [off]);
      p.dispatchWorkgroups(ceilDiv(T * B * C, 256));
    };
    doTranspose(b.rObs, b.tObs, obsDim, 0);
    doTranspose(b.rAct, b.tAct, numAtns, 0);
    doTranspose(b.rLp, b.tLp, 1, 0);
    doTranspose(b.rRew, b.tRew, 1, 1); // clamp rewards [-1, 1]
    doTranspose(b.rTerm, b.tTerm, 1, 0);
    doTranspose(b.rVal, b.tVal, 1, 0);

    const ppoBlocks = ceilDiv(mbSize, 256);
    const bgCache = this._getBG('cache_imp_and_v', [b.decOut, b.tAct, b.tLp, b.imp, b.gaeV, b.gradDec, b.weights]);
    const bgAdv = this._getBG('puff_advantage', [b.gaeV, b.tRew, b.tTerm, b.imp, b.adv]);
    const bgPpo = this._getBG('ppo_loss_compute', [b.decOut, b.tAct, b.tLp, b.adv, b.tVal, b.gaeV, b.gradDec, b.ppoPartials]);
    const bgPpoRed = this._getBG('ppo_loss_reduce', [b.ppoPartials, b.lossesAcc, b.grads]);
    const bgMuonPart = this._getBG('muon_sum_sq_partials', [b.grads, b.normPartials]);
    const bgMuonRedG = this._getBG('muon_sum_sq_reduce', [b.normPartials, b.gradNorm]);
    const bgMuonRedN = this._getBG('muon_sum_sq_reduce', [b.normPartials, b.nsNorm]);
    const bgMuonClip = this._getBG('muon_clip_nesterov', [b.gradNorm, b.mb, b.grads]);
    const bgMuonNorm = this._getBG('muon_l2_normalize', [b.grads, b.muonX, b.nsNorm]);
    const bgMuonPoly = this._getBG('muon_gram_poly', [b.muonGram, b.muonGramBuf]);
    const bgMuonUpd = this._getBG('muon_weight_update', [b.grads, b.weights]);
    const bgMuonClipFused = this._getBG('muon_clip_nesterov_fused', [b.mb, b.grads], [1, 2]);
    const bgMuonNs5Fused = this._getBG('muon_ns5_batch_fused', [b.grads, b.muonX, b.muonMatDescs, b.weights], [1, 2, 3, 4]);
    const bgMuonNs5M64Fused = this._getBG('muon_ns5_m64_fused', [b.grads, b.muonX, b.muonMatDescs64, b.weights], [1, 2, 3, 4]);

    for (let mbIdx = 0; mbIdx < totalMbs; mbIdx++) {
      let offB = (mbIdx * Nmb) % B;
      if (offB + Nmb > B) offB = 0;
      const mbElemOff = offB * T;

      // 1. Encoder forward: encOut(mbSize, H) = tObs[offB*T*obsDim] @ W_enc^T
      this._dispatchGemm(useBucket(2), b.tObs, b.weights, b.encOut, mbSize, H, obsDim, 0, 1, mbElemOff * obsDim, this.mats[0].offset, 0, 1.0, 0.0, true);

      // 2. MinGRU forward scan per layer
      let curX = b.encOut;
      for (let l = 0; l < L; l++) {
        this._dispatchGemm(useBucket(2), curX, b.weights, b.combL[l], mbSize, 3 * H, H, 0, 1, 0, this.mats[1 + l].offset, 0, 1.0, 0.0, true);
        const sOff = this._pushParams([Nmb, T, H, (l * B + offB) * H, mbElemOff, 0, 0, 0]);
        const pScan = useBucket(3);
        pScan.setPipeline(this.pipelines.mingru_scan_forward.pipe);
        pScan.setBindGroup(0, this._getBG('mingru_scan_forward', [b.combL[l], b.trainState, curX, b.tTerm, b.scanHL[l], b.outL[l]]));
        pScan.setBindGroup(1, this._curParamBG, [sOff]);
        pScan.dispatchWorkgroups(ceilDiv(Nmb * H, 64));
        curX = b.outL[l];
      }

      // 3. Decoder forward: decOut(mbSize, A+1) = curX @ W_dec^T
      this._dispatchGemm(useBucket(2), curX, b.weights, b.decOut, mbSize, actDim + 1, H, 0, 1, 0, this.mats[1 + L].offset, 0, 1.0, 0.0, true);

      // 4. cache_imp_and_v + puff_advantage + ppo_loss_compute + ppo_loss_reduce
      const pPpo = useBucket(4);
      const ciOff = this._pushParams([mbSize, logitsDim, mbElemOff, numAtns, isContinuous ? 1 : 0, logstdOff, 0, 0, actSizes[0], actSizes[1], actSizes[2], actSizes[3]]);
      pPpo.setPipeline(this.pipelines.cache_imp_and_v.pipe);
      pPpo.setBindGroup(0, bgCache);
      pPpo.setBindGroup(1, this._curParamBG, [ciOff]);
      pPpo.dispatchWorkgroups(ceilDiv(mbSize, 256));

      const avOff = this._pushParams(
        [Nmb, T, mbElemOff, c.vtrace ? 1 : 0, 0, 0, 0, 0],
        [[4, c.gamma], [5, c.gaeLambda], [6, c.vtraceRhoClip], [7, c.vtraceCClip]]
      );
      pPpo.setPipeline(this.pipelines.puff_advantage.pipe);
      pPpo.setBindGroup(0, bgAdv);
      pPpo.setBindGroup(1, this._curParamBG, [avOff]);
      pPpo.dispatchWorkgroups(ceilDiv(Nmb, 64));

      const ppOff = this._pushParams(
        [mbSize, logitsDim, mbElemOff, ppoBlocks, 0, 0, 0, 0, numAtns, isContinuous ? 1 : 0, logstdOff, 0, actSizes[0], actSizes[1], actSizes[2], actSizes[3]],
        [[4, c.clipCoef], [5, c.vfClipCoef], [6, c.vfCoef], [7, c.entCoef]]
      );
      pPpo.setPipeline(this.pipelines.ppo_loss_compute.pipe);
      pPpo.setBindGroup(0, bgPpo);
      pPpo.setBindGroup(1, this._curParamBG, [ppOff]);
      pPpo.dispatchWorkgroups(ppoBlocks);

      pPpo.setPipeline(this.pipelines.ppo_loss_reduce.pipe);
      pPpo.setBindGroup(0, bgPpoRed);
      pPpo.setBindGroup(1, this._curParamBG, [ppOff]);
      pPpo.dispatchWorkgroups(1);

      // 7. Backward: Decoder dW & dX (gradDec already populated in-place by ppo_loss_compute)
      const decIn = L > 0 ? b.outL[L - 1] : b.encOut;
      // dW_dec(A+1, H) = gradDec^T @ decIn
      this._dispatchGemm(useBucket(7), b.gradDec, decIn, b.grads, actDim + 1, H, mbSize, 1, 0, 0, 0, this.mats[1 + L].offset);
      // gradH(mbSize, H) = gradDec @ W_dec
      this._dispatchGemm(useBucket(6), b.gradDec, b.weights, b.gradH, mbSize, H, actDim + 1, 0, 0, 0, this.mats[1 + L].offset, 0);

      // 8. MinGRU backward per layer
      let gCur = b.gradH;
      for (let l = L - 1; l >= 0; l--) {
        const inp = l > 0 ? b.outL[l - 1] : b.encOut;
        const sbOff = this._pushParams([Nmb, T, H, 0, mbElemOff, 0, 0, 0]);
        const pBScan = useBucket(5);
        pBScan.setPipeline(this.pipelines.mingru_scan_backward.pipe);
        // Note: binding 5 (s_out) carries incoming grad_out (gCur)
        pBScan.setBindGroup(0, this._getBG('mingru_scan_backward', [b.combL[l], b.trainState, inp, b.tTerm, b.scanHL[l], gCur]));
        pBScan.setBindGroup(1, this._curParamBG, [sbOff]);
        pBScan.dispatchWorkgroups(ceilDiv(Nmb * H, 64));

        // dW_l(3H, H) = combL[l]^T @ inp
        this._dispatchGemm(useBucket(7), b.combL[l], inp, b.grads, 3 * H, H, mbSize, 1, 0, 0, 0, this.mats[1 + l].offset);
        // scanHL[l] += combL[l] @ W_l (beta = 1.0!)
        this._dispatchGemm(useBucket(6), b.combL[l], b.weights, b.scanHL[l], mbSize, H, 3 * H, 0, 0, 0, this.mats[1 + l].offset, 0, 1.0, 1.0);
        gCur = b.scanHL[l];
      }

      // 9. Encoder dW: dW_enc(H, obsDim) = gCur^T @ tObs[mbElemOff * obsDim]
      this._dispatchGemm(useBucket(7), gCur, b.tObs, b.grads, H, obsDim, mbSize, 1, 0, 0, mbElemOff * obsDim, this.mats[0].offset);

      // 10. Muon optimizer step (fused 1-workgroup clip+Nesterov + parallel single-workgroup NS5+update)
      const pMuon = useBucket(8);
      const nP = this.nParams;
      if (nP <= 65536) {
        const mGlobalOff = this._pushParams([nP, 0, 0, 0, 0, 0, 0, 0], [[4, c.maxGradNorm], [5, c.momentum]]);
        pMuon.setPipeline(this.pipelines.muon_clip_nesterov_fused.pipe);
        pMuon.setBindGroup(0, bgMuonClipFused);
        pMuon.setBindGroup(1, this._curParamBG, [mGlobalOff]);
        pMuon.dispatchWorkgroups(1);
      } else {
        const sumBlks = Math.min(256, ceilDiv(nP, 256));
        const mGlobalOff = this._pushParams([nP, 0, sumBlks, 0, 0, 0, 0, 0], [[4, c.maxGradNorm], [5, c.momentum]]);
        pMuon.setPipeline(this.pipelines.muon_sum_sq_partials.pipe);
        pMuon.setBindGroup(0, bgMuonPart);
        pMuon.setBindGroup(1, this._curParamBG, [mGlobalOff]);
        pMuon.dispatchWorkgroups(sumBlks);

        pMuon.setPipeline(this.pipelines.muon_sum_sq_reduce.pipe);
        pMuon.setBindGroup(0, bgMuonRedG);
        pMuon.setBindGroup(1, this._curParamBG, [mGlobalOff]);
        pMuon.dispatchWorkgroups(1);

        pMuon.setPipeline(this.pipelines.muon_clip_nesterov.pipe);
        pMuon.setBindGroup(0, bgMuonClip);
        pMuon.setBindGroup(1, this._curParamBG, [mGlobalOff]);
        pMuon.dispatchWorkgroups(ceilDiv(nP, 256));
      }

      // Fused parallel 5-step Newton-Schulz + weight update for all M <= 32 matrices (1 dispatch!)
      if (this.fusedMats.length > 0) {
        const nsOff = this._pushParams([this.fusedMats.length, 0, 0, 0, 0, 0, 0, 0], [[4, lr]]);
        pMuon.setPipeline(this.pipelines.muon_ns5_batch_fused.pipe);
        pMuon.setBindGroup(0, bgMuonNs5Fused);
        pMuon.setBindGroup(1, this._curParamBG, [nsOff]);
        pMuon.dispatchWorkgroups(this.fusedMats.length);
      }
      if (this.fusedMats64.length > 0) {
        const ns64Off = this._pushParams([this.fusedMats64.length, 0, 0, 0, 0, 0, 0, 0], [[4, lr]]);
        pMuon.setPipeline(this.pipelines.muon_ns5_m64_fused.pipe);
        pMuon.setBindGroup(0, bgMuonNs5M64Fused);
        pMuon.setBindGroup(1, this._curParamBG, [ns64Off]);
        pMuon.dispatchWorkgroups(this.fusedMats64.length);
      }

      // Fallback multi-dispatch NS5 + weight update for any M > 32 matrices
      for (const md of this.fallbackMats) {
        const R = md.R, C = md.C, ne = R * C;
        const M = Math.min(R, C), K = Math.max(R, C), mm = M * M;
        const tall = R > C;
        const nblk = Math.min(256, ceilDiv(ne, 256));
        const mMatOff = this._pushParams([ne, md.offset, nblk, M, 0, 0, 0, 0]);

        pMuon.setPipeline(this.pipelines.muon_sum_sq_partials.pipe);
        pMuon.setBindGroup(0, bgMuonPart);
        pMuon.setBindGroup(1, this._curParamBG, [mMatOff]);
        pMuon.dispatchWorkgroups(nblk);

        pMuon.setPipeline(this.pipelines.muon_sum_sq_reduce.pipe);
        pMuon.setBindGroup(0, bgMuonRedN);
        pMuon.setBindGroup(1, this._curParamBG, [mMatOff]);
        pMuon.dispatchWorkgroups(1);

        pMuon.setPipeline(this.pipelines.muon_l2_normalize.pipe);
        pMuon.setBindGroup(0, bgMuonNorm);
        pMuon.setBindGroup(1, this._curParamBG, [mMatOff]);
        pMuon.dispatchWorkgroups(ceilDiv(ne, 256));

        const scale = Math.sqrt(Math.max(1.0, R / C));
        for (let s = 0; s < 5; s++) {
          const even = (s % 2 === 0);
          const srcBuf = even ? b.muonX : b.grads;
          const srcOff = even ? 0 : md.offset;
          const dstBuf = even ? b.grads : b.muonX;
          const dstOff = even ? md.offset : 0;
          const sc = (s === 4) ? scale : 1.0;

          this._dispatchGemm(pMuon, srcBuf, srcBuf, b.muonGram, M, M, K,
            tall ? 1 : 0, tall ? 0 : 1, srcOff, srcOff, 0, 1.0, 0.0);
          this._dispatchGemm(pMuon, b.muonGram, b.muonGram, b.muonGramBuf, M, M, M,
            0, 0, 0, 0, 0, NS_COEFFS[s][2], 0.0);
          const polyOff = this._pushParams([mm, 0, 0, M, 0, 0, 0, 0], [[4, NS_COEFFS[s][0]], [5, NS_COEFFS[s][1]]]);
          pMuon.setPipeline(this.pipelines.muon_gram_poly.pipe);
          pMuon.setBindGroup(0, bgMuonPoly);
          pMuon.setBindGroup(1, this._curParamBG, [polyOff]);
          pMuon.dispatchWorkgroups(ceilDiv(mm, 256));
          if (tall) {
            this._dispatchGemm(pMuon, srcBuf, b.muonGramBuf, dstBuf, R, C, M, 0, 0, srcOff, 0, dstOff, sc, 0.0);
          } else {
            this._dispatchGemm(pMuon, b.muonGramBuf, srcBuf, dstBuf, R, C, M, 0, 0, 0, srcOff, dstOff, sc, 0.0);
          }
        }

        const updOff = this._pushParams([ne, md.offset, 0, 0, 0, 0, 0, 0], [[4, lr]]);
        pMuon.setPipeline(this.pipelines.muon_weight_update.pipe);
        pMuon.setBindGroup(0, bgMuonUpd);
        pMuon.setBindGroup(1, this._curParamBG, [updOff]);
        pMuon.dispatchWorkgroups(ceilDiv(ne, 256));
      }
    }

    if (tPass) tPass.end();
    const trainLastTsIdx = tsCursor - 1;

    // Copy tiny readback slice into slot's staging buffers
    const rbBuf = b.readback[slot];
    const wRbBuf = b.weightReadback[slot];
    const clipRbBuf = recordClip ? b.viewClipReadback[slot] : null;
    const clipBytes = recordClip ? (clipFrames * this.readbackViewBytes) : 0;
    enc.copyBufferToBuffer(b.statsOut, 0, rbBuf, 0, 16);
    enc.copyBufferToBuffer(b.lossesAcc, 0, rbBuf, 16, 36);
    enc.copyBufferToBuffer(b.statsOut, 16, rbBuf, 52, 4);
    enc.copyBufferToBuffer(b.envStates, 0, rbBuf, 64, this.readbackViewBytes);
    if (readWeights) {
      enc.copyBufferToBuffer(b.weights, 0, wRbBuf, 0, this.nParams * 4);
    }
    if (recordClip && clipBytes > 0) {
      enc.copyBufferToBuffer(b.viewClip, 0, clipRbBuf, 0, clipBytes);
    }

    const hasTsMap = !!tsQuery && tsCursor > 0;
    const tsReadBuf = hasTsMap ? b.tsRead[slot] : null;
    if (hasTsMap) {
      enc.resolveQuerySet(tsQuery, 0, tsCursor, b.tsResolve[slot], 0);
      enc.copyBufferToBuffer(b.tsResolve[slot], 0, tsReadBuf, 0, tsCursor * 8);
    }

    // Upload ALL uniform slots into this slot's buffer right before submit!
    this.device.queue.writeBuffer(this.paramsBufs[slot], 0, this.paramsCPU, 0, this.uniformSlot * this.paramAlign);
    this.device.queue.submit([enc.finish()]);

    // Kick off async mappings immediately so GPU -> CPU readback completes as soon as this submit finishes
    const mapOps = [rbBuf.mapAsync(GPUMapMode.READ)];
    if (hasTsMap) mapOps.push(tsReadBuf.mapAsync(GPUMapMode.READ));
    if (readWeights) mapOps.push(wRbBuf.mapAsync(GPUMapMode.READ));
    if (recordClip && clipBytes > 0) mapOps.push(clipRbBuf.mapAsync(GPUMapMode.READ));
    const mapPromise = Promise.all(mapOps);

    this.epoch += 1;
    this.totalSteps += BT;

    return {
      slot,
      epoch: this.epoch,
      totalSteps: this.totalSteps,
      stepsThisEpoch: BT,
      numViewEnvs: Math.min(B, MAX_VIEW_ENVS),
      lr,
      tWall0,
      rbBuf,
      wRbBuf,
      clipRbBuf,
      clipFrames,
      clipBytes,
      recordClip: recordClip && clipBytes > 0,
      tsReadBuf,
      hasTsMap,
      readWeights,
      detailedProfile,
      passRanges,
      tsCursor,
      trainFirstTsIdx,
      trainLastTsIdx,
      mapPromise,
    };
  }

  async finishEpoch(job, prevFinishTime = null) {
    await job.mapPromise;
    const now = performance.now();
    const totalMs = prevFinishTime !== null ? Math.max(0.01, now - prevFinishTime) : Math.max(0.01, now - job.tWall0);

    const mapped = job.rbBuf.getMappedRange();
    const f32 = new Float32Array(mapped);
    const u32 = new Uint32Array(mapped);
    this.lastReadback.stats.set(f32.subarray(0, 4));
    this.lastReadback.losses.set(f32.subarray(4, 13));
    const meanStepReward = Number.isFinite(f32[13]) ? f32[13] : 0;
    const viewWords = this.readbackViewBytes >>> 2;
    this.lastReadback.viewEnvs.set(u32.subarray(16, 16 + viewWords));
    job.rbBuf.unmap();

    let weightsOut = null;
    if (job.readWeights) {
      const wm = new Float32Array(job.wRbBuf.getMappedRange());
      this.lastReadback.weights.set(wm);
      job.wRbBuf.unmap();
      weightsOut = this.lastReadback.weights;
    }

    let viewClipOut = null;
    if (job.recordClip && job.clipRbBuf) {
      const cm = new Uint32Array(job.clipRbBuf.getMappedRange(0, job.clipBytes));
      const cmLen = cm.length;
      this.lastReadback.viewClip.set(cm);
      job.clipRbBuf.unmap();
      viewClipOut = this.lastReadback.viewClip.subarray(0, cmLen);
    }

    const profile = this.lastReadback.profile;
    profile.fill(0);
    let rolloutMs = 0, trainMs = 0, gpuGapMs = 0;

    if (job.hasTsMap) {
      const ts = new BigUint64Array(job.tsReadBuf.getMappedRange(), 0, job.tsCursor);
      const deltaMs = (s, e) => (ts[e] >= ts[s] ? Number(ts[e] - ts[s]) * 1e-6 : 0);

      if (job.detailedProfile) {
        let sumTrainBuckets = 0;
        for (const r of job.passRanges) {
          const dt = deltaMs(r.s, r.e);
          profile[r.bucket] += dt;
          if (r.bucket === 0) rolloutMs += dt;
          else sumTrainBuckets += dt;
        }
        const trainSpanMs = (job.trainLastTsIdx > job.trainFirstTsIdx)
          ? Math.max(sumTrainBuckets, deltaMs(job.trainFirstTsIdx, job.trainLastTsIdx))
          : sumTrainBuckets;
        trainMs = trainSpanMs;
        gpuGapMs = Math.max(0, trainSpanMs - sumTrainBuckets);
        profile[9] = Math.max(0, totalMs - (rolloutMs + sumTrainBuckets));
      } else {
        if (job.passRanges.length >= 1) rolloutMs = deltaMs(job.passRanges[0].s, job.passRanges[0].e);
        if (job.passRanges.length >= 2) trainMs = deltaMs(job.passRanges[1].s, job.passRanges[1].e);
        profile[0] = rolloutMs;
        profile[9] = Math.max(0, totalMs - (rolloutMs + trainMs));
      }
      job.tsReadBuf.unmap();
    } else {
      rolloutMs = totalMs * 0.4;
      trainMs = totalMs * 0.6;
      profile[0] = rolloutMs;
      profile[9] = Math.max(0, totalMs - rolloutMs);
    }

    const sumTrain = job.detailedProfile
      ? (profile[1] + profile[2] + profile[3] + profile[4] + profile[5] + profile[6] + profile[7] + profile[8])
      : trainMs;
    const profileObj = {
      detailed: job.detailedProfile,
      passCount: job.passRanges.length,
      gpuGapMs,
      gpuSumMs: rolloutMs + sumTrain,
      gpuTrainSpanMs: trainMs,
    };
    for (let i = 0; i < PROFILE_KEYS.length; i++) {
      profileObj[PROFILE_KEYS[i]] = profile[i];
    }

    this.lastReadback.rolloutMs = rolloutMs;
    this.lastReadback.trainMs = trainMs;
    this.lastReadback.totalMs = totalMs;

    return {
      epoch: job.epoch,
      totalSteps: job.totalSteps,
      stepsThisEpoch: job.stepsThisEpoch,
      rolloutMs,
      trainMs,
      totalMs,
      profile,
      profileObj,
      profileDetailed: job.detailedProfile,
      profilePassCount: job.passRanges.length,
      profileGpuGapMs: gpuGapMs,
      stats: this.lastReadback.stats,
      meanStepReward,
      losses: this.lastReadback.losses,
      viewEnvs: this.lastReadback.viewEnvs,
      numViewEnvs: job.numViewEnvs,
      viewClip: viewClipOut,
      clipFrames: job.recordClip ? job.clipFrames : 0,
      weights: weightsOut,
      lr: job.lr,
    };
  }

  async stepEpoch(opts = {}) {
    const job = this.enqueueEpoch(opts);
    return await this.finishEpoch(job);
  }

  destroyLiveView() {
    const lv = this.liveView;
    if (!lv) return;
    this.liveView = null;
    for (const k of ['states', 'obs', 'act', 'rew', 'term', 'drawCounts', 'drawCmds', 'params', 'staging']) {
      try { lv[k]?.destroy(); } catch (_) {}
    }
  }

  async initLiveView(envKind, customGpuKey, spec, seed = 1337) {
    this.destroyLiveView();
    if (!this.ready || !spec) return null;
    const N = 16; // 4 columns x 4 rows
    const obsDim = Math.max(1, spec.obsDim | 0);
    const numAtns = spec.isContinuous ? Math.max(1, spec.logitsDim | 0) : 1;
    const pipes = this._ensureEnvPipelines(envKind, customGpuKey);
    const hasDraw = !!pipes.drawPipe;
    const MAX_DRAW_CMDS = 256;
    const statesBytes = N * ENV_STATE_BYTES;
    const obsBytes = N * obsDim * 4;
    const termBytes = N * 4;
    const drawCountsBytes = hasDraw ? (N * 4) : 0;
    const drawCmdsBytes = hasDraw ? (N * MAX_DRAW_CMDS * 8 * 4) : 0;
    const drawCountsOff = statesBytes + obsBytes + termBytes;
    const drawCmdsOff = drawCountsOff + drawCountsBytes;
    const totalStage = drawCmdsOff + drawCmdsBytes;

    const states = this._mkBuf(statesBytes, 0, 'lv_states');
    const obs = this._mkBuf(obsBytes, 0, 'lv_obs');
    const act = this._mkBuf(N * numAtns * 4, 0, 'lv_act');
    const rew = this._mkBuf(N * 4, 0, 'lv_rew');
    const term = this._mkBuf(termBytes, 0, 'lv_term');
    const drawCounts = hasDraw ? this._mkBuf(drawCountsBytes, 0, 'lv_draw_counts') : null;
    const drawCmds = hasDraw ? this._mkBuf(drawCmdsBytes, 0, 'lv_draw_cmds') : null;
    const params = this.device.createBuffer({
      label: 'lv_params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(params, 0, new Uint32Array([N, Math.max(0, envKind | 0), (seed >>> 0) ^ 0x517cc1b7, 0]));
    const staging = this.device.createBuffer({
      label: 'lv_staging',
      size: totalStage,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const paramBG = this.device.createBindGroup({
      layout: this.paramBGL,
      entries: [{ binding: 0, resource: { buffer: params, offset: 0, size: 16 } }],
    });
    const resetBG = this.device.createBindGroup({
      layout: this.envResetBGL,
      entries: [
        { binding: 0, resource: { buffer: states } },
        { binding: 2, resource: { buffer: obs } },
        { binding: 3, resource: { buffer: rew } },
        { binding: 4, resource: { buffer: term } },
      ],
    });
    const stepBG = this.device.createBindGroup({
      layout: this.envStepBGL,
      entries: [
        { binding: 0, resource: { buffer: states } },
        { binding: 1, resource: { buffer: act } },
        { binding: 2, resource: { buffer: obs } },
        { binding: 3, resource: { buffer: rew } },
        { binding: 4, resource: { buffer: term } },
      ],
    });
    const drawBG = hasDraw ? this.device.createBindGroup({
      layout: this.envDrawBGL,
      entries: [
        { binding: 0, resource: { buffer: states } },
        { binding: 8, resource: { buffer: drawCounts } },
        { binding: 9, resource: { buffer: drawCmds } },
      ],
    }) : null;

    const lv = {
      N, obsDim, numAtns, isContinuous: !!spec.isContinuous, hasDraw,
      statesBytes, obsBytes, termBytes, drawCountsBytes, drawCmdsBytes, drawCountsOff, drawCmdsOff,
      states, obs, act, rew, term, drawCounts, drawCmds, params, staging,
      pipes, paramBG, resetBG, stepBG, drawBG,
      busy: false,
      stepCount: 0,
      lastStatesU32: new Uint32Array(N * 64),
      lastObsF32: new Float32Array(N * obsDim),
      lastTermF32: new Float32Array(N),
      lastDrawCountsU32: hasDraw ? new Uint32Array(N) : null,
      lastDrawCmdsF32: hasDraw ? new Float32Array(N * MAX_DRAW_CMDS * 8) : null,
    };
    this.liveView = lv;

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipes.resetPipe);
    pass.setBindGroup(0, resetBG);
    pass.setBindGroup(1, paramBG, [0]);
    pass.dispatchWorkgroups(1);
    if (hasDraw) {
      pass.setPipeline(pipes.drawPipe);
      pass.setBindGroup(0, drawBG);
      pass.setBindGroup(1, paramBG, [0]);
      pass.dispatchWorkgroups(1);
    }
    pass.end();
    enc.copyBufferToBuffer(states, 0, staging, 0, statesBytes);
    enc.copyBufferToBuffer(obs, 0, staging, statesBytes, obsBytes);
    enc.copyBufferToBuffer(term, 0, staging, statesBytes + obsBytes, termBytes);
    if (hasDraw) {
      enc.copyBufferToBuffer(drawCounts, 0, staging, drawCountsOff, drawCountsBytes);
      enc.copyBufferToBuffer(drawCmds, 0, staging, drawCmdsOff, drawCmdsBytes);
    }
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    if (this.liveView !== lv) { try { staging.unmap(); } catch (_) {} return null; }
    const mapped = staging.getMappedRange();
    lv.lastStatesU32.set(new Uint32Array(mapped, 0, N * 64));
    lv.lastObsF32.set(new Float32Array(mapped, statesBytes, N * obsDim));
    lv.lastTermF32.set(new Float32Array(mapped, statesBytes + obsBytes, N));
    if (hasDraw) {
      lv.lastDrawCountsU32.set(new Uint32Array(mapped, drawCountsOff, N));
      lv.lastDrawCmdsF32.set(new Float32Array(mapped, drawCmdsOff, N * MAX_DRAW_CMDS * 8));
    }
    staging.unmap();
    return {
      statesU32: lv.lastStatesU32, obsF32: lv.lastObsF32, termF32: lv.lastTermF32,
      drawCountsU32: lv.lastDrawCountsU32, drawCmdsF32: lv.lastDrawCmdsF32,
    };
  }

  async stepLiveView(actionsF32) {
    const lv = this.liveView;
    if (!lv || lv.busy || !this.ready) return null;
    lv.busy = true;
    try {
      this.device.queue.writeBuffer(lv.act, 0, actionsF32);
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(lv.pipes.stepPipe);
      pass.setBindGroup(0, lv.stepBG);
      pass.setBindGroup(1, lv.paramBG, [0]);
      pass.dispatchWorkgroups(1);
      if (lv.hasDraw) {
        pass.setPipeline(lv.pipes.drawPipe);
        pass.setBindGroup(0, lv.drawBG);
        pass.setBindGroup(1, lv.paramBG, [0]);
        pass.dispatchWorkgroups(1);
      }
      pass.end();
      enc.copyBufferToBuffer(lv.states, 0, lv.staging, 0, lv.statesBytes);
      enc.copyBufferToBuffer(lv.obs, 0, lv.staging, lv.statesBytes, lv.obsBytes);
      enc.copyBufferToBuffer(lv.term, 0, lv.staging, lv.statesBytes + lv.obsBytes, lv.termBytes);
      if (lv.hasDraw) {
        enc.copyBufferToBuffer(lv.drawCounts, 0, lv.staging, lv.drawCountsOff, lv.drawCountsBytes);
        enc.copyBufferToBuffer(lv.drawCmds, 0, lv.staging, lv.drawCmdsOff, lv.drawCmdsBytes);
      }
      this.device.queue.submit([enc.finish()]);
      await lv.staging.mapAsync(GPUMapMode.READ);
      if (this.liveView !== lv) { try { lv.staging.unmap(); } catch (_) {} return null; }
      const mapped = lv.staging.getMappedRange();
      lv.lastStatesU32.set(new Uint32Array(mapped, 0, lv.N * 64));
      lv.lastObsF32.set(new Float32Array(mapped, lv.statesBytes, lv.N * lv.obsDim));
      lv.lastTermF32.set(new Float32Array(mapped, lv.statesBytes + lv.obsBytes, lv.N));
      if (lv.hasDraw) {
        lv.lastDrawCountsU32.set(new Uint32Array(mapped, lv.drawCountsOff, lv.N));
        lv.lastDrawCmdsF32.set(new Float32Array(mapped, lv.drawCmdsOff, lv.N * 256 * 8));
      }
      lv.staging.unmap();
      lv.stepCount++;
      return {
        statesU32: lv.lastStatesU32, obsF32: lv.lastObsF32, termF32: lv.lastTermF32,
        drawCountsU32: lv.lastDrawCountsU32, drawCmdsF32: lv.lastDrawCmdsF32,
      };
    } finally {
      lv.busy = false;
    }
  }

  async readViewEnvs() {
    if (!this.ready || !this.bufs?.envStates || !this.dims) return null;
    const numView = Math.min(this.dims.B, MAX_VIEW_ENVS);
    const bytes = numView * ENV_STATE_BYTES;
    const staging = this.device.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.bufs.envStates, 0, staging, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return { viewEnvs: out, numViewEnvs: numView };
  }

  async readWeights() {
    const staging = this.device.createBuffer({
      size: this.nParams * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.bufs.weights, 0, staging, 0, this.nParams * 4);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return out;
  }

  // Exact WebGPU vs C++ CPU Parity Test (runs 1 full rollout + 1 full train epoch on both!)
  async runParityTest(wasm, envKind = 2) {
    const savedCfg = this.cfg ? { ...this.cfg } : null;
    const parityCfg = (envKind === 13) ? {
      envKind: 13,
      totalAgents: 32, horizon: 16, hiddenSize: 32, numLayers: 2, minibatchSize: 256,
      replayRatio: 2.0, learningRate: 0.00867, minLrRatio: 0.0, annealLr: true,
      gamma: 0.99, gaeLambda: 0.9898, clipCoef: 0.324, vfCoef: 0.354, vfClipCoef: 4.15,
      maxGradNorm: 1.5, entCoef: 0.000127, momentum: 0.884, vtrace: false,
      vtraceRhoClip: 1.0, vtraceCClip: 1.0, resetEveryHorizon: false, totalTimesteps: 100000, seed: 73,
    } : (envKind === 11) ? {
      envKind: 11,
      totalAgents: 32, horizon: 16, hiddenSize: 32, numLayers: 2, minibatchSize: 256,
      replayRatio: 2.0, learningRate: 0.003, minLrRatio: 0.0, annealLr: true,
      gamma: 0.9928, gaeLambda: 0.703, clipCoef: 0.2, vfCoef: 2.0, vfClipCoef: 1.0,
      maxGradNorm: 1.0, entCoef: 0.018, momentum: 0.95, vtrace: false,
      vtraceRhoClip: 1.0, vtraceCClip: 1.0, resetEveryHorizon: false, totalTimesteps: 100000, seed: 73,
    } : (envKind === 8) ? {
      envKind: 8,
      totalAgents: 32, horizon: 16, hiddenSize: 32, numLayers: 2, minibatchSize: 256,
      replayRatio: 1.0, learningRate: 0.001, minLrRatio: 0.0, annealLr: true,
      gamma: 0.99, gaeLambda: 0.95, clipCoef: 0.2, vfCoef: 0.5, vfClipCoef: 0.2,
      maxGradNorm: 0.5, entCoef: 0.01, momentum: 0.9, vtrace: false,
      vtraceRhoClip: 1.0, vtraceCClip: 1.0, resetEveryHorizon: false, totalTimesteps: 100000, seed: 73,
    } : (envKind === 9) ? {
      envKind: 9,
      totalAgents: 32, horizon: 16, hiddenSize: 32, numLayers: 2, minibatchSize: 256,
      replayRatio: 1.0, learningRate: 0.003, minLrRatio: 0.0, annealLr: true,
      gamma: 0.99, gaeLambda: 0.95, clipCoef: 0.2, vfCoef: 0.5, vfClipCoef: 0.2,
      maxGradNorm: 0.5, entCoef: 0.01, momentum: 0.9, vtrace: false,
      vtraceRhoClip: 1.0, vtraceCClip: 1.0, resetEveryHorizon: false, totalTimesteps: 100000, seed: 73,
    } : (envKind === 5) ? {
      envKind: 5,
      totalAgents: 32,
      horizon: 16,
      hiddenSize: 32,
      numLayers: 1,
      minibatchSize: 256,
      replayRatio: 2.0,
      learningRate: 0.003,
      minLrRatio: 0.0,
      annealLr: true,
      gamma: 0.99,
      gaeLambda: 0.95,
      clipCoef: 0.2,
      vfCoef: 1.0,
      vfClipCoef: 0.2,
      maxGradNorm: 0.5,
      entCoef: 0.01,
      momentum: 0.9,
      vtrace: false,
      vtraceRhoClip: 1.0,
      vtraceCClip: 1.0,
      resetEveryHorizon: false,
      totalTimesteps: 100000,
      seed: 73,
    } : (envKind === 4) ? {
      envKind: 4,
      totalAgents: 32,
      horizon: 16,
      hiddenSize: 32,
      numLayers: 2,
      minibatchSize: 256,
      replayRatio: 1.0,
      learningRate: 0.005,
      minLrRatio: 0.0,
      annealLr: true,
      gamma: 0.99,
      gaeLambda: 0.95,
      clipCoef: 0.2,
      vfCoef: 0.5,
      vfClipCoef: 1.0,
      maxGradNorm: 0.5,
      entCoef: 0.001,
      momentum: 0.9,
      vtrace: false,
      vtraceRhoClip: 1.0,
      vtraceCClip: 1.0,
      resetEveryHorizon: false,
      totalTimesteps: 100000,
      seed: 73,
    } : (envKind === 3) ? {
      envKind: 3,
      totalAgents: 32,
      horizon: 16,
      hiddenSize: 32,
      numLayers: 2,
      minibatchSize: 256,
      replayRatio: 2.0,
      learningRate: 0.01,
      minLrRatio: 0.0,
      annealLr: true,
      gamma: 0.995,
      gaeLambda: 0.92,
      clipCoef: 0.2,
      vfCoef: 1.5,
      vfClipCoef: 0.2,
      maxGradNorm: 0.5,
      entCoef: 0.003,
      momentum: 0.9,
      vtrace: false,
      vtraceRhoClip: 1.0,
      vtraceCClip: 1.0,
      resetEveryHorizon: false,
      totalTimesteps: 100000,
      seed: 73,
    } : {
      envKind: 2, // CartPole (exact deterministic RNG match!)
      totalAgents: 32,
      horizon: 16,
      hiddenSize: 32,
      numLayers: 2,
      minibatchSize: 256,
      replayRatio: 1.0,
      learningRate: 0.05,
      minLrRatio: 0.0,
      annealLr: true,
      gamma: 0.99,
      gaeLambda: 0.95,
      clipCoef: 0.143548,
      vfCoef: 1.77975,
      vfClipCoef: 3.90833,
      maxGradNorm: 0.329667,
      entCoef: 0.01,
      momentum: 0.942691,
      vtrace: false,
      vtraceRhoClip: 1.0,
      vtraceCClip: 1.0,
      resetEveryHorizon: false,
      totalTimesteps: 100000,
      seed: 73,
    };

    // Init WASM CPU parity trainer and extract exact initial weights
    const nParams = wasm._pw_parity_init(
      parityCfg.envKind, parityCfg.totalAgents, parityCfg.horizon,
      parityCfg.hiddenSize, parityCfg.numLayers, parityCfg.minibatchSize, parityCfg.seed
    );
    const wPtr = wasm._pw_parity_weights_ptr();
    const initW = new Float32Array(wasm.HEAPF32.buffer, wPtr, nParams).slice();

    // Force exact f32 GEMMs during GPU-vs-CPU parity verification
    const prevAllowF16 = this.allowF16Gemm;
    this.allowF16Gemm = false;
    this.configure(parityCfg, initW);

    // Step 1 epoch on BOTH
    const gpuRes = await this.stepEpoch();
    const gpuW = await this.readWeights();

    wasm._pw_parity_step();
    const cpuW = new Float32Array(wasm.HEAPF32.buffer, wasm._pw_parity_weights_ptr(), nParams);
    const cpuLosses = new Float32Array(wasm.HEAPF32.buffer, wasm._pw_parity_losses_ptr(), 8);

    const cnt = Math.max(1, gpuRes.losses[8]);
    let maxWeightDiff = 0;
    for (let i = 0; i < nParams; i++) {
      maxWeightDiff = Math.max(maxWeightDiff, Math.abs(gpuW[i] - cpuW[i]));
    }
    let maxLossDiff = 0;
    for (let i = 0; i < 8; i++) {
      maxLossDiff = Math.max(maxLossDiff, Math.abs(gpuRes.losses[i] / cnt - cpuLosses[i]));
    }

    // Restore previous config and f16 setting
    this.allowF16Gemm = prevAllowF16;
    if (savedCfg) this.configure(savedCfg);

    const pass = Number.isFinite(maxWeightDiff) && Number.isFinite(maxLossDiff)
      && maxWeightDiff < 1e-3 && maxLossDiff < 1e-3;
    return {
      pass,
      maxWeightDiff,
      maxLossDiff,
      gpuTotalLoss: gpuRes.losses[3] / cnt,
      cpuTotalLoss: cpuLosses[3],
      nParams,
    };
  }
}
