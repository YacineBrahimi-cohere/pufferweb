// PufferWeb Env Studio: IndexedDB persistence, Unified Env Registry,
// Sandboxed Worker supervisor, and Cancellable Hyperparameter Sweep runner.

import {
  PUFFERWEB_ENV_ABI_V1,
  compileWat,
  STARTER_TARGET_CHASE_WAT,
  STARTER_TARGET_CHASE_CONFIG,
  STARTER_LANE_DODGER_WAT,
  STARTER_LANE_DODGER_CONFIG,
} from './wat_compiler.js';
import {
  compilePufferGame,
  STARTER_GPU_GAMES,
} from './game_compiler.js';

export const STUDIO_DB_NAME = 'pufferweb-studio-v1';
export const STUDIO_STORE_NAME = 'projects';

export function bytesToBase64(bytes) {
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

export function base64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function parseProjectConfig(configJson, fallbackName = 'Custom Env', { isGpu = false } = {}) {
  let raw = {};
  if (typeof configJson === 'string' && configJson.trim()) {
    raw = JSON.parse(configJson);
  } else if (configJson && typeof configJson === 'object') {
    raw = configJson;
  }
  const clamp = (v, lo, hi, def) => {
    const n = Number(v);
    if (!Number.isFinite(n)) return def;
    return Math.max(lo, Math.min(hi, n));
  };
  const maxAgents = isGpu ? 8192 : 512;
  const defAgents = isGpu ? 2048 : 128;
  const defHidden = isGpu ? 64 : 32;
  const maxHidden = isGpu ? 256 : 128;
  const totalAgents = Math.round(clamp(raw.totalAgents, 16, maxAgents, defAgents));
  const horizon = Math.round(clamp(raw.horizon, 8, 128, 32));
  const hiddenSize = Math.round(clamp(raw.hiddenSize, 16, maxHidden, defHidden));
  const numLayers = Math.round(clamp(raw.numLayers, 1, 4, 2));
  const batchSize = totalAgents * horizon;
  const defMb = isGpu ? Math.min(16384, batchSize) : Math.min(2048, batchSize);
  const minibatchSize = Math.max(horizon, Math.min(batchSize, Math.round(clamp(raw.minibatchSize, horizon, batchSize, defMb))));
  const out = {
    name: typeof raw.name === 'string' && raw.name.trim() ? raw.name.trim() : fallbackName,
    totalAgents,
    horizon,
    hiddenSize,
    numLayers,
    minibatchSize,
    replayRatio: clamp(raw.replayRatio, 0.25, 8.0, 2.0),
    learningRate: clamp(raw.learningRate, 1e-5, 0.5, isGpu ? 0.02 : 0.03),
    gamma: clamp(raw.gamma, 0.5, 0.9999, isGpu ? 0.99 : 0.98),
    gaeLambda: clamp(raw.gaeLambda, 0.0, 1.0, 0.95),
    entCoef: clamp(raw.entCoef, 0.0, 0.5, 0.01),
    vfCoef: clamp(raw.vfCoef, 0.01, 10.0, isGpu ? 1.5 : 1.0),
    vfClipCoef: clamp(raw.vfClipCoef, 0.01, 10.0, 0.2),
    clipCoef: clamp(raw.clipCoef, 0.01, 1.0, 0.2),
    maxGradNorm: clamp(raw.maxGradNorm, 0.05, 10.0, 0.5),
    momentum: clamp(raw.momentum, 0.0, 0.999, 0.9),
    vtrace: raw.vtrace !== undefined ? !!raw.vtrace : true,
    resetEveryHorizon: !!raw.resetEveryHorizon,
    totalTimesteps: Math.round(clamp(raw.totalTimesteps, 4096, 1e9, isGpu ? 20000000 : 2000000)),
    seed: Math.round(clamp(raw.seed, 1, 0x7fffffff, 42)),
  };
  if (Number.isFinite(Number(raw.obsDim))) out.obsDim = Math.round(clamp(raw.obsDim, 1, 512, 4));
  if (Number.isFinite(Number(raw.actDim))) out.actDim = Math.round(clamp(raw.actDim, 1, 64, 2));
  if (raw.isContinuous !== undefined) out.isContinuous = !!raw.isContinuous;
  return out;
}

export function normalizeProjectRecord(rec) {
  if (!rec) return null;
  const mode = rec.mode || (rec.isImportedWasm ? 'wasm' : 'wat');
  const source = String(rec.source ?? rec.watSource ?? '');
  return {
    id: String(rec.id),
    name: String(rec.name || rec.id),
    mode,
    source,
    watSource: source,
    configJson: String(rec.configJson ?? '{}'),
    baseEnvKind: Number.isInteger(rec.baseEnvKind) ? rec.baseEnvKind : -1,
    stockHash: String(rec.stockHash || ""),
    wasmBase64: rec.wasmBase64 || null,
    isImportedWasm: !!(rec.isImportedWasm || mode === 'wasm'),
    built: !!rec.built,
    updatedAt: Number(rec.updatedAt) || 0,
  };
}

// =========================================================================
// IndexedDB Project Store
// =========================================================================
export class StudioStore {
  constructor() {
    this.dbPromise = null;
  }

  open() {
    if (this.dbPromise) return this.dbPromise;
    this.dbPromise = new Promise((resolve, reject) => {
      if (typeof indexedDB === 'undefined') {
        reject(new Error('IndexedDB unavailable in this browser'));
        return;
      }
      const req = indexedDB.open(STUDIO_DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STUDIO_STORE_NAME)) {
          db.createObjectStore(STUDIO_STORE_NAME, { keyPath: 'id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error('Failed to open IndexedDB'));
    });
    return this.dbPromise;
  }

  async _tx(mode, fn) {
    const db = await this.open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STUDIO_STORE_NAME, mode);
      const store = tx.objectStore(STUDIO_STORE_NAME);
      let out;
      try {
        out = fn(store);
      } catch (err) {
        reject(err);
        return;
      }
      let resultValue;
      if (out && typeof out === 'object' && 'onsuccess' in out) {
        out.onsuccess = () => { resultValue = out.result; };
        out.onerror = () => reject(out.error);
      }
      tx.oncomplete = () => resolve(resultValue);
      tx.onerror = () => reject(tx.error || new Error('IndexedDB transaction error'));
      tx.onabort = () => reject(tx.error || new Error('IndexedDB transaction aborted'));
    });
  }

  async listProjects() {
    const all = await this._tx('readonly', (s) => s.getAll());
    return (all || [])
      .map(normalizeProjectRecord)
      .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
  }

  async getProject(id) {
    const rec = await this._tx('readonly', (s) => s.get(id));
    return normalizeProjectRecord(rec);
  }

  async saveProject(project) {
    const mode = project.mode || (project.isImportedWasm ? 'wasm' : 'wat');
    const source = String(project.source ?? project.watSource ?? '');
    const rec = {
      id: String(project.id),
      name: String(project.name || project.id),
      mode,
      source,
      watSource: source,
      configJson: String(project.configJson ?? '{}'),
      baseEnvKind: Number.isInteger(project.baseEnvKind) ? project.baseEnvKind : -1,
      stockHash: String(project.stockHash || ""),
      wasmBase64: project.wasmBase64 || null,
      isImportedWasm: !!(project.isImportedWasm || mode === 'wasm'),
      built: !!project.built,
      updatedAt: project.updatedAt || Date.now(),
    };
    await this._tx('readwrite', (s) => s.put(rec));
    return normalizeProjectRecord(rec);
  }

  async deleteProject(id) {
    await this._tx('readwrite', (s) => s.delete(String(id)));
  }

  async seedStartersIfEmpty() {
    // Do not pre-seed custom starter envs into the dropdown; also prune legacy unmodified seeded starters
    const legacySeedIds = new Set([
      'gpu-target-chase',
      'gpu-rocket-lander',
      'gpu-pendulum-cont',
      'gpu-lava-grid',
      'target-chase',
      'lane-dodger',
    ]);
    const existing = await this.listProjects();
    for (const proj of existing) {
      if (legacySeedIds.has(proj.id) && !proj.built) {
        await this.deleteProject(proj.id);
      }
    }
    return this.listProjects();
  }
}

// =========================================================================
// Terminable Sandboxed Web Worker Supervisor
// =========================================================================
export class SandboxedEnvPool {
  constructor(workerUrl = './env_worker.js', timeoutMs = 1500) {
    this.workerUrl = workerUrl;
    this.timeoutMs = timeoutMs;
    this.worker = null;
    this.reqId = 0;
    this.pending = new Map();
    this.meta = null;
    this.destroyed = false;
  }

  _spawn() {
    if (this.worker) this._terminateWorker('respawning');
    this.destroyed = false;
    this.worker = new Worker(this.workerUrl, { type: 'module' });
    this.worker.onmessage = (ev) => {
      const msg = ev.data || {};
      const entry = this.pending.get(msg.id);
      if (!entry) return;
      this.pending.delete(msg.id);
      clearTimeout(entry.timer);
      if (msg.ok) entry.resolve(msg);
      else entry.reject(new Error(msg.error || 'Worker error'));
    };
    this.worker.onerror = (ev) => {
      const errMsg = ev?.message || 'Worker runtime error';
      this._terminateWorker(errMsg);
    };
  }

  _terminateWorker(reason) {
    if (this.worker) {
      try { this.worker.terminate(); } catch (_) {}
      this.worker = null;
    }
    for (const [, entry] of this.pending) {
      clearTimeout(entry.timer);
      entry.reject(new Error(reason));
    }
    this.pending.clear();
  }

  _call(msg, transfer = [], timeoutMs = this.timeoutMs) {
    if (!this.worker) {
      return Promise.reject(new Error('Env worker is not running'));
    }
    const id = ++this.reqId;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        this._terminateWorker(`Env worker timed out after ${timeoutMs}ms (terminated)`);
        reject(new Error(`Env worker timed out after ${timeoutMs}ms (terminated)`));
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      try {
        this.worker.postMessage({ ...msg, id }, transfer);
      } catch (err) {
        clearTimeout(timer);
        this.pending.delete(id);
        reject(err);
      }
    });
  }

  async load(wasmBytes, { numEnvs = 64, seed = 42, renderCount = 16, timeoutMs = this.timeoutMs } = {}) {
    this._spawn();
    // Copy bytes so caller keeps its Uint8Array intact
    const copy = new Uint8Array(wasmBytes);
    const res = await this._call(
      { cmd: 'load', wasmBytes: copy, numEnvs, seed, renderCount },
      [copy.buffer],
      timeoutMs,
    );
    this.meta = {
      abiVersion: res.abiVersion,
      obsDim: res.obsDim,
      actDim: res.actDim,
      stateBytes: res.stateBytes,
      numEnvs: res.numEnvs,
      maxDrawCmds: res.maxDrawCmds,
      hasRender: res.hasRender,
      memPages: res.memPages,
    };
    return res;
  }

  async reset(seed = 42, renderCount = 16) {
    return this._call({ cmd: 'reset', seed, renderCount });
  }

  async stepBatch(actionsInt32, renderCount = 0) {
    const copy = new Int32Array(actionsInt32);
    return this._call({ cmd: 'stepBatch', actions: copy, renderCount }, [copy.buffer]);
  }

  async render(count = 16) {
    return this._call({ cmd: 'render', count });
  }

  destroy() {
    this.destroyed = true;
    this._terminateWorker('Worker destroyed');
  }
}

// =========================================================================
// Unified Environment Registry (Built-in GPU + Custom Wasm Worker)
// =========================================================================
export const BUILTIN_ENVS = [
  {
    id: 'builtin:9',
    envKind: 9,
    name: 'Dino',
    kind: 'gpu',
    executionLabel: 'WebGPU',
    obsDim: 32,
    actDim: 3,
    defaultConfig: {
      envKind: 9, totalAgents: 2048, horizon: 64, hiddenSize: 64, numLayers: 2,
      minibatchSize: 16384, replayRatio: 1.0, learningRate: 0.003, gamma: 0.99,
      gaeLambda: 0.95, clipCoef: 0.2, vfCoef: 0.5, vfClipCoef: 0.2, maxGradNorm: 0.5,
      entCoef: 0.01, momentum: 0.9, vtrace: false, resetEveryHorizon: false,
      totalTimesteps: 100000000, seed: 73,
    },
  },
  {
    id: 'builtin:0',
    envKind: 0,
    name: 'Breakout',
    kind: 'gpu',
    executionLabel: 'WebGPU',
    obsDim: 118,
    actDim: 3,
    defaultConfig: {
      envKind: 0, totalAgents: 2048, horizon: 32, hiddenSize: 32, numLayers: 4,
      minibatchSize: 32768, replayRatio: 2.0, learningRate: 0.0627130643, gamma: 0.96761483,
      gaeLambda: 0.982877254, clipCoef: 0.81228894, vfCoef: 3.46657705, vfClipCoef: 4.97819614,
      maxGradNorm: 1.10759413, entCoef: 0.00489364704, momentum: 0.869982362,
      vtrace: false, resetEveryHorizon: false, totalTimesteps: 55000000, seed: 73,
    },
  },
  {
    id: 'builtin:1',
    envKind: 1,
    name: 'Pong',
    kind: 'gpu',
    executionLabel: 'WebGPU',
    obsDim: 8,
    actDim: 3,
    defaultConfig: {
      envKind: 1, totalAgents: 1024, horizon: 64, hiddenSize: 64, numLayers: 3,
      minibatchSize: 16384, replayRatio: 4.0, learningRate: 0.1, gamma: 0.98529,
      gaeLambda: 0.995, clipCoef: 0.538, vfCoef: 5.0, vfClipCoef: 4.38,
      maxGradNorm: 0.1, entCoef: 0.0000385, momentum: 0.5,
      vtrace: false, resetEveryHorizon: false, totalTimesteps: 8000000, seed: 73,
    },
  },
  {
    id: 'builtin:2',
    envKind: 2,
    name: 'CartPole',
    kind: 'gpu',
    executionLabel: 'WebGPU',
    obsDim: 4,
    actDim: 2,
    defaultConfig: {
      envKind: 2, totalAgents: 2048, horizon: 32, hiddenSize: 32, numLayers: 2,
      minibatchSize: 16384, replayRatio: 1.0, learningRate: 0.05, gamma: 0.99,
      gaeLambda: 0.95, clipCoef: 0.143548, vfCoef: 1.77975, vfClipCoef: 3.90833,
      maxGradNorm: 0.329667, entCoef: 0.01, momentum: 0.942691,
      vtrace: false, resetEveryHorizon: false, totalTimesteps: 15000000, seed: 73,
    },
  },
  {
    id: 'builtin:3',
    envKind: 3,
    name: 'Flappy',
    kind: 'gpu',
    executionLabel: 'WebGPU',
    obsDim: 6,
    actDim: 2,
    defaultConfig: {
      envKind: 3, totalAgents: 2048, horizon: 64, hiddenSize: 64, numLayers: 2,
      minibatchSize: 16384, replayRatio: 2.0, learningRate: 0.01, gamma: 0.995,
      gaeLambda: 0.92, clipCoef: 0.2, vfCoef: 1.5, vfClipCoef: 0.2, maxGradNorm: 0.5,
      entCoef: 0.003, momentum: 0.9, vtrace: false, resetEveryHorizon: false,
      totalTimesteps: 20000000, seed: 73,
    },
  },
  {
    id: 'builtin:4',
    envKind: 4,
    name: 'Double Pendulum',
    kind: 'gpu',
    executionLabel: 'WebGPU',
    obsDim: 10,
    actDim: 3,
    defaultConfig: {
      envKind: 4, totalAgents: 2048, horizon: 64, hiddenSize: 64, numLayers: 2,
      minibatchSize: 16384, replayRatio: 1.0, learningRate: 0.005, gamma: 0.99,
      gaeLambda: 0.95, clipCoef: 0.2, vfCoef: 0.5, vfClipCoef: 1.0, maxGradNorm: 0.5,
      entCoef: 0.001, momentum: 0.9, vtrace: false, resetEveryHorizon: false,
      totalTimesteps: 50000000, seed: 73,
    },
  },
  {
    id: 'builtin:5',
    envKind: 5,
    name: 'Docking',
    kind: 'gpu',
    executionLabel: 'WebGPU',
    obsDim: 8,
    actDim: 5,
    defaultConfig: {
      envKind: 5, totalAgents: 2048, horizon: 32, hiddenSize: 64, numLayers: 1,
      minibatchSize: 16384, replayRatio: 2.0, learningRate: 0.003, gamma: 0.99,
      gaeLambda: 0.95, clipCoef: 0.2, vfCoef: 1.0, vfClipCoef: 0.2, maxGradNorm: 0.5,
      entCoef: 0.01, momentum: 0.9, vtrace: false, resetEveryHorizon: false,
      totalTimesteps: 100000000, seed: 73,
    },
  },
  {
    id: 'builtin:8',
    envKind: 8,
    name: 'Space Invaders',
    kind: 'gpu',
    executionLabel: 'WebGPU',
    obsDim: 73,
    actDim: 4,
    defaultConfig: {
      envKind: 8, totalAgents: 2048, horizon: 64, hiddenSize: 64, numLayers: 2,
      minibatchSize: 16384, replayRatio: 1.0, learningRate: 0.001, gamma: 0.99,
      gaeLambda: 0.95, clipCoef: 0.2, vfCoef: 0.5, vfClipCoef: 0.2, maxGradNorm: 0.5,
      entCoef: 0.01, momentum: 0.9, vtrace: false, resetEveryHorizon: false,
      totalTimesteps: 50000000, seed: 73,
    },
  },
  {
    id: 'builtin:11',
    envKind: 11,
    name: 'Tetris',
    kind: 'gpu',
    executionLabel: 'WebGPU',
    obsDim: 234,
    actDim: 7,
    defaultConfig: {
      envKind: 11, totalAgents: 1024, horizon: 64, hiddenSize: 64, numLayers: 2,
      minibatchSize: 16384, replayRatio: 2.0, learningRate: 0.003, gamma: 0.9928,
      gaeLambda: 0.703, clipCoef: 0.2, vfCoef: 2.0, vfClipCoef: 1.0, maxGradNorm: 1.0,
      entCoef: 0.018, momentum: 0.95, vtrace: false, resetEveryHorizon: false,
      totalTimesteps: 200000000, seed: 73,
    },
  },
  {
    id: 'builtin:13',
    envKind: 13,
    name: 'Drone',
    kind: 'gpu',
    executionLabel: 'WebGPU (4D Cont)',
    obsDim: 23,
    actDim: 4,
    defaultConfig: {
      envKind: 13, totalAgents: 2048, horizon: 64, hiddenSize: 64, numLayers: 2,
      minibatchSize: 16384, replayRatio: 2.0, learningRate: 0.00867, gamma: 0.99,
      gaeLambda: 0.9898, clipCoef: 0.324, vfCoef: 0.354, vfClipCoef: 4.15, maxGradNorm: 1.5,
      entCoef: 0.000127, momentum: 0.884, vtrace: false, resetEveryHorizon: false,
      totalTimesteps: 89150896, seed: 73,
    },
  },
];

export class EnvRegistry {
  constructor() {
    this.entries = new Map();
    for (const e of BUILTIN_ENVS) {
      this.entries.set(e.id, { ...e, edited: false, customGpuKey: null, defaultConfig: { ...e.defaultConfig } });
    }
  }

  list() {
    return Array.from(this.entries.values());
  }

  get(id) {
    return this.entries.get(id) || null;
  }

  registerCustom({ projectId, name, wasmBytes, config, meta }) {
    const id = `custom:${projectId}`;
    const entry = {
      id,
      projectId,
      envKind: -1,
      name: name || projectId,
      kind: 'wasm-worker',
      executionLabel: 'CPU Wasm',
      obsDim: meta.obsDim,
      actDim: meta.actDim,
      stateBytes: meta.stateBytes,
      hasRender: meta.hasRender,
      memPages: meta.memPages,
      wasmBytes: new Uint8Array(wasmBytes),
      defaultConfig: { ...config },
      updatedAt: Date.now(),
    };
    this.entries.set(id, entry);
    return entry;
  }

  registerCustomGpu({
    projectId,
    name,
    mode = 'gpu-game',
    baseEnvKind = -1,
    customGpuKey,
    spec,
    fullWgsl,
    wgslBody,
    renderViewEnvs = null,
    config,
  }) {
    const id = `custom-gpu:${projectId}`;
    const executionLabel = spec?.isContinuous ? 'WebGPU (Cont)' : 'WebGPU';
    const entry = {
      id,
      projectId,
      envKind: Number.isInteger(baseEnvKind) ? baseEnvKind : -1,
      baseEnvKind: Number.isInteger(baseEnvKind) ? baseEnvKind : -1,
      mode,
      customGpuKey: customGpuKey || projectId,
      name: name || projectId,
      kind: 'gpu-custom',
      executionLabel,
      obsDim: spec.obsDim,
      actDim: spec.logitsDim,
      isContinuous: !!spec.isContinuous,
      spec,
      fullWgsl: fullWgsl || '',
      wgslBody: wgslBody || '',
      renderViewEnvs: renderViewEnvs || null,
      defaultConfig: {
        ...config,
        envKind: Number.isInteger(baseEnvKind) ? baseEnvKind : -1,
        customGpuKey: customGpuKey || projectId,
      },
      updatedAt: Date.now(),
    };
    this.entries.set(id, entry);
    return entry;
  }

  setBuiltinOverride(envKind, { projectId, customGpuKey, spec, fullWgsl, wgslBody, config, rewardOnlyEdit = false }) {
    const id = `builtin:${envKind}`;
    const entry = this.entries.get(id);
    if (!entry) return null;
    entry.edited = true;
    entry.overrideProjectId = projectId || `builtin-edit-${envKind}`;
    entry.customGpuKey = customGpuKey || entry.overrideProjectId;
    entry.baseEnvKind = envKind;
    entry.mode = 'gpu-wgsl';
    entry.spec = spec || entry.spec || null;
    entry.fullWgsl = fullWgsl || '';
    entry.wgslBody = wgslBody || '';
    entry.rewardOnlyEdit = !!rewardOnlyEdit;
    if (config && typeof config === 'object') {
      entry.defaultConfig = { ...entry.defaultConfig, ...config, envKind, customGpuKey: entry.customGpuKey };
    } else {
      entry.defaultConfig = { ...entry.defaultConfig, envKind, customGpuKey: entry.customGpuKey };
    }
    entry.updatedAt = Date.now();
    return entry;
  }

  clearBuiltinOverride(envKind) {
    const id = `builtin:${envKind}`;
    const entry = this.entries.get(id);
    const orig = BUILTIN_ENVS.find((e) => e.envKind === envKind);
    if (!entry || !orig) return null;
    entry.edited = false;
    entry.overrideProjectId = null;
    entry.customGpuKey = null;
    entry.baseEnvKind = envKind;
    entry.mode = null;
    entry.spec = null;
    entry.fullWgsl = '';
    entry.wgslBody = '';
    entry.rewardOnlyEdit = false;
    entry.defaultConfig = { ...orig.defaultConfig };
    entry.updatedAt = Date.now();
    return entry;
  }

  unregisterCustom(projectId) {
    this.entries.delete(`custom:${projectId}`);
    this.entries.delete(`custom-gpu:${projectId}`);
  }
}

// =========================================================================
// Build & Validate Helper (WAT -> Wasm or raw .wasm -> Sandboxed Worker probe)
// =========================================================================
export async function buildAndValidateProject(project, { timeoutMs = 1500 } = {}) {
  const config = parseProjectConfig(project.configJson, project.name);
  let wasmBytes;
  let sourceKind = 'wat';

  if (project.isImportedWasm && project.wasmBase64) {
    wasmBytes = base64ToBytes(project.wasmBase64);
    sourceKind = 'wasm';
  } else {
    wasmBytes = compileWat(project.watSource || '');
    sourceKind = 'wat';
  }

  // Probe inside a fresh sandboxed terminable worker to verify ABI, imports, bounds, and 1 step!
  const probe = new SandboxedEnvPool('./env_worker.js', timeoutMs);
  try {
    const loaded = await probe.load(wasmBytes, {
      numEnvs: Math.min(4, config.totalAgents),
      seed: config.seed || 42,
      renderCount: 1,
      timeoutMs,
    });
    // Run 1 smoke step to catch runtime traps or infinite loops inside env_step
    const acts = new Int32Array(loaded.numEnvs);
    await probe.stepBatch(acts, 1);
    return {
      wasmBytes,
      sourceKind,
      config,
      meta: {
        abiVersion: loaded.abiVersion,
        obsDim: loaded.obsDim,
        actDim: loaded.actDim,
        stateBytes: loaded.stateBytes,
        hasRender: loaded.hasRender,
        memPages: loaded.memPages,
        byteLength: wasmBytes.byteLength,
      },
      previewDrawCounts: loaded.drawCounts,
      previewDrawCmds: loaded.drawCmds,
    };
  } finally {
    probe.destroy();
  }
}

// =========================================================================
// Build & Validate Custom WebGPU Project (.puf.js Game or Forked WGSL)
// =========================================================================
export async function buildAndValidateGpuProject(project, engine) {
  const rec = normalizeProjectRecord(project);
  const mode = rec.mode === 'gpu-wgsl' ? 'gpu-wgsl' : 'gpu-game';
  let jsonOverrides = {};
  if (rec.configJson && rec.configJson.trim()) {
    jsonOverrides = JSON.parse(rec.configJson);
    if (!jsonOverrides || typeof jsonOverrides !== 'object' || Array.isArray(jsonOverrides)) {
      throw new Error('config.json must be a JSON object');
    }
  }

  if (mode === 'gpu-game') {
    const compiled = compilePufferGame(rec.source || '');
    const mergedRaw = {
      name: compiled.name || rec.name,
      ...(compiled.userConfig || {}),
      ...jsonOverrides,
    };
    const config = parseProjectConfig(mergedRaw, compiled.name || rec.name, { isGpu: true });
    const spec = {
      id: -1,
      name: config.name,
      obsDim: compiled.obsDim,
      logitsDim: compiled.actDim,
      numAtns: compiled.continuous ? compiled.actDim : 1,
      actSizes: compiled.continuous
        ? [0, 1, 2, 3].map((i) => (i < compiled.actDim ? 1 : 0))
        : [compiled.actDim, 0, 0, 0],
      isContinuous: compiled.continuous,
      milestones: [0, 20, 80],
    };

    if (!engine || !engine.ready) {
      const err = new Error('WebGPU is unavailable in this browser; compiled WGSL preview is ready, or use a WAT/.wasm project for CPU fallback.');
      err.wgslBody = compiled.wgslBody;
      throw err;
    }

    const reg = await engine.registerCustomGpuEnv(rec.id, compiled.wgslBody, spec);
    return {
      mode: 'gpu-game',
      baseEnvKind: -1,
      customGpuKey: rec.id,
      spec: reg.spec,
      config,
      wgslBody: compiled.wgslBody,
      fullWgsl: reg.fullWgsl,
      renderViewEnvs: compiled.renderViewEnvs,
      compileMs: compiled.compileMs,
      stateFields: compiled.stateFields,
    };
  }

  // Raw / forked WebGPU WGSL mode
  const t0 = performance.now();
  const baseEnv = rec.baseEnvKind >= 0 ? BUILTIN_ENVS.find((e) => e.envKind === rec.baseEnvKind) : null;
  const engineSpec = (rec.baseEnvKind >= 0 && engine?.getBuiltinShaderSource)
    ? engine.getBuiltinShaderSource(rec.baseEnvKind)?.spec
    : null;
  // For direct built-in shader edits (builtin-edit-*), always keep the matched
  // built-in defaultConfig so editing a game stays at exact native speed & GEMM shapes
  // rather than inheriting any stale oversized IndexedDB configJson.
  const isDirectBuiltinEdit = rec.id.startsWith('builtin-edit-') && !!baseEnv;
  const mergedRaw = isDirectBuiltinEdit
    ? {
        ...baseEnv.defaultConfig,
        name: rec.name,
      }
    : {
        ...(baseEnv?.defaultConfig || {}),
        name: rec.name,
        ...jsonOverrides,
      };
  const config = parseProjectConfig(mergedRaw, rec.name, { isGpu: true });
  const isContinuous = jsonOverrides.isContinuous !== undefined
    ? !!jsonOverrides.isContinuous
    : !!engineSpec?.isContinuous;
  const obsDim = Number.isFinite(Number(jsonOverrides.obsDim))
    ? Math.round(Number(jsonOverrides.obsDim))
    : (engineSpec?.obsDim ?? baseEnv?.obsDim ?? 4);
  const logitsDim = Number.isFinite(Number(jsonOverrides.actDim))
    ? Math.round(Number(jsonOverrides.actDim))
    : (engineSpec?.logitsDim ?? baseEnv?.actDim ?? 2);
  const spec = {
    id: rec.baseEnvKind,
    name: config.name,
    obsDim,
    logitsDim,
    numAtns: isContinuous ? logitsDim : (engineSpec?.numAtns ?? 1),
    actSizes: Number.isFinite(Number(jsonOverrides.actDim))
      ? (isContinuous ? [0, 1, 2, 3].map((i) => (i < logitsDim ? 1 : 0)) : [logitsDim, 0, 0, 0])
      : (engineSpec?.actSizes ? engineSpec.actSizes.slice(0, 4) : [logitsDim, 0, 0, 0]),
    isContinuous,
    milestones: engineSpec?.milestones || [0, 20, 80],
  };

  if (!engine || !engine.ready) {
    const err = new Error('WebGPU is unavailable in this browser; cannot compile custom WGSL shader.');
    err.wgslBody = rec.source || '';
    throw err;
  }

  const reg = await engine.registerCustomGpuEnv(rec.id, rec.source || '', spec);
  return {
    mode: 'gpu-wgsl',
    baseEnvKind: rec.baseEnvKind,
    customGpuKey: rec.id,
    spec: reg.spec,
    config,
    wgslBody: rec.source || '',
    fullWgsl: reg.fullWgsl,
    renderViewEnvs: null,
    compileMs: performance.now() - t0,
    stateFields: [],
  };
}

export {
  PUFFERWEB_ENV_ABI_V1,
  compileWat,
  compilePufferGame,
  STARTER_GPU_GAMES,
  STARTER_TARGET_CHASE_WAT,
  STARTER_TARGET_CHASE_CONFIG,
  STARTER_LANE_DODGER_WAT,
  STARTER_LANE_DODGER_CONFIG,
};
