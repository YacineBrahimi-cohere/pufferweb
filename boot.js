import createPufferWeb from './dist/pufferweb.js';
import { WebGPUPufferEngine, PROFILE_KEYS } from './webgpu_engine.js';
import { FallbackPufferEngine } from './webgl_engine.js';
import { ProteinSweep, buildPpoSweepSpaces } from './protein.js';
import {
  StudioStore,
  EnvRegistry,
  SandboxedEnvPool,
  BUILTIN_ENVS,
  STARTER_GPU_GAMES,
  compilePufferGame,
  buildAndValidateProject,
  buildAndValidateGpuProject,
  parseProjectConfig,
  bytesToBase64,
  STARTER_TARGET_CHASE_WAT,
  STARTER_TARGET_CHASE_CONFIG,
} from './env_studio.js';

const clientId = 'pw-' + Math.random().toString(36).slice(2, 10);
const errors = [];
let buildId = 0;
const IS_DEV_SERVER = /^(localhost|127\.0\.0\.1|.*\.ts\.net)$/i.test(location.hostname);
let wasm = null;
let engine = null;
const backendCache = { webgpu: null, webgl2: null, "wasm-simd": null };
let webgpuSupported = false;
let webgl2Supported = false;
let training = false;
let trainingRequested = false;
let trainingDone = false;
let loopRunning = false;
let col0ClipQueued = false;
let gpuBusy = false;
let cfgSeq = 0;
let cfgPending = 0;
let useWebGPU = false;
let curCfg = null;
let lastParity = null;
let lastBench = null;
let spsWindow = [];

// Unified Registry, Studio (IndexedDB), Custom Worker Pool, and Sweep State
const studioStore = new StudioStore();
const registry = new EnvRegistry();
let activeEnvId = 'builtin:9';
let activeCustomPool = null;
let activeCustomCfg = null;
let activeCustomEpoch = 0;
let activeCustomSteps = 0;
let currentStudioProjectId = null;
const MAX_CUSTOM_DRAW_CMDS = 256;
const gpuCustomDrawCounts = new Int32Array(16);
const gpuCustomDrawCmds = new Float32Array(16 * MAX_CUSTOM_DRAW_CMDS * 8);

function getActiveEntry() {
  return registry.get(activeEnvId);
}
function isActiveWasmWorker() {
  return getActiveEntry()?.kind === 'wasm-worker';
}
function stripRewardOnlyParts(wgsl) {
  let s = String(wgsl || '')
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/\/\/[^\n]*/g, '');
  // Normalize reward-only constants (e.g. DINO_STEP_REWARD, TETRIS_ROTATE_REWARD, DRONE_SPIN_PENALTY)
  s = s.replace(/const\s+[A-Z0-9_]+_(?:REWARD|BONUS|PENALTY)\s*:\s*f32\s*=\s*[^;]+;/g, 'const _REW_CONST: f32 = 0.0;');
  // Replace body of fn *_compute_reward(...) -> f32 { ... } with {}
  const m = s.match(/fn\s+[A-Za-z0-9_]+_compute_reward\s*\([^)]*\)\s*->\s*f32\s*\{/);
  if (m) {
    const startBrace = m.index + m[0].length - 1;
    let depth = 0, endBrace = -1;
    for (let i = startBrace; i < s.length; i++) {
      if (s[i] === '{') depth++;
      else if (s[i] === '}') {
        depth--;
        if (depth === 0) { endBrace = i; break; }
      }
    }
    if (endBrace !== -1) {
      s = s.slice(0, startBrace + 1) + '}' + s.slice(endBrace + 1);
    }
  }
  return s.replace(/\s+/g, ' ').trim();
}

function isRewardOnlyBuiltinEdit(editedSource, stockSource) {
  if (!editedSource || !stockSource) return false;
  return stripRewardOnlyParts(editedSource) === stripRewardOnlyParts(stockSource);
}

function isActiveGpuCustom() {
  const e = getActiveEntry();
  return e?.kind === 'gpu-custom' || (e?.kind === 'gpu' && !!e.customGpuKey);
}

function usesClipPlayback(entry = getActiveEntry()) {
  if (!entry) return false;
  if (entry.kind === 'gpu-custom') return true;
  if (entry.kind === 'gpu' && entry.customGpuKey) {
    // Reward-only edits keep bit-identical physics/obs -> run continuous 60 FPS live policy rollouts
    return !entry.rewardOnlyEdit;
  }
  return false;
}
function getBackendLabel() {
  const e = getActiveEntry();
  if (e?.kind === 'wasm-worker') return 'wasm-worker-cpu';
  if (engine?.backendKind) return engine.backendKind;
  return useWebGPU ? 'webgpu' : 'wasm-simd';
}

let sweepState = {
  running: false,
  abort: false,
  envId: 'builtin:9',
  summary: 'Ready. Pick an environment and press Start Sweep.',
  trials: [],
  activePool: null,
};

let lastMetrics = {
  epoch: 0, totalSteps: 0, sps: 0, peakSps: 0, rolloutMs: 0, trainMs: 0, totalMs: 0,
  meanScore: 0, meanPerf: 0, meanEpLen: 0, epCount: 0,
  losses: { pg: 0, vf: 0, ent: 0, total: 0, oldKl: 0, kl: 0, clipfrac: 0, imp: 0 },
  profile: null,
};

function wasmLog(msg) {
  if (!wasm) return;
  try {
    wasm.ccall('pw_log', null, ['string'], [String(msg)]);
  } catch (_) {}
}

let errorPostCount = 0;
let lastErrorKey = '';
function reportError(source, message) {
  const msgStr = String(message);
  const key = `${source}:${msgStr}`;
  const isDup = key === lastErrorKey;
  lastErrorKey = key;
  const entry = { ts: new Date().toISOString(), clientId, source, message: msgStr };
  errors.push(entry);
  if (errors.length > 50) errors.shift();
  if (!isDup) {
    console.error(`[PufferWeb:${source}]`, msgStr);
    wasmLog(`ERROR [${source}]: ${msgStr}`);
  }
  if (IS_DEV_SERVER && !isDup && errorPostCount < 30) {
    errorPostCount++;
    fetch('./api/error', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(entry),
    }).catch(() => {});
  }
}

window.addEventListener('error', (e) => reportError('window-error', `${e.message} @ ${e.filename}:${e.lineno}`));
window.addEventListener('unhandledrejection', (e) => reportError('unhandled-rejection', e.reason?.stack || String(e.reason)));

async function sendTelemetry() {
  if (!IS_DEV_SERVER) return;
  const activeEntry = registry.get(activeEnvId);
  const payload = {
    ts: new Date().toISOString(),
    clientId,
    buildId,
    userAgent: navigator.userAgent,
    backend: getBackendLabel(),
    activeEnvId,
    activeEnvName: activeEntry?.name || 'Breakout',
    training,
    adapterInfo: engine?.adapterInfo || null,
    features: engine?.features || [],
    limits: engine?.limits || null,
    hasTimestamps: !!engine?.hasTimestamps,
    hasF16: !!engine?.hasF16,
    tuneSummary: engine?.tuneSummary || null,
    profileKernels: !!engine?.profileKernels,
    config: activeEntry?.kind === 'wasm-worker' ? activeCustomCfg : curCfg,
    metrics: lastMetrics,
    parity: lastParity,
    bench: lastBench,
    sweep: {
      running: sweepState.running,
      envId: sweepState.envId,
      summary: sweepState.summary,
      trials: sweepState.trials,
    },
    errorCount: errors.length,
    recentErrors: errors.slice(-5),
  };
  try {
    await fetch('./api/telemetry', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(payload),
    });
  } catch (_) {}
}

function getMilestones(envKind, cfg = null) {
  let defaultPair = null;
  if (envKind === 0) defaultPair = [80, 300];   // Breakout
  else if (envKind === 1) defaultPair = [20, 60];    // Pong
  else if (envKind === 2) defaultPair = [15, 60];    // CartPole
  else if (envKind === 3) defaultPair = [25, 85];    // Flappy
  else if (envKind === 4) defaultPair = [40, 150];   // Double Pendulum
  else if (envKind === 5) defaultPair = [60, 250];   // Docking
  else if (envKind === 8) defaultPair = [40, 150];   // Space Invaders
  else if (envKind === 9) defaultPair = [60, 240];   // Dino
  else if (envKind === 11) defaultPair = [60, 250];  // Tetris
  else if (envKind === 13) defaultPair = [50, 220];  // Drone

  const B = Math.max(1, Number(cfg?.totalAgents) || 2048);
  const T = Math.max(1, Number(cfg?.horizon) || 32);
  const rawTot = Number(cfg?.totalTimesteps) || 0;
  const totalEp = rawTot > 0 ? Math.max(3, Math.floor(rawTot / (B * T))) : 0;

  if (defaultPair) {
    let [m1, m2] = defaultPair;
    if (totalEp > 0 && totalEp <= m2) {
      m1 = Math.max(1, Math.round(totalEp * 0.20));
      m2 = Math.max(m1 + 1, Math.round(totalEp * 0.55));
    }
    return [0, m1, m2];
  }
  const effEp = totalEp > 0 ? totalEp : Math.max(6, Math.floor(20000000 / (B * T)));
  const m1 = Math.max(1, Math.round(effEp * 0.20));
  const m2 = Math.max(m1 + 1, Math.round(effEp * 0.55));
  return [0, m1, m2];
}

function pushRunBudgetToWasm(envKind, cfg) {
  if (!wasm?._pw_set_run_budget || !cfg) return;
  const [, m1, m2] = getMilestones(envKind, cfg);
  wasm._pw_set_run_budget(
    Number(cfg.totalAgents) || 0,
    Number(cfg.horizon) || 0,
    Number(cfg.totalTimesteps) || 0,
    m1,
    m2,
  );
}

function extractFourEnvClip(fullClipU32, numFrames, numViewEnvs) {
  const nf = Math.max(1, numFrames | 0);
  const srcEnvs = Math.max(1, numViewEnvs | 0);
  const out = new Uint32Array(nf * 4 * 64);
  for (let f = 0; f < nf; f++) {
    const srcFrameBase = f * srcEnvs * 64;
    const dstFrameBase = f * 4 * 64;
    for (let r = 0; r < 4; r++) {
      const srcEnv = (r < srcEnvs) ? r : (r % srcEnvs);
      const sOff = srcFrameBase + srcEnv * 64;
      out.set(fullClipU32.subarray(sOff, sOff + 64), dstFrameBase + r * 64);
    }
  }
  return out;
}

function pushColClipToWasm(col, clip4U32, numFrames, epoch, totalSteps) {
  if (!wasm?._pw_col_clip_ptr || !wasm?._pw_col_clip_commit || !clip4U32) return;
  const ptr = wasm._pw_col_clip_ptr(col);
  if (!ptr) return;
  const words = numFrames * 4 * 64;
  new Uint32Array(wasm.HEAPU32.buffer, ptr, words).set(clip4U32.subarray(0, words));
  wasm._pw_col_clip_commit(col, numFrames, epoch | 0, Math.min(2147483647, Math.round(totalSteps || 0)));
}

function pushCheckpointToWasm(slot, epoch, totalSteps, weightsF32) {
  if (!wasm || !wasm._pw_ckpt_weights_ptr || !weightsF32) return;
  const ptr = wasm._pw_ckpt_weights_ptr(slot, weightsF32.length);
  if (!ptr) return;
  new Float32Array(wasm.HEAPF32.buffer, ptr, weightsF32.length).set(weightsF32);
  wasm._pw_ckpt_commit(slot, epoch, totalSteps);
}

function pushCustomDrawToWasm(drawCounts, drawCmds) {
  if (!wasm || !wasm._pw_custom_draw_counts_ptr || !drawCounts || !drawCmds) return;
  const cPtr = wasm._pw_custom_draw_counts_ptr();
  const dPtr = wasm._pw_custom_draw_cmds_ptr();
  const dstCounts = new Int32Array(wasm.HEAP32.buffer, cPtr, 16);
  dstCounts.fill(0);
  dstCounts.set(drawCounts.subarray(0, Math.min(16, drawCounts.length)));
  const maxFloats = 16 * MAX_CUSTOM_DRAW_CMDS * 8;
  const dstCmds = new Float32Array(wasm.HEAPF32.buffer, dPtr, maxFloats);
  dstCmds.set(drawCmds.subarray(0, Math.min(maxFloats, drawCmds.length)));
}

function syncRegistryToWasm() {
  if (!wasm || !wasm._pw_registry_clear) return;
  wasm._pw_registry_clear();
  for (const e of registry.list()) {
    const wireKind = (e.kind === 'gpu' && e.edited) ? 'gpu-edited' : e.kind;
    wasm.ccall(
      'pw_registry_add',
      null,
      ['string', 'string', 'string', 'string', 'number', 'number', 'number'],
      [e.id, e.name, wireKind, e.executionLabel, e.envKind ?? -1, e.obsDim || 0, e.actDim || 0],
    );
  }
}

async function syncStudioProjectsToWasm() {
  if (!wasm || !wasm._pw_studio_projects_clear) return [];
  const list = await studioStore.listProjects();
  wasm._pw_studio_projects_clear();
  for (const p of list) {
    wasm.ccall(
      'pw_studio_projects_add',
      null,
      ['string', 'string', 'string', 'number', 'number', 'number'],
      [p.id, p.name, p.mode || 'wat', Number.isInteger(p.baseEnvKind) ? p.baseEnvKind : -1, p.isImportedWasm ? 1 : 0, p.built ? 1 : 0],
    );
  }
  return list;
}

function setStudioStatus(kind, msg) {
  if (!wasm || !wasm._pw_studio_set_status) return;
  wasm.ccall('pw_studio_set_status', null, ['number', 'string'], [kind, String(msg)]);
}

function syncSweepToWasm() {
  if (!wasm || !wasm._pw_sweep_clear) return;
  wasm.ccall(
    'pw_sweep_clear',
    null,
    ['number', 'string', 'string'],
    [sweepState.running ? 1 : 0, sweepState.envId || activeEnvId, sweepState.summary || ''],
  );
  for (const tr of sweepState.trials) {
    wasm.ccall(
      'pw_sweep_add_trial',
      null,
      ['number', 'string', 'string', 'number', 'number', 'number', 'number', 'number', 'number', 'number', 'string'],
      [
        tr.index, tr.label, tr.status, tr.epoch, tr.epochsTarget,
        tr.totalSteps, (tr.trueScore || tr.meanScore), tr.meanPerf, tr.sps, tr.elapsedMs, tr.error || '',
      ],
    );
  }
}

// Smooth 60 FPS per-column trajectory clip playback for custom .puf.js GPU games (viewMode == 1)
function mkCustomColClip() {
  return {
    active: null,
    pending: null,
    len: 0,
    cursor: 0,
    pendingLen: 0,
    hasPending: false,
    accum: 0,
    epoch: 0,
    totalSteps: 0,
    pendingEpoch: 0,
    pendingSteps: 0,
  };
}
const gpuCustomCols = [mkCustomColClip(), mkCustomColClip(), mkCustomColClip(), mkCustomColClip()];
let gpuCustomRafId = 0;
let gpuCustomLastTs = 0;

function resetGpuCustomClip() {
  for (let c = 0; c < 4; c++) {
    gpuCustomCols[c] = mkCustomColClip();
  }
  gpuCustomLastTs = 0;
  gpuCustomDrawCounts.fill(0);
  col0ClipQueued = false;
}

function renderCustomColFrame(activeEntry, col, clip4U32, frameIdx) {
  if (!activeEntry?.renderViewEnvs || !clip4U32) return;
  const stride = 4 * 64;
  const off = frameIdx * stride;
  const sliceU32 = clip4U32.subarray(off, off + stride);
  const viewF32 = new Float32Array(sliceU32.buffer, sliceU32.byteOffset, stride);
  const countsSub = gpuCustomDrawCounts.subarray(col * 4, col * 4 + 4);
  const cmdBase = col * 4 * MAX_CUSTOM_DRAW_CMDS * 8;
  const cmdsSub = gpuCustomDrawCmds.subarray(cmdBase, cmdBase + 4 * MAX_CUSTOM_DRAW_CMDS * 8);
  countsSub.fill(0);
  activeEntry.renderViewEnvs(viewF32, 4, countsSub, cmdsSub, MAX_CUSTOM_DRAW_CMDS);
}

function tickGpuCustomClip(ts) {
  gpuCustomRafId = 0;
  const activeEntry = getActiveEntry();
  if (!activeEntry || !activeEntry.renderViewEnvs) return;
  let anyActive = false;
  for (let c = 0; c < 4; c++) {
    if (gpuCustomCols[c].len > 0) { anyActive = true; break; }
  }
  if (!anyActive) return;
  gpuCustomRafId = requestAnimationFrame(tickGpuCustomClip);
  if (!training && !trainingDone) {
    gpuCustomLastTs = ts;
    return;
  }
  const dt = gpuCustomLastTs ? Math.min(0.05, Math.max(0, (ts - gpuCustomLastTs) * 1e-3)) : (1 / 60);
  gpuCustomLastTs = ts;
  const STEP_DT = 1 / 60;
  let anyStepped = false;
  for (let c = 0; c < 4; c++) {
    const cc = gpuCustomCols[c];
    if (cc.len <= 0) continue;
    cc.accum += dt;
    let colStepped = false;
    while (cc.accum >= STEP_DT) {
      cc.accum -= STEP_DT;
      cc.cursor++;
      colStepped = true;
      if (cc.cursor >= cc.len) {
        if (c === 3 && cc.hasPending && cc.pending && cc.pendingLen > 0) {
          cc.active = cc.pending;
          cc.len = cc.pendingLen;
          cc.epoch = cc.pendingEpoch;
          cc.totalSteps = cc.pendingSteps;
          cc.pending = null;
          cc.hasPending = false;
          if (wasm?._pw_col_meta_set) {
            wasm._pw_col_meta_set(3, 1, cc.epoch | 0, Math.min(2147483647, Math.round(cc.totalSteps || 0)), -2);
          }
        }
        cc.cursor = 0;
      }
    }
    if (colStepped && cc.active) {
      renderCustomColFrame(activeEntry, c, cc.active, cc.cursor);
      anyStepped = true;
    }
  }
  if (anyStepped) {
    pushCustomDrawToWasm(gpuCustomDrawCounts, gpuCustomDrawCmds);
  }
}

function pushGpuCustomColClip(col, clip4U32, numFrames, epoch, totalSteps) {
  const copy = new Uint32Array(clip4U32);
  const cc = gpuCustomCols[col];
  const stepsI32 = Math.min(2147483647, Math.round(totalSteps || 0));
  if (col === 3 && cc.len > 0) {
    cc.pending = copy;
    cc.pendingLen = numFrames;
    cc.pendingEpoch = epoch | 0;
    cc.pendingSteps = stepsI32;
    cc.hasPending = true;
    if (wasm?._pw_col_meta_set) {
      wasm._pw_col_meta_set(3, 1, epoch | 0, stepsI32, -2);
    }
  } else {
    cc.active = copy;
    cc.len = numFrames;
    cc.cursor = 0;
    cc.accum = 0;
    cc.epoch = epoch | 0;
    cc.totalSteps = stepsI32;
    cc.hasPending = false;
    const activeEntry = getActiveEntry();
    if (activeEntry?.renderViewEnvs) {
      renderCustomColFrame(activeEntry, col, copy, 0);
      pushCustomDrawToWasm(gpuCustomDrawCounts, gpuCustomDrawCmds);
    }
    if (wasm?._pw_col_meta_set) {
      wasm._pw_col_meta_set(col, 1, epoch | 0, stepsI32, -2);
    }
  }
  if (!gpuCustomRafId) {
    gpuCustomRafId = requestAnimationFrame(tickGpuCustomClip);
  }
}

function needsClipRefresh(activeEntry) {
  if (!activeEntry || !usesClipPlayback(activeEntry)) return false;
  if (activeEntry.renderViewEnvs) {
    const c3 = gpuCustomCols[3];
    if (c3.hasPending) return false;
    if (c3.len <= 1) return true;
    return c3.cursor >= Math.floor((c3.len * 2) / 3);
  }
  return !!(wasm?._pw_view_clip_needs_refresh && wasm._pw_view_clip_needs_refresh() !== 0);
}

let clipInFlight = false;
let liveGpuViewSeq = 0;
let liveGpuViewRunning = false;
let lvObsPtr = 0, lvTermPtr = 0, lvActPtr = 0, lvObsCap = 0;

function ensureLiveViewWasmBufs(obsDim) {
  const needObs = Math.max(256, 4 * obsDim);
  if (!lvObsPtr || needObs > lvObsCap) {
    if (lvObsPtr) wasm._free(lvObsPtr);
    lvObsPtr = wasm._malloc(needObs * 4);
    lvObsCap = needObs;
  }
  if (!lvTermPtr) lvTermPtr = wasm._malloc(4 * 4);
  if (!lvActPtr) lvActPtr = wasm._malloc(4 * 32 * 4);
}

function stopLiveGpuViewer() {
  liveGpuViewSeq++;
  liveGpuViewRunning = false;
  engine?.destroyLiveView?.();
}

function pushLiveGpuStatesToWasm(entry, stepOut, colMask) {
  if (!wasm || !stepOut?.statesU32) return;
  if (stepOut.drawCountsU32 && stepOut.drawCmdsF32) {
    const counts = new Int32Array(16);
    for (let c = 0; c < 4; c++) {
      if ((colMask & (1 << c)) === 0) continue;
      for (let r = 0; r < 4; r++) {
        const idx = c * 4 + r;
        counts[idx] = stepOut.drawCountsU32[idx] | 0;
      }
    }
    pushCustomDrawToWasm(counts, stepOut.drawCmdsF32);
  } else if (entry?.renderViewEnvs) {
    const viewF32 = new Float32Array(stepOut.statesU32.buffer, stepOut.statesU32.byteOffset, 16 * 64);
    entry.renderViewEnvs(viewF32, 16, gpuCustomDrawCounts, gpuCustomDrawCmds, MAX_CUSTOM_DRAW_CMDS);
    pushCustomDrawToWasm(gpuCustomDrawCounts, gpuCustomDrawCmds);
  } else if (wasm._pw_col_live_views_ptr && wasm._pw_col_live_views_commit) {
    const dst = new Uint32Array(wasm.HEAPU32.buffer, wasm._pw_col_live_views_ptr(), 16 * 64);
    dst.set(stepOut.statesU32.subarray(0, 16 * 64));
    wasm._pw_col_live_views_commit(colMask);
  }
}

async function runLiveGpuViewLoop(mySeq) {
  if (liveGpuViewRunning) return;
  liveGpuViewRunning = true;
  try {
    while (mySeq === liveGpuViewSeq && engine?.liveView && engine.ready) {
      const activeEntry = getActiveEntry();
      if (!activeEntry || !usesClipPlayback(activeEntry)) break;
      if (!training && !trainingDone) {
        await new Promise((r) => setTimeout(r, 80));
        continue;
      }
      const t0 = performance.now();
      const lv = engine.liveView;
      ensureLiveViewWasmBufs(lv.obsDim);
      const actionsAll = new Float32Array(16 * lv.numAtns);
      let readyMask = 0;
      for (let c = 0; c < 4; c++) {
        new Float32Array(wasm.HEAPF32.buffer, lvObsPtr, 4 * lv.obsDim).set(
          lv.lastObsF32.subarray(c * 4 * lv.obsDim, (c + 1) * 4 * lv.obsDim)
        );
        new Float32Array(wasm.HEAPF32.buffer, lvTermPtr, 4).set(
          lv.lastTermF32.subarray(c * 4, (c + 1) * 4)
        );
        const ok = wasm._pw_ckpt_infer_actions(c, lvObsPtr, lvTermPtr, lvActPtr);
        if (ok) {
          readyMask |= (1 << c);
          const colActs = new Float32Array(wasm.HEAPF32.buffer, lvActPtr, 4 * lv.numAtns);
          actionsAll.set(colActs, c * 4 * lv.numAtns);
        }
      }
      if (readyMask === 0) {
        await new Promise((r) => setTimeout(r, 50));
        continue;
      }
      const stepOut = await engine.stepLiveView(actionsAll);
      if (!stepOut || mySeq !== liveGpuViewSeq) break;
      pushLiveGpuStatesToWasm(activeEntry, stepOut, readyMask);
      const elapsed = performance.now() - t0;
      const waitMs = Math.max(4, Math.round(16.6 - elapsed));
      await new Promise((r) => setTimeout(r, waitMs));
    }
  } catch (err) {
    console.warn("[LiveGpuView] stopped:", err?.message || err);
  } finally {
    liveGpuViewRunning = false;
  }
}

async function pauseMainLoop() {
  training = false;
  if (wasm?._pw_set_training_flag) wasm._pw_set_training_flag(0);
  while (loopRunning || gpuBusy) {
    await new Promise((r) => setTimeout(r, 10));
  }
}

function enqueueWithMeta() {
  const nextEp = engine.epoch + 1;
  const customGpu = usesClipPlayback();
  const [, m1, m2] = getMilestones(curCfg.envKind, curCfg);
  const stepsPerEp = Math.max(1, (curCfg.totalAgents || 1) * (curCfg.horizon || 1));
  const needFinal = curCfg.totalTimesteps > 0 && (engine.totalSteps + stepsPerEp >= curCfg.totalTimesteps);
  const needM1 = (nextEp === m1);
  const needM2 = (nextEp === m2);
  const needCol0 = false;
  const needClip = false;
  const needLive = (nextEp <= 5) || (nextEp % 15 === 0) || needM1 || needM2 || needFinal;
  const job = engine.enqueueEpoch({ readWeights: needLive, recordClip: needClip });
  job._needCol0 = needCol0;
  job._needM1 = needM1;
  job._needM2 = needM2;
  job._needLive = needLive;
  job._needClip = needClip;
  return job;
}

function consumeEpochResult(res, job) {
  const cnt = Math.max(1, res.losses[8]);
  const lPg = res.losses[0] / cnt;
  const lVf = res.losses[1] / cnt;
  const lEnt = res.losses[2] / cnt;
  const lTot = res.losses[3] / cnt;
  const lOkl = res.losses[4] / cnt;
  const lKl = res.losses[5] / cnt;
  const lCf = res.losses[6] / cnt;
  const lImp = res.losses[7] / cnt;

  spsWindow.push({ steps: res.stepsThisEpoch, ms: Math.max(0.1, res.totalMs) });
  if (spsWindow.length > 4) spsWindow.shift();
  let winSteps = 0, winMs = 0;
  for (const w of spsWindow) { winSteps += w.steps; winMs += w.ms; }
  const sps = winMs > 0 ? (winSteps / (winMs * 1e-3)) : 0;
  const epN = res.stats[3];
  const meanScore = epN > 0 ? res.stats[0] / epN : lastMetrics.meanScore;
  const meanPerf = epN > 0 ? res.stats[1] / epN : lastMetrics.meanPerf;
  const meanEpLen = epN > 0 ? res.stats[2] / epN : lastMetrics.meanEpLen;

  lastMetrics = {
    epoch: res.epoch,
    totalSteps: res.totalSteps,
    sps,
    peakSps: Math.max(lastMetrics.peakSps || 0, sps),
    rolloutMs: res.rolloutMs,
    trainMs: res.trainMs,
    totalMs: res.totalMs,
    meanScore, meanPerf, meanEpLen, epCount: epN,
    meanStepReward: Number.isFinite(res.meanStepReward) ? res.meanStepReward : 0,
    losses: { pg: lPg, vf: lVf, ent: lEnt, total: lTot, oldKl: lOkl, kl: lKl, clipfrac: lCf, imp: lImp },
    profile: res.profileObj,
  };

  if (res.profile && wasm._pw_profile_ptr) {
    const pPtr = wasm._pw_profile_ptr();
    const profF32 = new Float32Array(wasm.HEAPF32.buffer, pPtr, PROFILE_KEYS.length);
    profF32.set(res.profile);
    wasm._pw_push_profile(res.profileDetailed ? 1 : 0, res.profilePassCount || 0, res.profileGpuGapMs || 0);
  }

  if (res.weights) {
    if (job._needM1) pushCheckpointToWasm(1, res.epoch, res.totalSteps, res.weights);
    if (job._needM2) pushCheckpointToWasm(2, res.epoch, res.totalSteps, res.weights);
    if (job._needLive) pushCheckpointToWasm(3, res.epoch, res.totalSteps, res.weights);
  }

  if (job._needClip) clipInFlight = false;
  const activeEntry = getActiveEntry();
  const isCustomGpu = usesClipPlayback(activeEntry);

  if (isCustomGpu && res.viewClip && res.clipFrames > 0 && res.numViewEnvs > 0) {
    const clip4 = extractFourEnvClip(res.viewClip, res.clipFrames, res.numViewEnvs);
    if (activeEntry?.renderViewEnvs) {
      if (job._needCol0) pushGpuCustomColClip(0, clip4, res.clipFrames, 0, 0);
      if (job._needM1) pushGpuCustomColClip(1, clip4, res.clipFrames, res.epoch, res.totalSteps);
      if (job._needM2) pushGpuCustomColClip(2, clip4, res.clipFrames, res.epoch, res.totalSteps);
      pushGpuCustomColClip(3, clip4, res.clipFrames, res.epoch, res.totalSteps);
    } else {
      if (job._needCol0) pushColClipToWasm(0, clip4, res.clipFrames, 0, 0);
      if (job._needM1) pushColClipToWasm(1, clip4, res.clipFrames, res.epoch, res.totalSteps);
      if (job._needM2) pushColClipToWasm(2, clip4, res.clipFrames, res.epoch, res.totalSteps);
      pushColClipToWasm(3, clip4, res.clipFrames, res.epoch, res.totalSteps);
    }
  } else if (!isCustomGpu) {
    const vPtr = wasm._pw_view_envs_ptr();
    const viewU32 = new Uint32Array(wasm.HEAPU32.buffer, vPtr, res.numViewEnvs * 64);
    viewU32.set(res.viewEnvs.subarray(0, res.numViewEnvs * 64));
  }

  wasm._pw_push_epoch_metrics(
    res.epoch, res.totalSteps, res.stepsThisEpoch,
    res.rolloutMs, res.trainMs, res.totalMs, res.lr,
    res.stats[0], res.stats[1], res.stats[2], res.stats[3],
    lPg, lVf, lEnt, lTot, lOkl, lKl, lCf, lImp,
    res.numViewEnvs
  );
  if (wasm._pw_push_step_reward) {
    wasm._pw_push_step_reward(Number.isFinite(res.meanStepReward) ? res.meanStepReward : 0);
  }

  // Cleanly finish when training reaches totalTimesteps while keeping all 4 columns animating
  if (curCfg && curCfg.totalTimesteps > 0 && res.totalSteps >= curCfg.totalTimesteps && !trainingDone) {
    trainingDone = true;
    training = false;
    trainingRequested = false;
    if (wasm?._pw_set_training_flag) wasm._pw_set_training_flag(0);
    if (wasm?._pw_set_training_done) wasm._pw_set_training_done(1);
    wasmLog(`Training complete: ${res.totalSteps.toLocaleString()} / ${curCfg.totalTimesteps.toLocaleString()} steps (epoch ${res.epoch}). All 4 columns stay live for comparison.`);
    sendTelemetry();
  }
}

async function gpuTrainLoop() {
  if (loopRunning) return;
  loopRunning = true;
  clipInFlight = false;
  let inFlight = null;
  try {
    if (!engine.cfg) configureGpuTrainer();
    if (!engine.hasCachedTune()) await engine.autotune();
    let prevFinishTime = null;
    while (training && useWebGPU && engine?.ready && !isActiveWasmWorker()) {
      // When Studio is open, use 1-deep submission + a single rAF breather so Metal/Chrome
      // never starves ImGui compositing or editor keystroke latency; when Studio is closed,
      // run full 2-deep zero-bubble pipelining at maximum SPS.
      const studioOpen = !!(wasm?._pw_studio_is_open && wasm._pw_studio_is_open() !== 0);
      const isFallback = !!engine?.backendKind;
      if (studioOpen || isFallback) {
        if (inFlight) {
          const res = await engine.finishEpoch(inFlight, prevFinishTime);
          prevFinishTime = performance.now();
          consumeEpochResult(res, inFlight);
          inFlight = null;
        }
        await new Promise((r) => requestAnimationFrame(r));
        if (!training || !useWebGPU || !engine?.ready || isActiveWasmWorker()) break;
        const job = enqueueWithMeta();
        const res = await engine.finishEpoch(job, prevFinishTime);
        prevFinishTime = performance.now();
        consumeEpochResult(res, job);
      } else {
        if (!inFlight) {
          inFlight = enqueueWithMeta();
        }
        const budgetReached = curCfg?.totalTimesteps > 0 && engine.totalSteps >= curCfg.totalTimesteps;
        const nextJob = budgetReached ? null : enqueueWithMeta();
        const res = await engine.finishEpoch(inFlight, prevFinishTime);
        prevFinishTime = performance.now();
        consumeEpochResult(res, inFlight);
        inFlight = nextJob;
      }
    }
    if (inFlight) {
      const res = await engine.finishEpoch(inFlight, prevFinishTime);
      consumeEpochResult(res, inFlight);
      inFlight = null;
    }
  } catch (err) {
    training = false;
    wasm._pw_set_training_flag(0);
    reportError('gpu-train-loop', err?.stack || String(err));
  } finally {
    clipInFlight = false;
    loopRunning = false;
  }
}

function initWasmExtTrainer(obsDim, actDim, cfg) {
  return wasm._pw_ext_init(
    obsDim, actDim, cfg.totalAgents, cfg.horizon, cfg.hiddenSize, cfg.numLayers,
    cfg.minibatchSize, cfg.replayRatio, cfg.learningRate, cfg.gamma, cfg.gaeLambda,
    cfg.clipCoef, cfg.vfCoef, cfg.vfClipCoef, cfg.maxGradNorm,
    cfg.entCoef, cfg.momentum, cfg.vtrace ? 1 : 0, cfg.totalTimesteps, cfg.seed,
  );
}

async function customTrainLoop() {
  if (loopRunning) return;
  loopRunning = true;
  const mySeq = cfgSeq;
  try {
    while (training && activeEnvId.startsWith('custom:') && activeCustomPool && activeCustomCfg && mySeq === cfgSeq) {
      const cfg = activeCustomCfg;
      const B = cfg.totalAgents;
      const T = cfg.horizon;
      const obsDim = activeCustomPool.meta.obsDim;
      const t0 = performance.now();
      let sumScore = 0, sumPerf = 0, sumLen = 0, epCount = 0;

      for (let t = 0; t < T; t++) {
        if (!training || mySeq !== cfgSeq || !activeCustomPool) break;
        wasm._pw_ext_rollout_step(t);
        const actPtr = wasm._pw_ext_act_ptr();
        const acts = new Int32Array(wasm.HEAP32.buffer, actPtr, B);
        const wantRender = (t === T - 1) ? Math.min(16, B) : 0;
        const stepRes = await activeCustomPool.stepBatch(acts, wantRender);
        if (mySeq !== cfgSeq) break;

        new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_obs_ptr(), B * obsDim).set(stepRes.obs);
        new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_rew_ptr(), B).set(stepRes.rewards);
        new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_term_ptr(), B).set(stepRes.terminals);

        sumScore += stepRes.stats[0];
        sumPerf += stepRes.stats[1];
        sumLen += stepRes.stats[2];
        epCount += stepRes.stats[3];
        if (wantRender > 0) {
          const [, m1, m2] = getMilestones(-1, cfg);
          const nextEp = activeCustomEpoch + 1;
          const copyFour = (dstCol) => {
            for (let r = 0; r < 4; r++) {
              const srcEnv = r % Math.max(1, wantRender);
              const dstIdx = dstCol * 4 + r;
              gpuCustomDrawCounts[dstIdx] = stepRes.drawCounts[srcEnv] || 0;
              const sOff = srcEnv * MAX_CUSTOM_DRAW_CMDS * 8;
              const dOff = dstIdx * MAX_CUSTOM_DRAW_CMDS * 8;
              gpuCustomDrawCmds.set(stepRes.drawCmds.subarray(sOff, sOff + MAX_CUSTOM_DRAW_CMDS * 8), dOff);
            }
          };
          if (nextEp === m1) {
            copyFour(1);
            if (wasm?._pw_col_meta_set) wasm._pw_col_meta_set(1, 1, nextEp, Math.min(2147483647, activeCustomSteps + B * T), -2);
          }
          if (nextEp === m2) {
            copyFour(2);
            if (wasm?._pw_col_meta_set) wasm._pw_col_meta_set(2, 1, nextEp, Math.min(2147483647, activeCustomSteps + B * T), -2);
          }
          copyFour(3);
          if (wasm?._pw_col_meta_set) wasm._pw_col_meta_set(3, 1, nextEp, Math.min(2147483647, activeCustomSteps + B * T), -2);
          pushCustomDrawToWasm(gpuCustomDrawCounts, gpuCustomDrawCmds);
        }
      }

      if (!training || mySeq !== cfgSeq) break;
      const rolloutMs = performance.now() - t0;
      const lr = wasm._pw_ext_train_epoch();
      const totalMs = Math.max(0.1, performance.now() - t0);
      const trainMs = Math.max(0.0, totalMs - rolloutMs);

      activeCustomEpoch += 1;
      const stepsThisEpoch = B * T;
      activeCustomSteps += stepsThisEpoch;
      const losses = new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_losses_ptr(), 8);

      spsWindow.push({ steps: stepsThisEpoch, ms: totalMs });
      if (spsWindow.length > 4) spsWindow.shift();
      let winSteps = 0, winMs = 0;
      for (const w of spsWindow) { winSteps += w.steps; winMs += w.ms; }
      const sps = winMs > 0 ? (winSteps / (winMs * 1e-3)) : 0;
      const meanScore = epCount > 0 ? sumScore / epCount : lastMetrics.meanScore;
      const meanPerf = epCount > 0 ? sumPerf / epCount : lastMetrics.meanPerf;
      const meanEpLen = epCount > 0 ? sumLen / epCount : lastMetrics.meanEpLen;

      lastMetrics = {
        epoch: activeCustomEpoch,
        totalSteps: activeCustomSteps,
        sps,
        peakSps: Math.max(lastMetrics.peakSps || 0, sps),
        rolloutMs, trainMs, totalMs,
        meanScore, meanPerf, meanEpLen, epCount,
        losses: {
          pg: losses[0], vf: losses[1], ent: losses[2], total: losses[3],
          oldKl: losses[4], kl: losses[5], clipfrac: losses[6], imp: losses[7],
        },
        profile: null,
      };

      wasm._pw_push_epoch_metrics(
        activeCustomEpoch, activeCustomSteps, stepsThisEpoch,
        rolloutMs, trainMs, totalMs, lr,
        sumScore, sumPerf, sumLen, epCount,
        losses[0], losses[1], losses[2], losses[3],
        losses[4], losses[5], losses[6], losses[7],
        Math.min(16, B),
      );

      if (cfg.totalTimesteps > 0 && activeCustomSteps >= cfg.totalTimesteps && !trainingDone) {
        trainingDone = true;
        training = false;
        trainingRequested = false;
        if (wasm?._pw_set_training_flag) wasm._pw_set_training_flag(0);
        if (wasm?._pw_set_training_done) wasm._pw_set_training_done(1);
        wasmLog(`Training complete: ${activeCustomSteps.toLocaleString()} / ${cfg.totalTimesteps.toLocaleString()} steps (epoch ${activeCustomEpoch}).`);
        sendTelemetry();
        break;
      }

      // Yield to browser frame loop so ImGui renders at 60 FPS
      await new Promise((r) => setTimeout(r, 0));
    }
  } catch (err) {
    training = false;
    if (wasm?._pw_set_training_flag) wasm._pw_set_training_flag(0);
    setStudioStatus(2, `Runtime error: ${err?.message || err}`);
    reportError('custom-train-loop', err?.stack || String(err));
  } finally {
    loopRunning = false;
  }
}

async function activateCustomEnv(entry, autoTrain = true) {
  const mySeq = ++cfgSeq;
  await pauseMainLoop();
  if (mySeq !== cfgSeq) return;
  gpuBusy = true;
  try {
    if (activeCustomPool) {
      activeCustomPool.destroy();
      activeCustomPool = null;
    }
    const cfg = parseProjectConfig(entry.defaultConfig, entry.name);
    const pool = new SandboxedEnvPool('./env_worker.js', 1500);
    const loaded = await pool.load(entry.wasmBytes, {
      numEnvs: cfg.totalAgents,
      seed: cfg.seed,
      renderCount: Math.min(16, cfg.totalAgents),
    });
    if (mySeq !== cfgSeq) {
      pool.destroy();
      return;
    }

    activeCustomPool = pool;
    activeCustomCfg = cfg;
    activeCustomEpoch = 0;
    activeCustomSteps = 0;
    activeEnvId = entry.id;
    spsWindow = [];
    lastMetrics = { ...lastMetrics, epoch: 0, totalSteps: 0, sps: 0, peakSps: 0, meanScore: 0, meanPerf: 0, meanEpLen: 0, epCount: 0 };

    const nParams = initWasmExtTrainer(loaded.obsDim, loaded.actDim, cfg);
    trainingDone = false;
    if (wasm?._pw_set_training_done) wasm._pw_set_training_done(0);
    new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_obs_ptr(), cfg.totalAgents * loaded.obsDim).set(loaded.obs);
    new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_rew_ptr(), cfg.totalAgents).fill(0);
    new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_term_ptr(), cfg.totalAgents).fill(0);
    gpuCustomDrawCounts.fill(0);
    const initRenderN = Math.max(1, Math.min(16, cfg.totalAgents));
    for (const col of [0, 3]) {
      for (let r = 0; r < 4; r++) {
        const srcEnv = r % initRenderN;
        const dstIdx = col * 4 + r;
        gpuCustomDrawCounts[dstIdx] = loaded.drawCounts[srcEnv] || 0;
        const sOff = srcEnv * MAX_CUSTOM_DRAW_CMDS * 8;
        const dOff = dstIdx * MAX_CUSTOM_DRAW_CMDS * 8;
        gpuCustomDrawCmds.set(loaded.drawCmds.subarray(sOff, sOff + MAX_CUSTOM_DRAW_CMDS * 8), dOff);
      }
    }
    pushCustomDrawToWasm(gpuCustomDrawCounts, gpuCustomDrawCmds);

    wasm.ccall(
      'pw_set_active_env_info',
      null,
      ['number', 'number', 'number', 'string', 'string', 'string', 'number', 'number', 'number'],
      [1, 0, -1, entry.id, entry.name, entry.executionLabel, loaded.obsDim, loaded.actDim, 1],
    );
    pushRunBudgetToWasm(-1, cfg);
    if (wasm?._pw_col_meta_set) {
      wasm._pw_col_meta_set(0, 1, 0, 0, 0);
      wasm._pw_col_meta_set(3, 1, 0, 0, -1);
    }
    wasmLog(`Loaded custom Wasm env "${entry.name}" (${entry.executionLabel}): obs=${loaded.obsDim} act=${loaded.actDim} B=${cfg.totalAgents} T=${cfg.horizon} H=${cfg.hiddenSize} params=${nParams}`);
  } catch (err) {
    reportError('custom-env-activate', err?.stack || String(err));
    setStudioStatus(2, `Activate failed: ${err?.message || err}`);
    throw err;
  } finally {
    gpuBusy = false;
  }

  if (trainingRequested && autoTrain && mySeq === cfgSeq) {
    training = true;
    wasm._pw_set_training_flag(1);
    customTrainLoop();
  }
  sendTelemetry();
}

async function activateCustomGpuEnv(entry, autoTrain = true) {
  if (!engine?.ready) {
    const err = new Error('WebGPU is unavailable in this browser; cannot run custom GPU shader.');
    setStudioStatus(2, err.message);
    throw err;
  }
  const mySeq = ++cfgSeq;
  await pauseMainLoop();
  if (mySeq !== cfgSeq) return;
  gpuBusy = true;
  try {
    if (activeCustomPool) {
      activeCustomPool.destroy();
      activeCustomPool = null;
      activeCustomCfg = null;
    }
    trainingDone = false;
    if (wasm?._pw_set_training_done) wasm._pw_set_training_done(0);
    resetGpuCustomClip();
    const base = entry.defaultConfig || {};
    curCfg = {
      envKind: Number.isInteger(entry.baseEnvKind) ? entry.baseEnvKind : -1,
      customGpuKey: entry.customGpuKey,
      totalAgents: base.totalAgents || 2048,
      horizon: base.horizon || 32,
      hiddenSize: base.hiddenSize || 64,
      numLayers: base.numLayers || 2,
      minibatchSize: base.minibatchSize || Math.min(16384, (base.totalAgents || 2048) * (base.horizon || 32)),
      replayRatio: base.replayRatio ?? 2.0,
      learningRate: base.learningRate ?? 0.02,
      minLrRatio: 0.0,
      annealLr: true,
      gamma: base.gamma ?? 0.99,
      gaeLambda: base.gaeLambda ?? 0.95,
      clipCoef: base.clipCoef ?? 0.2,
      vfCoef: base.vfCoef ?? 1.5,
      vfClipCoef: base.vfClipCoef ?? 0.2,
      maxGradNorm: base.maxGradNorm ?? 0.5,
      entCoef: base.entCoef ?? 0.01,
      momentum: base.momentum ?? 0.9,
      vtrace: base.vtrace !== undefined ? !!base.vtrace : false,
      vtraceRhoClip: 1.0,
      vtraceCClip: 1.0,
      resetEveryHorizon: !!base.resetEveryHorizon,
      totalTimesteps: base.totalTimesteps || 20000000,
      seed: base.seed || 73,
    };
    activeEnvId = entry.id;
    useWebGPU = true;
    spsWindow = [];
    lastMetrics = { ...lastMetrics, epoch: 0, totalSteps: 0, sps: 0, peakSps: 0, meanScore: 0, meanPerf: 0, meanEpLen: 0, epCount: 0 };

    engine.configure(curCfg);

    stopLiveGpuViewer();
    const useGpuLiveView = usesClipPlayback(entry);
    const hasWgslDraw = useGpuLiveView && /\bfn\s+env_draw\b/.test(entry.wgslBody || '');
    const viewMode = (entry.renderViewEnvs || hasWgslDraw) ? 1 : (useGpuLiveView ? 2 : 0);
    wasm.ccall(
      'pw_set_active_env_info',
      null,
      ['number', 'number', 'number', 'string', 'string', 'string', 'number', 'number', 'number'],
      [viewMode, 1, Number.isInteger(entry.baseEnvKind) ? entry.baseEnvKind : -1,
       entry.id, entry.name, entry.executionLabel, entry.obsDim, entry.actDim, 1],
    );
    pushRunBudgetToWasm(curCfg.envKind, curCfg);

    if (useGpuLiveView && wasm._pw_ckpt_configure_dims) {
      wasm._pw_ckpt_configure_dims(
        entry.obsDim,
        entry.actDim,
        curCfg.hiddenSize,
        curCfg.numLayers,
        entry.isContinuous ? 1 : 0,
        Number.isInteger(entry.baseEnvKind) ? entry.baseEnvKind : -1,
      );
    }
    if (engine.initWeightsCPU) {
      pushCheckpointToWasm(0, 0, 0, engine.initWeightsCPU);
      pushCheckpointToWasm(3, 0, 0, engine.initWeightsCPU);
    }

    if (useGpuLiveView) {
      const lvSpec = entry.spec || { obsDim: entry.obsDim, logitsDim: entry.actDim, isContinuous: !!entry.isContinuous };
      const initLv = await engine.initLiveView(curCfg.envKind, curCfg.customGpuKey, lvSpec, curCfg.seed || 73);
      if (initLv && mySeq === cfgSeq) {
        const vPtr = wasm._pw_view_envs_ptr();
        new Uint32Array(wasm.HEAPU32.buffer, vPtr, 16 * 64).set(initLv.statesU32);
        pushLiveGpuStatesToWasm(entry, initLv, (1 << 0) | (1 << 3));
        wasm._pw_push_epoch_metrics(0, 0, 0, 0, 0, 0, curCfg.learningRate, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16);
        const lvSeq = ++liveGpuViewSeq;
        runLiveGpuViewLoop(lvSeq);
      }
    } else {
      const initView = await engine.readViewEnvs();
      if (initView && mySeq === cfgSeq) {
        const vPtr = wasm._pw_view_envs_ptr();
        new Uint32Array(wasm.HEAPU32.buffer, vPtr, initView.numViewEnvs * 64).set(initView.viewEnvs);
        wasm._pw_push_epoch_metrics(0, 0, 0, 0, 0, 0, curCfg.learningRate, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, initView.numViewEnvs);
      }
    }

    wasmLog(`Loaded custom GPU env "${entry.name}" (${entry.executionLabel}): obs=${entry.obsDim} act=${entry.actDim}${entry.isContinuous ? ' cont' : ''} B=${curCfg.totalAgents} T=${curCfg.horizon} H=${curCfg.hiddenSize} params=${engine.nParams}`);
  } catch (err) {
    reportError('custom-gpu-activate', err?.stack || String(err));
    setStudioStatus(2, `GPU activate failed: ${err?.message || err}`);
    throw err;
  } finally {
    gpuBusy = false;
  }

  if (trainingRequested && autoTrain && mySeq === cfgSeq) {
    training = true;
    wasm._pw_set_training_flag(1);
    gpuTrainLoop();
  }
  sendTelemetry();
}

async function selectEnvById(envId, autoTrain = true) {
  const entry = registry.get(envId);
  if (!entry) throw new Error(`Unknown env in unified registry: ${envId}`);
  const studioOpen = !!(wasm?._pw_studio_is_open && wasm._pw_studio_is_open() !== 0);
  if (entry.kind === 'wasm-worker') {
    await activateCustomEnv(entry, autoTrain);
    if (studioOpen) await studioController.openForActiveEnv(envId);
    return entry;
  }
  if (entry.kind === 'gpu-custom' || (entry.kind === 'gpu' && entry.customGpuKey)) {
    await activateCustomGpuEnv(entry, autoTrain);
    if (studioOpen) await studioController.openForActiveEnv(envId);
    return entry;
  }
  // Unmodified built-in GPU / CPU env
  if (activeCustomPool) {
    activeCustomPool.destroy();
    activeCustomPool = null;
    activeCustomCfg = null;
  }
  stopLiveGpuViewer();
  resetGpuCustomClip();
  activeEnvId = entry.id;
  const gpuOn = !!engine?.ready;
  wasm.ccall(
    'pw_set_active_env_info',
    null,
    ['number', 'number', 'number', 'string', 'string', 'string', 'number', 'number', 'number'],
    [0, gpuOn ? 1 : 0, entry.envKind, entry.id, entry.name, engine?.backendKind === 'webgl2' ? 'WebGL2 + SIMD' : engine?.backendKind === 'wasm-simd' ? 'WASM SIMD' : (gpuOn ? (entry.executionLabel || 'WebGPU') : 'WASM SIMD'), entry.obsDim, entry.actDim, 1],
  );
  const baseCfg = { ...entry.defaultConfig, useWebGPU: gpuOn, autoTrain };
  if (!gpuOn) {
    baseCfg.totalAgents = 128;
    baseCfg.minibatchSize = 2048;
  }
  window.__pufferweb.configure(baseCfg);
  if (studioOpen) await studioController.openForActiveEnv(envId);
  return entry;
}

// =========================================================================
// Studio Controller (IndexedDB + Live Browser->WebGPU Compiler + File Link + WAT/.wasm)
// =========================================================================
const BUILTIN_SHADER_FILES = {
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

let studioLiveReload = true;
let liveCompileBusy = false;
let liveCompilePending = null;
let linkedFileState = null; // { handle, name, lastModified, timer, projectId }

function setStudioWgslPreview(wgsl) {
  if (!wasm || !wasm._pw_studio_set_wgsl_preview) return;
  wasm.ccall('pw_studio_set_wgsl_preview', null, ['string'], [String(wgsl || '')]);
}

function setStudioSourceText(srcTxt) {
  if (!wasm || !wasm._pw_studio_set_source) return;
  wasm.ccall('pw_studio_set_source', null, ['string'], [String(srcTxt || '')]);
}

function setStudioFileLinkUI(linked, filename) {
  if (!wasm || !wasm._pw_studio_set_file_link) return;
  wasm.ccall('pw_studio_set_file_link', null, ['number', 'string'], [linked ? 1 : 0, String(filename || '')]);
}

function previewWgslForProject(proj) {
  if (!proj) return '';
  if (proj.mode === 'gpu-wgsl') return proj.source || '';
  if (proj.mode === 'gpu-game') {
    try {
      return compilePufferGame(proj.source || '').wgslBody;
    } catch (err) {
      return `// Compile error: ${err?.message || err}`;
    }
  }
  return '';
}

function hashShaderText(text) {
  const s = String(text || "");
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, "0");
}

async function fetchLatestBuiltinShaderBody(envKind) {
  let body = engine?.getBuiltinShaderSource?.(envKind)?.body || "";
  if (!body && BUILTIN_SHADER_FILES[envKind]) {
    const resp = await fetch(`./shaders/${BUILTIN_SHADER_FILES[envKind]}.wgsl?v=${Date.now()}`, { cache: "no-store" });
    if (resp.ok) body = await resp.text();
  }
  return body;
}

const studioController = {
  initialized: false,

  compileGame(source) {
    return compilePufferGame(source);
  },

  setLiveReload(on) {
    studioLiveReload = !!on;
  },

  async init() {
    try {
      let list = await studioStore.seedStartersIfEmpty();
      // Auto-migrate stale built-in shader edits whenever the stock shader version changes
      // so the latest stock shader is always the clean current baseline for gitsigns.
      if (engine?.ready) {
        let prunedAny = false;
        for (const proj of list) {
          if (proj.mode === "gpu-wgsl" && Number.isInteger(proj.baseEnvKind) && proj.id === `builtin-edit-${proj.baseEnvKind}`) {
            const latestBody = await fetchLatestBuiltinShaderBody(proj.baseEnvKind);
            const latestHash = latestBody ? hashShaderText(latestBody) : "";
            if (latestHash && proj.stockHash !== latestHash) {
              await studioStore.deleteProject(proj.id);
              prunedAny = true;
            }
          }
        }
        if (prunedAny) list = await studioStore.listProjects();
      }
      // Re-register any previously built projects into the unified registry on boot
      for (const proj of list) {
        if (!proj.built) continue;
        try {
          if (proj.mode === 'gpu-game' || proj.mode === 'gpu-wgsl') {
            if (!engine?.ready) continue;
            const built = await buildAndValidateGpuProject(proj, engine);
            const isBuiltinEdit = (built.mode === 'gpu-wgsl' && Number.isInteger(built.baseEnvKind) && proj.id === `builtin-edit-${built.baseEnvKind}`);
            if (isBuiltinEdit) {
              const stockBody = engine.getBuiltinShaderSource?.(built.baseEnvKind)?.body || '';
              registry.setBuiltinOverride(built.baseEnvKind, {
                projectId: proj.id,
                customGpuKey: built.customGpuKey,
                spec: built.spec,
                fullWgsl: built.fullWgsl,
                wgslBody: built.wgslBody,
                config: built.config,
                rewardOnlyEdit: isRewardOnlyBuiltinEdit(built.wgslBody, stockBody),
              });
            } else {
              registry.registerCustomGpu({
                projectId: proj.id,
                name: built.config.name || proj.name,
                mode: built.mode,
                baseEnvKind: built.baseEnvKind,
                customGpuKey: built.customGpuKey,
                spec: built.spec,
                fullWgsl: built.fullWgsl,
                wgslBody: built.wgslBody,
                renderViewEnvs: built.renderViewEnvs,
                config: built.config,
              });
            }
          } else {
            const built = await buildAndValidateProject(proj, { timeoutMs: 1500 });
            registry.registerCustom({
              projectId: proj.id,
              name: built.config.name || proj.name,
              wasmBytes: built.wasmBytes,
              config: built.config,
              meta: built.meta,
            });
          }
        } catch (err) {
          console.warn('[Studio] Skipped auto-registering project', proj.id, err);
        }
      }
      syncRegistryToWasm();
      await syncStudioProjectsToWasm();
      // If the currently active built-in env has a persisted in-place edit, activate it (paused)
      const activeEntry = registry.get(activeEnvId);
      if (activeEntry?.kind === 'gpu' && activeEntry.customGpuKey && engine?.ready && !training && lastMetrics.epoch === 0) {
        await activateCustomGpuEnv(activeEntry, false);
      }
      if (list.length > 0) {
        await this.openProject(list[0].id);
      }
    } catch (err) {
      setStudioStatus(2, `IndexedDB init warning: ${err?.message || err}`);
    } finally {
      this.initialized = true;
    }
  },

  async listProjects() {
    return studioStore.listProjects();
  },

  async getProject(id) {
    return studioStore.getProject(id);
  },

  async openForActiveEnv(envIdOverride = null) {
    const eid = envIdOverride || activeEnvId || "builtin:9";
    if (eid.startsWith("custom-gpu:")) {
      const pid = eid.slice("custom-gpu:".length);
      return await this.openProject(pid);
    }
    if (eid.startsWith("custom:")) {
      const pid = eid.slice("custom:".length);
      return await this.openProject(pid);
    }
    if (eid.startsWith("builtin:")) {
      const k = Number(eid.slice("builtin:".length));
      const baseEnv = BUILTIN_ENVS.find((e) => e.envKind === k);
      if (!baseEnv) return null;
      const pid = `builtin-edit-${k}`;
      const latestBody = await fetchLatestBuiltinShaderBody(k);
      const latestHash = latestBody ? hashShaderText(latestBody) : "";
      const cleanName = baseEnv.name;
      const freshCfg = JSON.stringify({ ...baseEnv.defaultConfig, name: cleanName }, null, 2);
      let rec = await studioStore.getProject(pid);
      const staleStock = !!(rec && latestHash && rec.stockHash !== latestHash);
      if (!rec || staleStock) {
        if (staleStock) {
          registry.clearBuiltinOverride(k);
          engine?.unregisterCustomGpuEnv?.(pid);
          syncRegistryToWasm();
        }
        rec = await studioStore.saveProject({
          id: pid,
          name: cleanName,
          mode: "gpu-wgsl",
          source: latestBody,
          stockHash: latestHash,
          configJson: freshCfg,
          baseEnvKind: k,
          wasmBase64: null,
          isImportedWasm: false,
          built: false,
        });
        await syncStudioProjectsToWasm();
      } else {
        let freshSource = rec.source;
        if (!rec.built && latestBody) freshSource = latestBody;
        if (rec.name !== cleanName || rec.configJson !== freshCfg || rec.source !== freshSource || rec.stockHash !== latestHash) {
          rec = await studioStore.saveProject({
            ...rec,
            name: cleanName,
            configJson: freshCfg,
            source: freshSource,
            stockHash: latestHash || rec.stockHash || "",
          });
        }
      }
      return await this.openProject(rec.id);
    }
    return null;
  },

  async getOriginalSourceForProject(proj) {
    if (!proj) return null;
    if (proj.mode === "gpu-wgsl" && Number.isInteger(proj.baseEnvKind) && proj.baseEnvKind >= 0) {
      const k = proj.baseEnvKind;
      let orig = engine?.getBuiltinShaderSource?.(k)?.body || "";
      if (!orig && BUILTIN_SHADER_FILES[k]) {
        const resp = await fetch(`./shaders/${BUILTIN_SHADER_FILES[k]}.wgsl?v=${Date.now()}`, { cache: "no-store" });
        if (resp.ok) orig = await resp.text();
      }
      return orig || null;
    }
    if (proj.mode === "gpu-game") {
      const starter = STARTER_GPU_GAMES.find((g) => g.id === proj.id);
      if (starter) return starter.source;
      return STARTER_GPU_GAMES[0].source.replace(
        /name:\s*"[^"]*"/,
        `name: ${JSON.stringify(proj.name || "My RL Game")}`,
      );
    }
    if (!proj.isImportedWasm) {
      return STARTER_TARGET_CHASE_WAT;
    }
    return null;
  },

  async resetProjectSource(id) {
    const pid = id || currentStudioProjectId;
    const proj = pid ? await studioStore.getProject(pid) : null;
    if (!proj) return null;

    let origSource = null;
    let origCfg = proj.configJson || "{}";

    if (proj.mode === "gpu-wgsl" && Number.isInteger(proj.baseEnvKind) && proj.baseEnvKind >= 0) {
      const k = proj.baseEnvKind;
      const baseEnv = BUILTIN_ENVS.find((e) => e.envKind === k);
      origSource = engine?.getBuiltinShaderSource?.(k)?.body || "";
      if (!origSource && BUILTIN_SHADER_FILES[k]) {
        const resp = await fetch(`./shaders/${BUILTIN_SHADER_FILES[k]}.wgsl?v=${Date.now()}`, { cache: "no-store" });
        if (resp.ok) origSource = await resp.text();
      }
      if (baseEnv) origCfg = JSON.stringify({ ...baseEnv.defaultConfig, name: proj.name }, null, 2);
    } else if (proj.mode === "gpu-game") {
      const starter = STARTER_GPU_GAMES.find((g) => g.id === proj.id);
      if (starter) {
        origSource = starter.source;
        origCfg = "{}";
      } else {
        origSource = STARTER_GPU_GAMES[0].source.replace(
          /name:\s*"[^"]*"/,
          `name: ${JSON.stringify(proj.name || "My RL Game")}`,
        );
        origCfg = "{}";
      }
    } else if (!proj.isImportedWasm) {
      origSource = STARTER_TARGET_CHASE_WAT;
      origCfg = STARTER_TARGET_CHASE_CONFIG;
    }

    if (origSource == null) {
      setStudioStatus(0, "No original source available for this project.");
      return null;
    }

    const isBuiltinEdit = (proj.mode === "gpu-wgsl" && Number.isInteger(proj.baseEnvKind) && proj.id === `builtin-edit-${proj.baseEnvKind}`);
    const saved = await studioStore.saveProject({
      ...proj,
      source: origSource,
      stockHash: isBuiltinEdit ? hashShaderText(origSource) : (proj.stockHash || ""),
      configJson: origCfg,
      built: isBuiltinEdit ? false : !!proj.built,
    });
    await this.openProject(saved.id);
    if (isBuiltinEdit) {
      const k = proj.baseEnvKind;
      registry.clearBuiltinOverride(k);
      engine?.unregisterCustomGpuEnv?.(proj.id);
      syncRegistryToWasm();
      await syncStudioProjectsToWasm();
      if (activeEnvId === `builtin:${k}`) {
        await selectEnvById(`builtin:${k}`, training);
      }
    } else if (saved.mode === "gpu-game" || saved.mode === "gpu-wgsl") {
      if (engine?.ready && (activeEnvId === `custom-gpu:${saved.id}` || saved.built)) {
        await this.buildAndLoad(saved, { activate: activeEnvId === `custom-gpu:${saved.id}`, autoTrain: training });
      }
    }
    setStudioStatus(1, `Reset "${saved.name}" to original code.`);
    return saved;
  },

  async newGameAndOpen() {
    const rec = await this.newGpuGame();
    await this.buildAndLoad(rec, { activate: true, autoTrain: false });
    this.setOpen(true);
    return rec;
  },

  async openProject(id) {
    const proj = await studioStore.getProject(id);
    if (!proj) return null;
    currentStudioProjectId = proj.id;
    const wgslPrev = previewWgslForProject(proj);
    const baseSrc = await this.getOriginalSourceForProject(proj);
    wasm.ccall(
      'pw_studio_load_editor',
      null,
      ['string', 'string', 'string', 'number', 'string', 'string', 'string', 'number'],
      [
        proj.id,
        proj.name,
        proj.mode || 'gpu-game',
        Number.isInteger(proj.baseEnvKind) ? proj.baseEnvKind : -1,
        proj.source || '',
        proj.configJson || '{}',
        wgslPrev,
        proj.isImportedWasm ? 1 : 0,
      ],
    );
    if (wasm._pw_studio_set_base_source) {
      wasm.ccall('pw_studio_set_base_source', null, ['string'], [baseSrc || '']);
    }
    const kindHint = proj.mode === 'gpu-game'
      ? `${(proj.source || '').length} chars .puf.js -> WebGPU`
      : proj.mode === 'gpu-wgsl'
      ? `${(proj.source || '').length} chars WGSL (Forked Ocean GPU)`
      : proj.isImportedWasm
      ? 'imported .wasm'
      : `${(proj.source || '').length} chars WAT`;
    setStudioStatus(0, `Opened "${proj.name}" (${kindHint}). Press Ctrl+S or Run on GPU to train live!`);
    return proj;
  },

  async newGpuGame(name = null) {
    const id = 'gpu-' + Math.random().toString(36).slice(2, 8);
    const label = name || `My RL Game ${id.slice(-4)}`;
    const template = STARTER_GPU_GAMES[0].source.replace(
      /name:\s*"[^"]*"/,
      `name: ${JSON.stringify(label)}`,
    );
    const rec = await studioStore.saveProject({
      id,
      name: label,
      mode: 'gpu-game',
      source: template,
      configJson: '{}',
      baseEnvKind: -1,
      wasmBase64: null,
      isImportedWasm: false,
      built: false,
    });
    await syncStudioProjectsToWasm();
    await this.openProject(rec.id);
    setStudioStatus(1, `Created "${rec.name}" (.puf.js -> WebGPU). Edit & press Ctrl+S to train on GPU!`);
    return rec;
  },

  async newProject(name = null) {
    return this.newGpuGame(name);
  },

  async forkBuiltinEnv(envKind, { activate = true, autoTrain = true } = {}) {
    const k = Number(envKind);
    const baseEnv = BUILTIN_ENVS.find((e) => e.envKind === k);
    if (!baseEnv) throw new Error(`Unknown built-in env kind: ${k}`);
    let body = engine?.getBuiltinShaderSource?.(k)?.body || '';
    if (!body) {
      const fname = BUILTIN_SHADER_FILES[k];
      if (!fname) throw new Error(`No WGSL shader file for envKind=${k}`);
      const resp = await fetch(`./shaders/${fname}.wgsl?v=${Date.now()}`, { cache: 'no-store' });
      if (!resp.ok) throw new Error(`Failed to fetch ${fname}.wgsl (${resp.status})`);
      body = await resp.text();
    }
    const id = `fork-${k}-${Math.random().toString(36).slice(2, 6)}`;
    const label = `${baseEnv.name} (Fork)`;
    const header = `// Forked from built-in Ocean env: ${baseEnv.name} (envKind=${k})
// Tweak physics, rewards, speeds, or termination and press Ctrl+S to hot-reload on WebGPU!
`;
    const rec = await studioStore.saveProject({
      id,
      name: label,
      mode: 'gpu-wgsl',
      source: header + body,
      configJson: JSON.stringify({ ...baseEnv.defaultConfig, name: label }, null, 2),
      baseEnvKind: k,
      wasmBase64: null,
      isImportedWasm: false,
      built: false,
    });
    await syncStudioProjectsToWasm();
    await this.openProject(rec.id);
    if (engine?.ready && activate) {
      return await this.buildAndLoad(rec, { activate: true, autoTrain });
    }
    setStudioStatus(1, `Forked ${baseEnv.name} WGSL into Studio. Edit and click Run on GPU!`);
    return { project: rec };
  },

  async saveProject(rec) {
    const saved = await studioStore.saveProject(rec);
    await syncStudioProjectsToWasm();
    setStudioStatus(1, `Saved "${saved.name}" to IndexedDB.`);
    return saved;
  },

  async saveFromUI(id, name, source, configJson) {
    const existing = id ? await studioStore.getProject(id) : null;
    const mode = existing?.mode || 'gpu-game';
    const saved = await studioStore.saveProject({
      id: id || ('gpu-' + Math.random().toString(36).slice(2, 8)),
      name: name || existing?.name || 'Custom Game',
      mode,
      source: existing?.isImportedWasm ? (existing.source || '') : source,
      configJson,
      baseEnvKind: existing ? existing.baseEnvKind : -1,
      stockHash: existing?.stockHash || "",
      wasmBase64: existing?.wasmBase64 || null,
      isImportedWasm: !!existing?.isImportedWasm,
      built: !!existing?.built,
    });
    currentStudioProjectId = saved.id;
    await syncStudioProjectsToWasm();
    setStudioWgslPreview(previewWgslForProject(saved));
    setStudioStatus(1, `Saved "${saved.name}" to IndexedDB.`);
    return saved;
  },

  async deleteProject(id) {
    if (!id) return;
    if (linkedFileState?.projectId === id) this.unlinkLocalFile();
    await studioStore.deleteProject(id);
    registry.unregisterCustom(id);
    engine?.unregisterCustomGpuEnv?.(id);
    syncRegistryToWasm();
    const list = await syncStudioProjectsToWasm();
    if (activeEnvId === `custom:${id}` || activeEnvId === `custom-gpu:${id}`) {
      await selectEnvById('builtin:9', true);
    }
    if (list.length > 0) await this.openProject(list[0].id);
    setStudioStatus(0, `Deleted project "${id}".`);
  },

  async buildAndLoad(projectOrId, { activate = true, autoTrain = true } = {}) {
    const proj = typeof projectOrId === 'string'
      ? await studioStore.getProject(projectOrId)
      : projectOrId;
    if (!proj) throw new Error('Project not found');
    const mode = proj.mode || (proj.isImportedWasm ? 'wasm' : 'wat');

    if (mode === 'gpu-game' || mode === 'gpu-wgsl') {
      setStudioStatus(0, `Compiling "${proj.name}" -> WebGPU WGSL...`);
      try {
        const built = await buildAndValidateGpuProject(proj, engine);
        setStudioWgslPreview(built.wgslBody);
        const isBuiltinEdit = (built.mode === 'gpu-wgsl' && Number.isInteger(built.baseEnvKind) && proj.id === `builtin-edit-${built.baseEnvKind}`);
        const baseEnv = isBuiltinEdit ? BUILTIN_ENVS.find((e) => e.envKind === built.baseEnvKind) : null;
        const saved = await studioStore.saveProject({
          ...proj,
          mode: built.mode,
          name: isBuiltinEdit ? (baseEnv?.name || proj.name) : (built.config.name || proj.name),
          built: true,
        });
        const stockBody = isBuiltinEdit ? (engine.getBuiltinShaderSource?.(built.baseEnvKind)?.body || '') : '';
        const entry = isBuiltinEdit
          ? registry.setBuiltinOverride(built.baseEnvKind, {
              projectId: saved.id,
              customGpuKey: built.customGpuKey,
              spec: built.spec,
              fullWgsl: built.fullWgsl,
              wgslBody: built.wgslBody,
              config: built.config,
              rewardOnlyEdit: isRewardOnlyBuiltinEdit(built.wgslBody, stockBody),
            })
          : registry.registerCustomGpu({
              projectId: saved.id,
              name: saved.name,
              mode: built.mode,
              baseEnvKind: built.baseEnvKind,
              customGpuKey: built.customGpuKey,
              spec: built.spec,
              fullWgsl: built.fullWgsl,
              wgslBody: built.wgslBody,
              renderViewEnvs: built.renderViewEnvs,
              config: built.config,
            });
        syncRegistryToWasm();
        await syncStudioProjectsToWasm();
        const actStr = built.spec.isContinuous ? `${built.spec.logitsDim}D cont` : `${built.spec.logitsDim} disc`;
        const fieldsStr = built.stateFields?.length ? ` | ${built.stateFields.length} state vars` : '';
        setStudioStatus(
          1,
          `GPU Live (${built.compileMs.toFixed(1)}ms) | obs=${built.spec.obsDim} act=${actStr}${fieldsStr} | B=${built.config.totalAgents} | ${entry.executionLabel}`,
        );
        if (activate) {
          await activateCustomGpuEnv(entry, autoTrain);
        }
        return { project: saved, entry, built };
      } catch (err) {
        if (err?.wgslBody) setStudioWgslPreview(err.wgslBody);
        const msg = err?.message || String(err);
        setStudioStatus(2, `GPU Compile failed: ${msg}`);
        throw err;
      }
    }

    // Existing WAT / imported .wasm CPU Worker path
    setStudioStatus(0, `Compiling & validating "${proj.name}" in sandboxed worker...`);
    try {
      const built = await buildAndValidateProject(proj, { timeoutMs: 1500 });
      const saved = await studioStore.saveProject({ ...proj, name: built.config.name || proj.name, built: true });
      const entry = registry.registerCustom({
        projectId: saved.id,
        name: saved.name,
        wasmBytes: built.wasmBytes,
        config: built.config,
        meta: built.meta,
      });
      syncRegistryToWasm();
      await syncStudioProjectsToWasm();
      setStudioStatus(
        1,
        `Built ${built.meta.byteLength}B (${built.sourceKind}) | ABI v${built.meta.abiVersion} | obs=${built.meta.obsDim} act=${built.meta.actDim} state=${built.meta.stateBytes}B | ${entry.executionLabel}`,
      );
      if (activate) {
        await activateCustomEnv(entry, autoTrain);
      }
      return { project: saved, entry, meta: built.meta };
    } catch (err) {
      const msg = err?.message || String(err);
      setStudioStatus(2, `Build/Validation failed: ${msg}`);
      throw err;
    }
  },

  async saveDraftFromUI(id, name, source, configJson) {
    try {
      const existing = id ? await studioStore.getProject(id) : null;
      if (!existing || existing.isImportedWasm) return null;
      if (existing.source === source) return existing;
      return await studioStore.saveProject({
        ...existing,
        name: name || existing.name,
        source,
        configJson: configJson || existing.configJson,
      });
    } catch (_) {
      return null;
    }
  },

  async buildAndLoadFromUI(id, name, source, configJson) {
    if (liveCompileBusy) {
      liveCompilePending = { id, name, source, configJson };
      return null;
    }
    liveCompileBusy = true;
    try {
      const saved = await this.saveFromUI(id, name, source, configJson);
      trainingRequested = true;
      return await this.buildAndLoad(saved, { activate: true, autoTrain: true });
    } catch (err) {
      console.error('[Studio] buildAndLoadFromUI failed:', err);
      return null;
    } finally {
      liveCompileBusy = false;
      if (liveCompilePending) {
        const next = liveCompilePending;
        liveCompilePending = null;
        this.buildAndLoadFromUI(next.id, next.name, next.source, next.configJson);
      }
    }
  },

  async liveCompileFromUI(id, name, source, configJson) {
    if (!studioLiveReload) return null;
    if (liveCompileBusy) {
      liveCompilePending = { id, name, source, configJson };
      return null;
    }
    liveCompileBusy = true;
    try {
      const saved = await this.saveFromUI(id, name, source, configJson);
      const shouldActivate = (saved.mode === 'gpu-game' || saved.mode === 'gpu-wgsl')
        ? !!engine?.ready
        : (activeEnvId === `custom:${saved.id}`);
      await this.buildAndLoad(saved, { activate: shouldActivate, autoTrain: training });
    } catch (err) {
      setStudioStatus(2, `Live edit error: ${err?.message || err}`);
    } finally {
      liveCompileBusy = false;
      if (liveCompilePending) {
        const next = liveCompilePending;
        liveCompilePending = null;
        this.liveCompileFromUI(next.id, next.name, next.source, next.configJson);
      }
    }
  },

  unlinkLocalFile() {
    if (linkedFileState?.timer) clearInterval(linkedFileState.timer);
    linkedFileState = null;
    setStudioFileLinkUI(false, '');
    setStudioStatus(0, 'Unlinked local file.');
  },

  async _loadFileTextIntoStudio(filename, text) {
    const lower = String(filename || '').toLowerCase();
    const detectedMode = lower.endsWith('.wgsl') ? 'gpu-wgsl'
                       : lower.endsWith('.wat')  ? 'wat'
                                                 : 'gpu-game';
    const cur = currentStudioProjectId ? await studioStore.getProject(currentStudioProjectId) : null;
    let targetProj = cur;
    if (!cur || cur.isImportedWasm || cur.mode !== detectedMode) {
      const id = 'file-' + Math.random().toString(36).slice(2, 8);
      const cleanName = filename.replace(/\.(puf\.js|js|wgsl|wat)$/i, '');
      targetProj = await studioStore.saveProject({
        id,
        name: cleanName || 'Linked File',
        mode: detectedMode,
        source: text,
        configJson: '{}',
        baseEnvKind: -1,
        wasmBase64: null,
        isImportedWasm: false,
        built: false,
      });
      await syncStudioProjectsToWasm();
      await this.openProject(targetProj.id);
    } else {
      targetProj = await studioStore.saveProject({
        ...cur,
        source: text,
      });
      setStudioSourceText(text);
      setStudioWgslPreview(previewWgslForProject(targetProj));
    }
    if (studioLiveReload) {
      await this.buildAndLoad(targetProj, { activate: true, autoTrain: true });
    }
    return targetProj;
  },

  async linkLocalFile() {
    this.unlinkLocalFile();
    if (typeof window.showOpenFilePicker === 'function') {
      try {
        const [handle] = await window.showOpenFilePicker({
          multiple: false,
          types: [{
            description: 'PufferWeb RL Game / Shader (.puf.js, .js, .wgsl, .wat, .wasm)',
            accept: {
              'text/javascript': ['.puf.js', '.js'],
              'text/plain': ['.wgsl', '.wat'],
              'application/wasm': ['.wasm'],
            },
          }],
        });
        if (!handle) return;
        const file = await handle.getFile();
        if (file.name.toLowerCase().endsWith('.wasm')) {
          const buf = await file.arrayBuffer();
          await this.importWasmBytes(file.name, new Uint8Array(buf));
          return;
        }
        const text = await file.text();
        const proj = await this._loadFileTextIntoStudio(file.name, text);
        const state = {
          handle,
          name: file.name,
          lastModified: file.lastModified,
          projectId: proj.id,
          timer: null,
        };
        state.timer = setInterval(async () => {
          try {
            const f = await state.handle.getFile();
            if (f.lastModified !== state.lastModified) {
              state.lastModified = f.lastModified;
              const nextText = await f.text();
              const p = await studioStore.getProject(state.projectId);
              if (!p) { this.unlinkLocalFile(); return; }
              const updated = await studioStore.saveProject({ ...p, source: nextText });
              if (currentStudioProjectId === updated.id) {
                setStudioSourceText(nextText);
                setStudioWgslPreview(previewWgslForProject(updated));
              }
              if (studioLiveReload) {
                await this.buildAndLoad(updated, { activate: true, autoTrain: true });
                setStudioStatus(1, `Hot-reloaded "${state.name}" on GPU (${new Date().toLocaleTimeString()})`);
              }
            }
          } catch (err) {
            setStudioStatus(2, `File watch error (${state.name}): ${err?.message || err}`);
          }
        }, 600);
        linkedFileState = state;
        setStudioFileLinkUI(true, file.name);
        setStudioStatus(1, `Linked "${file.name}" — save in VS Code / Neovim to live-reload on GPU!`);
        return;
      } catch (err) {
        if (err?.name === 'AbortError') return;
        console.warn('[Studio] showOpenFilePicker fallback:', err);
      }
    }

    const inp = document.createElement('input');
    inp.type = 'file';
    inp.accept = '.puf.js,.js,.wgsl,.wat,.wasm';
    inp.onchange = async () => {
      const file = inp.files?.[0];
      if (!file) return;
      try {
        if (file.name.toLowerCase().endsWith('.wasm')) {
          const buf = await file.arrayBuffer();
          await this.importWasmBytes(file.name, new Uint8Array(buf));
        } else {
          const text = await file.text();
          await this._loadFileTextIntoStudio(file.name, text);
          setStudioStatus(1, `Loaded "${file.name}" into Studio & GPU! (Tip: Chrome/Edge supports live auto-watch via Link Local File.)`);
        }
      } catch (err) {
        setStudioStatus(2, `File load failed: ${err?.message || err}`);
      }
    };
    inp.click();
  },

  exportCurrentFile(id, name, mode, source) {
    const slug = String(name || id || 'game')
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-|-$/g, '') || 'game';
    const ext = mode === 'gpu-wgsl' ? '.wgsl' : mode === 'wat' ? '.wat' : '.puf.js';
    const filename = `${slug}${ext}`;
    const blob = new Blob([String(source || '')], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    setStudioStatus(1, `Exported "${filename}" — edit in VS Code/Neovim, then click Link Local File for live GPU reload!`);
  },

  async importWasmBytes(name, wasmBytes, configJson = null) {
    const bytes = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
    const id = 'wasm-' + Math.random().toString(36).slice(2, 8);
    const cleanName = (name || 'Imported Env').replace(/\.wasm$/i, '');
    const cfgStr = configJson || JSON.stringify({ ...JSON.parse(STARTER_TARGET_CHASE_CONFIG), name: cleanName }, null, 2);
    const proj = {
      id,
      name: cleanName,
      mode: 'wasm',
      source: '',
      watSource: '',
      configJson: cfgStr,
      baseEnvKind: -1,
      wasmBase64: bytesToBase64(bytes),
      isImportedWasm: true,
      built: false,
    };
    const res = await this.buildAndLoad(proj, { activate: true, autoTrain: true });
    await this.openProject(res.project.id);
    return res;
  },

  triggerImportWasm() {
    const inp = document.createElement('input');
    inp.type = 'file';
    inp.accept = '.wasm,application/wasm';
    inp.onchange = async () => {
      const file = inp.files?.[0];
      if (!file) return;
      try {
        const buf = await file.arrayBuffer();
        await this.importWasmBytes(file.name, new Uint8Array(buf));
      } catch (err) {
        setStudioStatus(2, `Import .wasm failed: ${err?.message || err}`);
      }
    };
    inp.click();
  },

  setOpen(open) {
    if (wasm?._pw_studio_set_open) wasm._pw_studio_set_open(open ? 1 : 0);
  },
};

// =========================================================================
// Cancellable Sobol Hyperparameter Sweep Runner (Unified Registry)
// =========================================================================
const SOBOL_BEST_KEY = 'pufferweb:sobol-best:v1';

// Per-environment solve criteria (early-stops each trial once solved)
const SWEEP_TARGETS = {
  0: { metric: 'score', threshold: 100,  minEpisodes: 3, defaultMaxEpochs: 150, desc: 'Target: mean score >= 100 (early-stops on solve)' },
  1: { metric: 'perf',  threshold: 0.75, minEpisodes: 3, defaultMaxEpochs: 80,  desc: 'Target: perf >= 75% (early-stops on solve)' },
  2: { metric: 'score', threshold: 150,  minEpisodes: 5, defaultMaxEpochs: 60,  desc: 'Target: mean score >= 150/200 (early-stops on solve)' },
  3: { metric: 'score', threshold: 10,   minEpisodes: 3, defaultMaxEpochs: 100, desc: 'Target: mean score >= 10 (early-stops on solve)' },
  4: { metric: 'perf',  threshold: 0.70, minEpisodes: 3, defaultMaxEpochs: 100, desc: 'Target: perf >= 70% (early-stops on solve)' },
  5: { metric: 'perf',  threshold: 0.65, minEpisodes: 3, defaultMaxEpochs: 100, desc: 'Target: perf >= 65% (early-stops on solve)' },
  8: { metric: 'score', threshold: 300,  minEpisodes: 3, defaultMaxEpochs: 120, desc: 'Target: mean score >= 300 (early-stops on solve)' },
  9: { metric: 'perf',  threshold: 0.65, minEpisodes: 3, defaultMaxEpochs: 100, desc: 'Target: perf >= 65% (early-stops on solve)' },
  11: { metric: 'score', threshold: 1000, minEpisodes: 3, defaultMaxEpochs: 100, desc: 'Target: mean score >= 1000 (early-stops on solve)' },
  13: { metric: 'perf',  threshold: 0.70, minEpisodes: 3, defaultMaxEpochs: 100, desc: 'Target: perf >= 70% (early-stops on solve)' },
};

function getSweepTarget(entry) {
  if (entry && entry.kind === 'gpu' && SWEEP_TARGETS[entry.envKind]) {
    return SWEEP_TARGETS[entry.envKind];
  }
  return { metric: 'perf', threshold: 0.75, minEpisodes: 3, defaultMaxEpochs: 60, desc: 'Target: perf >= 75% (early-stops on solve)' };
}

function isTrialSolved(meanScore, meanPerf, epCount, target) {
  if (!target || epCount < (target.minEpisodes || 1)) return false;
  return target.metric === 'score' ? meanScore >= target.threshold : meanPerf >= target.threshold;
}

// 5D Joe & Kuo (2008) Sobol direction numbers with per-laptop random digital shift
const SOBOL_DIRS = (() => {
  const specs = [
    null, // dim 0: van der Corput base 2
    { s: 1, a: 0, m: [1] },
    { s: 2, a: 1, m: [1, 3] },
    { s: 3, a: 1, m: [1, 3, 1] },
    { s: 3, a: 2, m: [1, 1, 1] },
  ];
  return specs.map((sp) => {
    const v = new Uint32Array(32);
    if (!sp) {
      for (let i = 0; i < 32; i++) v[i] = (1 << (31 - i)) >>> 0;
      return v;
    }
    for (let i = 0; i < sp.s; i++) v[i] = (sp.m[i] << (31 - i)) >>> 0;
    for (let i = sp.s; i < 32; i++) {
      let x = (v[i - sp.s] ^ (v[i - sp.s] >>> sp.s)) >>> 0;
      for (let k = 1; k < sp.s; k++) {
        if ((sp.a >>> (sp.s - 1 - k)) & 1) x = (x ^ v[i - k]) >>> 0;
      }
      v[i] = x >>> 0;
    }
    return v;
  });
})();

const sobolShift = crypto.getRandomValues(new Uint32Array(5));
let sobolIndex = 0;

function sampleSobol5D(n) {
  const out = new Float64Array(5);
  for (let d = 0; d < 5; d++) {
    const dirs = SOBOL_DIRS[d];
    let x = sobolShift[d];
    let bits = n >>> 0;
    let bit = 0;
    while (bits !== 0) {
      if (bits & 1) x = (x ^ dirs[bit]) >>> 0;
      bits >>>= 1;
      bit++;
    }
    out[d] = (x >>> 0) / 4294967296.0;
  }
  return out;
}

function logLerp(lo, hi, u) {
  const a = Math.log(Math.max(1e-7, lo));
  const b = Math.log(Math.max(1e-7, hi));
  return Math.exp(a + (b - a) * u);
}

function fmtParam(v) {
  if (!Number.isFinite(v)) return '0';
  if (v >= 0.1) return v.toFixed(3);
  if (v >= 0.001) return v.toPrecision(3);
  return v.toExponential(2);
}

function formatParamsLine(p) {
  return `lr=${fmtParam(p.learningRate)}  ent=${fmtParam(p.entCoef)}  clip=${fmtParam(p.clipCoef)}  gae=${p.gaeLambda.toFixed(3)}  vf=${fmtParam(p.vfCoef)}`;
}

function formatStepsShort(steps) {
  if (steps >= 1e6) return `${(steps / 1e6).toFixed(2)}M`;
  if (steps >= 1e3) return `${(steps / 1e3).toFixed(1)}K`;
  return String(Math.round(steps));
}

function sampleSobolHyperparams(entry, index) {
  const base = entry.defaultConfig || {};
  const u = sampleSobol5D(index);
  const baseLr = Math.max(1e-4, Number(base.learningRate) || 0.01);
  const baseEnt = Math.max(1e-5, Number(base.entCoef) || 0.005);
  const baseClip = Math.max(0.05, Number(base.clipCoef) || 0.2);
  const baseGae = Math.min(0.998, Math.max(0.65, Number(base.gaeLambda) || 0.95));
  const baseVf = Math.max(0.1, Number(base.vfCoef) || 1.0);

  const learningRate = logLerp(Math.max(1e-4, baseLr * 0.25), Math.min(0.25, baseLr * 3.0), u[0]);
  const entCoef = logLerp(Math.max(1e-5, baseEnt * 0.1), Math.min(0.15, Math.max(1e-4, baseEnt) * 8.0), u[1]);
  const clipLo = Math.max(0.05, baseClip * 0.5);
  const clipHi = Math.min(0.95, baseClip * 1.6);
  const clipCoef = clipLo + (clipHi - clipLo) * u[2];
  const gaeLo = Math.max(0.65, baseGae - 0.08);
  const gaeHi = Math.min(0.998, baseGae + 0.03);
  const gaeLambda = gaeLo + (gaeHi - gaeLo) * u[3];
  const vfCoef = logLerp(Math.max(0.1, baseVf * 0.4), Math.min(6.0, baseVf * 2.2), u[4]);

  return {
    learningRate,
    entCoef,
    clipCoef,
    gaeLambda,
    vfCoef,
    label: formatParamsLine({ learningRate, entCoef, clipCoef, gaeLambda, vfCoef }),
  };
}

let sobolBestByEnv = {};
try {
  const raw = JSON.parse(localStorage.getItem(SOBOL_BEST_KEY) || '{}');
  if (raw && typeof raw === 'object') sobolBestByEnv = raw;
} catch (_) {
  sobolBestByEnv = {};
}

function saveSobolBestMap() {
  try {
    localStorage.setItem(SOBOL_BEST_KEY, JSON.stringify(sobolBestByEnv));
  } catch (_) {}
}

const PROTEIN_HISTORY_KEY = 'pufferweb_protein_obs_v1';
function loadProteinHistory(envId) {
  try {
    const all = JSON.parse(localStorage.getItem(PROTEIN_HISTORY_KEY) || '{}');
    return all[envId] || null;
  } catch (_) {
    return null;
  }
}
function saveProteinHistory(envId, historyObj) {
  try {
    const all = JSON.parse(localStorage.getItem(PROTEIN_HISTORY_KEY) || '{}');
    if (!historyObj) delete all[envId];
    else all[envId] = historyObj;
    localStorage.setItem(PROTEIN_HISTORY_KEY, JSON.stringify(all));
  } catch (_) {}
}
function getProteinTrialScore(entry, tr) {
  const k = Number.isInteger(entry?.baseEnvKind) ? entry.baseEnvKind : entry?.envKind;
  if (k === 9 && tr.meanEpLen > 0) return tr.meanEpLen; // Dino true survival ticks
  if (k === 4 || k === 5) return tr.meanPerf * 100.0;   // Double Pendulum / Docking %
  return tr.meanScore;
}

function isBetterSweepResult(cand, cur, target) {
  if (!cur) return true;
  if (cand.solved && !cur.solved) return true;
  if (!cand.solved && cur.solved) return false;
  if (cand.solved && cur.solved) {
    if (Math.abs(cand.elapsedMs - cur.elapsedMs) > 1e-3) return cand.elapsedMs < cur.elapsedMs;
    return cand.totalSteps < cur.totalSteps;
  }
  if (target?.metric === 'perf') return cand.meanPerf > cur.meanPerf;
  return cand.meanScore > cur.meanScore;
}

function syncSweepBestToWasm(envId) {
  if (!wasm || !wasm._pw_sweep_set_best) return;
  const targetId = envId || sweepState.envId || activeEnvId;
  const entry = registry.get(targetId);
  const target = getSweepTarget(entry);
  const best = sobolBestByEnv[targetId] || null;
  if (!best) {
    wasm.ccall(
      'pw_sweep_set_best',
      null,
      ['number', 'number', 'string', 'string', 'string', 'string'],
      [0, 0, target.desc, '', '', ''],
    );
    return;
  }
  const sec = (best.elapsedMs * 1e-3).toFixed(2);
  const costStr = `${formatStepsShort(best.totalSteps)} steps (${best.epoch} ep)`;
  const scoreStr = `${best.meanScore.toFixed(1)} (${Math.round(best.meanPerf * 100)}%)`;
  const headline = best.solved
    ? `FASTEST SOLVE: ${sec}s  |  Cost: ${costStr}  |  Score: ${scoreStr}`
    : `BEST SO FAR (unsolved): Score ${scoreStr}  |  Cost: ${costStr} in ${sec}s`;
  const paramsLine = formatParamsLine(best.params);
  const jsonCfg = JSON.stringify({
    env: entry?.name || targetId,
    solved: !!best.solved,
    solveTimeSec: Number(sec),
    costSteps: best.totalSteps,
    costEpochs: best.epoch,
    score: Number(best.meanScore.toFixed(2)),
    perf: Number(best.meanPerf.toFixed(4)),
    sps: Math.round(best.sps || 0),
    hyperparams: {
      learningRate: Number(best.params.learningRate.toPrecision(6)),
      entCoef: Number(best.params.entCoef.toPrecision(6)),
      clipCoef: Number(best.params.clipCoef.toPrecision(5)),
      gaeLambda: Number(best.params.gaeLambda.toPrecision(5)),
      vfCoef: Number(best.params.vfCoef.toPrecision(5)),
    },
  }, null, 2);
  wasm.ccall(
    'pw_sweep_set_best',
    null,
    ['number', 'number', 'string', 'string', 'string', 'string'],
    [1, best.solved ? 1 : 0, target.desc, headline, paramsLine, jsonCfg],
  );
}

const sweepController = {
  getState() {
    const eid = sweepState.envId || activeEnvId;
    return {
      running: sweepState.running,
      envId: eid,
      summary: sweepState.summary,
      best: sobolBestByEnv[eid] ? { ...sobolBestByEnv[eid], params: { ...sobolBestByEnv[eid].params } } : null,
      trials: sweepState.trials.map((t) => ({ ...t })),
    };
  },

  setOpen(open) {
    if (open && !sweepState.running) {
      sweepState.envId = sweepState.envId || activeEnvId;
      syncSweepBestToWasm(sweepState.envId);
      syncSweepToWasm();
    }
    if (wasm?._pw_sweep_set_open) wasm._pw_sweep_set_open(open ? 1 : 0);
  },

  onSelectEnv(envId) {
    if (sweepState.running) return;
    const targetId = envId || activeEnvId;
    sweepState.envId = targetId;
    const entry = registry.get(targetId);
    const hist = loadProteinHistory(targetId);
    const nHist = hist?.succ?.length || 0;
    if (sweepState.trials.length === 0) {
      sweepState.summary = entry
        ? `Protein ready on ${entry.name} (${entry.executionLabel})${nHist > 0 ? ` — ${nHist} saved obs` : ' — 5 Sobol warmup -> Dual-GP Pareto'}.`
        : 'Ready. Pick an environment and press Start Protein.';
    }
    syncSweepBestToWasm(targetId);
    syncSweepToWasm();
  },

  clearBest(envId) {
    const targetId = envId || sweepState.envId || activeEnvId;
    delete sobolBestByEnv[targetId];
    saveSobolBestMap();
    saveProteinHistory(targetId, null);
    sweepState.summary = 'Cleared saved best & Protein GP history for this environment.';
    syncSweepBestToWasm(targetId);
    syncSweepToWasm();
  },

  async applyBest(envId) {
    if (sweepState.running) return false;
    const targetId = envId || sweepState.envId || activeEnvId;
    const best = sobolBestByEnv[targetId];
    const entry = registry.get(targetId);
    if (!best || !entry) return false;
    const p = best.params;
    if (entry.kind === 'gpu' && !entry.customGpuKey) {
      if (wasm?._pw_apply_hyperparams) {
        wasm._pw_apply_hyperparams(
          entry.envKind,
          p.learningRate,
          p.entCoef,
          p.clipCoef,
          p.gaeLambda,
          p.vfCoef,
        );
      }
      wasmLog(`Applied best Sobol hyperparams to ${entry.name}: ${formatParamsLine(p)} (press Train to run)`);
      sweepState.summary = `Applied best config to ${entry.name}. Press Train when ready.`;
      syncSweepToWasm();
      return true;
    }
    entry.defaultConfig = { ...entry.defaultConfig, ...p };
    await selectEnvById(targetId, false);
    wasmLog(`Applied best Sobol hyperparams to ${entry.name}: ${formatParamsLine(p)} (press Train to run)`);
    sweepState.summary = `Applied best config to ${entry.name}. Press Train when ready.`;
    syncSweepToWasm();
    return true;
  },

  cancel() {
    if (!sweepState.running) return;
    sweepState.abort = true;
    sweepState.summary = 'Stopping sweep...';
    if (sweepState.activePool) {
      try { sweepState.activePool.destroy(); } catch (_) {}
      sweepState.activePool = null;
    }
    syncSweepToWasm();
  },

  startProteinFromUI(envId, numTrials = 12, maxEpochs = 0) {
    const targetId = envId || sweepState.envId || activeEnvId;
    const entry = registry.get(targetId);
    if (!entry) return Promise.reject(new Error(`Sweep env not found: ${targetId}`));
    const target = getSweepTarget(entry);
    const nTrials = Math.max(1, Math.min(100, Number(numTrials) || 12));
    const epLimit = (Number(maxEpochs) > 0) ? Math.min(500, Number(maxEpochs) | 0) : target.defaultMaxEpochs;
    return this.start({ envId: targetId, numTrials: nTrials, useProtein: true, epochsPerTrial: epLimit, autoResume: false, stopOnSolve: true });
  },

  startSobolFromUI(envId, numTrials = 12, maxEpochs = 0) {
    return this.startProteinFromUI(envId, numTrials, maxEpochs);
  },

  async start({ envId, trials = null, numTrials = 12, useProtein = true, epochsPerTrial = 0, autoResume = false, stopOnSolve = true, numRandomSamples = 5 } = {}) {
    if (sweepState.running) {
      throw new Error('Sweep already running');
    }
    const targetId = envId || sweepState.envId || activeEnvId;
    const entry = registry.get(targetId);
    if (!entry) throw new Error(`Sweep env not found in registry: ${targetId}`);
    const target = getSweepTarget(entry);
    const epTarget = (Number(epochsPerTrial) > 0) ? (Number(epochsPerTrial) | 0) : target.defaultMaxEpochs;

    const wasTraining = training;
    const prevEnvId = activeEnvId;
    await pauseMainLoop();
    gpuBusy = true;

    const adaptiveProtein = useProtein && !(trials && trials.length > 0);
    const totalTrials = adaptiveProtein
      ? Math.max(1, Math.min(100, Number(numTrials) || 12))
      : Math.max(1, trials.length);

    let protein = null;
    if (adaptiveProtein) {
      const spaces = buildPpoSweepSpaces(entry.defaultConfig || {});
      protein = new ProteinSweep(spaces, {
        numRandomSamples: Math.max(2, Math.min(numRandomSamples, Math.max(2, Math.floor(totalTrials * 0.45)))),
      });
      const prevHist = loadProteinHistory(entry.id);
      if (prevHist) protein.importHistory(prevHist);
    }

    const execBackend = (entry.kind === 'wasm-worker')
      ? 'Wasm Worker'
      : (engine?.backendKind === 'webgl2' ? 'WebGL2 + SIMD' : engine?.backendKind === 'wasm-simd' ? 'WASM SIMD' : (engine?.ready ? 'WebGPU' : 'WASM SIMD'));

    sweepState = {
      running: true,
      abort: false,
      envId: entry.id,
      protein,
      summary: adaptiveProtein
        ? `Protein GP (${execBackend}): 0/${totalTrials} on ${entry.name} (${protein.succ.length} prior obs)...`
        : `Sweep (${execBackend}): 0/${totalTrials} on ${entry.name}...`,
      trials: [],
      activePool: null,
    };
    syncSweepBestToWasm(entry.id);
    syncSweepToWasm();
    sendTelemetry();

    try {
      for (let i = 0; i < totalTrials; i++) {
        if (sweepState.abort) break;

        let spec, sug = null;
        if (adaptiveProtein) {
          sug = protein.suggest();
          const tag = sug.isRandom ? '[Sobol]' : '[Protein]';
          spec = {
            ...sug.params,
            label: `${tag} ${formatParamsLine(sug.params)}`,
          };
        } else {
          spec = trials[i];
        }

        const tr = {
          index: i,
          isProtein: !!(sug && !sug.isRandom),
          predScore: sug ? sug.predictedScore : NaN,
          predCost: sug ? sug.predictedCost : NaN,
          label: spec.label || formatParamsLine({
            learningRate: spec.learningRate ?? entry.defaultConfig.learningRate,
            entCoef: spec.entCoef ?? entry.defaultConfig.entCoef,
            clipCoef: spec.clipCoef ?? entry.defaultConfig.clipCoef,
            gaeLambda: spec.gaeLambda ?? entry.defaultConfig.gaeLambda,
            vfCoef: spec.vfCoef ?? entry.defaultConfig.vfCoef,
          }),
          params: {
            learningRate: spec.learningRate ?? entry.defaultConfig.learningRate,
            entCoef: spec.entCoef ?? entry.defaultConfig.entCoef,
            clipCoef: spec.clipCoef ?? entry.defaultConfig.clipCoef,
            gaeLambda: spec.gaeLambda ?? entry.defaultConfig.gaeLambda,
            vfCoef: spec.vfCoef ?? entry.defaultConfig.vfCoef,
            totalAgents: spec.totalAgents,
          },
          status: 'running',
          solved: false,
          earlyStopped: false,
          epoch: 0,
          epochsTarget: Math.max(1, epTarget),
          totalSteps: 0,
          meanScore: 0,
          meanPerf: 0,
          meanEpLen: 0,
          trueScore: 0,
          sps: 0,
          elapsedMs: 0,
          finalLossVf: 0,
          error: '',
        };
        sweepState.trials.push(tr);

        const modeStr = sug
          ? (sug.isRandom
              ? `Protein Sobol warmup ${i + 1}/${totalTrials}`
              : `Protein GP ${i + 1}/${totalTrials} (obs=${sug.nGpObs} pareto=${sug.nPareto} pred=${sug.predictedScore.toFixed(1)}@${sug.predictedCost.toFixed(1)}s)`)
          : `Trial ${i + 1}/${totalTrials}`;
        sweepState.summary = `${modeStr} [${execBackend}] — ${entry.name}`;
        syncSweepToWasm();

        const tStart = performance.now();
        try {
          if (entry.kind === 'wasm-worker') {
            await this._runCustomTrial(entry, tr, tStart, target, stopOnSolve, protein);
          } else {
            await this._runBuiltinTrial(entry, tr, tStart, target, stopOnSolve, protein);
          }
          if (sweepState.abort) {
            tr.status = tr.solved ? 'SOLVED' : 'stopped';
          } else if (tr.earlyStopped) {
            tr.status = 'pruned';
          } else {
            tr.status = tr.solved ? 'SOLVED' : 'done';
          }
        } catch (err) {
          if (sweepState.abort) {
            tr.status = 'stopped';
          } else {
            tr.status = 'error';
            tr.error = err?.message || String(err);
          }
        }
        tr.elapsedMs = Math.max(0.1, performance.now() - tStart);
        tr.sps = tr.totalSteps / (tr.elapsedMs * 1e-3);
        tr.trueScore = getProteinTrialScore(entry, tr);

        // Observe trial outcome in Protein GP + persist to localStorage
        if (protein && sug && tr.epoch > 0) {
          const isFailure = (tr.status === 'error') || !Number.isFinite(tr.trueScore);
          protein.observe(sug.normParams, tr.trueScore, tr.elapsedMs * 1e-3, isFailure);
          saveProteinHistory(entry.id, protein.exportHistory());
        }

        if (tr.epoch > 0 && tr.status !== 'error') {
          const cand = {
            solved: tr.solved,
            elapsedMs: tr.elapsedMs,
            totalSteps: tr.totalSteps,
            epoch: tr.epoch,
            meanScore: tr.trueScore,
            meanPerf: tr.meanPerf,
            sps: tr.sps,
            params: {
              learningRate: tr.params.learningRate,
              entCoef: tr.params.entCoef,
              clipCoef: tr.params.clipCoef,
              gaeLambda: tr.params.gaeLambda,
              vfCoef: tr.params.vfCoef,
            },
          };
          if (isBetterSweepResult(cand, sobolBestByEnv[entry.id], target)) {
            sobolBestByEnv[entry.id] = cand;
            saveSobolBestMap();
            if (tr.solved) tr.status = '*SOLVED';
            syncSweepBestToWasm(entry.id);
          }
        }
        syncSweepToWasm();
        sendTelemetry();
      }

      const solvedCount = sweepState.trials.filter((t) => t.solved).length;
      const doneCount = sweepState.trials.filter((t) => t.status !== 'pending' && t.status !== 'stopped' && t.status !== 'error').length;
      const paretoN = protein ? protein.getParetoIndices().length : 0;
      const totalObs = protein ? protein.succ.length : doneCount;
      const best = sobolBestByEnv[entry.id];
      if (sweepState.abort) {
        sweepState.summary = `Stopped after ${doneCount}/${totalTrials} trial(s) (obs=${totalObs}, pareto=${paretoN}).`;
      } else if (best?.solved) {
        sweepState.summary = `Protein done: ${solvedCount}/${totalTrials} solved | Pareto=${paretoN} (obs=${totalObs}) | Best: ${(best.elapsedMs * 1e-3).toFixed(2)}s`;
      } else if (best) {
        sweepState.summary = `Protein done (${doneCount}/${totalTrials}) | Pareto=${paretoN} (obs=${totalObs}) | Best True Score: ${best.meanScore.toFixed(1)}`;
      } else {
        sweepState.summary = `Finished (${doneCount}/${totalTrials} completed).`;
      }
    } finally {
      if (sweepState.activePool) {
        try { sweepState.activePool.destroy(); } catch (_) {}
        sweepState.activePool = null;
      }
      sweepState.running = false;
      gpuBusy = false;
      syncSweepBestToWasm(entry.id);
      syncSweepToWasm();

      // Restore main engine cleanly (never auto-start main training unless autoResume was explicitly requested)
      if ((prevEnvId.startsWith('builtin:') || prevEnvId.startsWith('custom-gpu:')) && useWebGPU && engine?.ready && curCfg) {
        try { engine.configure(curCfg); } catch (_) {}
      } else if (prevEnvId.startsWith('custom:') && activeCustomPool && activeCustomCfg) {
        try {
          initWasmExtTrainer(activeCustomPool.meta.obsDim, activeCustomPool.meta.actDim, activeCustomCfg);
          const resetRes = await activeCustomPool.reset(activeCustomCfg.seed, Math.min(16, activeCustomCfg.totalAgents));
          new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_obs_ptr(), activeCustomCfg.totalAgents * activeCustomPool.meta.obsDim).set(resetRes.obs);
          new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_rew_ptr(), activeCustomCfg.totalAgents).fill(0);
          new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_term_ptr(), activeCustomCfg.totalAgents).fill(0);
        } catch (_) {}
      }
      sendTelemetry();
      if (autoResume && wasTraining && !sweepState.abort) {
        window.__pufferweb.setTraining(true);
      }
    }
    return this.getState();
  },

  async _runCustomTrial(entry, tr, tStart, target, stopOnSolve, protein = null) {
    const cfg = parseProjectConfig({ ...entry.defaultConfig, ...tr.params }, entry.name);
    const pool = new SandboxedEnvPool('./env_worker.js', 1500);
    sweepState.activePool = pool;
    try {
      const loaded = await pool.load(entry.wasmBytes, {
        numEnvs: cfg.totalAgents,
        seed: (cfg.seed || 42) + tr.index * 17,
        renderCount: 0,
      });
      initWasmExtTrainer(loaded.obsDim, loaded.actDim, cfg);
      new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_obs_ptr(), cfg.totalAgents * loaded.obsDim).set(loaded.obs);
      new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_rew_ptr(), cfg.totalAgents).fill(0);
      new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_term_ptr(), cfg.totalAgents).fill(0);

      const B = cfg.totalAgents;
      const T = cfg.horizon;
      const obsDim = loaded.obsDim;
      let totalSteps = 0;

      for (let ep = 0; ep < tr.epochsTarget; ep++) {
        if (sweepState.abort) break;
        let sumScore = 0, sumPerf = 0, epCount = 0;
        for (let t = 0; t < T; t++) {
          if (sweepState.abort) break;
          wasm._pw_ext_rollout_step(t);
          const acts = new Int32Array(wasm.HEAP32.buffer, wasm._pw_ext_act_ptr(), B);
          const stepRes = await pool.stepBatch(acts, 0);
          if (sweepState.abort) break;
          new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_obs_ptr(), B * obsDim).set(stepRes.obs);
          new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_rew_ptr(), B).set(stepRes.rewards);
          new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_term_ptr(), B).set(stepRes.terminals);
          sumScore += stepRes.stats[0];
          sumPerf += stepRes.stats[1];
          epCount += stepRes.stats[3];
        }
        if (sweepState.abort) break;
        wasm._pw_ext_train_epoch();
        const losses = new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_losses_ptr(), 8);
        totalSteps += B * T;
        tr.epoch = ep + 1;
        tr.totalSteps = totalSteps;
        if (epCount > 0) {
          tr.meanScore = sumScore / epCount;
          tr.meanPerf = sumPerf / epCount;
        }
        tr.finalLossVf = losses[1];
        tr.elapsedMs = Math.max(0.1, performance.now() - tStart);
        tr.sps = totalSteps / (tr.elapsedMs * 1e-3);
        if (isTrialSolved(tr.meanScore, tr.meanPerf, epCount, target)) {
          tr.solved = true;
          syncSweepToWasm();
          if (stopOnSolve) break;
        }
        syncSweepToWasm();
        await new Promise((r) => setTimeout(r, 0));
      }
    } finally {
      pool.destroy();
      if (sweepState.activePool === pool) sweepState.activePool = null;
    }
  },

  async _runBuiltinTrial(entry, tr, tStart, target, stopOnSolve, protein = null) {
    const base = { ...entry.defaultConfig, ...tr.params };
    const useGpu = (useWebGPU || entry.kind === 'gpu-custom') && !!engine?.ready;
    if (entry.kind === 'gpu-custom' && !engine?.ready) {
      throw new Error('WebGPU unavailable for custom GPU sweep');
    }

    const defaultB = useGpu ? (base.totalAgents || 1024) : Math.min(256, base.totalAgents || 128);
    const B = Math.max(16, Math.min(4096, Number(tr.params.totalAgents || defaultB)));
    const T = base.horizon || 32;
    const defaultMb = useGpu ? (base.minibatchSize || Math.min(16384, B * T)) : Math.min(2048, B * T);
    const mb = Math.max(T, Math.min(B * T, defaultMb));
    const trialCfg = {
      ...base,
      envKind: entry.envKind,
      customGpuKey: entry.customGpuKey || null,
      totalAgents: B,
      horizon: T,
      minibatchSize: mb,
      seed: ((base.seed || 73) + tr.index * 97 + (sobolIndex & 0xfff)) >>> 0,
      minLrRatio: 0.0,
      annealLr: true,
      vtraceRhoClip: 1.0,
      vtraceCClip: 1.0,
    };

    if (useGpu) {
      engine.configure(trialCfg);
      if (!engine.hasCachedTune()) {
        await engine.autotune();
      }
      let totalSteps = 0;
      let lastYield = performance.now();
      for (let ep = 0; ep < tr.epochsTarget; ep++) {
        if (sweepState.abort) break;
        const res = await engine.stepEpoch();
        totalSteps += res.stepsThisEpoch;
        tr.epoch = ep + 1;
        tr.totalSteps = totalSteps;
        const epCount = res.stats[3];
        if (epCount > 0) {
          tr.meanScore = res.stats[0] / epCount;
          tr.meanPerf = res.stats[1] / epCount;
          tr.meanEpLen = res.stats[2] / epCount;
          tr.trueScore = getProteinTrialScore(entry, tr);
        }
        const cnt = Math.max(1, res.losses[8]);
        tr.finalLossVf = res.losses[1] / cnt;
        tr.elapsedMs = Math.max(0.1, performance.now() - tStart);
        tr.sps = totalSteps / (tr.elapsedMs * 1e-3);
        if (isTrialSolved(tr.meanScore, tr.meanPerf, epCount, target)) {
          tr.solved = true;
          syncSweepToWasm();
          if (stopOnSolve) break;
        }
        if (protein && epCount > 0 && ep >= 4 && protein.shouldStop(tr.trueScore, tr.elapsedMs * 1e-3)) {
          tr.earlyStopped = true;
          syncSweepToWasm();
          break;
        }
        const now = performance.now();
        if (now - lastYield >= 32 || ep === tr.epochsTarget - 1) {
          lastYield = now;
          syncSweepToWasm();
          await new Promise((r) => setTimeout(r, 0));
        }
      }
    } else {
      wasm._pw_ext_init_builtin(
        entry.envKind, B, T, trialCfg.hiddenSize, trialCfg.numLayers, mb,
        trialCfg.replayRatio, trialCfg.learningRate, trialCfg.gamma, trialCfg.gaeLambda,
        trialCfg.clipCoef, trialCfg.vfCoef, trialCfg.vfClipCoef, trialCfg.maxGradNorm,
        trialCfg.entCoef, trialCfg.momentum, trialCfg.vtrace ? 1 : 0, trialCfg.totalTimesteps, trialCfg.seed,
      );
      let totalSteps = 0;
      for (let ep = 0; ep < tr.epochsTarget; ep++) {
        if (sweepState.abort) break;
        wasm._pw_ext_step_builtin();
        const stats = new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_stats_ptr(), 4);
        const losses = new Float32Array(wasm.HEAPF32.buffer, wasm._pw_ext_losses_ptr(), 8);
        totalSteps += B * T;
        tr.epoch = ep + 1;
        tr.totalSteps = totalSteps;
        const epCount = stats[3];
        if (epCount > 0) {
          tr.meanScore = stats[0] / epCount;
          tr.meanPerf = stats[1] / epCount;
          tr.meanEpLen = stats[2] / epCount;
          tr.trueScore = getProteinTrialScore(entry, tr);
        }
        tr.finalLossVf = losses[1];
        tr.elapsedMs = Math.max(0.1, performance.now() - tStart);
        tr.sps = totalSteps / (tr.elapsedMs * 1e-3);
        if (isTrialSolved(tr.meanScore, tr.meanPerf, epCount, target)) {
          tr.solved = true;
          syncSweepToWasm();
          if (stopOnSolve) break;
        }
        syncSweepToWasm();
        await new Promise((r) => setTimeout(r, 0));
      }
    }
  },
};

// =========================================================================
// Parity & Benchmark (existing built-in GPU checks)
// =========================================================================
async function runParity(envKind = 2) {
  if (!engine?.ready) {
    wasm.ccall('pw_set_parity_result', null, ['number', 'number', 'number', 'string'], [0, -1, -1, 'WebGPU unavailable']);
    return;
  }
  await pauseMainLoop();
  gpuBusy = true;
  try {
    const r = await engine.runParityTest(wasm, envKind);
    lastParity = { ...r, ts: new Date().toISOString() };
    const summary = `wDiff=${r.maxWeightDiff.toExponential(2)} lDiff=${r.maxLossDiff.toExponential(2)}`;
    wasm.ccall('pw_set_parity_result', null, ['number', 'number', 'number', 'string'],
      [r.pass ? 1 : 0, r.maxWeightDiff, r.maxLossDiff, summary]);
    await sendTelemetry();
    return r;
  } catch (err) {
    reportError('parity-test', err?.stack || String(err));
    wasm.ccall('pw_set_parity_result', null, ['number', 'number', 'number', 'string'], [0, -1, -1, String(err)]);
  } finally {
    gpuBusy = false;
  }
}

async function runBench(durationMs = 5000) {
  if (!engine?.ready) {
    wasmLog('Bench skipped: WebGPU not available.');
    return;
  }
  await pauseMainLoop();
  gpuBusy = true;

  wasmLog(`Starting ${durationMs}ms WebGPU benchmark (B=${curCfg.totalAgents}, T=${curCfg.horizon}, H=${curCfg.hiddenSize}, L=${curCfg.numLayers})...`);
  try {
    if (!engine.cfg) configureGpuTrainer();
    await engine.stepEpoch();
    await engine.stepEpoch();
    const t0 = performance.now();
    let steps = 0, epochs = 0, rollMs = 0, trMs = 0, gapMs = 0;
    let profDetailed = false, profPasses = 0;
    const profSum = new Float64Array(PROFILE_KEYS.length);
    let inFlight = engine.enqueueEpoch();
    let prevT = t0;
    while (performance.now() - t0 < durationMs) {
      const nextJob = engine.enqueueEpoch();
      const res = await engine.finishEpoch(inFlight, prevT);
      prevT = performance.now();
      inFlight = nextJob;
      steps += res.stepsThisEpoch;
      epochs += 1;
      rollMs += res.rolloutMs;
      trMs += res.trainMs;
      gapMs += res.profileGpuGapMs || 0;
      profDetailed = !!res.profileDetailed;
      profPasses = res.profilePassCount || 0;
      if (res.profile) {
        for (let i = 0; i < PROFILE_KEYS.length; i++) profSum[i] += res.profile[i];
      }
    }
    if (inFlight) {
      const res = await engine.finishEpoch(inFlight, prevT);
      steps += res.stepsThisEpoch;
      epochs += 1;
      rollMs += res.rolloutMs;
      trMs += res.trainMs;
      gapMs += res.profileGpuGapMs || 0;
      profDetailed = !!res.profileDetailed;
      profPasses = res.profilePassCount || 0;
      if (res.profile) {
        for (let i = 0; i < PROFILE_KEYS.length; i++) profSum[i] += res.profile[i];
      }
    }
    const sec = (performance.now() - t0) * 1e-3;
    const sps = steps / sec;
    const avgProfile = { detailed: profDetailed, passCount: profPasses, avgGpuGapMs: gapMs / epochs };
    const avgProfF32 = new Float32Array(PROFILE_KEYS.length);
    for (let i = 0; i < PROFILE_KEYS.length; i++) {
      avgProfile[PROFILE_KEYS[i]] = profSum[i] / epochs;
      avgProfF32[i] = profSum[i] / epochs;
    }
    if (wasm._pw_profile_ptr) {
      const pPtr = wasm._pw_profile_ptr();
      new Float32Array(wasm.HEAPF32.buffer, pPtr, PROFILE_KEYS.length).set(avgProfF32);
      wasm._pw_push_profile(profDetailed ? 1 : 0, profPasses, gapMs / epochs);
    }
    lastBench = {
      ts: new Date().toISOString(),
      config: { ...curCfg },
      profileKernels: !!engine.profileKernels,
      epochs, steps, sec, sps,
      avgRolloutMs: rollMs / epochs,
      avgTrainMs: trMs / epochs,
      avgEpochMs: (sec * 1000) / epochs,
      avgProfile,
    };
    const topStr = profDetailed
      ? ' | ' + PROFILE_KEYS
          .map((k, i) => [k, avgProfF32[i]])
          .sort((a, b) => b[1] - a[1])
          .slice(0, 3)
          .map(([k, v]) => `${k}:${v.toFixed(2)}ms`)
          .join(' ')
      : '';
    wasmLog(`BENCH PASS: ${Math.round(sps).toLocaleString()} SPS | ${epochs} epochs (${(sec * 1000 / epochs).toFixed(2)} ms/ep, R:${(rollMs / epochs).toFixed(2)}ms T:${(trMs / epochs).toFixed(2)}ms${topStr})`);
    await sendTelemetry();
  } catch (err) {
    reportError('benchmark', err?.stack || String(err));
  } finally {
    gpuBusy = false;
  }
}

function configureGpuTrainer() {
  engine.configure(curCfg);
  if (engine.initWeightsCPU) {
    pushCheckpointToWasm(0, 0, 0, engine.initWeightsCPU);
    pushCheckpointToWasm(3, 0, 0, engine.initWeightsCPU);
  }
}

window.__pufferweb = {
  configure(cfg) {
    if (activeCustomPool) {
      activeCustomPool.destroy();
      activeCustomPool = null;
      activeCustomCfg = null;
    }
    trainingDone = false;
    if (wasm?._pw_set_training_done) wasm._pw_set_training_done(0);
    activeEnvId = `builtin:${cfg.envKind}`;
    curCfg = {
      envKind: cfg.envKind,
      totalAgents: cfg.totalAgents,
      horizon: cfg.horizon,
      hiddenSize: cfg.hiddenSize,
      numLayers: cfg.numLayers,
      minibatchSize: cfg.minibatchSize,
      replayRatio: cfg.replayRatio,
      learningRate: cfg.learningRate,
      minLrRatio: 0.0,
      annealLr: true,
      gamma: cfg.gamma,
      gaeLambda: cfg.gaeLambda,
      clipCoef: cfg.clipCoef,
      vfCoef: cfg.vfCoef,
      vfClipCoef: cfg.vfClipCoef,
      maxGradNorm: cfg.maxGradNorm,
      entCoef: cfg.entCoef,
      momentum: cfg.momentum,
      vtrace: cfg.vtrace,
      vtraceRhoClip: 1.0,
      vtraceCClip: 1.0,
      resetEveryHorizon: !!cfg.resetEveryHorizon,
      totalTimesteps: cfg.totalTimesteps,
      seed: cfg.seed,
    };
    useWebGPU = !!cfg.useWebGPU && !!engine?.ready;
    pushRunBudgetToWasm(curCfg.envKind, curCfg);
    lastMetrics = { ...lastMetrics, epoch: 0, totalSteps: 0, sps: 0, peakSps: 0 };
    spsWindow = [];
    const mySeq = ++cfgSeq;
    const wantTrain = trainingRequested && (cfg.autoTrain !== undefined ? !!cfg.autoTrain : training);
    cfgPending++;
    const applyCfg = async () => {
      try {
        await pauseMainLoop();
        if (mySeq !== cfgSeq) return;
        gpuBusy = true;
        try {
          if (useWebGPU && engine?.ready) {
            if (engine.cfg || wantTrain) configureGpuTrainer();
            const envLabel = registry.get(`builtin:${curCfg.envKind}`)?.name || `env#${curCfg.envKind}`;
            wasmLog(`Configured WebGPU: env=${envLabel} B=${curCfg.totalAgents} T=${curCfg.horizon} H=${curCfg.hiddenSize} L=${curCfg.numLayers} mb=${curCfg.minibatchSize} params=${engine.nParams}`);
          } else {
            const envLabel = registry.get(`builtin:${curCfg.envKind}`)?.name || `env#${curCfg.envKind}`;
            wasmLog(`Configured WASM CPU: env=${envLabel} B=${curCfg.totalAgents} T=${curCfg.horizon}`);
          }
        } catch (err) {
          reportError('configure', err?.stack || String(err));
        } finally {
          gpuBusy = false;
        }
        if (trainingRequested && wantTrain && mySeq === cfgSeq) {
          training = true;
          wasm._pw_set_training_flag(1);
          if (useWebGPU && engine?.ready) gpuTrainLoop();
        }
        sendTelemetry();
      } finally {
        cfgPending = Math.max(0, cfgPending - 1);
      }
    };
    applyCfg();
  },

  selectEnv: selectEnvById,
  registry: {
    list: () => registry.list().map((e) => ({
      id: e.id, name: e.name, kind: (e.kind === 'gpu' && e.edited) ? 'gpu-edited' : e.kind,
      edited: !!e.edited, executionLabel: e.executionLabel,
      obsDim: e.obsDim, actDim: e.actDim, envKind: e.envKind,
    })),
    get: (id) => registry.get(id),
    activeId: () => activeEnvId,
  },
  studio: studioController,
  sweep: sweepController,

  async probeSandboxWasm(wasmBytes, timeoutMs = 400) {
    const pool = new SandboxedEnvPool('./env_worker.js', timeoutMs);
    try {
      await pool.load(wasmBytes, { numEnvs: 2, seed: 1, renderCount: 1, timeoutMs });
      await pool.stepBatch(new Int32Array([0, 0]), 1);
      return { ok: true };
    } catch (err) {
      return { ok: false, error: err?.message || String(err) };
    } finally {
      pool.destroy();
    }
  },

  setTrainingFromUI(on) {
    if (on && trainingDone) {
      trainingDone = false;
      trainingRequested = true;
      if (wasm?._pw_set_training_done) wasm._pw_set_training_done(0);
      selectEnvById(activeEnvId, true).catch((err) => reportError('retrain', err?.stack || String(err)));
      return;
    }
    trainingRequested = !!on;
    this.setTraining(on);
  },

  setTraining(on) {
    if (on && !trainingRequested) return;
    if (!on) trainingRequested = false;
    training = !!on;
    if (wasm?._pw_set_training_flag) wasm._pw_set_training_flag(training ? 1 : 0);
    if (training) {
      (async () => {
        while (gpuBusy || cfgPending > 0) await new Promise((r) => setTimeout(r, 10));
        if (!training) return;
        if (isActiveWasmWorker() && activeCustomPool) customTrainLoop();
        else if (useWebGPU && engine?.ready) gpuTrainLoop();
      })();
    }
    sendTelemetry();
  },

  setProfileKernels(on) {
    if (engine) engine.profileKernels = !!on;
    wasmLog(`GPU per-kernel timestamps: ${on ? 'ON' : 'OFF (coarse R/T only)'}`);
    sendTelemetry();
  },

  _lastClipboardText: "",

  _writeClipboard(text) {
    const str = String(text ?? "");
    this._lastClipboardText = str;
    const fallbackCopy = () => {
      try {
        const ta = document.createElement("textarea");
        ta.value = str;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.left = "-9999px";
        ta.style.top = "-9999px";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
        document.getElementById("canvas")?.focus({ preventScroll: true });
      } catch (_) {}
    };
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      navigator.clipboard.writeText(str).catch(fallbackCopy);
    } else {
      fallbackCopy();
    }
  },

  async _requestExternalPaste(before) {
    const kind = before ? 2 : 1;
    let clipText = "";
    if (navigator.clipboard && typeof navigator.clipboard.readText === "function") {
      try {
        clipText = await navigator.clipboard.readText();
      } catch (_) {
        clipText = "";
      }
    }
    if (wasm?._pw_studio_paste_text) {
      wasm.ccall("pw_studio_paste_text", null, ["string", "number"], [clipText || "", kind]);
    }
  },

  _persistScoreBaseline(envId, label, pinned, stepsArr, valsArr, count) {
    try {
      const KEY = "pufferweb_score_baselines_v1";
      const store = JSON.parse(localStorage.getItem(KEY) || "{}");
      if (!stepsArr || !valsArr || !count) {
        delete store[envId];
      } else {
        store[envId] = { label: label || "Base", pinned: !!pinned, steps: stepsArr, vals: valsArr };
      }
      localStorage.setItem(KEY, JSON.stringify(store));
    } catch (_) {}
  },

  async setBackend(targetId) {
    const id = (targetId === "wasm" || targetId === "wasm-simd") ? "wasm-simd"
             : (targetId === "webgl2") ? "webgl2"
             : "webgpu";
    if (sweepState.running) return false;
    await pauseMainLoop();
    stopLiveGpuViewer();
    trainingDone = false;
    trainingRequested = false;
    if (wasm?._pw_set_training_done) wasm._pw_set_training_done(0);
    gpuBusy = true;
    try {
      let nextEng = backendCache[id];
      if (!nextEng) {
        if (id === "webgpu") {
          const g = new WebGPUPufferEngine(reportError);
          await g.initDevice("./shaders");
          nextEng = g;
          webgpuSupported = true;
        } else if (id === "webgl2") {
          const fb = new FallbackPufferEngine(wasm, { onError: reportError, onLog: wasmLog });
          await fb.initDevice("./shaders", { allowWebGL2: true, forceWebGL2Gemm: true });
          if (fb.backendKind !== "webgl2") throw new Error("WebGL2 EXT_color_buffer_float unavailable");
          nextEng = fb;
          webgl2Supported = true;
        } else {
          const fb = new FallbackPufferEngine(wasm, { onError: reportError, onLog: wasmLog });
          await fb.initDevice("./shaders", { allowWebGL2: false });
          nextEng = fb;
        }
        backendCache[id] = nextEng;
      } else {
        if (wasm._pw_set_webgl_gemm_enabled) {
          wasm._pw_set_webgl_gemm_enabled(id === "webgl2" && nextEng.webglGemmActive ? 1 : 0);
        }
      }
      engine = nextEng;
      useWebGPU = true;
      const ai = engine.adapterInfo || {};
      const gpuName = id === "webgpu"
        ? ([ai.vendor, ai.architecture, ai.device, ai.description].filter(Boolean).join(" ") || "WebGPU Device")
        : (ai.description || ai.device || (id === "webgl2" ? "WebGL2 GPU" : "WASM SIMD 128-bit"));
      const featStr = (engine.features || []).join(", ");
      wasm.ccall("pw_set_gpu_info", null, ["number", "number", "number", "string", "string"],
        [1, engine.hasTimestamps ? 1 : 0, buildId, gpuName, featStr]);
      if (wasm._pw_set_backend_state) {
        wasm.ccall("pw_set_backend_state", null, ["string", "number", "number"],
          [id, webgpuSupported ? 1 : 0, webgl2Supported ? 1 : 0]);
      }

      // Re-register any active edited built-in or custom GPU shaders onto the new backend
      for (const e of registry.list()) {
        if (e.customGpuKey && e.wgslBody) {
          await engine.registerCustomGpuEnv(e.customGpuKey, e.wgslBody, e.spec || { obsDim: e.obsDim, logitsDim: e.actDim, isContinuous: !!e.isContinuous });
        }
      }
      wasmLog(`Switched backend -> ${id} (${engine.tuneSummary || gpuName})`);
    } catch (err) {
      reportError("switch-backend", err?.message || String(err));
      return false;
    } finally {
      gpuBusy = false;
    }
    await selectEnvById(activeEnvId, false);
    sendTelemetry();
    return true;
  },

  runParity,
  runBench,
  getMetrics: () => ({ ...lastMetrics, activeEnvId, trainingDone, backend: getBackendLabel() }),
  getErrors: () => errors.slice(),
  getDebug: () => ({ engine, wasm, registry, activeCustomPool, sweepState }),
};

function connectLiveReload() {
  if (!IS_DEV_SERVER) return;
  const es = new EventSource('./events');
  es.addEventListener('reload', () => {
    wasmLog('Live reload triggered by server...');
    location.reload();
  });
  es.addEventListener('cmd', (ev) => {
    try {
      const cmd = JSON.parse(ev.data);
      if (cmd.type === 'reload') location.reload();
      else if (cmd.type === 'parity' && training) runParity();
      else if (cmd.type === 'bench' && training) runBench(cmd.durationMs || 5000);
      else if (cmd.type === 'pause') window.__pufferweb.setTraining(false);
      else if (cmd.type === 'retune' && training) {
        (async () => {
          const wasTrain = training;
          await pauseMainLoop();
          gpuBusy = true;
          try {
            if (engine?.ready) await engine.autotune(true);
            await sendTelemetry();
          } catch (err) {
            reportError('autotune', err?.stack || String(err));
          } finally {
            gpuBusy = false;
          }
          if (wasTrain) window.__pufferweb.setTraining(true);
        })();
      } else if (cmd.type === 'profile') {
        const on = cmd.enabled !== undefined ? !!cmd.enabled : !engine?.profileKernels;
        if (wasm._pw_set_profile_flag) wasm._pw_set_profile_flag(on ? 1 : 0);
        window.__pufferweb.setProfileKernels(on);
      }
    } catch (_) {}
  });
}

async function main() {
  try {
    const bi = await fetch('./dist/build-info.json', { cache: 'no-store' }).then((r) => r.json());
    buildId = bi.buildId || 0;
  } catch (_) {}

  const canvas = document.getElementById('canvas');
  wasm = await createPufferWeb({
    canvas,
    locateFile: (path) => `./dist/${path}`,
    print: (t) => console.log('[wasm]', t),
    printErr: (t) => reportError('wasm-stderr', t),
  });

  // Load crisp monospace TTF font for the built-in WASM Vim code editor
  fetch('./mono.ttf').then((r) => r.ok ? r.arrayBuffer() : null).then((buf) => {
    if (!buf || !wasm?._pw_load_code_font) return;
    const u8 = new Uint8Array(buf);
    const ptr = wasm._malloc(u8.length);
    wasm.HEAPU8.set(u8, ptr);
    wasm._pw_load_code_font(ptr, u8.length);
    wasm._free(ptr);
  }).catch(() => {});

  // Prevent browser shortcuts from hijacking Vim/editor keys while Studio is open
  // Runs in bubble phase AFTER Sokol capture-phase keydown handler so WASM receives every key.
  window.addEventListener('keydown', (e) => {
    if (!wasm?._pw_studio_is_open || wasm._pw_studio_is_open() === 0) return;
    const mod = e.ctrlKey || e.metaKey;
    const k = (e.key || '').toLowerCase();
    if (e.key === 'Tab') { e.preventDefault(); return; }
    if (mod && !e.shiftKey && (k === 's' || k === 'r' || k === 'd' || k === 'u' || k === 'f' || k === '[' || k === '=' || k === '+' || k === '-')) {
      e.preventDefault();
    }
  }, false);

  window.__pufferweb.studio.getEditorState = () => {
    if (!wasm?._pw_studio_get_editor_state) return null;
    try { return JSON.parse(wasm.UTF8ToString(wasm._pw_studio_get_editor_state())); } catch { return null; }
  };

  const reqBackend = (new URLSearchParams(location.search).get('backend') || 'auto').toLowerCase();
  let gpuOk = false;
  let gpuName = 'WASM SIMD 128-bit';
  let featStr = '';

  // Probe WebGL2 float-FBO availability so the topbar dropdown knows which backends are available
  try {
    const probeCanvas = document.createElement("canvas");
    const probeGl = probeCanvas.getContext("webgl2");
    webgl2Supported = !!(probeGl && probeGl.getExtension("EXT_color_buffer_float"));
  } catch (_) {
    webgl2Supported = false;
  }

  if (reqBackend === 'auto' || reqBackend === 'webgpu') {
    try {
      const gpuEng = new WebGPUPufferEngine(reportError);
      await gpuEng.initDevice('./shaders');
      engine = gpuEng;
      backendCache.webgpu = gpuEng;
      webgpuSupported = true;
      gpuOk = true;
      const ai = engine.adapterInfo;
      gpuName = [ai.vendor, ai.architecture, ai.device, ai.description].filter(Boolean).join(' ') || 'WebGPU Device';
      featStr = engine.features.join(', ');
      wasmLog(`WebGPU ready: ${gpuName} (timestamps=${engine.hasTimestamps})`);
    } catch (err) {
      webgpuSupported = false;
      wasmLog(`WebGPU unavailable (${err?.message || err}); falling back to WebGL2 / WASM SIMD...`);
    }
  } else {
    webgpuSupported = !!navigator.gpu;
  }

  if (!gpuOk) {
    const allowGL = reqBackend !== 'wasm' && reqBackend !== 'wasm-simd';
    const forceGL = reqBackend === 'webgl2';
    const fbEng = new FallbackPufferEngine(wasm, { onError: reportError, onLog: wasmLog });
    await fbEng.initDevice('./shaders', { allowWebGL2: allowGL, forceWebGL2Gemm: forceGL });
    engine = fbEng;
    backendCache[fbEng.backendKind] = fbEng;
    if (fbEng.backendKind === 'webgl2') webgl2Supported = true;
    gpuOk = true;
    const ai = engine.adapterInfo;
    gpuName = ai.description || ai.device || (engine.backendKind === 'webgl2' ? 'WebGL2 + WASM SIMD' : 'WASM SIMD 128-bit');
    featStr = engine.features.join(', ');
    wasmLog(`Active backend: ${engine.backendKind} (${engine.tuneSummary || gpuName})`);
  }

  syncRegistryToWasm();
  wasm.ccall('pw_set_gpu_info', null, ['number', 'number', 'number', 'string', 'string'],
    [gpuOk ? 1 : 0, engine.hasTimestamps ? 1 : 0, buildId, gpuName, featStr]);
  if (wasm._pw_set_backend_state) {
    wasm.ccall('pw_set_backend_state', null, ['string', 'number', 'number'],
      [engine.backendKind || 'webgpu', webgpuSupported ? 1 : 0, webgl2Supported ? 1 : 0]);
  }

  await studioController.init();
  // Restore persisted per-env True Score baselines from localStorage
  try {
    const store = JSON.parse(localStorage.getItem("pufferweb_score_baselines_v1") || "{}");
    for (const [eid, rec] of Object.entries(store)) {
      if (!rec || !Array.isArray(rec.steps) || !Array.isArray(rec.vals) || rec.steps.length === 0) continue;
      const n = Math.min(rec.steps.length, rec.vals.length, 512);
      const sPtr = wasm._malloc(n * 4);
      const vPtr = wasm._malloc(n * 4);
      new Float32Array(wasm.HEAPF32.buffer, sPtr, n).set(rec.steps.slice(0, n));
      new Float32Array(wasm.HEAPF32.buffer, vPtr, n).set(rec.vals.slice(0, n));
      wasm.ccall("pw_set_score_baseline", null, ["string", "string", "number", "number", "number", "number"],
        [eid, rec.label || "Base", rec.pinned ? 1 : 0, sPtr, vPtr, n]);
      wasm._free(sPtr);
      wasm._free(vPtr);
    }
  } catch (_) {}
  syncSweepBestToWasm(activeEnvId);
  syncSweepToWasm();

  // External OS clipboard listeners for Studio (Ctrl/Cmd+V and Ctrl/Cmd+C without double-paste or canvas blur)
  window.addEventListener("paste", (ev) => {
    if (!wasm?._pw_studio_is_open || wasm._pw_studio_is_open() === 0) return;
    const txt = ev.clipboardData?.getData("text/plain") ?? "";
    ev.stopImmediatePropagation();
    ev.preventDefault();
    if (wasm._pw_studio_paste_text) {
      wasm.ccall("pw_studio_paste_text", null, ["string", "number"], [txt, 0]);
    }
  }, true);

  window.addEventListener("copy", (ev) => {
    if (!wasm?._pw_studio_is_open || wasm._pw_studio_is_open() === 0) return;
    const reg = wasm._pw_studio_get_register
      ? wasm.ccall("pw_studio_get_register", "string", [], [])
      : window.__pufferweb._lastClipboardText;
    if (reg) {
      ev.clipboardData?.setData("text/plain", reg);
      ev.preventDefault();
    }
  }, true);

  if (IS_DEV_SERVER) {
    connectLiveReload();
    setInterval(sendTelemetry, 1000);
    sendTelemetry();
  }

}

main().catch((err) => reportError('boot', err?.stack || String(err)));
