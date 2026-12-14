// PufferWeb Sandboxed Custom Environment Worker (PUFFERWEB_ENV_ABI_V1)
// Executes untrusted user-compiled or imported .wasm RL environments in an isolated,
// terminable Web Worker with zero Wasm imports and strict memory/dimension bounds.

const ABI_VERSION = 1;
const MAX_WASM_BYTES = 1024 * 1024; // 1 MiB
const MAX_MEM_PAGES = 64;           // 4 MiB max linear memory
const MAX_OBS_DIM = 512;
const MAX_ACT_DIM = 64;
const MAX_STATE_BYTES = 4096;
const MAX_ENVS = 512;
const MAX_RENDER_ENVS = 16;
const MAX_DRAW_CMDS_PER_ENV = 32;   // 32 cmds * 8 f32 = 1024 bytes per env

let state = null;

function align8(n) {
  return (n + 7) & ~7;
}

function sanitizeF32(v) {
  return Number.isFinite(v) ? v : 0.0;
}

function checkMemLimit(mem) {
  const pages = mem.buffer.byteLength >>> 16;
  if (pages > MAX_MEM_PAGES) {
    throw new Error(`Wasm memory exceeded limit (${pages} > ${MAX_MEM_PAGES} pages)`);
  }
  return pages;
}

function renderEnvs(st, count) {
  const n = Math.max(0, Math.min(count | 0, st.numEnvs, MAX_RENDER_ENVS));
  const counts = new Int32Array(n);
  const cmds = new Float32Array(n * st.maxDrawCmds * 8);
  if (!st.fnRender || n === 0) {
    return { drawCounts: counts, drawCmds: cmds };
  }
  for (let i = 0; i < n; i++) {
    const sp = st.statesPtr + i * st.stateStride;
    let c = st.fnRender(sp, st.drawPtr, st.maxDrawCmds) | 0;
    checkMemLimit(st.memory);
    if (c < 0) c = 0;
    if (c > st.maxDrawCmds) c = st.maxDrawCmds;
    counts[i] = c;
    if (c > 0) {
      const view = new Float32Array(st.memory.buffer, st.drawPtr, c * 8);
      const dstOff = i * st.maxDrawCmds * 8;
      for (let k = 0; k < c * 8; k++) {
        cmds[dstOff + k] = sanitizeF32(view[k]);
      }
    }
  }
  return { drawCounts: counts, drawCmds: cmds };
}

function handleLoad(msg) {
  state = null;
  const raw = msg.wasmBytes;
  if (!raw || !(raw instanceof Uint8Array || raw instanceof ArrayBuffer)) {
    throw new Error('Missing wasmBytes');
  }
  const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
  if (bytes.byteLength === 0 || bytes.byteLength > MAX_WASM_BYTES) {
    throw new Error(`Wasm size out of bounds (${bytes.byteLength} bytes, max ${MAX_WASM_BYTES})`);
  }

  const mod = new WebAssembly.Module(bytes);

  // Enforce zero imports (strict sandbox)
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length > 0) {
    const names = imports.slice(0, 4).map((imp) => `${imp.module}.${imp.name}`).join(', ');
    throw new Error(`Sandbox rejected module with ${imports.length} import(s): ${names}`);
  }

  // Instantiate with an empty import object
  const inst = new WebAssembly.Instance(mod, {});
  const ex = inst.exports || {};

  const requiredFns = [
    'env_abi_version',
    'env_obs_dim',
    'env_act_dim',
    'env_state_bytes',
    'env_reset',
    'env_step',
  ];
  if (!(ex.memory instanceof WebAssembly.Memory)) {
    throw new Error('Missing required export "memory" (WebAssembly.Memory)');
  }
  for (const fn of requiredFns) {
    if (typeof ex[fn] !== 'function') {
      throw new Error(`Missing required exported function "${fn}"`);
    }
  }

  const abi = ex.env_abi_version() | 0;
  if (abi !== ABI_VERSION) {
    throw new Error(`Unsupported env_abi_version=${abi} (expected ${ABI_VERSION})`);
  }
  const obsDim = ex.env_obs_dim() | 0;
  const actDim = ex.env_act_dim() | 0;
  const stateBytes = ex.env_state_bytes() | 0;
  if (obsDim < 1 || obsDim > MAX_OBS_DIM) {
    throw new Error(`env_obs_dim=${obsDim} out of bounds [1, ${MAX_OBS_DIM}]`);
  }
  if (actDim < 2 || actDim > MAX_ACT_DIM) {
    throw new Error(`env_act_dim=${actDim} out of bounds [2, ${MAX_ACT_DIM}]`);
  }
  if (stateBytes < 4 || stateBytes > MAX_STATE_BYTES) {
    throw new Error(`env_state_bytes=${stateBytes} out of bounds [4, ${MAX_STATE_BYTES}]`);
  }

  const numEnvs = Math.max(1, Math.min((msg.numEnvs | 0) || 64, MAX_ENVS));
  const maxDrawCmds = Math.max(1, Math.min((msg.maxDrawCmds | 0) || MAX_DRAW_CMDS_PER_ENV, MAX_DRAW_CMDS_PER_ENV));
  const stateStride = align8(stateBytes);

  let heapBase = 4096;
  if (ex.__heap_base !== undefined) {
    const hb = typeof ex.__heap_base === 'object' && ex.__heap_base !== null && 'value' in ex.__heap_base
      ? Number(ex.__heap_base.value)
      : Number(ex.__heap_base);
    if (Number.isFinite(hb) && hb > heapBase) {
      heapBase = align8(hb);
    }
  }

  const statesPtr = align8(heapBase);
  const obsPtr = align8(statesPtr + numEnvs * stateStride);
  const outPtr = align8(obsPtr + numEnvs * obsDim * 4);
  const drawPtr = align8(outPtr + 32);
  const requiredBytes = align8(drawPtr + maxDrawCmds * 32);

  const curBytes = ex.memory.buffer.byteLength;
  if (curBytes < requiredBytes) {
    const addPages = Math.ceil((requiredBytes - curBytes) / 65536);
    const curPages = curBytes >>> 16;
    if (curPages + addPages > MAX_MEM_PAGES) {
      throw new Error(`Required memory (${curPages + addPages} pages) exceeds ${MAX_MEM_PAGES}-page sandbox cap`);
    }
    ex.memory.grow(addPages);
  }
  const memPages = checkMemLimit(ex.memory);

  state = {
    memory: ex.memory,
    fnReset: ex.env_reset,
    fnStep: ex.env_step,
    fnRender: typeof ex.env_render === 'function' ? ex.env_render : null,
    abiVersion: abi,
    obsDim,
    actDim,
    stateBytes,
    stateStride,
    numEnvs,
    maxDrawCmds,
    statesPtr,
    obsPtr,
    outPtr,
    drawPtr,
  };

  const seed = (msg.seed >>> 0) || 1;
  const obsOut = new Float32Array(numEnvs * obsDim);
  for (let i = 0; i < numEnvs; i++) {
    const sp = statesPtr + i * stateStride;
    const op = obsPtr + i * obsDim * 4;
    const s = ((seed * 2654435761) ^ ((i + 1) * 747796405)) >>> 0;
    state.fnReset(sp, op, s || 1);
    checkMemLimit(state.memory);
    const v = new Float32Array(state.memory.buffer, op, obsDim);
    for (let k = 0; k < obsDim; k++) {
      obsOut[i * obsDim + k] = sanitizeF32(v[k]);
    }
  }

  const renderCount = msg.renderCount !== undefined ? (msg.renderCount | 0) : Math.min(numEnvs, MAX_RENDER_ENVS);
  const { drawCounts, drawCmds } = renderEnvs(state, renderCount);

  return {
    payload: {
      abiVersion: abi,
      obsDim,
      actDim,
      stateBytes,
      numEnvs,
      maxDrawCmds,
      hasRender: !!state.fnRender,
      memPages,
      obs: obsOut,
      drawCounts,
      drawCmds,
    },
    transfer: [obsOut.buffer, drawCounts.buffer, drawCmds.buffer],
  };
}

function handleReset(msg) {
  if (!state) throw new Error('No environment loaded');
  const seed = (msg.seed >>> 0) || 1;
  const obsOut = new Float32Array(state.numEnvs * state.obsDim);
  for (let i = 0; i < state.numEnvs; i++) {
    const sp = state.statesPtr + i * state.stateStride;
    const op = state.obsPtr + i * state.obsDim * 4;
    const s = ((seed * 2654435761) ^ ((i + 1) * 747796405)) >>> 0;
    state.fnReset(sp, op, s || 1);
    checkMemLimit(state.memory);
    const v = new Float32Array(state.memory.buffer, op, state.obsDim);
    for (let k = 0; k < state.obsDim; k++) {
      obsOut[i * state.obsDim + k] = sanitizeF32(v[k]);
    }
  }
  const renderCount = msg.renderCount !== undefined ? (msg.renderCount | 0) : Math.min(state.numEnvs, MAX_RENDER_ENVS);
  const { drawCounts, drawCmds } = renderEnvs(state, renderCount);
  return {
    payload: { obs: obsOut, drawCounts, drawCmds },
    transfer: [obsOut.buffer, drawCounts.buffer, drawCmds.buffer],
  };
}

function handleStepBatch(msg) {
  if (!state) throw new Error('No environment loaded');
  const actions = msg.actions;
  if (!actions || actions.length < state.numEnvs) {
    throw new Error('Invalid actions array length');
  }
  const B = state.numEnvs;
  const obsDim = state.obsDim;
  const actDim = state.actDim;
  const obsOut = new Float32Array(B * obsDim);
  const rewOut = new Float32Array(B);
  const termOut = new Float32Array(B);
  let sumScore = 0, sumPerf = 0, sumLen = 0, epCount = 0;

  for (let i = 0; i < B; i++) {
    let a = actions[i] | 0;
    if (a < 0) a = 0;
    else if (a >= actDim) a = actDim - 1;
    const sp = state.statesPtr + i * state.stateStride;
    const op = state.obsPtr + i * obsDim * 4;
    state.fnStep(sp, a, op, state.outPtr);
    checkMemLimit(state.memory);
    const ov = new Float32Array(state.memory.buffer, state.outPtr, 5);
    const rew = sanitizeF32(ov[0]);
    const term = ov[1] !== 0 ? 1.0 : 0.0;
    rewOut[i] = rew;
    termOut[i] = term;
    if (term !== 0.0) {
      sumScore += sanitizeF32(ov[2]);
      sumPerf += sanitizeF32(ov[3]);
      sumLen += sanitizeF32(ov[4]);
      epCount += 1;
    }
    const v = new Float32Array(state.memory.buffer, op, obsDim);
    const dst = i * obsDim;
    for (let k = 0; k < obsDim; k++) {
      obsOut[dst + k] = sanitizeF32(v[k]);
    }
  }

  const renderCount = (msg.renderCount | 0) || 0;
  const { drawCounts, drawCmds } = renderEnvs(state, renderCount);
  const stats = new Float32Array([sumScore, sumPerf, sumLen, epCount]);
  return {
    payload: { obs: obsOut, rewards: rewOut, terminals: termOut, stats, drawCounts, drawCmds },
    transfer: [obsOut.buffer, rewOut.buffer, termOut.buffer, stats.buffer, drawCounts.buffer, drawCmds.buffer],
  };
}

function handleRender(msg) {
  if (!state) throw new Error('No environment loaded');
  const count = msg.count !== undefined ? (msg.count | 0) : Math.min(state.numEnvs, MAX_RENDER_ENVS);
  const { drawCounts, drawCmds } = renderEnvs(state, count);
  return {
    payload: { drawCounts, drawCmds },
    transfer: [drawCounts.buffer, drawCmds.buffer],
  };
}

self.onmessage = (ev) => {
  const msg = ev.data || {};
  const id = msg.id;
  try {
    let res;
    if (msg.cmd === 'load') res = handleLoad(msg);
    else if (msg.cmd === 'reset') res = handleReset(msg);
    else if (msg.cmd === 'stepBatch') res = handleStepBatch(msg);
    else if (msg.cmd === 'render') res = handleRender(msg);
    else throw new Error(`Unknown worker command: ${msg.cmd}`);
    self.postMessage({ id, ok: true, ...res.payload }, res.transfer || []);
  } catch (err) {
    self.postMessage({ id, ok: false, error: err?.message || String(err) });
  }
};
