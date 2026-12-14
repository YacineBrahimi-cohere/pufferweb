import createPufferWeb from './dist/pufferweb.js';
import { BUILTIN_ENVS } from './env_studio.js';

const cartPole = BUILTIN_ENVS.find(env => env.name === 'CartPole').defaultConfig;
const epochLimit = 180;
const target = 150;

function sobolConfig(index) {
  let horizontal = 0, vertical = 0;
  let direction = 0x80000000;
  for (let gray = (index ^ (index >>> 1)) >>> 0, bit = 0; gray; gray >>>= 1, bit++) {
    if (gray & 1) {
      horizontal ^= 0x80000000 >>> bit;
      vertical ^= direction;
    }
    direction ^= direction >>> 1;
  }
  const factor = coordinate => 2 ** (2 * (coordinate >>> 0) / 2 ** 32 - 1);
  return { ...cartPole, totalAgents: 64, minibatchSize: 1024,
    learningRate: Math.fround(cartPole.learningRate * factor(horizontal)), entCoef: Math.fround(cartPole.entCoef * factor(vertical)) };
}

self.onmessage = async ({ data: id }) => {
  try {
    const wasm = await createPufferWeb({ noInitialRun: true });
    const cfg = sobolConfig(id);
    postMessage({ config: cfg });
    const start = performance.now();
    wasm._pw_ext_init_builtin(cfg.envKind, cfg.totalAgents, cfg.horizon, cfg.hiddenSize, cfg.numLayers,
      cfg.minibatchSize, cfg.replayRatio, cfg.learningRate, cfg.gamma, cfg.gaeLambda, cfg.clipCoef,
      cfg.vfCoef, cfg.vfClipCoef, cfg.maxGradNorm, cfg.entCoef, cfg.momentum, Number(cfg.vtrace), cfg.totalTimesteps, cfg.seed);
    let best = null, lastUpdate = 0;
    for (let epoch = 1; epoch <= epochLimit; epoch++) {
      wasm._pw_ext_step_builtin();
      const offset = wasm._pw_ext_stats_ptr() / 4;
      const episodes = wasm.HEAPF32[offset + 3];
      const score = episodes >= 5 ? wasm.HEAPF32[offset] / episodes : null;
      if (Number.isFinite(score)) best = best === null ? score : Math.max(best, score);
      const ms = performance.now() - start;
      const solved = best >= target;
      const done = solved || epoch === epochLimit;
      if (done || epoch === 1 || ms - lastUpdate >= 200) {
        postMessage({ done, solved, score: best, epoch, ms });
        lastUpdate = ms;
      }
      if (done) break;
    }
  } catch (err) {
    postMessage({ error: err.message || String(err) });
  }
};
