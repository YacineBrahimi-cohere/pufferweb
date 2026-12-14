// PufferWeb — Faithful browser port of PufferLib 5.0's Protein hyperparameter optimizer
// (ported directly from vendor/PufferLib/src/protein.cu in Float64 for numerical stability).
//
// Features:
//   - Linear / Log10 / Pow2 / Logit hyperparameter spaces mapped to [-1, +1]
//   - Scrambled 5D Joe & Kuo (2008) Sobol warmup
//   - Dual Gaussian Processes (gp_score & gp_cost) with ARD Matern-3/2 + Linear + Offset kernel
//   - Analytic MLL gradients + log-normal noise prior + AMSGrad optimizer
//   - Pareto frontier extraction + flat-tail pruning + cost-aware ratio-pool acquisition
//   - Balanced L2 logistic success classifier when failures occur
//   - Nelder-Mead pinball quantile cost model for early stopping

const PROTEIN_EPSILON = 1e-6;
const PROTEIN_COST_QUANTILE = 0.97;
const PROTEIN_MIN_OBS_NO_FAIL = 100;
const PROTEIN_COST_GROWTH = 1.01;
const PROTEIN_CLF_ITERS = 100;
const PROTEIN_THRESHOLD_COST_CAP = 1.2;
const PROTEIN_THRESHOLD_FALLBACK = 0.9;
const NOISE_PRIOR_MU = -4.60517;
const NOISE_PRIOR_SIGMA = 0.5;
const SP_LB = 1e-4;
const SQRT3 = Math.sqrt(3.0);
const LOG_2PI = Math.log(2.0 * Math.PI);

// =========================================================================
// 1. Hyperparameter Space Transforms (linear, log, pow2, logit)
// =========================================================================
function spaceFwd(type, v) {
  if (type === 'log') return Math.log10(Math.max(1e-12, v));
  if (type === 'pow2') return Math.log2(Math.max(1e-12, v));
  if (type === 'logit') return Math.log10(Math.max(1e-12, 1.0 - v));
  return v;
}

export function spaceNormalize(space, value) {
  let v = value;
  if (space.type === 'logit') {
    v = Math.max(space.min, Math.min(space.max, v));
  }
  const t = spaceFwd(space.type, v);
  const lo = spaceFwd(space.type, space.min);
  const hi = spaceFwd(space.type, space.max);
  const span = Math.abs(hi - lo) > 1e-12 ? (hi - lo) : 1.0;
  return Math.max(-1.0, Math.min(1.0, 2.0 * ((t - lo) / span) - 1.0));
}

export function spaceUnnormalize(space, norm) {
  const clamped = Math.max(-1.0, Math.min(1.0, norm));
  const u = (clamped + 1.0) * 0.5;
  const lo = spaceFwd(space.type, space.min);
  const hi = spaceFwd(space.type, space.max);
  let t = u * (hi - lo) + lo;
  if (space.type === 'pow2') t = Math.round(t);
  let val = t;
  if (space.type === 'log') val = Math.pow(10.0, t);
  else if (space.type === 'pow2') val = Math.pow(2.0, t);
  else if (space.type === 'logit') val = 1.0 - Math.pow(10.0, t);
  if (space.isInteger) val = Math.round(val);
  return Math.max(space.min, Math.min(space.max, val));
}

// =========================================================================
// 2. Scrambled 5D Joe & Kuo (2008) Sobol Generator
// =========================================================================
const SOBOL_DIRS = (() => {
  const specs = [
    null, // dim 0: van der Corput base 2
    { s: 1, a: 0, m: [1] },
    { s: 2, a: 1, m: [1, 3] },
    { s: 3, a: 1, m: [1, 3, 1] },
    { s: 3, a: 2, m: [1, 1, 1] },
    { s: 4, a: 1, m: [1, 1, 3, 3] },
    { s: 4, a: 4, m: [1, 3, 5, 13] },
    { s: 5, a: 2, m: [1, 1, 5, 5, 17] },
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

function makePrng(seed) {
  let state = (seed >>> 0) || 0x9E3779B9;
  return () => {
    state = (state ^ (state << 13)) >>> 0;
    state = (state ^ (state >>> 17)) >>> 0;
    state = (state ^ (state << 5)) >>> 0;
    return (state >>> 0) / 4294967296.0;
  };
}

function softplus(x) {
  return (x > 20.0 ? x : Math.log1p(Math.exp(x))) + SP_LB;
}

function invSoftplus(x) {
  const v = Math.max(1e-7, x - SP_LB);
  return v > 20.0 ? v : Math.log(Math.expm1(v));
}

function softplusGrad(x) {
  return 1.0 / (1.0 + Math.exp(-Math.max(-40.0, Math.min(40.0, x))));
}

// =========================================================================
// 3. Exact ARD Matern-3/2 + Linear + Offset Gaussian Process (Float64)
// =========================================================================
class GaussianProcess {
  constructor(dim, initNoise = 0.01) {
    this.dim = dim;
    // rawParams: [ell_0..ell_{d-1}, sigma_f, offset]
    this.nKernelParams = dim + 2;
    this.rawParams = new Float64Array(this.nKernelParams);
    for (let i = 0; i < dim; i++) this.rawParams[i] = invSoftplus(1.0);
    this.rawParams[dim] = invSoftplus(1.0);     // sigma_f
    this.rawParams[dim + 1] = invSoftplus(1.0); // offset
    this.rawNoise = invSoftplus(initNoise);
    this.mean = 0.0;

    // AMSGrad state for [rawParams..., rawNoise, mean]
    this.nOpt = this.nKernelParams + 2;
    this.optM = new Float64Array(this.nOpt);
    this.optV = new Float64Array(this.nOpt);
    this.optVmax = new Float64Array(this.nOpt);
    this.optT = 0;

    // Fitted state
    this.X = null;
    this.y = null;
    this.n = 0;
    this.L = null;
    this.alpha = null;
  }

  resetOptimizer() {
    this.optM.fill(0);
    this.optV.fill(0);
    this.optVmax.fill(0);
    this.optT = 0;
  }

  _buildGramAndFactor(X, y, n) {
    const d = this.dim;
    const sigmaF = softplus(this.rawParams[d]);
    const offset = softplus(this.rawParams[d + 1]);
    const noise = softplus(this.rawNoise);
    const invEll = new Float64Array(d);
    for (let k = 0; k < d; k++) invEll[k] = 1.0 / softplus(this.rawParams[k]);

    const K = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      const iOff = i * d;
      for (let j = i; j < n; j++) {
        const jOff = j * d;
        let dot = 0.0, r2 = 0.0;
        for (let k = 0; k < d; k++) {
          const xi = X[iOff + k], xj = X[jOff + k];
          dot += xi * xj;
          const diff = (xi - xj) * invEll[k];
          r2 += diff * diff;
        }
        const u = SQRT3 * Math.sqrt(r2);
        const val = sigmaF * (dot + offset + (1.0 + u) * Math.exp(-u));
        K[i * n + j] = val;
        K[j * n + i] = val;
      }
      K[i * n + i] += noise;
    }

    // Cholesky L * L^T = K + jitter * I (with automatic jitter backoff)
    const L = new Float64Array(n * n);
    let factored = false;
    for (const jitter of [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]) {
      L.fill(0);
      factored = true;
      for (let i = 0; i < n; i++) {
        for (let j = 0; j <= i; j++) {
          let sum = K[i * n + j] + (i === j ? jitter : 0.0);
          for (let k = 0; k < j; k++) sum -= L[i * n + k] * L[j * n + k];
          if (i === j) {
            if (!(sum > 0.0) || !Number.isFinite(sum)) {
              factored = false;
              break;
            }
            L[i * n + j] = Math.sqrt(sum);
          } else {
            L[i * n + j] = sum / L[j * n + j];
          }
        }
        if (!factored) break;
      }
      if (factored) break;
    }
    if (!factored) return null;

    // Solve L * z = (y - mean), then L^T * alpha = z
    const z = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let sum = y[i] - this.mean;
      for (let k = 0; k < i; k++) sum -= L[i * n + k] * z[k];
      z[i] = sum / L[i * n + i];
    }
    const alpha = new Float64Array(n);
    for (let i = n - 1; i >= 0; i--) {
      let sum = z[i];
      for (let k = i + 1; k < n; k++) sum -= L[k * n + i] * alpha[k];
      alpha[i] = sum / L[i * n + i];
    }

    return { L, alpha, sigmaF, offset, noise, invEll };
  }

  _invertFromCholesky(L, n) {
    // Compute K^{-1} by solving L * L^T * X = I column by column
    const Kinv = new Float64Array(n * n);
    const col = new Float64Array(n);
    for (let c = 0; c < n; c++) {
      col.fill(0);
      for (let i = c; i < n; i++) {
        let sum = (i === c) ? 1.0 : 0.0;
        for (let k = c; k < i; k++) sum -= L[i * n + k] * col[k];
        col[i] = sum / L[i * n + i];
      }
      for (let i = n - 1; i >= 0; i--) {
        let sum = col[i];
        for (let k = i + 1; k < n; k++) sum -= L[k * n + i] * Kinv[k * n + c];
        Kinv[i * n + c] = sum / L[i * n + i];
      }
    }
    return Kinv;
  }

  train(X, y, n, iters = 30, lr = 0.05) {
    this.X = X;
    this.y = y;
    this.n = n;
    if (n <= 0) return 0.0;

    const d = this.dim;
    const nKp = this.nKernelParams;
    const beta1 = 0.9, beta2 = 0.999;
    let loss = 0.0;

    for (let iter = 0; iter < iters; iter++) {
      const f = this._buildGramAndFactor(X, y, n);
      if (!f) break;
      const { L, alpha, sigmaF, offset, noise, invEll } = f;
      const Kinv = this._invertFromCholesky(L, n);

      let dataFit = 0.0, sumAlpha = 0.0, logDet = 0.0, alphaSq = 0.0, traceKinv = 0.0;
      for (let i = 0; i < n; i++) {
        dataFit += (y[i] - this.mean) * alpha[i];
        sumAlpha += alpha[i];
        logDet += Math.log(Math.max(1e-30, L[i * n + i]));
        alphaSq += alpha[i] * alpha[i];
        traceKinv += Kinv[i * n + i];
      }

      // MLL kernel gradients: d(MLL)/dtheta = 0.5 * sum_{i,j} W_{ij} * dK_{ij}/dtheta
      const gradSum = new Float64Array(d + 2);
      for (let i = 0; i < n; i++) {
        const iOff = i * d;
        for (let j = 0; j < n; j++) {
          const jOff = j * d;
          let dot = 0.0, r2 = 0.0;
          for (let k = 0; k < d; k++) {
            const xi = X[iOff + k], xj = X[jOff + k];
            dot += xi * xj;
            const diff = (xi - xj) * invEll[k];
            r2 += diff * diff;
          }
          const u = SQRT3 * Math.sqrt(r2);
          const e = Math.exp(-u);
          const W = alpha[i] * alpha[j] - Kinv[i * n + j];
          for (let k = 0; k < d; k++) {
            const diff = X[iOff + k] - X[jOff + k];
            const inv = invEll[k];
            // d/d(ell_k) of sigmaF*(1+u)*exp(-u) = sigmaF * 3 * e * diff^2 * inv^3
            gradSum[k] += W * sigmaF * 3.0 * e * diff * diff * inv * inv * inv;
          }
          gradSum[d] += W * (dot + offset + (1.0 + u) * e);
          gradSum[d + 1] += W;
        }
      }

      const invN = 0.5 / n;
      const kg = new Float64Array(nKp);
      for (let k = 0; k < d; k++) {
        kg[k] = invN * gradSum[k] * softplusGrad(this.rawParams[k]);
      }
      kg[d] = invN * gradSum[d] * softplusGrad(this.rawParams[d]);
      kg[d + 1] = invN * sigmaF * gradSum[d + 1] * softplusGrad(this.rawParams[d + 1]);

      const dNoise = 0.5 * (alphaSq - traceKinv) * softplusGrad(this.rawNoise) / n;
      const dMean = sumAlpha / n;

      // Log-normal prior on noise (exact constants from protein.cu)
      const lnNoise = Math.log(noise);
      const sigN = softplusGrad(this.rawNoise);
      const zNoise = (lnNoise - NOISE_PRIOR_MU) / NOISE_PRIOR_SIGMA;
      const npGrad = ((-zNoise / NOISE_PRIOR_SIGMA - 1.0) * sigN / noise) / n;
      const mll = (-0.5 * dataFit - logDet - 0.5 * n * LOG_2PI) / n;
      loss = -mll - (-0.5 * zNoise * zNoise - lnNoise - Math.log(NOISE_PRIOR_SIGMA)) / n;

      this.optT++;
      const bc1 = 1.0 - Math.pow(beta1, this.optT);
      const bc2 = 1.0 - Math.pow(beta2, this.optT);
      for (let i = 0; i < this.nOpt; i++) {
        let g;
        if (i < nKp) g = -kg[i];
        else if (i === nKp) g = -dNoise - npGrad;
        else g = -dMean;
        if (!Number.isFinite(g)) g = 0.0;
        this.optM[i] = beta1 * this.optM[i] + (1.0 - beta1) * g;
        this.optV[i] = beta2 * this.optV[i] + (1.0 - beta2) * g * g;
        const mHat = this.optM[i] / bc1;
        const vHat = this.optV[i] / bc2;
        if (vHat > this.optVmax[i]) this.optVmax[i] = vHat;
        const step = lr * mHat / (Math.sqrt(this.optVmax[i]) + 1e-8);
        if (i < nKp) this.rawParams[i] -= step;
        else if (i === nKp) this.rawNoise -= step;
        else this.mean -= step;
      }
    }

    const finalF = this._buildGramAndFactor(X, y, n);
    if (finalF) {
      this.L = finalF.L;
      this.alpha = finalF.alpha;
    }
    return loss;
  }

  predict(cands, nCands) {
    const out = new Float64Array(nCands);
    if (!this.alpha || this.n <= 0) {
      out.fill(this.mean);
      return out;
    }
    const n = this.n, d = this.dim;
    const sigmaF = softplus(this.rawParams[d]);
    const offset = softplus(this.rawParams[d + 1]);
    const invEll = new Float64Array(d);
    for (let k = 0; k < d; k++) invEll[k] = 1.0 / softplus(this.rawParams[k]);
    const X = this.X;
    const alpha = this.alpha;

    for (let c = 0; c < nCands; c++) {
      const cOff = c * d;
      let pred = this.mean;
      for (let i = 0; i < n; i++) {
        const iOff = i * d;
        let dot = 0.0, r2 = 0.0;
        for (let k = 0; k < d; k++) {
          const xc = cands[cOff + k], xi = X[iOff + k];
          dot += xc * xi;
          const diff = (xc - xi) * invEll[k];
          r2 += diff * diff;
        }
        const u = SQRT3 * Math.sqrt(r2);
        pred += sigmaF * (dot + offset + (1.0 + u) * Math.exp(-u)) * alpha[i];
      }
      out[c] = Number.isFinite(pred) ? pred : this.mean;
    }
    return out;
  }
}

// =========================================================================
// 4. Pinball Quantile Cost Model (Nelder-Mead, exact port from protein.cu)
// =========================================================================
function pinballLoss(a, b, x, y, n, q) {
  let loss = 0.0;
  for (let i = 0; i < n; i++) {
    const r = y[i] - (a + b * x[i]);
    loss += r > 0.0 ? q * r : (q - 1.0) * r;
  }
  return loss;
}

function fitPinballLine(x, y, n, q) {
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) {
    sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; sxy += x[i] * y[i];
  }
  const det = n * sxx - sx * sx;
  let aInit = sy / Math.max(1, n), bInit = 0.0;
  if (Math.abs(det) >= 1e-10) {
    bInit = (n * sxy - sx * sy) / det;
    aInit = (sy - bInit * sx) / n;
  }
  const nmX = [aInit, aInit + 0.05, aInit - 0.05];
  const nmY = [bInit, bInit - 0.05, bInit + 0.05];
  const nmV = [0, 1, 2].map((i) => pinballLoss(nmX[i], nmY[i], x, y, n, q));

  for (let iter = 0; iter < 500; iter++) {
    for (let i = 0; i < 2; i++) {
      for (let j = i + 1; j < 3; j++) {
        if (nmV[j] < nmV[i]) {
          [nmX[i], nmX[j]] = [nmX[j], nmX[i]];
          [nmY[i], nmY[j]] = [nmY[j], nmY[i]];
          [nmV[i], nmV[j]] = [nmV[j], nmV[i]];
        }
      }
    }
    if (Math.abs(nmV[2] - nmV[0]) < 1e-7) break;
    const cx = (nmX[0] + nmX[1]) * 0.5;
    const cy = (nmY[0] + nmY[1]) * 0.5;
    const rx = cx + (cx - nmX[2]), ry = cy + (cy - nmY[2]);
    const rv = pinballLoss(rx, ry, x, y, n, q);
    if (rv < nmV[1] && rv >= nmV[0]) {
      nmX[2] = rx; nmY[2] = ry; nmV[2] = rv;
      continue;
    }
    if (rv < nmV[0]) {
      let ex = cx + 2.0 * (rx - cx), ey = cy + 2.0 * (ry - cy);
      let ev = pinballLoss(ex, ey, x, y, n, q);
      if (ev >= rv) { ex = rx; ey = ry; ev = rv; }
      nmX[2] = ex; nmY[2] = ey; nmV[2] = ev;
      continue;
    }
    const ccx = rv < nmV[2] ? cx + 0.5 * (rx - cx) : cx + 0.5 * (nmX[2] - cx);
    const ccy = rv < nmV[2] ? cy + 0.5 * (ry - cy) : cy + 0.5 * (nmY[2] - cy);
    const ccv = pinballLoss(ccx, ccy, x, y, n, q);
    if (ccv < nmV[2]) {
      nmX[2] = ccx; nmY[2] = ccy; nmV[2] = ccv;
      continue;
    }
    for (let i = 1; i < 3; i++) {
      nmX[i] = nmX[0] + 0.5 * (nmX[i] - nmX[0]);
      nmY[i] = nmY[0] + 0.5 * (nmY[i] - nmY[0]);
      nmV[i] = pinballLoss(nmX[i], nmY[i], x, y, n, q);
    }
  }
  return { A: nmX[0], B: nmY[0] };
}

// =========================================================================
// 5. ProteinSweep Optimizer (Real PufferLib 5.0 Protein)
// =========================================================================
export class ProteinSweep {
  constructor(spaces, opts = {}) {
    this.spaces = spaces;
    this.dim = spaces.length;
    this.costIdx = Number.isInteger(opts.costIdx) ? opts.costIdx : -1;
    this.optimizeDirection = opts.optimizeDirection ?? 1;
    this.numRandomSamples = opts.numRandomSamples ?? 5;
    this.suggestionsPerPareto = opts.suggestionsPerPareto ?? 128;
    this.gpTrainingIter = opts.gpTrainingIter ?? 30;
    this.gpLearningRate = opts.gpLearningRate ?? 0.05;
    this.optimizerResetFrequency = opts.optimizerResetFrequency ?? 20;
    this.gpMaxObs = opts.gpMaxObs ?? 120;
    this.useSuccessProb = opts.useSuccessProb ?? true;
    this.prunePareto = opts.prunePareto ?? true;
    this.globalSearchScale = opts.globalSearchScale ?? 0.5;
    this.maxSuggestionCost = opts.maxSuggestionCost ?? 1e9;
    this.expansionRate = opts.expansionRate ?? 0.25;
    this.earlyStopQuantile = opts.earlyStopQuantile ?? 0.2;
    this.topK = opts.topK ?? 5;
    this.cmMinSamples = opts.cmMinSamples ?? 16;

    const seed = opts.seed ?? ((crypto.getRandomValues(new Uint32Array(1))[0] >>> 0) || 1337);
    this.rng = makePrng(seed);
    this.sobolShift = crypto.getRandomValues(new Uint32Array(Math.max(8, this.dim)));
    this.sobolCounter = 0;

    this.gpScore = new GaussianProcess(this.dim, 0.01);
    this.gpCost = new GaussianProcess(this.dim, 0.01);

    this.succ = []; // { norm: Float64Array, score: number, cost: number }
    this.fail = []; // { norm: Float64Array, score: number, cost: number }
    this.suggestionIdx = 0;
    this.upperCostThreshold = -Infinity;
    this.ratioPool = [0.16, 0.32, 0.48, 0.64, 0.80, 1.0];
    this.poolRemaining = 0;

    this.cmFitted = false;
    this.cmA = 0.0;
    this.cmB = 0.0;
    this.cmMaxScore = 0.0;
    this.cmUpper = 0.0;
  }

  _noise01() {
    const u1 = Math.max(1e-9, this.rng());
    const u2 = this.rng();
    return 0.1 * Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }

  _sampleSobolNorm() {
    const n = ++this.sobolCounter;
    const out = new Float64Array(this.dim);
    for (let d = 0; d < this.dim; d++) {
      const dirs = SOBOL_DIRS[d % SOBOL_DIRS.length];
      let x = this.sobolShift[d];
      let bits = n >>> 0;
      let bit = 0;
      while (bits !== 0) {
        if (bits & 1) x = (x ^ dirs[bit]) >>> 0;
        bits >>>= 1;
        bit++;
      }
      const u = (x >>> 0) / 4294967296.0;
      out[d] = 2.0 * u - 1.0;
    }
    return out;
  }

  decodeParams(norm) {
    const out = {};
    for (let d = 0; d < this.dim; d++) {
      out[this.spaces[d].name] = spaceUnnormalize(this.spaces[d], norm[d]);
    }
    return out;
  }

  encodeParams(params) {
    const out = new Float64Array(this.dim);
    for (let d = 0; d < this.dim; d++) {
      const sp = this.spaces[d];
      const val = params[sp.name] ?? sp.defaultValue ?? (sp.min + sp.max) * 0.5;
      out[d] = spaceNormalize(sp, val);
    }
    return out;
  }

  observe(normOrParams, score, cost, isFailure = false) {
    const norm = (normOrParams instanceof Float64Array || Array.isArray(normOrParams))
      ? Float64Array.from(normOrParams)
      : this.encodeParams(normOrParams);
    const safeCost = Math.max(PROTEIN_EPSILON, Number(cost) || PROTEIN_EPSILON);
    if (isFailure || !Number.isFinite(score)) {
      this.fail.push({ norm, score: Number.isFinite(score) ? score : -1e9, cost: safeCost });
      return;
    }
    // Update near-duplicate observation in place
    for (let i = 0; i < this.succ.length; i++) {
      let dist2 = 0.0;
      for (let d = 0; d < this.dim; d++) {
        const diff = norm[d] - this.succ[i].norm[d];
        dist2 += diff * diff;
      }
      if (dist2 < PROTEIN_EPSILON * PROTEIN_EPSILON) {
        this.succ[i] = { norm, score, cost: safeCost };
        return;
      }
    }
    this.succ.push({ norm, score, cost: safeCost });
  }

  getParetoIndices(prune = this.prunePareto) {
    if (this.succ.length === 0) return [];
    const order = this.succ.map((_, i) => i).sort((a, b) => this.succ[a].cost - this.succ[b].cost);
    const pareto = [];
    let maxPs = -Infinity;
    for (const idx of order) {
      const s = this.optimizeDirection * this.succ[idx].score;
      if (s > maxPs + PROTEIN_EPSILON) {
        pareto.push(idx);
        maxPs = s;
      }
    }
    if (!prune || pareto.length < 2) return pareto;

    let sMin = Infinity, sMax = -Infinity, cMin = Infinity, cMax = -Infinity;
    for (const idx of pareto) {
      const ss = this.optimizeDirection * this.succ[idx].score;
      const cc = this.succ[idx].cost;
      if (ss < sMin) sMin = ss;
      if (ss > sMax) sMax = ss;
      if (cc < cMin) cMin = cc;
      if (cc > cMax) cMax = cc;
    }
    const sRange = Math.max(sMax - sMin, PROTEIN_EPSILON);
    const cRange = Math.max(cMax - cMin, PROTEIN_EPSILON);
    const maxParetoS = this.optimizeDirection * this.succ[pareto[pareto.length - 1]].score;

    let nPruned = pareto.length;
    for (let i = nPruned - 1; i > 1; i--) {
      const sPrev = this.optimizeDirection * this.succ[pareto[i - 1]].score;
      if (sPrev < 0.98 * maxParetoS) break;
      const sCur = this.optimizeDirection * this.succ[pareto[i]].score;
      const ng = (sCur - sPrev) / sRange;
      const nc = (this.succ[pareto[i]].cost - this.succ[pareto[i - 1]].cost) / cRange;
      if (ng / (nc + PROTEIN_EPSILON) >= 0.5) break;
      nPruned--;
    }
    return pareto.slice(0, nPruned);
  }

  shouldStop(score, cost) {
    if (!this.cmFitted || !Number.isFinite(score) || cost <= PROTEIN_EPSILON) return false;
    const minAllowed = this.cmUpper * 0.3 + 2.0;
    if (cost < minAllowed) return false;
    const threshold = (cost > PROTEIN_THRESHOLD_COST_CAP * this.cmUpper)
      ? PROTEIN_THRESHOLD_FALLBACK * this.cmMaxScore
      : (this.cmA + this.cmB * Math.log(cost));
    return score < threshold;
  }

  exportHistory() {
    return {
      succ: this.succ.map((o) => ({ norm: Array.from(o.norm), score: o.score, cost: o.cost })),
      fail: this.fail.map((o) => ({ norm: Array.from(o.norm), score: o.score, cost: o.cost })),
    };
  }

  importHistory(data) {
    if (!data || typeof data !== 'object') return;
    if (Array.isArray(data.succ)) {
      for (const o of data.succ) {
        if (Array.isArray(o.norm) && o.norm.length === this.dim && Number.isFinite(o.score) && Number.isFinite(o.cost)) {
          this.observe(o.norm, o.score, o.cost, false);
        }
      }
    }
    if (Array.isArray(data.fail)) {
      for (const o of data.fail) {
        if (Array.isArray(o.norm) && o.norm.length === this.dim && Number.isFinite(o.cost)) {
          this.observe(o.norm, o.score ?? -1e9, o.cost, true);
        }
      }
    }
  }

  suggest() {
    this.suggestionIdx++;
    const dim = this.dim;

    // Warmup phase: scrambled Sobol exploration until we have numRandomSamples successful obs
    if (this.succ.length < this.numRandomSamples) {
      const norm = this._sampleSobolNorm();
      return {
        normParams: norm,
        params: this.decodeParams(norm),
        isRandom: true,
        predictedScore: NaN,
        predictedCost: NaN,
        rating: 0,
        nPareto: this.getParetoIndices().length,
        nGpObs: this.succ.length,
        nCandidates: 1,
        scoreLoss: 0,
        costLoss: 0,
      };
    }

    // 1. Score & log-cost normalization bounds
    let minScore = Infinity, maxScore = -Infinity;
    const logCosts = new Float64Array(this.succ.length);
    for (let i = 0; i < this.succ.length; i++) {
      const s = this.succ[i].score;
      if (s < minScore) minScore = s;
      if (s > maxScore) maxScore = s;
      logCosts[i] = Math.log(Math.max(this.succ[i].cost, PROTEIN_EPSILON));
    }
    const sortedLogC = Float64Array.from(logCosts).sort();
    const logCMin = sortedLogC[0];
    const qIdx = PROTEIN_COST_QUANTILE * (sortedLogC.length - 1);
    const qLo = Math.floor(qIdx);
    const qHi = Math.min(sortedLogC.length - 1, qLo + 1);
    const qFrac = qIdx - qLo;
    const logCMax = sortedLogC[qLo] * (1.0 - qFrac) + sortedLogC[qHi] * qFrac;

    const scoreRange = Math.abs(maxScore - minScore) + PROTEIN_EPSILON;
    const costRange = Math.max(logCMax - logCMin, 0.0) + PROTEIN_EPSILON;

    // 2. Build GP training set (optionally include failures at minScore)
    const useFailures = (this.succ.length < PROTEIN_MIN_OBS_NO_FAIL && this.fail.length > 0);
    const combined = [];
    if (useFailures) {
      for (const f of this.fail) combined.push({ norm: f.norm, score: minScore, cost: f.cost });
    }
    for (const s of this.succ) combined.push(s);

    let gpObs = combined;
    if (gpObs.length > this.gpMaxObs) {
      const recentCount = Math.floor(this.gpMaxObs * 0.5);
      const older = gpObs.slice(0, gpObs.length - recentCount);
      const recent = gpObs.slice(gpObs.length - recentCount);
      const pickCount = this.gpMaxObs - recentCount;
      for (let i = 0; i < pickCount; i++) {
        const j = i + Math.floor(this.rng() * (older.length - i));
        [older[i], older[j]] = [older[j], older[i]];
      }
      gpObs = [...older.slice(0, pickCount), ...recent];
    }

    const nGp = gpObs.length;
    const trainX = new Float64Array(nGp * dim);
    const trainY = new Float64Array(nGp);
    const trainC = new Float64Array(nGp);
    for (let i = 0; i < nGp; i++) {
      trainX.set(gpObs[i].norm, i * dim);
      trainY[i] = (gpObs[i].score - minScore) / scoreRange;
      trainC[i] = (Math.log(Math.max(gpObs[i].cost, PROTEIN_EPSILON)) - logCMin) / costRange;
    }

    // 3. Fit dual Gaussian Processes (score + cost)
    const scoreLoss = this.gpScore.train(trainX, trainY, nGp, this.gpTrainingIter, this.gpLearningRate);
    const costLoss = this.gpCost.train(trainX, trainC, nGp, this.gpTrainingIter, this.gpLearningRate);
    if (this.optimizerResetFrequency > 0 && this.suggestionIdx % this.optimizerResetFrequency === 0) {
      this.gpScore.resetOptimizer();
      this.gpCost.resetOptimizer();
    }

    // 4. Pareto front + pruning + upper cost threshold
    const usePareto = this.getParetoIndices(this.prunePareto);
    if (usePareto.length > 0) {
      const prunedMaxCost = this.succ[usePareto[usePareto.length - 1]].cost;
      if (!Number.isFinite(this.upperCostThreshold)) this.upperCostThreshold = prunedMaxCost;
      else if (prunedMaxCost > this.upperCostThreshold) this.upperCostThreshold *= PROTEIN_COST_GROWTH;
    }

    // 5. Pinball quantile cost model (for optional early stopping)
    this.cmFitted = false;
    this.cmMaxScore = maxScore;
    this.cmUpper = Number.isFinite(this.upperCostThreshold) ? this.upperCostThreshold : 1.0;
    if (this.succ.length >= this.cmMinSamples) {
      const validX = [], validY = [];
      for (const s of this.succ) {
        if (s.cost > PROTEIN_EPSILON && Number.isFinite(s.score)) {
          validX.push(Math.log(s.cost));
          validY.push(s.score);
        }
      }
      if (validX.length >= this.cmMinSamples) {
        const fit = fitPinballLine(validX, validY, validX.length, this.earlyStopQuantile);
        this.cmA = fit.A;
        this.cmB = fit.B;
        this.cmFitted = true;
      }
    }

    // 6. Build search centers from Pareto front + top-K points
    const centers = [];
    for (const idx of usePareto) centers.push(this.succ[idx].norm);
    const topOrder = this.succ
      .map((_, i) => i)
      .sort((a, b) => this.optimizeDirection * (this.succ[b].score - this.succ[a].score))
      .slice(0, Math.min(this.topK, this.succ.length));
    for (const idx of topOrder) centers.push(this.succ[idx].norm);
    if (centers.length === 0) centers.push(new Float64Array(dim));

    // 7. Pick target cost from shuffled ratio pool + Gaussian jitter
    if (this.poolRemaining <= 0) {
      for (let i = this.ratioPool.length - 1; i > 0; i--) {
        const j = Math.floor(this.rng() * (i + 1));
        [this.ratioPool[i], this.ratioPool[j]] = [this.ratioPool[j], this.ratioPool[i]];
      }
      this.poolRemaining = this.ratioPool.length;
    }
    const baseRatio = this.ratioPool[--this.poolRemaining];
    const ratio = Math.max(0.0, Math.min(1.0, baseRatio + this._noise01()));
    const targetCost = (1.0 + this.expansionRate) * ratio;

    // 8. Sample candidate batch around centers (plus 10% global exploration candidates)
    const nCands = Math.min(2048, Math.max(256, centers.length * this.suggestionsPerPareto));
    const cands = new Float64Array(nCands * dim);
    for (let i = 0; i < nCands; i++) {
      const isGlobal = (i % 10 === 0);
      const center = centers[Math.floor(this.rng() * centers.length)];
      for (let d = 0; d < dim; d++) {
        if (isGlobal) {
          cands[i * dim + d] = 2.0 * this.rng() - 1.0;
        } else {
          const scale = (this.spaces[d].scale ?? 0.5) * this.globalSearchScale;
          const v = center[d] + scale * (2.0 * this.rng() - 1.0);
          cands[i * dim + d] = Math.max(-1.0, Math.min(1.0, v));
        }
      }
    }

    // 9. Optional balanced L2 logistic success classifier
    let clfW = null, clfBias = 0.0;
    if (this.useSuccessProb && this.succ.length > 9 && this.fail.length > 9) {
      const nPos = this.succ.length, nNeg = this.fail.length, nClf = nPos + nNeg;
      const wPos = nClf / (2.0 * nPos), wNeg = nClf / (2.0 * nNeg);
      clfW = new Float64Array(dim);
      const grad = new Float64Array(dim);
      for (let iter = 0; iter < PROTEIN_CLF_ITERS; iter++) {
        const lr = 0.1 / (1.0 + 0.01 * iter);
        grad.fill(0);
        let gradB = 0.0;
        const stepSample = (norm, label) => {
          let z = clfBias;
          for (let d = 0; d < dim; d++) z += norm[d] * clfW[d];
          const sig = 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, z))));
          const err = (label ? wPos : wNeg) * (sig - label) / nClf;
          for (let d = 0; d < dim; d++) grad[d] += err * norm[d];
          gradB += err;
        };
        for (const s of this.succ) stepSample(s.norm, 1);
        for (const f of this.fail) stepSample(f.norm, 0);
        for (let d = 0; d < dim; d++) clfW[d] -= lr * (grad[d] + clfW[d]);
        clfBias -= lr * gradB;
      }
    }

    // 10. Dual GP prediction + cost-aware acquisition argmax
    const predY = this.gpScore.predict(cands, nCands);
    const predC = this.gpCost.predict(cands, nCands);

    let bestIdx = 0;
    let bestRating = -Infinity;
    for (let i = 0; i < nCands; i++) {
      let rating = this.optimizeDirection * predY[i];
      const cn = predC[i];
      const predCostRaw = Math.exp(cn * (logCMax - logCMin) + logCMin);
      rating *= (predCostRaw < this.maxSuggestionCost ? 1.0 : 0.0) * (1.0 - Math.abs(targetCost - cn));
      if (clfW) {
        let z = clfBias;
        for (let d = 0; d < dim; d++) z += cands[i * dim + d] * clfW[d];
        rating *= 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, z))));
      }
      if (rating > bestRating) {
        bestRating = rating;
        bestIdx = i;
      }
    }

    const bestNorm = cands.slice(bestIdx * dim, (bestIdx + 1) * dim);
    const yNorm = predY[bestIdx];
    const cNorm = predC[bestIdx];
    const predictedScore = yNorm * (maxScore - minScore) + minScore;
    const predictedCost = Math.exp(cNorm * (logCMax - logCMin) + logCMin);

    return {
      normParams: bestNorm,
      params: this.decodeParams(bestNorm),
      isRandom: false,
      predictedScore,
      predictedCost,
      rating: bestRating,
      nPareto: usePareto.length,
      nGpObs: nGp,
      nCandidates: nCands,
      scoreLoss,
      costLoss,
    };
  }
}

export function buildPpoSweepSpaces(baseCfg = {}) {
  const baseLr = Math.max(1e-4, Number(baseCfg.learningRate) || 0.01);
  const baseEnt = Math.max(1e-5, Number(baseCfg.entCoef) || 0.005);
  const baseClip = Math.max(0.05, Number(baseCfg.clipCoef) || 0.2);
  const baseGae = Math.min(0.998, Math.max(0.65, Number(baseCfg.gaeLambda) || 0.95));
  const baseVf = Math.max(0.1, Number(baseCfg.vfCoef) || 1.0);
  return [
    { name: 'learningRate', type: 'log',    min: Math.max(1e-4, baseLr * 0.2),   max: Math.min(0.25, baseLr * 3.5),                  scale: 0.5, defaultValue: baseLr },
    { name: 'entCoef',      type: 'log',    min: Math.max(1e-5, baseEnt * 0.1),  max: Math.min(0.15, Math.max(1e-4, baseEnt) * 8.0), scale: 0.5, defaultValue: baseEnt },
    { name: 'clipCoef',     type: 'linear', min: Math.max(0.05, baseClip * 0.5), max: Math.min(0.95, baseClip * 1.6),                scale: 0.5, defaultValue: baseClip },
    { name: 'gaeLambda',    type: 'logit',  min: Math.max(0.65, baseGae - 0.10), max: Math.min(0.998, baseGae + 0.03),               scale: 0.5, defaultValue: baseGae },
    { name: 'vfCoef',       type: 'log',    min: Math.max(0.1, baseVf * 0.35),   max: Math.min(6.0, baseVf * 2.5),                   scale: 0.5, defaultValue: baseVf },
  ];
}
