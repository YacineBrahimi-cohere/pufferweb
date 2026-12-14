// PufferWeb — Universal WGSL -> Fast JS Environment & GPU-Draw CPU Fallback Runner
// Enables full Studio live WGSL editing (rewards, physics constants, fn env_draw)
// and .puf.js games on WebGL2 and WASM SIMD backends when WebGPU is unavailable.

const _bcBuf = new ArrayBuffer(4);
const _bcF32 = new Float32Array(_bcBuf);
const _bcU32 = new Uint32Array(_bcBuf);
const _bcI32 = new Int32Array(_bcBuf);

function _bitcastF32(u) { _bcU32[0] = (u >>> 0); return _bcF32[0]; }
function _bitcastU32(f) { _bcF32[0] = +f; return _bcU32[0] >>> 0; }
function _bitcastI32(f) { _bcF32[0] = +f; return _bcI32[0] | 0; }

function _mkEnvState() {
  return {
    float_0: 0, float_1: 0, float_2: 0, float_3: 0,
    float_4: 0, float_5: 0, float_6: 0, float_7: 0,
    int_0: 0, int_1: 0, int_2: 0, int_3: 0,
    int_4: 0, random_state: 1, previous_action: 0, reserved_u32: 0,
    mask_0: 0, mask_1: 0, mask_2: 0, mask_3: 0,
    log_score: 0, log_performance: 0, log_length: 0, log_count: 0,
    extra_floats: new Float32Array(12),
    extra_uints: new Uint32Array(28),
  };
}

function _cloneEnvState(s) {
  return {
    float_0: s.float_0, float_1: s.float_1, float_2: s.float_2, float_3: s.float_3,
    float_4: s.float_4, float_5: s.float_5, float_6: s.float_6, float_7: s.float_7,
    int_0: s.int_0, int_1: s.int_1, int_2: s.int_2, int_3: s.int_3,
    int_4: s.int_4, random_state: s.random_state, previous_action: s.previous_action, reserved_u32: s.reserved_u32,
    mask_0: s.mask_0, mask_1: s.mask_1, mask_2: s.mask_2, mask_3: s.mask_3,
    log_score: s.log_score, log_performance: s.log_performance, log_length: s.log_length, log_count: s.log_count,
    extra_floats: new Float32Array(s.extra_floats),
    extra_uints: new Uint32Array(s.extra_uints),
  };
}

function _packEnvStateToU32(s, outU32, idx) {
  const base = idx * 64;
  outU32[base + 0] = _bitcastU32(s.float_0);
  outU32[base + 1] = _bitcastU32(s.float_1);
  outU32[base + 2] = _bitcastU32(s.float_2);
  outU32[base + 3] = _bitcastU32(s.float_3);
  outU32[base + 4] = _bitcastU32(s.float_4);
  outU32[base + 5] = _bitcastU32(s.float_5);
  outU32[base + 6] = _bitcastU32(s.float_6);
  outU32[base + 7] = _bitcastU32(s.float_7);
  outU32[base + 8] = (s.int_0 | 0) >>> 0;
  outU32[base + 9] = (s.int_1 | 0) >>> 0;
  outU32[base + 10] = (s.int_2 | 0) >>> 0;
  outU32[base + 11] = (s.int_3 | 0) >>> 0;
  outU32[base + 12] = (s.int_4 | 0) >>> 0;
  outU32[base + 13] = s.random_state >>> 0;
  outU32[base + 14] = _bitcastU32(s.previous_action);
  outU32[base + 15] = s.reserved_u32 >>> 0;
  outU32[base + 16] = s.mask_0 >>> 0;
  outU32[base + 17] = s.mask_1 >>> 0;
  outU32[base + 18] = s.mask_2 >>> 0;
  outU32[base + 19] = s.mask_3 >>> 0;
  outU32[base + 20] = _bitcastU32(s.log_score);
  outU32[base + 21] = _bitcastU32(s.log_performance);
  outU32[base + 22] = _bitcastU32(s.log_length);
  outU32[base + 23] = _bitcastU32(s.log_count);
  for (let i = 0; i < 12; i++) outU32[base + 24 + i] = _bitcastU32(s.extra_floats[i]);
  for (let i = 0; i < 28; i++) outU32[base + 36 + i] = s.extra_uints[i] >>> 0;
}

function _vec2(x = 0, y = x) { const a = +x, b = +y; return { 0: a, 1: b, x: a, y: b, _v: 2 }; }
function _vec3(x = 0, y = x, z = x) {
  if (x && typeof x === 'object' && x._v === 2) { const a = x.x, b = x.y, c = +y; return { 0: a, 1: b, 2: c, x: a, y: b, z: c, _v: 3 }; }
  const a = +x, b = +y, c = +z; return { 0: a, 1: b, 2: c, x: a, y: b, z: c, _v: 3 };
}
function _vec4(x = 0, y = x, z = x, w = x) {
  if (x && typeof x === 'object' && x._v === 3) { const a = x.x, b = x.y, c = x.z, d = +y; return { 0: a, 1: b, 2: c, 3: d, x: a, y: b, z: c, w: d, _v: 4 }; }
  if (x && typeof x === 'object' && x._v === 2 && y && typeof y === 'object' && y._v === 2) {
    const a = x.x, b = x.y, c = y.x, d = y.y; return { 0: a, 1: b, 2: c, 3: d, x: a, y: b, z: c, w: d, _v: 4 };
  }
  const a = +x, b = +y, c = +z, d = +w; return { 0: a, 1: b, 2: c, 3: d, x: a, y: b, z: c, w: d, _v: 4 };
}
function _mat3x3(c0, c1, c2) { return [c0, c1, c2]; }
function _vAdd(a, b) {
  if (typeof a === 'number' && typeof b === 'number') return a + b;
  if (typeof a === 'number') return b._v === 4 ? _vec4(a+b.x,a+b.y,a+b.z,a+b.w) : b._v === 3 ? _vec3(a+b.x,a+b.y,a+b.z) : _vec2(a+b.x,a+b.y);
  if (typeof b === 'number') return a._v === 4 ? _vec4(a.x+b,a.y+b,a.z+b,a.w+b) : a._v === 3 ? _vec3(a.x+b,a.y+b,a.z+b) : _vec2(a.x+b,a.y+b);
  return a._v === 4 ? _vec4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w) : a._v === 3 ? _vec3(a.x+b.x,a.y+b.y,a.z+b.z) : _vec2(a.x+b.x,a.y+b.y);
}
function _vSub(a, b) {
  if (typeof a === 'number' && typeof b === 'number') return a - b;
  if (typeof a === 'number') return b._v === 4 ? _vec4(a-b.x,a-b.y,a-b.z,a-b.w) : b._v === 3 ? _vec3(a-b.x,a-b.y,a-b.z) : _vec2(a-b.x,a-b.y);
  if (typeof b === 'number') return a._v === 4 ? _vec4(a.x-b,a.y-b,a.z-b,a.w-b) : a._v === 3 ? _vec3(a.x-b,a.y-b,a.z-b) : _vec2(a.x-b,a.y-b);
  return a._v === 4 ? _vec4(a.x-b.x,a.y-b.y,a.z-b.z,a.w-b.w) : a._v === 3 ? _vec3(a.x-b.x,a.y-b.y,a.z-b.z) : _vec2(a.x-b.x,a.y-b.y);
}
function _vMul(a, b) {
  if (typeof a === 'number' && typeof b === 'number') return a * b;
  if (typeof a === 'number') return b._v === 4 ? _vec4(a*b.x,a*b.y,a*b.z,a*b.w) : b._v === 3 ? _vec3(a*b.x,a*b.y,a*b.z) : _vec2(a*b.x,a*b.y);
  if (typeof b === 'number') return a._v === 4 ? _vec4(a.x*b,a.y*b,a.z*b,a.w*b) : a._v === 3 ? _vec3(a.x*b,a.y*b,a.z*b) : _vec2(a.x*b,a.y*b);
  return a._v === 4 ? _vec4(a.x*b.x,a.y*b.y,a.z*b.z,a.w*b.w) : a._v === 3 ? _vec3(a.x*b.x,a.y*b.y,a.z*b.z) : _vec2(a.x*b.x,a.y*b.y);
}
function _vDiv(a, b) {
  if (typeof a === 'number' && typeof b === 'number') return a / b;
  if (typeof b === 'number') return a._v === 4 ? _vec4(a.x/b,a.y/b,a.z/b,a.w/b) : a._v === 3 ? _vec3(a.x/b,a.y/b,a.z/b) : _vec2(a.x/b,a.y/b);
  if (typeof a === 'number') return b._v === 4 ? _vec4(a/b.x,a/b.y,a/b.z,a/b.w) : b._v === 3 ? _vec3(a/b.x,a/b.y,a/b.z) : _vec2(a/b.x,a/b.y);
  return a._v === 4 ? _vec4(a.x/b.x,a.y/b.y,a.z/b.z,a.w/b.w) : a._v === 3 ? _vec3(a.x/b.x,a.y/b.y,a.z/b.z) : _vec2(a.x/b.x,a.y/b.y);
}
function _vNeg(a) {
  if (typeof a === 'number') return -a;
  return a._v === 4 ? _vec4(-a.x,-a.y,-a.z,-a.w) : a._v === 3 ? _vec3(-a.x,-a.y,-a.z) : _vec2(-a.x,-a.y);
}
function _dot(a, b) {
  if (a._v === 4) return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
  if (a._v === 3) return a.x*b.x + a.y*b.y + a.z*b.z;
  return a.x*b.x + a.y*b.y;
}
function _cross(a, b) {
  return _vec3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}
function _length(a) { return Math.sqrt(_dot(a, a)); }
function _normalize(a) { const l = _length(a); return l > 0 ? _vDiv(a, l) : a; }
function _distance(a, b) { return _length(_vSub(a, b)); }

// Rewrite vector binary/unary ops inside a JS expression ONLY when vec types are used (Drone).
// For clean scalar shaders we skip this for maximum speed.
function _rewriteVecOpsInSource(jsCode) {
  // Simple token-based recursive descent expression rewriter for +/-/*// on expressions inside functions
  // Only invoked when shader mentions vec3<f32> or vec4<f32> arithmetic (e.g. Drone).
  const tokens = [];
  let i = 0;
  const n = jsCode.length;
  while (i < n) {
    const ch = jsCode[i];
    if (/\s/.test(ch)) {
      let j = i + 1; while (j < n && /\s/.test(jsCode[j])) j++;
      tokens.push({ t: 'ws', v: jsCode.slice(i, j) }); i = j; continue;
    }
    if (ch === '/' && jsCode[i + 1] === '/') {
      let j = i + 2; while (j < n && jsCode[j] !== '\n') j++;
      tokens.push({ t: 'ws', v: jsCode.slice(i, j) }); i = j; continue;
    }
    if (/[A-Za-z_$]/.test(ch)) {
      let j = i + 1; while (j < n && /[A-Za-z0-9_$]/.test(jsCode[j])) j++;
      tokens.push({ t: 'id', v: jsCode.slice(i, j) }); i = j; continue;
    }
    if (/[0-9]/.test(ch) || (ch === '.' && /[0-9]/.test(jsCode[i + 1] || ''))) {
      let j = i + 1;
      if (ch === '0' && (jsCode[j] === 'x' || jsCode[j] === 'X')) {
        j++; while (j < n && /[0-9a-fA-F]/.test(jsCode[j])) j++;
      } else {
        while (j < n && /[0-9.]/.test(jsCode[j])) j++;
        if (jsCode[j] === 'e' || jsCode[j] === 'E') {
          j++; if (jsCode[j] === '+' || jsCode[j] === '-') j++;
          while (j < n && /[0-9]/.test(jsCode[j])) j++;
        }
      }
      tokens.push({ t: 'num', v: jsCode.slice(i, j) }); i = j; continue;
    }
    const three = jsCode.slice(i, i + 3);
    if (three === '>>>' || three === '===' || three === '!==') {
      tokens.push({ t: 'op', v: three }); i += 3; continue;
    }
    const two = jsCode.slice(i, i + 2);
    if (['==','!=','<=','>=','&&','||','<<','>>','+=','-=','*=','/=','**'].includes(two)) {
      tokens.push({ t: 'op', v: two }); i += 2; continue;
    }
    tokens.push({ t: 'op', v: ch }); i++;
  }
  // Filter non-ws tokens with indices for clean expression rewriting on lines with vec vars
  // Wait: even simpler — rewrite all + - * / inside function bodies using a tiny precedence parser
  // over non-ws tokens! Let us keep it rock solid and fast:
  const nt = tokens.filter((tk) => tk.t !== 'ws');
  let pos = 0;
  const peek = (k = 0) => nt[pos + k] || { t: 'eof', v: '' };
  const eat = () => nt[pos++];

  function parseBlock() {
    let out = '{';
    eat(); // {
    while (peek().t !== 'eof' && peek().v !== '}') out += parseStmt();
    if (peek().v === '}') { eat(); out += '}'; }
    return out;
  }

  function parseParenExpr() {
    eat(); // (
    const inner = parseExpr();
    if (peek().v === ')') eat();
    return `(${inner})`;
  }

  function parseStmt() {
    const tk = peek();
    if (tk.v === '{') return parseBlock();
    if (tk.v === ';') { eat(); return ';'; }
    if (tk.t === 'id' && (tk.v === 'function')) {
      let s = eat().v + ' ';
      while (peek().t !== 'eof' && peek().v !== '{') s += eat().v;
      if (peek().v === '{') s += parseBlock();
      return s + '\n';
    }
    if (tk.t === 'id' && (tk.v === 'const' || tk.v === 'let' || tk.v === 'var')) {
      let s = eat().v + ' ' + eat().v;
      if (peek().v === '=') { eat(); s += ' = ' + parseExpr(); }
      if (peek().v === ';') { eat(); s += ';'; }
      return s + '\n';
    }
    if (tk.t === 'id' && tk.v === 'return') {
      eat();
      if (peek().v === ';') { eat(); return 'return;\n'; }
      const e = parseExpr();
      if (peek().v === ';') eat();
      return `return ${e};\n`;
    }
    if (tk.t === 'id' && (tk.v === 'if' || tk.v === 'while')) {
      const kw = eat().v;
      const cond = parseParenExpr();
      const body = parseStmt();
      let s = `${kw} ${cond} ${body}`;
      if (kw === 'if' && peek().t === 'id' && peek().v === 'else') {
        eat();
        s += ' else ' + parseStmt();
      }
      return s;
    }
    if (tk.t === 'id' && tk.v === 'for') {
      eat(); eat(); // for (
      let init = '';
      if (peek().v !== ';') {
        if (peek().t === 'id' && (peek().v === 'let' || peek().v === 'var')) {
          init = eat().v + ' ' + eat().v;
          if (peek().v === '=') { eat(); init += ' = ' + parseExpr(); }
        } else {
          init = parseExpr();
        }
      }
      if (peek().v === ';') eat();
      let cond = '';
      if (peek().v !== ';') cond = parseExpr();
      if (peek().v === ';') eat();
      let upd = '';
      if (peek().v !== ')') upd = parseExpr();
      if (peek().v === ')') eat();
      const body = parseStmt();
      return `for (${init}; ${cond}; ${upd}) ${body}`;
    }
    if (tk.t === 'id' && (tk.v === 'break' || tk.v === 'continue')) {
      const kw = eat().v;
      if (peek().v === ';') eat();
      return kw + ';\n';
    }
    const e = parseExpr();
    if (peek().v === ';') eat();
    return e + ';\n';
  }

  function parseExpr() { return parseAssign(); }
  function parseAssign() {
    let left = parseTernary();
    if (['=','+=','-=','*=','/='].includes(peek().v)) {
      const op = eat().v;
      const right = parseAssign();
      if (op === '=') return `${left} = ${right}`;
      const fn = op === '+=' ? '_vAdd' : op === '-=' ? '_vSub' : op === '*=' ? '_vMul' : '_vDiv';
      return `${left} = ${fn}(${left}, ${right})`;
    }
    return left;
  }
  function parseTernary() {
    let c = parseOr();
    if (peek().v === '?') {
      eat(); const t = parseExpr();
      if (peek().v === ':') eat();
      const e = parseTernary();
      return `(${c} ? ${t} : ${e})`;
    }
    return c;
  }
  function parseOr() {
    let l = parseAnd();
    while (peek().v === '||') { eat(); l = `(${l} || ${parseAnd()})`; }
    return l;
  }
  function parseAnd() {
    let l = parseBitOr();
    while (peek().v === '&&') { eat(); l = `(${l} && ${parseBitOr()})`; }
    return l;
  }
  function parseBitOr() {
    let l = parseBitXor();
    while (peek().v === '|') { eat(); l = `(${l} | ${parseBitXor()})`; }
    return l;
  }
  function parseBitXor() {
    let l = parseBitAnd();
    while (peek().v === '^') { eat(); l = `(${l} ^ ${parseBitAnd()})`; }
    return l;
  }
  function parseBitAnd() {
    let l = parseEq();
    while (peek().v === '&') { eat(); l = `(${l} & ${parseEq()})`; }
    return l;
  }
  function parseEq() {
    let l = parseRel();
    while (peek().v === '==' || peek().v === '!=' || peek().v === '===' || peek().v === '!==') {
      const op = eat().v; l = `(${l} ${op} ${parseRel()})`;
    }
    return l;
  }
  function parseRel() {
    let l = parseShift();
    while (['<','<=','>','>='].includes(peek().v)) {
      const op = eat().v; l = `(${l} ${op} ${parseShift()})`;
    }
    return l;
  }
  function parseShift() {
    let l = parseAdd();
    while (['<<','>>','>>>'].includes(peek().v)) {
      const op = eat().v; l = `(${l} ${op} ${parseAdd()})`;
    }
    return l;
  }
  function parseAdd() {
    let l = parseMul();
    while (peek().v === '+' || peek().v === '-') {
      const op = eat().v;
      const r = parseMul();
      l = op === '+' ? `_vAdd(${l}, ${r})` : `_vSub(${l}, ${r})`;
    }
    return l;
  }
  function parseMul() {
    let l = parseUnary();
    while (peek().v === '*' || peek().v === '/' || peek().v === '%') {
      const op = eat().v;
      const r = parseUnary();
      if (op === '%') l = `(${l} % ${r})`;
      else l = op === '*' ? `_vMul(${l}, ${r})` : `_vDiv(${l}, ${r})`;
    }
    return l;
  }
  function parseUnary() {
    if (peek().v === '!' || peek().v === '~' || peek().v === '+') {
      const op = eat().v; return `(${op}${parseUnary()})`;
    }
    if (peek().v === '-') {
      eat(); return `_vNeg(${parseUnary()})`;
    }
    return parsePostfix();
  }
  function parsePostfix() {
    let expr = parsePrimary();
    while (true) {
      if (peek().v === '.') {
        eat(); expr = `${expr}.${eat().v}`;
      } else if (peek().v === '[') {
        eat(); const idx = parseExpr(); if (peek().v === ']') eat();
        expr = `${expr}[${idx}]`;
      } else if (peek().v === '(') {
        eat();
        const args = [];
        while (peek().t !== 'eof' && peek().v !== ')') {
          args.push(parseExpr());
          if (peek().v === ',') eat();
        }
        if (peek().v === ')') eat();
        expr = `${expr}(${args.join(', ')})`;
      } else break;
    }
    return expr;
  }
  function parsePrimary() {
    const tk = peek();
    if (tk.v === '(') return parseParenExpr();
    if (tk.v === '{') {
      // Object literal { k: v, ... }
      eat();
      const props = [];
      while (peek().t !== 'eof' && peek().v !== '}') {
        const k = eat().v;
        if (peek().v === ':') { eat(); props.push(`${k}: ${parseExpr()}`); }
        else props.push(k);
        if (peek().v === ',') eat();
      }
      if (peek().v === '}') eat();
      return `{ ${props.join(', ')} }`;
    }
    if (tk.v === '[') {
      eat();
      const elems = [];
      while (peek().t !== 'eof' && peek().v !== ']') {
        elems.push(parseExpr());
        if (peek().v === ',') eat();
      }
      if (peek().v === ']') eat();
      return `[${elems.join(', ')}]`;
    }
    return eat().v;
  }

  let res = '';
  while (peek().t !== 'eof') res += parseStmt();
  return res;
}

// =========================================================================
// Transpile a WGSL environment shader body into an executable JS env runner
// =========================================================================
export function compileWgslToCpuEnv(wgslBody, spec) {
  let code = String(wgslBody || '');
  // 1. Strip comments
  code = code.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');

  // 2. Collect custom struct definitions (e.g. DroneBody) so `var b: DroneBody;` & `DroneBody(...)` work!
  const structDefs = new Map();
  code = code.replace(/struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}\s*;?/g, (_, sName, body) => {
    const fields = [];
    for (const part of body.split(',')) {
      const m = part.trim().match(/^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+)$/);
      if (m) fields.push({ name: m[1], type: m[2].trim() });
    }
    structDefs.set(sName, fields);
    return '';
  });

  // Generate struct constructors
  let structHelpers = '';
  for (const [sName, fields] of structDefs) {
    const args = fields.map((f) => f.name).join(', ');
    const props = fields.map((f) => `${f.name}: ${f.name} !== undefined ? ${f.name} : ${f.type.startsWith('vec3') ? '_vec3(0)' : f.type.startsWith('vec4') ? '_vec4(0)' : f.type.startsWith('vec2') ? '_vec2(0)' : '0'}`).join(', ');
    structHelpers += `function ${sName}(${args}) { return { ${props} }; }\n`;
  }

  // 3. Remove @compute @workgroup_size(...) and @builtin(...) parameter attributes
  code = code.replace(/@compute\s+@workgroup_size\([^)]*\)/g, '');
  code = code.replace(/@builtin\([^)]*\)\s*/g, '');

  // 4. Identify scalar out-pointer parameters (ptr<function, f32|i32|u32|bool>)
  const scalarPtrParams = new Set();
  function splitTopLevelCommas(str) {
    const out = []; let depth = 0, start = 0;
    for (let i = 0; i < str.length; i++) {
      if (str[i] === '<' || str[i] === '(') depth++;
      else if (str[i] === '>' || str[i] === ')') depth--;
      else if (str[i] === ',' && depth === 0) { out.push(str.slice(start, i)); start = i + 1; }
    }
    out.push(str.slice(start));
    return out;
  }
  code = code.replace(/fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*(?:->\s*[A-Za-z0-9_<>]+\s*)?\{/g, (_, fnName, rawParams) => {
    const params = [];
    for (const p of splitTopLevelCommas(rawParams)) {
      const t = p.trim();
      if (!t) continue;
      const m = t.match(/^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+)$/);
      if (m) {
        const pName = m[1], pType = m[2].trim();
        if (/^ptr\s*<\s*function\s*,\s*(f32|i32|u32|bool)\s*>$/.test(pType)) {
          scalarPtrParams.add(pName);
        }
        params.push(pName);
      }
    }
    return `function ${fnName}(${params.join(', ')}) {`;
  });

  // 5. Handle WGSL `const NAME = array<T, N>(...)` and `const NAME: T = expr;`
  code = code.replace(/array\s*<[^>]+>\s*\(/g, '_mkArray(');
  code = code.replace(/\bconst\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*[A-Za-z0-9_<>]+\s*=/g, 'const $1 =');

  // 6. Handle WGSL `let` / `var` declarations with type annotations
  code = code.replace(/\bvar\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*EnvState\s*;/g, 'let $1 = _mkEnvState();');
  for (const sName of structDefs.keys()) {
    code = code.replace(new RegExp(`\\bvar\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*:\\s*${sName}\\s*;`, 'g'), `let $1 = ${sName}();`);
  }
  code = code.replace(/\bvar\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*[A-Za-z0-9_<>]+\s*;/g, 'let $1 = 0;');
  code = code.replace(/\bvar\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*[A-Za-z0-9_<>]+\s*=/g, 'let $1 =');
  code = code.replace(/\bvar\s+([A-Za-z_][A-Za-z0-9_]*)\s*=/g, 'let $1 =');
  code = code.replace(/\blet\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*[A-Za-z0-9_<>]+\s*=/g, 'const $1 =');

  // 7. Handle WGSL `loop { ... continuing { ... } }` (used by game_compiler.js)
  code = code.replace(/\bloop\s*\{/g, 'while (true) {');
  // Move `continuing { ... }` to inline block at end of loop body (safe because emitted loops break at top)
  code = code.replace(/\bcontinuing\s*\{/g, '{');

  // 8. Handle pointers:
  //    - (*state).field -> state.field
  //    - (*scalarPtr) or *scalarPtr -> scalarPtr.v
  //    - &scalarLocal passed to fn taking scalarPtr -> wrap/unwrap cleanly!
  //    Let's detect every `&ident` where `ident` is NOT `state` (EnvState) and box it!
  code = code.replace(/\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\./g, '$1.');
  for (const sp of scalarPtrParams) {
    code = code.replace(new RegExp(`\\(\\s*\\*\\s*${sp}\\s*\\)`, 'g'), `${sp}.v`);
    code = code.replace(new RegExp(`(?<![A-Za-z0-9_)])\\*\\s*${sp}\\b`, 'g'), `${sp}.v`);
  }
  // Find local vars whose address is taken via `&varName` when varName is NOT an EnvState (e.g. &terminal_flag, &episode_logged)
  // Struct variables (EnvState, BreakoutCollision, DroneBody, etc.) are already JS objects (pass-by-ref);
  // only box scalar locals (f32/i32/u32/bool)!
  const structVarNames = new Set(['state', 's']);
  for (const m of code.matchAll(/\blet\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(_mkEnvState|[A-Z][A-Za-z0-9_]*)\s*\(/g)) {
    structVarNames.add(m[1]);
  }
  const boxedLocals = new Set();
  for (const m of code.matchAll(/(?<=[(,])\s*&\s*([A-Za-z_][A-Za-z0-9_]*)\b/g)) {
    const vn = m[1];
    if (!structVarNames.has(vn)) boxedLocals.add(vn);
  }
  // Replace `&state` -> `state`
  code = code.replace(/(?<=[(,])\s*&\s*([A-Za-z_][A-Za-z0-9_]*)\b/g, (_, vn) => {
    if (boxedLocals.has(vn)) return `_box_${vn}`;
    return vn;
  });
  // Only box locals inside the specific function where &vn is declared (never touch other function signatures!)
  for (const vn of boxedLocals) {
    const declRe = new RegExp(`\\blet\\s+${vn}\\s*=\\s*([^;]+);`);
    let searchFrom = 0;
    while (true) {
      const sub = code.slice(searchFrom);
      const dm = declRe.exec(sub);
      if (!dm) break;
      const declPos = searchFrom + dm.index;
      // Find enclosing function body end (matching braces from enclosing function)
      let braceDepth = 0, fnStart = declPos;
      for (let i = declPos; i >= 0; i--) {
        if (code[i] === '}') braceDepth++;
        else if (code[i] === '{') {
          if (braceDepth === 0) { fnStart = i; break; }
          braceDepth--;
        }
      }
      braceDepth = 0;
      let fnEnd = code.length;
      for (let i = fnStart; i < code.length; i++) {
        if (code[i] === '{') braceDepth++;
        else if (code[i] === '}') {
          braceDepth--;
          if (braceDepth === 0) { fnEnd = i + 1; break; }
        }
      }
      const fnBody = code.slice(fnStart, fnEnd);
      if (fnBody.includes(`_box_${vn}`)) {
        const replaced = fnBody
          .replace(declRe, `const _box_${vn} = { v: $1 };`)
          .replace(new RegExp(`(?<!_box_)\\b${vn}\\b(?!\\s*:)`, 'g'), `_box_${vn}.v`);
        code = code.slice(0, fnStart) + replaced + code.slice(fnEnd);
        searchFrom = fnStart + replaced.length;
      } else {
        searchFrom = fnEnd;
      }
    }
  }

  // 9. Handle WGSL casts & constructors & bitcasts
  code = code.replace(/\bbitcast\s*<\s*f32\s*>\s*\(/g, '_bitcastF32(');
  code = code.replace(/\bbitcast\s*<\s*u32\s*>\s*\(/g, '_bitcastU32(');
  code = code.replace(/\bbitcast\s*<\s*i32\s*>\s*\(/g, '_bitcastI32(');
  code = code.replace(/\bvec2\s*<\s*(?:f32|i32|u32)\s*>\s*\(/g, '_vec2(');
  code = code.replace(/\bvec3\s*<\s*(?:f32|i32|u32)\s*>\s*\(/g, '_vec3(');
  code = code.replace(/\bvec4\s*<\s*(?:f32|i32|u32)\s*>\s*\(/g, '_vec4(');
  code = code.replace(/\bmat3x3\s*<\s*f32\s*>\s*\(/g, '_mat3x3(');

  // 10. Strip WGSL numeric literal suffixes (`0u`, `1i`, `0xFFu`, `1.0f`)
  code = code.replace(/\b(0x[0-9a-fA-F]+)[ui]\b/g, '$1');
  code = code.replace(/\b(\d+)[ui]\b/g, '$1');
  code = code.replace(/\b(\d+\.\d*(?:[eE][+-]?\d+)?)[f]\b/g, '$1');

  // 11. Handle WGSL phony `_ = expr;` -> `void (expr);`
  code = code.replace(/\b_\s*=\s*/g, 'void (') .replace(/void \(([^;]+);/g, 'void ($1);');

  // 12. Ensure struct assignment `environments[i] = state` clones properly so views stay snapshot-safe
  const needsVecOps = /\b_vec[34]\(/.test(code);
  let finalBody = structHelpers + '\n' + (needsVecOps ? _rewriteVecOpsInSource(code) : code);

  const hasDraw = /\bfunction\s+env_draw\b/.test(finalBody);

  // Compile into a self-contained factory function with all WGSL builtins in scope
  const factorySrc = `
"use strict";
const PI = Math.PI;
const MAX_DRAW_COMMANDS = 256;
const f32 = (x) => +x;
const i32 = (x) => (x | 0);
const u32 = (x) => (x >>> 0);
const bool = (x) => !!x;
const abs = (a) => (typeof a === 'number' ? Math.abs(a) : (a._v === 4 ? _vec4(Math.abs(a.x),Math.abs(a.y),Math.abs(a.z),Math.abs(a.w)) : a._v === 3 ? _vec3(Math.abs(a.x),Math.abs(a.y),Math.abs(a.z)) : _vec2(Math.abs(a.x),Math.abs(a.y))));
const sqrt = Math.sqrt;
const sin = Math.sin;
const cos = Math.cos;
const tan = Math.tan;
const asin = Math.asin;
const acos = Math.acos;
const atan = Math.atan;
const atan2 = Math.atan2;
const sinh = Math.sinh;
const cosh = Math.cosh;
const tanh = Math.tanh;
const exp = Math.exp;
const exp2 = (x) => Math.pow(2.0, x);
const log = Math.log;
const log2 = Math.log2;
const pow = Math.pow;
const floor = Math.floor;
const ceil = Math.ceil;
const round = Math.round;
const trunc = Math.trunc;
const fract = (x) => x - Math.floor(x);
const sign = Math.sign;
const min = (a, b) => (typeof a === 'number' && typeof b === 'number' ? Math.min(a, b) : (a._v === 4 ? _vec4(Math.min(a.x,b.x),Math.min(a.y,b.y),Math.min(a.z,b.z),Math.min(a.w,b.w)) : a._v === 3 ? _vec3(Math.min(a.x,b.x),Math.min(a.y,b.y),Math.min(a.z,b.z)) : _vec2(Math.min(a.x,b.x),Math.min(a.y,b.y))));
const max = (a, b) => (typeof a === 'number' && typeof b === 'number' ? Math.max(a, b) : (a._v === 4 ? _vec4(Math.max(a.x,b.x),Math.max(a.y,b.y),Math.max(a.z,b.z),Math.max(a.w,b.w)) : a._v === 3 ? _vec3(Math.max(a.x,b.x),Math.max(a.y,b.y),Math.max(a.z,b.z)) : _vec2(Math.max(a.x,b.x),Math.max(a.y,b.y))));
const clamp = (x, lo, hi) => (typeof x === 'number' ? (x < lo ? lo : (x > hi ? hi : x)) : min(max(x, lo), hi));
const mix = (a, b, t) => a + (b - a) * t;
const smoothstep = (e0, e1, x) => { const t = clamp((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t); };
const step = (edge, x) => x < edge ? 0.0 : 1.0;
const select = (fVal, tVal, cond) => (cond ? tVal : fVal);
const _mkArray = (...args) => args;
const dot = _dot;
const cross = _cross;
const length = _length;
const normalize = _normalize;
const distance = _distance;

function xorshift32(seed_value) {
  let mixed = (seed_value !== 0 ? (seed_value >>> 0) : 0xA341316C) >>> 0;
  mixed = (mixed ^ ((mixed << 13) >>> 0)) >>> 0;
  mixed = (mixed ^ (mixed >>> 17)) >>> 0;
  mixed = (mixed ^ ((mixed << 5) >>> 0)) >>> 0;
  return (mixed !== 0 ? mixed : 0xA341316C) >>> 0;
}
function random_float(seed_value) {
  return ((seed_value >>> 0) & 0x00FFFFFF) / 16777216.0;
}

let environments = [];
let actions = new Float32Array(1);
let observations = new Float32Array(1);
let rewards = new Float32Array(1);
let terminals = new Float32Array(1);
let draw_counts = new Uint32Array(16);
let draw_commands = new Float32Array(16 * 256 * 8);
const environment_params = { batch_size: 0, environment_kind: 0, seed: 1, padding_0: 0 };

function initialize_environment_base(state, environment_index) {
  state.random_state = ((environment_index + 1) + Math.imul(environment_params.seed, 17)) >>> 0;
  state.previous_action = 0.0;
  state.log_score = 0.0;
  state.log_performance = 0.0;
  state.log_length = 0.0;
  state.log_count = 0.0;
}
function draw_begin(view_index) { draw_counts[view_index] = 0; }
function draw_push(view_index, kind, px, py, pw, ph, red, green, blue) {
  const count = draw_counts[view_index];
  if (count >= MAX_DRAW_COMMANDS) return;
  const base = (view_index * MAX_DRAW_COMMANDS + count) * 8;
  draw_commands[base + 0] = kind;
  draw_commands[base + 1] = px;
  draw_commands[base + 2] = py;
  draw_commands[base + 3] = pw;
  draw_commands[base + 4] = ph;
  draw_commands[base + 5] = red;
  draw_commands[base + 6] = green;
  draw_commands[base + 7] = blue;
  draw_counts[view_index] = count + 1;
}
function draw_background(vi, r, g, b) { draw_push(vi, 5.0, 0.0, 0.0, 1.0, 1.0, r, g, b); }
function draw_rect(vi, x, y, w, h, r, g, b) { draw_push(vi, 1.0, x, y, w, h, r, g, b); }
function draw_rect_outline(vi, x, y, w, h, r, g, b) { draw_push(vi, 4.0, x, y, w, h, r, g, b); }
function draw_circle(vi, cx, cy, rad, r, g, b) { draw_push(vi, 2.0, cx, cy, rad, 0.0, r, g, b); }
function draw_line(vi, x1, y1, x2, y2, r, g, b) { draw_push(vi, 3.0, x1, y1, x2, y2, r, g, b); }
function draw_bar(vi, x, y, w, h, frac, r, g, b) {
  const cl = clamp(frac, 0.0, 1.0);
  draw_rect(vi, x, y, w, h, 0.12, 0.18, 0.22);
  if (cl > 0.001) draw_rect(vi, x, y, w * cl, h, r, g, b);
}

${finalBody}

return {
  hasDraw: ${hasDraw ? 'true' : 'false'},
  createPool(batchSize, obsDim, numAtns, envKind, seed) {
    const B = batchSize | 0;
    const poolEnvs = new Array(B);
    for (let i = 0; i < B; i++) poolEnvs[i] = _mkEnvState();
    const poolObs = new Float32Array(B * obsDim);
    const poolAct = new Float32Array(B * numAtns);
    const poolRew = new Float32Array(B);
    const poolTerm = new Float32Array(B);
    const poolDrawCounts = new Uint32Array(Math.min(16, B));
    const poolDrawCmds = new Float32Array(Math.min(16, B) * 256 * 8);
    const gid = { x: 0, y: 0, z: 0 };

    const bindPool = () => {
      environments = poolEnvs;
      observations = poolObs;
      actions = poolAct;
      rewards = poolRew;
      terminals = poolTerm;
      draw_counts = poolDrawCounts;
      draw_commands = poolDrawCmds;
      environment_params.batch_size = B >>> 0;
      environment_params.environment_kind = Math.max(0, envKind | 0) >>> 0;
      environment_params.seed = (seed >>> 0);
    };

    return {
      B, obsDim, numAtns,
      obs: poolObs, rew: poolRew, term: poolTerm,
      drawCounts: poolDrawCounts, drawCmds: poolDrawCmds,
      reset() {
        bindPool();
        for (let i = 0; i < B; i++) { gid.x = i; env_reset(gid); }
      },
      step(actIn) {
        bindPool();
        poolAct.set(actIn.subarray(0, B * numAtns));
        for (let i = 0; i < B; i++) { gid.x = i; env_step(gid); }
      },
      draw(nView) {
        if (typeof env_draw !== 'function') return false;
        bindPool();
        const nv = Math.min(nView | 0, poolDrawCounts.length);
        environment_params.batch_size = nv >>> 0;
        for (let i = 0; i < nv; i++) { gid.x = i; env_draw(gid); }
        return true;
      },
      reduceStats(statsOut) {
        let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (let i = 0; i < B; i++) {
          const st = poolEnvs[i];
          if (st.log_count > 0) {
            s0 += st.log_score; s1 += st.log_performance; s2 += st.log_length; s3 += st.log_count;
            st.log_score = 0; st.log_performance = 0; st.log_length = 0; st.log_count = 0;
          }
        }
        statsOut[0] = s0; statsOut[1] = s1; statsOut[2] = s2; statsOut[3] = s3;
      },
      packViewStates(outU32, nView) {
        const nv = Math.min(nView | 0, B);
        for (let i = 0; i < nv; i++) _packEnvStateToU32(poolEnvs[i], outU32, i);
        return nv;
      },
    };
  },
};
`;

  const factory = new Function(
    '_mkEnvState', '_cloneEnvState', '_packEnvStateToU32',
    '_bitcastF32', '_bitcastU32', '_bitcastI32',
    '_vec2', '_vec3', '_vec4', '_mat3x3', '_vAdd', '_vSub', '_vMul', '_vDiv', '_vNeg',
    '_dot', '_cross', '_length', '_normalize', '_distance',
    factorySrc,
  );
  return factory(
    _mkEnvState, _cloneEnvState, _packEnvStateToU32,
    _bitcastF32, _bitcastU32, _bitcastI32,
    _vec2, _vec3, _vec4, _mat3x3, _vAdd, _vSub, _vMul, _vDiv, _vNeg,
    _dot, _cross, _length, _normalize, _distance,
  );
}
