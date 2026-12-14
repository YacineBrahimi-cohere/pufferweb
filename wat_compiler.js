// Locally bundled, zero-dependency WebAssembly Text (WAT) -> Wasm binary compiler
// plus starter RL environments conforming to PUFFERWEB_ENV_ABI_V1.

export const PUFFERWEB_ENV_ABI_V1 = 1;

const VALTYPE = { i32: 0x7f, i64: 0x7e, f32: 0x7d, f64: 0x7c };

const SIMPLE_OPS = {
  unreachable: 0x00,
  nop: 0x01,
  return: 0x0f,
  drop: 0x1a,
  select: 0x1b,
  // i32 comparisons
  'i32.eqz': 0x45, 'i32.eq': 0x46, 'i32.ne': 0x47,
  'i32.lt_s': 0x48, 'i32.lt_u': 0x49, 'i32.gt_s': 0x4a, 'i32.gt_u': 0x4b,
  'i32.le_s': 0x4c, 'i32.le_u': 0x4d, 'i32.ge_s': 0x4e, 'i32.ge_u': 0x4f,
  // i64 comparisons
  'i64.eqz': 0x50, 'i64.eq': 0x51, 'i64.ne': 0x52,
  'i64.lt_s': 0x53, 'i64.lt_u': 0x54, 'i64.gt_s': 0x55, 'i64.gt_u': 0x56,
  'i64.le_s': 0x57, 'i64.le_u': 0x58, 'i64.ge_s': 0x59, 'i64.ge_u': 0x5a,
  // f32 comparisons
  'f32.eq': 0x5b, 'f32.ne': 0x5c, 'f32.lt': 0x5d, 'f32.gt': 0x5e, 'f32.le': 0x5f, 'f32.ge': 0x60,
  // f64 comparisons
  'f64.eq': 0x61, 'f64.ne': 0x62, 'f64.lt': 0x63, 'f64.gt': 0x64, 'f64.le': 0x65, 'f64.ge': 0x66,
  // i32 arithmetic
  'i32.clz': 0x67, 'i32.ctz': 0x68, 'i32.popcnt': 0x69,
  'i32.add': 0x6a, 'i32.sub': 0x6b, 'i32.mul': 0x6c,
  'i32.div_s': 0x6d, 'i32.div_u': 0x6e, 'i32.rem_s': 0x6f, 'i32.rem_u': 0x70,
  'i32.and': 0x71, 'i32.or': 0x72, 'i32.xor': 0x73,
  'i32.shl': 0x74, 'i32.shr_s': 0x75, 'i32.shr_u': 0x76, 'i32.rotl': 0x77, 'i32.rotr': 0x78,
  // i64 arithmetic
  'i64.add': 0x7c, 'i64.sub': 0x7d, 'i64.mul': 0x7e,
  'i64.div_s': 0x7f, 'i64.div_u': 0x80, 'i64.rem_s': 0x81, 'i64.rem_u': 0x82,
  'i64.and': 0x83, 'i64.or': 0x84, 'i64.xor': 0x85,
  'i64.shl': 0x86, 'i64.shr_s': 0x87, 'i64.shr_u': 0x88,
  // f32 arithmetic
  'f32.abs': 0x8b, 'f32.neg': 0x8c, 'f32.ceil': 0x8d, 'f32.floor': 0x8e,
  'f32.trunc': 0x8f, 'f32.nearest': 0x90, 'f32.sqrt': 0x91,
  'f32.add': 0x92, 'f32.sub': 0x93, 'f32.mul': 0x94, 'f32.div': 0x95,
  'f32.min': 0x96, 'f32.max': 0x97, 'f32.copysign': 0x98,
  // f64 arithmetic
  'f64.abs': 0x99, 'f64.neg': 0x9a, 'f64.ceil': 0x9b, 'f64.floor': 0x9c,
  'f64.trunc': 0x9d, 'f64.nearest': 0x9e, 'f64.sqrt': 0x9f,
  'f64.add': 0xa0, 'f64.sub': 0xa1, 'f64.mul': 0xa2, 'f64.div': 0xa3,
  'f64.min': 0xa4, 'f64.max': 0xa5, 'f64.copysign': 0xa6,
  // Conversions
  'i32.wrap_i64': 0xa7,
  'i32.trunc_f32_s': 0xa8, 'i32.trunc_f32_u': 0xa9,
  'i32.trunc_f64_s': 0xaa, 'i32.trunc_f64_u': 0xab,
  'i64.extend_i32_s': 0xac, 'i64.extend_i32_u': 0xad,
  'f32.convert_i32_s': 0xb2, 'f32.convert_i32_u': 0xb3,
  'f32.convert_i64_s': 0xb4, 'f32.convert_i64_u': 0xb5,
  'f32.demote_f64': 0xb6,
  'f64.convert_i32_s': 0xb7, 'f64.convert_i32_u': 0xb8,
  'f64.promote_f32': 0xbb,
  'i32.reinterpret_f32': 0xbc, 'i64.reinterpret_f64': 0xbd,
  'f32.reinterpret_i32': 0xbe, 'f64.reinterpret_i64': 0xbf,
};

const MEM_OPS = {
  'i32.load': [0x28, 2], 'i64.load': [0x29, 3], 'f32.load': [0x2a, 2], 'f64.load': [0x2b, 3],
  'i32.load8_s': [0x2c, 0], 'i32.load8_u': [0x2d, 0], 'i32.load16_s': [0x2e, 1], 'i32.load16_u': [0x2f, 1],
  'i32.store': [0x36, 2], 'i64.store': [0x37, 3], 'f32.store': [0x38, 2], 'f64.store': [0x39, 3],
  'i32.store8': [0x3a, 0], 'i32.store16': [0x3b, 1],
};

function encodeU32(v, out) {
  let x = v >>> 0;
  do {
    let b = x & 0x7f;
    x >>>= 7;
    if (x !== 0) b |= 0x80;
    out.push(b);
  } while (x !== 0);
}

function encodeS32(v, out) {
  let x = v | 0;
  while (true) {
    const b = x & 0x7f;
    x >>= 7;
    if ((x === 0 && (b & 0x40) === 0) || (x === -1 && (b & 0x40) !== 0)) {
      out.push(b);
      break;
    }
    out.push(b | 0x80);
  }
}

function encodeS64(v, out) {
  let x = BigInt(v);
  while (true) {
    const b = Number(x & 0x7fn);
    x >>= 7n;
    if ((x === 0n && (b & 0x40) === 0) || (x === -1n && (b & 0x40) !== 0)) {
      out.push(b);
      break;
    }
    out.push(b | 0x80);
  }
}

function encodeF32(v, out) {
  const buf = new ArrayBuffer(4);
  new DataView(buf).setFloat32(0, v, true);
  const u8 = new Uint8Array(buf);
  out.push(u8[0], u8[1], u8[2], u8[3]);
}

function encodeF64(v, out) {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, v, true);
  const u8 = new Uint8Array(buf);
  for (let i = 0; i < 8; i++) out.push(u8[i]);
}

function encodeStr(s, out) {
  const bytes = new TextEncoder().encode(s);
  encodeU32(bytes.length, out);
  for (let i = 0; i < bytes.length; i++) out.push(bytes[i]);
}

function emitSection(id, body, out) {
  if (body.length === 0) return;
  out.push(id);
  encodeU32(body.length, out);
  for (let i = 0; i < body.length; i++) out.push(body[i]);
}

function parseIntLit(tok, line) {
  const s = tok.replace(/_/g, '');
  if (/^[+-]?0x[0-9a-fA-F]+$/.test(s)) return Number.parseInt(s, 16);
  if (/^[+-]?\d+$/.test(s)) return Number.parseInt(s, 10);
  throw new Error(`Line ${line}: invalid integer literal "${tok}"`);
}

function parseFloatLit(tok, line) {
  const s = tok.replace(/_/g, '');
  if (s === 'inf' || s === '+inf') return Infinity;
  if (s === '-inf') return -Infinity;
  if (s === 'nan' || s === '+nan' || s === '-nan') return NaN;
  const v = Number(s);
  if (Number.isNaN(v)) throw new Error(`Line ${line}: invalid float literal "${tok}"`);
  return v;
}

function tokenize(src) {
  const tokens = [];
  let i = 0;
  let line = 1;
  const n = src.length;
  while (i < n) {
    const ch = src[i];
    if (ch === ' ' || ch === '\t' || ch === '\r') { i++; continue; }
    if (ch === '\n') { line++; i++; continue; }
    if (ch === ';' && src[i + 1] === ';') {
      while (i < n && src[i] !== '\n') i++;
      continue;
    }
    if (ch === '(' && src[i + 1] === ';') {
      let depth = 1;
      i += 2;
      while (i < n && depth > 0) {
        if (src[i] === '\n') line++;
        if (src[i] === '(' && src[i + 1] === ';') { depth++; i += 2; }
        else if (src[i] === ';' && src[i + 1] === ')') { depth--; i += 2; }
        else i++;
      }
      if (depth !== 0) throw new Error(`Line ${line}: unterminated block comment`);
      continue;
    }
    if (ch === '(' || ch === ')') {
      tokens.push({ type: ch, val: ch, line });
      i++;
      continue;
    }
    if (ch === '"') {
      const startLine = line;
      i++;
      const bytes = [];
      let raw = '';
      while (i < n && src[i] !== '"') {
        if (src[i] === '\\') {
          i++;
          if (i >= n) throw new Error(`Line ${startLine}: unterminated string escape`);
          const e = src[i];
          if (e === 'n') { bytes.push(0x0a); raw += '\n'; i++; }
          else if (e === 'r') { bytes.push(0x0d); raw += '\r'; i++; }
          else if (e === 't') { bytes.push(0x09); raw += '\t'; i++; }
          else if (e === '\\' || e === '"' || e === '\'') { bytes.push(e.charCodeAt(0)); raw += e; i++; }
          else if (/^[0-9a-fA-F]{2}$/.test(src.slice(i, i + 2))) {
            const b = parseInt(src.slice(i, i + 2), 16);
            bytes.push(b); raw += String.fromCharCode(b); i += 2;
          } else {
            throw new Error(`Line ${startLine}: unsupported string escape \\${e}`);
          }
        } else {
          if (src[i] === '\n') line++;
          const encoded = new TextEncoder().encode(src[i]);
          for (const b of encoded) bytes.push(b);
          raw += src[i];
          i++;
        }
      }
      if (i >= n) throw new Error(`Line ${startLine}: unterminated string literal`);
      i++;
      tokens.push({ type: 'str', val: raw, bytes, line: startLine });
      continue;
    }
    const start = i;
    while (i < n && !' \t\r\n()";'.includes(src[i])) i++;
    tokens.push({ type: 'atom', val: src.slice(start, i), line });
  }
  return tokens;
}

function parseSExprs(tokens) {
  let pos = 0;
  function parseOne() {
    const t = tokens[pos++];
    if (!t) throw new Error('Unexpected end of WAT input');
    if (t.type === '(') {
      const items = [];
      while (pos < tokens.length && tokens[pos].type !== ')') {
        items.push(parseOne());
      }
      if (pos >= tokens.length) throw new Error(`Line ${t.line}: missing closing ')'`);
      pos++;
      return { kind: 'list', items, line: t.line };
    }
    if (t.type === ')') throw new Error(`Line ${t.line}: unexpected ')'`);
    return { kind: t.type, val: t.val, bytes: t.bytes, line: t.line };
  }
  const out = [];
  while (pos < tokens.length) out.push(parseOne());
  return out;
}

function isAtom(node, val) {
  return node && node.kind === 'atom' && (val === undefined || node.val === val);
}
function isListHead(node, head) {
  return node && node.kind === 'list' && node.items.length > 0 && isAtom(node.items[0], head);
}

function parseValType(node) {
  if (!isAtom(node) || !(node.val in VALTYPE)) {
    throw new Error(`Line ${node?.line || 0}: expected value type (i32/i64/f32/f64), got "${node?.val}"`);
  }
  return VALTYPE[node.val];
}

export function compileWat(source) {
  const tokens = tokenize(source);
  const exprs = parseSExprs(tokens);
  if (exprs.length === 0) throw new Error('Empty WAT source');
  let modItems;
  if (exprs.length === 1 && isListHead(exprs[0], 'module')) {
    modItems = exprs[0].items.slice(1);
    if (modItems.length > 0 && isAtom(modItems[0]) && modItems[0].val.startsWith('$')) {
      modItems = modItems.slice(1);
    }
  } else {
    throw new Error('WAT source must contain a single top-level (module ...)');
  }

  const types = [];
  const typeMap = new Map();
  function internType(params, results) {
    const key = `${params.join(',')}=>${results.join(',')}`;
    if (typeMap.has(key)) return typeMap.get(key);
    const idx = types.length;
    types.push({ params, results });
    typeMap.set(key, idx);
    return idx;
  }

  const funcs = [];
  const funcNameMap = new Map();
  const globals = [];
  const globalNameMap = new Map();
  const exportsList = [];
  const dataSegments = [];
  let memory = null;

  // Pass 1: collect declarations, names, signatures, globals, memory, exports
  for (const item of modItems) {
    if (item.kind !== 'list' || item.items.length === 0 || !isAtom(item.items[0])) {
      throw new Error(`Line ${item.line}: unexpected top-level form`);
    }
    const head = item.items[0].val;
    if (head === 'import') {
      throw new Error(`Line ${item.line}: imports are forbidden by the PufferWeb sandbox`);
    } else if (head === 'memory') {
      if (memory) throw new Error(`Line ${item.line}: multiple memories are not supported`);
      let idx = 1;
      if (idx < item.items.length && isAtom(item.items[idx]) && item.items[idx].val.startsWith('$')) idx++;
      while (idx < item.items.length && isListHead(item.items[idx], 'export')) {
        const expName = item.items[idx].items[1];
        if (!expName || expName.kind !== 'str') throw new Error(`Line ${item.line}: expected export name`);
        exportsList.push({ name: expName.val, kind: 2, ref: 0, line: item.line });
        idx++;
      }
      if (idx >= item.items.length) throw new Error(`Line ${item.line}: memory requires initial page count`);
      const minPages = parseIntLit(item.items[idx].val, item.items[idx].line);
      idx++;
      let maxPages = null;
      if (idx < item.items.length && isAtom(item.items[idx])) {
        maxPages = parseIntLit(item.items[idx].val, item.items[idx].line);
      }
      memory = { min: minPages, max: maxPages };
    } else if (head === 'global') {
      let idx = 1;
      const gIdx = globals.length;
      if (idx < item.items.length && isAtom(item.items[idx]) && item.items[idx].val.startsWith('$')) {
        globalNameMap.set(item.items[idx].val, gIdx);
        idx++;
      }
      while (idx < item.items.length && isListHead(item.items[idx], 'export')) {
        const expName = item.items[idx].items[1];
        exportsList.push({ name: expName.val, kind: 3, ref: gIdx, line: item.line });
        idx++;
      }
      let mut = 0;
      let valtype;
      const tNode = item.items[idx++];
      if (isListHead(tNode, 'mut')) {
        mut = 1;
        valtype = parseValType(tNode.items[1]);
      } else {
        valtype = parseValType(tNode);
      }
      const initNodes = item.items.slice(idx);
      globals.push({ valtype, mut, initNodes, line: item.line });
    } else if (head === 'func') {
      let idx = 1;
      const fIdx = funcs.length;
      let name = null;
      if (idx < item.items.length && isAtom(item.items[idx]) && item.items[idx].val.startsWith('$')) {
        name = item.items[idx].val;
        funcNameMap.set(name, fIdx);
        idx++;
      }
      while (idx < item.items.length && isListHead(item.items[idx], 'export')) {
        const expName = item.items[idx].items[1];
        if (!expName || expName.kind !== 'str') throw new Error(`Line ${item.line}: expected export name`);
        exportsList.push({ name: expName.val, kind: 0, ref: fIdx, line: item.line });
        idx++;
      }
      const params = [];
      const localMap = new Map();
      const results = [];
      const locals = [];
      while (idx < item.items.length && isListHead(item.items[idx], 'param')) {
        const pItems = item.items[idx].items;
        if (pItems.length === 3 && isAtom(pItems[1]) && pItems[1].val.startsWith('$')) {
          localMap.set(pItems[1].val, params.length);
          params.push(parseValType(pItems[2]));
        } else {
          for (let k = 1; k < pItems.length; k++) params.push(parseValType(pItems[k]));
        }
        idx++;
      }
      while (idx < item.items.length && isListHead(item.items[idx], 'result')) {
        const rItems = item.items[idx].items;
        for (let k = 1; k < rItems.length; k++) results.push(parseValType(rItems[k]));
        idx++;
      }
      while (idx < item.items.length && isListHead(item.items[idx], 'local')) {
        const lItems = item.items[idx].items;
        if (lItems.length === 3 && isAtom(lItems[1]) && lItems[1].val.startsWith('$')) {
          localMap.set(lItems[1].val, params.length + locals.length);
          locals.push(parseValType(lItems[2]));
        } else {
          for (let k = 1; k < lItems.length; k++) locals.push(parseValType(lItems[k]));
        }
        idx++;
      }
      const typeIdx = internType(params, results);
      funcs.push({ name, typeIdx, params, results, locals, localMap, body: item.items.slice(idx), line: item.line });
    } else if (head === 'export') {
      const nameNode = item.items[1];
      const desc = item.items[2];
      if (!nameNode || nameNode.kind !== 'str' || !desc || desc.kind !== 'list') {
        throw new Error(`Line ${item.line}: invalid (export ...)`);
      }
      const dk = desc.items[0].val;
      const kind = dk === 'func' ? 0 : dk === 'memory' ? 2 : dk === 'global' ? 3 : -1;
      if (kind < 0) throw new Error(`Line ${item.line}: unsupported export kind "${dk}"`);
      exportsList.push({ name: nameNode.val, kind, ref: desc.items[1], line: item.line });
    } else if (head === 'data') {
      const offNode = item.items[1];
      const strNodes = item.items.slice(2);
      const bytes = [];
      for (const sn of strNodes) {
        if (sn.kind !== 'str') throw new Error(`Line ${sn.line}: expected string in data segment`);
        for (const b of sn.bytes) bytes.push(b);
      }
      dataSegments.push({ offNode, bytes, line: item.line });
    } else {
      throw new Error(`Line ${item.line}: unsupported top-level section "(${head} ...)"`);
    }
  }

  function resolveIndex(node, map, kindName) {
    if (typeof node === 'number') return node;
    if (isAtom(node)) {
      if (node.val.startsWith('$')) {
        if (!map.has(node.val)) throw new Error(`Line ${node.line}: unknown ${kindName} "${node.val}"`);
        return map.get(node.val);
      }
      return parseIntLit(node.val, node.line);
    }
    throw new Error(`Line ${node?.line || 0}: expected ${kindName} index`);
  }

  function resolveLabel(node, labelStack) {
    if (isAtom(node)) {
      if (node.val.startsWith('$')) {
        for (let i = labelStack.length - 1; i >= 0; i--) {
          if (labelStack[i] === node.val) return labelStack.length - 1 - i;
        }
        throw new Error(`Line ${node.line}: unknown label "${node.val}"`);
      }
      return parseIntLit(node.val, node.line);
    }
    throw new Error(`Line ${node?.line || 0}: expected branch label`);
  }

  function parseBlockType(nodes, pos) {
    if (pos < nodes.length && isListHead(nodes[pos], 'result')) {
      const r = nodes[pos].items;
      if (r.length !== 2) throw new Error(`Line ${nodes[pos].line}: only single-value block results supported`);
      return { bt: parseValType(r[1]), nextPos: pos + 1 };
    }
    return { bt: 0x40, nextPos: pos };
  }

  function emitMemArg(opName, nodes, pos, out) {
    let align = MEM_OPS[opName][1];
    let offset = 0;
    while (pos < nodes.length && isAtom(nodes[pos])) {
      const v = nodes[pos].val;
      if (v.startsWith('offset=')) {
        offset = parseIntLit(v.slice(7), nodes[pos].line);
        pos++;
      } else if (v.startsWith('align=')) {
        const a = parseIntLit(v.slice(6), nodes[pos].line);
        align = Math.round(Math.log2(Math.max(1, a)));
        pos++;
      } else break;
    }
    encodeU32(align, out);
    encodeU32(offset, out);
    return pos;
  }

  function emitBody(nodes, localMap, labelStack, out) {
    let i = 0;
    while (i < nodes.length) {
      const node = nodes[i];
      if (node.kind === 'list') {
        emitFolded(node, localMap, labelStack, out);
        i++;
        continue;
      }
      if (node.kind !== 'atom') throw new Error(`Line ${node.line}: unexpected token in function body`);
      const op = node.val;
      i++;
      if (op in SIMPLE_OPS) {
        out.push(SIMPLE_OPS[op]);
      } else if (op === 'end') {
        if (labelStack.length === 0) throw new Error(`Line ${node.line}: unmatched 'end'`);
        labelStack.pop();
        out.push(0x0b);
      } else if (op === 'else') {
        out.push(0x05);
      } else if (op === 'block' || op === 'loop' || op === 'if') {
        let lbl = null;
        if (i < nodes.length && isAtom(nodes[i]) && nodes[i].val.startsWith('$')) {
          lbl = nodes[i].val;
          i++;
        }
        const { bt, nextPos } = parseBlockType(nodes, i);
        i = nextPos;
        labelStack.push(lbl);
        out.push(op === 'block' ? 0x02 : op === 'loop' ? 0x03 : 0x04, bt);
      } else if (op === 'br' || op === 'br_if') {
        const depth = resolveLabel(nodes[i++], labelStack);
        out.push(op === 'br' ? 0x0c : 0x0d);
        encodeU32(depth, out);
      } else if (op === 'call') {
        const fIdx = resolveIndex(nodes[i++], funcNameMap, 'function');
        out.push(0x10);
        encodeU32(fIdx, out);
      } else if (op === 'local.get' || op === 'local.set' || op === 'local.tee') {
        const lIdx = resolveIndex(nodes[i++], localMap, 'local');
        out.push(op === 'local.get' ? 0x20 : op === 'local.set' ? 0x21 : 0x22);
        encodeU32(lIdx, out);
      } else if (op === 'global.get' || op === 'global.set') {
        const gIdx = resolveIndex(nodes[i++], globalNameMap, 'global');
        out.push(op === 'global.get' ? 0x23 : 0x24);
        encodeU32(gIdx, out);
      } else if (op in MEM_OPS) {
        out.push(MEM_OPS[op][0]);
        i = emitMemArg(op, nodes, i, out);
      } else if (op === 'memory.size') {
        out.push(0x3f, 0x00);
      } else if (op === 'memory.grow') {
        out.push(0x40, 0x00);
      } else if (op === 'i32.const') {
        const n = nodes[i++];
        out.push(0x41);
        encodeS32(parseIntLit(n.val, n.line), out);
      } else if (op === 'i64.const') {
        const n = nodes[i++];
        out.push(0x42);
        encodeS64(n.val.replace(/_/g, ''), out);
      } else if (op === 'f32.const') {
        const n = nodes[i++];
        out.push(0x43);
        encodeF32(parseFloatLit(n.val, n.line), out);
      } else if (op === 'f64.const') {
        const n = nodes[i++];
        out.push(0x44);
        encodeF64(parseFloatLit(n.val, n.line), out);
      } else {
        throw new Error(`Line ${node.line}: unsupported instruction "${op}"`);
      }
    }
  }

  function emitFolded(listNode, localMap, labelStack, out) {
    const items = listNode.items;
    if (items.length === 0 || !isAtom(items[0])) {
      throw new Error(`Line ${listNode.line}: expected instruction at start of s-expression`);
    }
    const op = items[0].val;
    if (op === 'block' || op === 'loop') {
      let idx = 1;
      let lbl = null;
      if (idx < items.length && isAtom(items[idx]) && items[idx].val.startsWith('$')) {
        lbl = items[idx++].val;
      }
      const { bt, nextPos } = parseBlockType(items, idx);
      idx = nextPos;
      labelStack.push(lbl);
      out.push(op === 'block' ? 0x02 : 0x03, bt);
      emitBody(items.slice(idx), localMap, labelStack, out);
      labelStack.pop();
      out.push(0x0b);
      return;
    }
    if (op === 'if') {
      let idx = 1;
      let lbl = null;
      if (idx < items.length && isAtom(items[idx]) && items[idx].val.startsWith('$')) {
        lbl = items[idx++].val;
      }
      const { bt, nextPos } = parseBlockType(items, idx);
      idx = nextPos;
      const condNodes = [];
      while (idx < items.length && !isListHead(items[idx], 'then')) {
        condNodes.push(items[idx++]);
      }
      if (idx >= items.length || !isListHead(items[idx], 'then')) {
        throw new Error(`Line ${listNode.line}: folded (if ...) requires (then ...)`);
      }
      const thenBody = items[idx++].items.slice(1);
      let elseBody = null;
      if (idx < items.length && isListHead(items[idx], 'else')) {
        elseBody = items[idx++].items.slice(1);
      }
      // Emit condition operands BEFORE the `if` opcode
      emitBody(condNodes, localMap, labelStack, out);
      labelStack.push(lbl);
      out.push(0x04, bt);
      emitBody(thenBody, localMap, labelStack, out);
      if (elseBody) {
        out.push(0x05);
        emitBody(elseBody, localMap, labelStack, out);
      }
      labelStack.pop();
      out.push(0x0b);
      return;
    }

    // Standard folded instruction: separate immediates from folded operand children
    let immEnd = 1;
    if (op === 'br' || op === 'br_if' || op === 'call' ||
        op === 'local.get' || op === 'local.set' || op === 'local.tee' ||
        op === 'global.get' || op === 'global.set' ||
        op === 'i32.const' || op === 'i64.const' || op === 'f32.const' || op === 'f64.const') {
      immEnd = 2;
    } else if (op in MEM_OPS) {
      while (immEnd < items.length && isAtom(items[immEnd]) &&
             (items[immEnd].val.startsWith('offset=') || items[immEnd].val.startsWith('align='))) {
        immEnd++;
      }
    }
    // Emit operand sub-expressions first
    for (let k = immEnd; k < items.length; k++) {
      emitFolded(items[k], localMap, labelStack, out);
    }
    // Emit the instruction + its immediates
    emitBody(items.slice(0, immEnd), localMap, labelStack, out);
  }

  // Assemble binary sections
  const wasm = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

  // 1. Type section
  if (types.length > 0) {
    const sec = [];
    encodeU32(types.length, sec);
    for (const t of types) {
      sec.push(0x60);
      encodeU32(t.params.length, sec);
      for (const p of t.params) sec.push(p);
      encodeU32(t.results.length, sec);
      for (const r of t.results) sec.push(r);
    }
    emitSection(1, sec, wasm);
  }

  // 3. Function section
  if (funcs.length > 0) {
    const sec = [];
    encodeU32(funcs.length, sec);
    for (const f of funcs) encodeU32(f.typeIdx, sec);
    emitSection(3, sec, wasm);
  }

  // 5. Memory section
  if (memory) {
    const sec = [];
    encodeU32(1, sec);
    if (memory.max !== null) {
      sec.push(0x01);
      encodeU32(memory.min, sec);
      encodeU32(memory.max, sec);
    } else {
      sec.push(0x00);
      encodeU32(memory.min, sec);
    }
    emitSection(5, sec, wasm);
  }

  // 6. Global section
  if (globals.length > 0) {
    const sec = [];
    encodeU32(globals.length, sec);
    for (const g of globals) {
      sec.push(g.valtype, g.mut);
      emitBody(g.initNodes, new Map(), [], sec);
      sec.push(0x0b);
    }
    emitSection(6, sec, wasm);
  }

  // 7. Export section
  if (exportsList.length > 0) {
    const sec = [];
    encodeU32(exportsList.length, sec);
    for (const ex of exportsList) {
      encodeStr(ex.name, sec);
      sec.push(ex.kind);
      const map = ex.kind === 0 ? funcNameMap : ex.kind === 3 ? globalNameMap : new Map();
      const idx = ex.kind === 2 ? (typeof ex.ref === 'number' ? ex.ref : parseIntLit(ex.ref.val, ex.line)) : resolveIndex(ex.ref, map, 'export target');
      encodeU32(idx, sec);
    }
    emitSection(7, sec, wasm);
  }

  // 10. Code section
  if (funcs.length > 0) {
    const sec = [];
    encodeU32(funcs.length, sec);
    for (const f of funcs) {
      const fBody = [];
      // Run-length compress locals
      const groups = [];
      for (const lt of f.locals) {
        if (groups.length > 0 && groups[groups.length - 1].type === lt) {
          groups[groups.length - 1].count++;
        } else {
          groups.push({ count: 1, type: lt });
        }
      }
      encodeU32(groups.length, fBody);
      for (const g of groups) {
        encodeU32(g.count, fBody);
        fBody.push(g.type);
      }
      const labelStack = [];
      emitBody(f.body, f.localMap, labelStack, fBody);
      if (labelStack.length !== 0) {
        throw new Error(`Line ${f.line}: unclosed block/loop/if in function ${f.name || ''}`);
      }
      fBody.push(0x0b);
      encodeU32(fBody.length, sec);
      for (let i = 0; i < fBody.length; i++) sec.push(fBody[i]);
    }
    emitSection(10, sec, wasm);
  }

  // 11. Data section
  if (dataSegments.length > 0) {
    const sec = [];
    encodeU32(dataSegments.length, sec);
    for (const d of dataSegments) {
      sec.push(0x00);
      if (d.offNode.kind === 'list' && isAtom(d.offNode.items[0], 'offset')) {
        emitBody(d.offNode.items.slice(1), new Map(), [], sec);
      } else {
        emitBody([d.offNode], new Map(), [], sec);
      }
      sec.push(0x0b);
      encodeU32(d.bytes.length, sec);
      for (let i = 0; i < d.bytes.length; i++) sec.push(d.bytes[i]);
    }
    emitSection(11, sec, wasm);
  }

  return new Uint8Array(wasm);
}

// =========================================================================
// Starter RL Environment Templates (PUFFERWEB_ENV_ABI_V1)
// =========================================================================

export const STARTER_TARGET_CHASE_WAT = `;; PufferWeb Starter Env #1: Target Chase (ABI v1)
;; Edit constants below (step speed, coin radius, rewards) and click Build & Load!
;; State layout (32 bytes per env):
;;   [0] f32 x   [4] f32 y   [8] f32 tx   [12] f32 ty
;;   [16] i32 rng [20] i32 tick [24] i32 score [28] f32 prev_dist
;; Actions (5): 0=stay, 1=left, 2=right, 3=up, 4=down
;; Obs (6): [x, y, tx, ty, tx - x, ty - y]

(module
  (memory (export "memory") 4 16)

  ;; Tunable game constants — try editing these!
  (global $STEP_SPEED f32 (f32.const 0.09))
  (global $COIN_RADIUS f32 (f32.const 0.16))
  (global $SHAPING_COEF f32 (f32.const 1.5))
  (global $COIN_REWARD f32 (f32.const 1.0))
  (global $MAX_TICKS i32 (i32.const 120))

  (func (export "env_abi_version") (result i32) (i32.const 1))
  (func (export "env_obs_dim") (result i32) (i32.const 6))
  (func (export "env_act_dim") (result i32) (i32.const 5))
  (func (export "env_state_bytes") (result i32) (i32.const 32))

  ;; xorshift32 PRNG stored at state+16
  (func $next_rng (param $sp i32) (result i32)
    (local $x i32)
    (local.set $x (i32.load offset=16 (local.get $sp)))
    (if (i32.eqz (local.get $x))
      (then (local.set $x (i32.const 0x1234567)))
    )
    (local.set $x (i32.xor (local.get $x) (i32.shl (local.get $x) (i32.const 13))))
    (local.set $x (i32.xor (local.get $x) (i32.shr_u (local.get $x) (i32.const 17))))
    (local.set $x (i32.xor (local.get $x) (i32.shl (local.get $x) (i32.const 5))))
    (i32.store offset=16 (local.get $sp) (local.get $x))
    (local.get $x)
  )

  ;; Random float in [-0.82, 0.82]
  (func $rand_coord (param $sp i32) (result f32)
    (local $r i32)
    (local.set $r (i32.and (call $next_rng (local.get $sp)) (i32.const 0xFFFF)))
    (f32.sub
      (f32.mul (f32.div (f32.convert_i32_u (local.get $r)) (f32.const 65535.0)) (f32.const 1.64))
      (f32.const 0.82)
    )
  )

  (func $dist (param $x f32) (param $y f32) (param $tx f32) (param $ty f32) (result f32)
    (local $dx f32)
    (local $dy f32)
    (local.set $dx (f32.sub (local.get $tx) (local.get $x)))
    (local.set $dy (f32.sub (local.get $ty) (local.get $y)))
    (f32.sqrt (f32.add (f32.mul (local.get $dx) (local.get $dx)) (f32.mul (local.get $dy) (local.get $dy))))
  )

  (func $write_obs (param $sp i32) (param $op i32)
    (local $x f32) (local $y f32) (local $tx f32) (local $ty f32)
    (local.set $x (f32.load offset=0 (local.get $sp)))
    (local.set $y (f32.load offset=4 (local.get $sp)))
    (local.set $tx (f32.load offset=8 (local.get $sp)))
    (local.set $ty (f32.load offset=12 (local.get $sp)))
    (f32.store offset=0 (local.get $op) (local.get $x))
    (f32.store offset=4 (local.get $op) (local.get $y))
    (f32.store offset=8 (local.get $op) (local.get $tx))
    (f32.store offset=12 (local.get $op) (local.get $ty))
    (f32.store offset=16 (local.get $op) (f32.sub (local.get $tx) (local.get $x)))
    (f32.store offset=20 (local.get $op) (f32.sub (local.get $ty) (local.get $y)))
  )

  (func $reset_inner (param $sp i32) (param $op i32)
    (local $tx f32) (local $ty f32)
    (f32.store offset=0 (local.get $sp) (f32.const 0.0))
    (f32.store offset=4 (local.get $sp) (f32.const 0.0))
    (local.set $tx (call $rand_coord (local.get $sp)))
    (local.set $ty (call $rand_coord (local.get $sp)))
    (f32.store offset=8 (local.get $sp) (local.get $tx))
    (f32.store offset=12 (local.get $sp) (local.get $ty))
    (i32.store offset=20 (local.get $sp) (i32.const 0))
    (i32.store offset=24 (local.get $sp) (i32.const 0))
    (f32.store offset=28 (local.get $sp) (call $dist (f32.const 0.0) (f32.const 0.0) (local.get $tx) (local.get $ty)))
    (call $write_obs (local.get $sp) (local.get $op))
  )

  (func (export "env_reset") (param $sp i32) (param $op i32) (param $seed i32)
    (i32.store offset=16 (local.get $sp) (i32.or (local.get $seed) (i32.const 1)))
    (call $reset_inner (local.get $sp) (local.get $op))
  )

  ;; out_ptr: [0]=reward [4]=terminal [8]=ep_score [12]=ep_perf [16]=ep_len
  (func (export "env_step") (param $sp i32) (param $act i32) (param $op i32) (param $out i32)
    (local $x f32) (local $y f32) (local $tx f32) (local $ty f32)
    (local $d f32) (local $prev_d f32) (local $rew f32)
    (local $tick i32) (local $score i32)

    (local.set $x (f32.load offset=0 (local.get $sp)))
    (local.set $y (f32.load offset=4 (local.get $sp)))
    (local.set $tx (f32.load offset=8 (local.get $sp)))
    (local.set $ty (f32.load offset=12 (local.get $sp)))
    (local.set $tick (i32.add (i32.load offset=20 (local.get $sp)) (i32.const 1)))
    (local.set $score (i32.load offset=24 (local.get $sp)))
    (local.set $prev_d (f32.load offset=28 (local.get $sp)))

    (if (i32.eq (local.get $act) (i32.const 1))
      (then (local.set $x (f32.sub (local.get $x) (global.get $STEP_SPEED))))
    )
    (if (i32.eq (local.get $act) (i32.const 2))
      (then (local.set $x (f32.add (local.get $x) (global.get $STEP_SPEED))))
    )
    (if (i32.eq (local.get $act) (i32.const 3))
      (then (local.set $y (f32.sub (local.get $y) (global.get $STEP_SPEED))))
    )
    (if (i32.eq (local.get $act) (i32.const 4))
      (then (local.set $y (f32.add (local.get $y) (global.get $STEP_SPEED))))
    )
    (local.set $x (f32.max (f32.const -0.92) (f32.min (f32.const 0.92) (local.get $x))))
    (local.set $y (f32.max (f32.const -0.92) (f32.min (f32.const 0.92) (local.get $y))))

    (local.set $d (call $dist (local.get $x) (local.get $y) (local.get $tx) (local.get $ty)))
    (local.set $rew
      (f32.sub
        (f32.mul (f32.sub (local.get $prev_d) (local.get $d)) (global.get $SHAPING_COEF))
        (f32.const 0.004)
      )
    )

    ;; Coin collected!
    (if (f32.lt (local.get $d) (global.get $COIN_RADIUS))
      (then
        (local.set $score (i32.add (local.get $score) (i32.const 1)))
        (local.set $rew (f32.add (local.get $rew) (global.get $COIN_REWARD)))
        (local.set $tx (call $rand_coord (local.get $sp)))
        (local.set $ty (call $rand_coord (local.get $sp)))
        (local.set $d (call $dist (local.get $x) (local.get $y) (local.get $tx) (local.get $ty)))
      )
    )

    (f32.store offset=0 (local.get $sp) (local.get $x))
    (f32.store offset=4 (local.get $sp) (local.get $y))
    (f32.store offset=8 (local.get $sp) (local.get $tx))
    (f32.store offset=12 (local.get $sp) (local.get $ty))
    (i32.store offset=20 (local.get $sp) (local.get $tick))
    (i32.store offset=24 (local.get $sp) (local.get $score))
    (f32.store offset=28 (local.get $sp) (local.get $d))

    (f32.store offset=0 (local.get $out) (local.get $rew))
    (if (i32.ge_s (local.get $tick) (global.get $MAX_TICKS))
      (then
        (f32.store offset=4 (local.get $out) (f32.const 1.0))
        (f32.store offset=8 (local.get $out) (f32.convert_i32_s (local.get $score)))
        (f32.store offset=12 (local.get $out)
          (f32.min (f32.const 1.0) (f32.div (f32.convert_i32_s (local.get $score)) (f32.const 10.0)))
        )
        (f32.store offset=16 (local.get $out) (f32.convert_i32_s (local.get $tick)))
        (call $reset_inner (local.get $sp) (local.get $op))
      )
      (else
        (f32.store offset=4 (local.get $out) (f32.const 0.0))
        (call $write_obs (local.get $sp) (local.get $op))
      )
    )
  )

  ;; Helper: emit one 8-float draw command (kind: 1=rect, 2=circle, 3=line)
  (func $emit_cmd (param $dp i32) (param $idx i32) (param $kind f32)
                  (param $x f32) (param $y f32) (param $w f32) (param $h f32)
                  (param $r f32) (param $g f32) (param $b f32)
    (local $p i32)
    (local.set $p (i32.add (local.get $dp) (i32.mul (local.get $idx) (i32.const 32))))
    (f32.store offset=0 (local.get $p) (local.get $kind))
    (f32.store offset=4 (local.get $p) (local.get $x))
    (f32.store offset=8 (local.get $p) (local.get $y))
    (f32.store offset=12 (local.get $p) (local.get $w))
    (f32.store offset=16 (local.get $p) (local.get $h))
    (f32.store offset=20 (local.get $p) (local.get $r))
    (f32.store offset=24 (local.get $p) (local.get $g))
    (f32.store offset=28 (local.get $p) (local.get $b))
  )

  (func (export "env_render") (param $sp i32) (param $dp i32) (param $max_cmds i32) (result i32)
    (local $ax f32) (local $ay f32) (local $tx f32) (local $ty f32) (local $sc f32)
    (if (i32.lt_s (local.get $max_cmds) (i32.const 5)) (then (return (i32.const 0))))
    (local.set $ax (f32.add (f32.const 0.5) (f32.mul (f32.load offset=0 (local.get $sp)) (f32.const 0.45))))
    (local.set $ay (f32.add (f32.const 0.5) (f32.mul (f32.load offset=4 (local.get $sp)) (f32.const 0.45))))
    (local.set $tx (f32.add (f32.const 0.5) (f32.mul (f32.load offset=8 (local.get $sp)) (f32.const 0.45))))
    (local.set $ty (f32.add (f32.const 0.5) (f32.mul (f32.load offset=12 (local.get $sp)) (f32.const 0.45))))
    (local.set $sc (f32.min (f32.const 1.0) (f32.div (f32.convert_i32_s (i32.load offset=24 (local.get $sp))) (f32.const 10.0))))

    ;; 0: Arena border box
    (call $emit_cmd (local.get $dp) (i32.const 0) (f32.const 1.0)
      (f32.const 0.05) (f32.const 0.08) (f32.const 0.90) (f32.const 0.87)
      (f32.const 0.04) (f32.const 0.14) (f32.const 0.16))
    ;; 1: Score progress bar at top
    (call $emit_cmd (local.get $dp) (i32.const 1) (f32.const 1.0)
      (f32.const 0.05) (f32.const 0.02) (f32.mul (f32.const 0.90) (local.get $sc)) (f32.const 0.035)
      (f32.const 0.25) (f32.const 0.92) (f32.const 0.55))
    ;; 2: Guide line from agent to coin
    (call $emit_cmd (local.get $dp) (i32.const 2) (f32.const 3.0)
      (local.get $ax) (local.get $ay) (local.get $tx) (local.get $ty)
      (f32.const 0.22) (f32.const 0.52) (f32.const 0.56))
    ;; 3: Target coin (gold circle)
    (call $emit_cmd (local.get $dp) (i32.const 3) (f32.const 2.0)
      (local.get $tx) (local.get $ty) (f32.const 0.055) (f32.const 0.0)
      (f32.const 1.0) (f32.const 0.84) (f32.const 0.22))
    ;; 4: RL agent (cyan circle)
    (call $emit_cmd (local.get $dp) (i32.const 4) (f32.const 2.0)
      (local.get $ax) (local.get $ay) (f32.const 0.05) (f32.const 0.0)
      (f32.const 0.0) (f32.const 0.95) (f32.const 0.95))
    (i32.const 5)
  )
)
`;

export const STARTER_TARGET_CHASE_CONFIG = JSON.stringify({
  name: 'Target Chase (Custom)',
  totalAgents: 128,
  horizon: 32,
  hiddenSize: 32,
  numLayers: 2,
  minibatchSize: 2048,
  replayRatio: 2.0,
  learningRate: 0.03,
  gamma: 0.98,
  gaeLambda: 0.95,
  entCoef: 0.01,
  vfCoef: 1.0,
  clipCoef: 0.2,
  maxGradNorm: 0.5,
  momentum: 0.9,
  totalTimesteps: 2000000,
}, null, 2);

export const STARTER_LANE_DODGER_WAT = `;; PufferWeb Starter Env #2: Lane Dodger (ABI v1)
;; Dodge falling meteors across 5 lanes!
;; State layout (32 bytes):
;;   [0] i32 lane (0..4)  [4] i32 meteor_lane (0..4)  [8] f32 meteor_y (0..1)
;;   [12] f32 speed       [16] i32 rng                [20] i32 tick
;;   [24] i32 dodged      [28] i32 unused
;; Actions (3): 0=stay, 1=left, 2=right
;; Obs (5): [lane/4, meteor_lane/4, (meteor_lane-lane)/4, meteor_y, speed*10]

(module
  (memory (export "memory") 4 16)
  (global $BASE_SPEED f32 (f32.const 0.08))
  (global $MAX_TICKS i32 (i32.const 200))

  (func (export "env_abi_version") (result i32) (i32.const 1))
  (func (export "env_obs_dim") (result i32) (i32.const 5))
  (func (export "env_act_dim") (result i32) (i32.const 3))
  (func (export "env_state_bytes") (result i32) (i32.const 32))

  (func $next_rng (param $sp i32) (result i32)
    (local $x i32)
    (local.set $x (i32.load offset=16 (local.get $sp)))
    (if (i32.eqz (local.get $x)) (then (local.set $x (i32.const 0x2468ACE1))))
    (local.set $x (i32.xor (local.get $x) (i32.shl (local.get $x) (i32.const 13))))
    (local.set $x (i32.xor (local.get $x) (i32.shr_u (local.get $x) (i32.const 17))))
    (local.set $x (i32.xor (local.get $x) (i32.shl (local.get $x) (i32.const 5))))
    (i32.store offset=16 (local.get $sp) (local.get $x))
    (local.get $x)
  )

  (func $write_obs (param $sp i32) (param $op i32)
    (local $pl f32) (local $ml f32)
    (local.set $pl (f32.convert_i32_s (i32.load offset=0 (local.get $sp))))
    (local.set $ml (f32.convert_i32_s (i32.load offset=4 (local.get $sp))))
    (f32.store offset=0 (local.get $op) (f32.mul (local.get $pl) (f32.const 0.25)))
    (f32.store offset=4 (local.get $op) (f32.mul (local.get $ml) (f32.const 0.25)))
    (f32.store offset=8 (local.get $op) (f32.mul (f32.sub (local.get $ml) (local.get $pl)) (f32.const 0.25)))
    (f32.store offset=12 (local.get $op) (f32.load offset=8 (local.get $sp)))
    (f32.store offset=16 (local.get $op) (f32.mul (f32.load offset=12 (local.get $sp)) (f32.const 10.0)))
  )

  (func $reset_inner (param $sp i32) (param $op i32)
    (i32.store offset=0 (local.get $sp) (i32.const 2))
    (i32.store offset=4 (local.get $sp) (i32.rem_u (call $next_rng (local.get $sp)) (i32.const 5)))
    (f32.store offset=8 (local.get $sp) (f32.const 0.05))
    (f32.store offset=12 (local.get $sp) (global.get $BASE_SPEED))
    (i32.store offset=20 (local.get $sp) (i32.const 0))
    (i32.store offset=24 (local.get $sp) (i32.const 0))
    (call $write_obs (local.get $sp) (local.get $op))
  )

  (func (export "env_reset") (param $sp i32) (param $op i32) (param $seed i32)
    (i32.store offset=16 (local.get $sp) (i32.or (local.get $seed) (i32.const 1)))
    (call $reset_inner (local.get $sp) (local.get $op))
  )

  (func (export "env_step") (param $sp i32) (param $act i32) (param $op i32) (param $out i32)
    (local $pl i32) (local $ml i32) (local $my f32) (local $spd f32)
    (local $tick i32) (local $dodged i32) (local $rew f32) (local $done i32)

    (local.set $pl (i32.load offset=0 (local.get $sp)))
    (local.set $ml (i32.load offset=4 (local.get $sp)))
    (local.set $my (f32.load offset=8 (local.get $sp)))
    (local.set $spd (f32.load offset=12 (local.get $sp)))
    (local.set $tick (i32.add (i32.load offset=20 (local.get $sp)) (i32.const 1)))
    (local.set $dodged (i32.load offset=24 (local.get $sp)))
    (local.set $rew (f32.const 0.02))
    (local.set $done (i32.const 0))

    (if (i32.eq (local.get $act) (i32.const 1))
      (then (if (i32.gt_s (local.get $pl) (i32.const 0))
        (then (local.set $pl (i32.sub (local.get $pl) (i32.const 1))))))
    )
    (if (i32.eq (local.get $act) (i32.const 2))
      (then (if (i32.lt_s (local.get $pl) (i32.const 4))
        (then (local.set $pl (i32.add (local.get $pl) (i32.const 1))))))
    )

    (local.set $my (f32.add (local.get $my) (local.get $spd)))
    (if (f32.ge (local.get $my) (f32.const 0.88))
      (then
        (if (i32.eq (local.get $pl) (local.get $ml))
          (then
            (local.set $rew (f32.const -1.0))
            (local.set $done (i32.const 1))
          )
          (else
            (local.set $dodged (i32.add (local.get $dodged) (i32.const 1)))
            (local.set $rew (f32.const 0.5))
            (local.set $my (f32.const 0.05))
            (local.set $ml (i32.rem_u (call $next_rng (local.get $sp)) (i32.const 5)))
            (local.set $spd (f32.min (f32.const 0.16) (f32.add (local.get $spd) (f32.const 0.003))))
          )
        )
      )
    )

    (if (i32.ge_s (local.get $tick) (global.get $MAX_TICKS))
      (then (local.set $done (i32.const 1)))
    )

    (i32.store offset=0 (local.get $sp) (local.get $pl))
    (i32.store offset=4 (local.get $sp) (local.get $ml))
    (f32.store offset=8 (local.get $sp) (local.get $my))
    (f32.store offset=12 (local.get $sp) (local.get $spd))
    (i32.store offset=20 (local.get $sp) (local.get $tick))
    (i32.store offset=24 (local.get $sp) (local.get $dodged))

    (f32.store offset=0 (local.get $out) (local.get $rew))
    (if (local.get $done)
      (then
        (f32.store offset=4 (local.get $out) (f32.const 1.0))
        (f32.store offset=8 (local.get $out) (f32.convert_i32_s (local.get $dodged)))
        (f32.store offset=12 (local.get $out)
          (f32.min (f32.const 1.0) (f32.div (f32.convert_i32_s (local.get $dodged)) (f32.const 15.0)))
        )
        (f32.store offset=16 (local.get $out) (f32.convert_i32_s (local.get $tick)))
        (call $reset_inner (local.get $sp) (local.get $op))
      )
      (else
        (f32.store offset=4 (local.get $out) (f32.const 0.0))
        (call $write_obs (local.get $sp) (local.get $op))
      )
    )
  )

  (func $emit_cmd (param $dp i32) (param $idx i32) (param $kind f32)
                  (param $x f32) (param $y f32) (param $w f32) (param $h f32)
                  (param $r f32) (param $g f32) (param $b f32)
    (local $p i32)
    (local.set $p (i32.add (local.get $dp) (i32.mul (local.get $idx) (i32.const 32))))
    (f32.store offset=0 (local.get $p) (local.get $kind))
    (f32.store offset=4 (local.get $p) (local.get $x))
    (f32.store offset=8 (local.get $p) (local.get $y))
    (f32.store offset=12 (local.get $p) (local.get $w))
    (f32.store offset=16 (local.get $p) (local.get $h))
    (f32.store offset=20 (local.get $p) (local.get $r))
    (f32.store offset=24 (local.get $p) (local.get $g))
    (f32.store offset=28 (local.get $p) (local.get $b))
  )

  (func (export "env_render") (param $sp i32) (param $dp i32) (param $max_cmds i32) (result i32)
    (local $px f32) (local $mx f32) (local $my f32)
    (if (i32.lt_s (local.get $max_cmds) (i32.const 4)) (then (return (i32.const 0))))
    (local.set $px (f32.add (f32.const 0.14) (f32.mul (f32.convert_i32_s (i32.load offset=0 (local.get $sp))) (f32.const 0.18))))
    (local.set $mx (f32.add (f32.const 0.14) (f32.mul (f32.convert_i32_s (i32.load offset=4 (local.get $sp))) (f32.const 0.18))))
    (local.set $my (f32.load offset=8 (local.get $sp)))
    ;; Background
    (call $emit_cmd (local.get $dp) (i32.const 0) (f32.const 1.0)
      (f32.const 0.05) (f32.const 0.05) (f32.const 0.90) (f32.const 0.90)
      (f32.const 0.04) (f32.const 0.12) (f32.const 0.15))
    ;; Meteor (red circle)
    (call $emit_cmd (local.get $dp) (i32.const 1) (f32.const 2.0)
      (local.get $mx) (local.get $my) (f32.const 0.065) (f32.const 0.0)
      (f32.const 0.95) (f32.const 0.25) (f32.const 0.25))
    ;; Player (cyan rect)
    (call $emit_cmd (local.get $dp) (i32.const 2) (f32.const 1.0)
      (f32.sub (local.get $px) (f32.const 0.06)) (f32.const 0.84) (f32.const 0.12) (f32.const 0.07)
      (f32.const 0.0) (f32.const 0.95) (f32.const 0.92))
    (i32.const 3)
  )
)
`;

export const STARTER_LANE_DODGER_CONFIG = JSON.stringify({
  name: 'Lane Dodger (Custom)',
  totalAgents: 128,
  horizon: 32,
  hiddenSize: 32,
  numLayers: 2,
  minibatchSize: 2048,
  replayRatio: 2.0,
  learningRate: 0.03,
  gamma: 0.98,
  gaeLambda: 0.95,
  entCoef: 0.01,
  vfCoef: 1.0,
  clipCoef: 0.2,
  maxGradNorm: 0.5,
  momentum: 0.9,
  totalTimesteps: 2000000,
}, null, 2);
