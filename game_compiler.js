// PufferWeb Easy RL Game -> WebGPU WGSL Compiler & Safe Preview Renderer
// Compiles simple JavaScript-like .puf.js RL game definitions directly into
// native WebGPU WGSL compute shaders (env_reset + env_step) in the browser
// with zero runtime overhead, plus a safe bounded AST renderer for draw(s, g).

const MAX_STATE_FIELDS = 48; // float_0..float_7 (8) + extra_floats[0..11] (12) + extra_uints[0..27] (28)

// Map state field slot index [0..47] to EnvState WGSL accessors and 64-word offset
function fieldSlotInfo(slot) {
  if (slot < 8) {
    return {
      slot,
      wordOffset: slot,
      readWgsl: `(*state).float_${slot}`,
      writeWgsl: (expr) => `(*state).float_${slot} = ${expr};`,
    };
  }
  if (slot < 20) {
    const offset = slot - 8;
    return {
      slot,
      wordOffset: 24 + offset,
      readWgsl: `(*state).extra_floats[${offset}u]`,
      writeWgsl: (expr) => `(*state).extra_floats[${offset}u] = ${expr};`,
    };
  }
  const offset = slot - 20;
  return {
    slot,
    wordOffset: 36 + offset,
    readWgsl: `bitcast<f32>((*state).extra_uints[${offset}u])`,
    writeWgsl: (expr) => `(*state).extra_uints[${offset}u] = bitcast<u32>(f32(${expr}));`,
  };
}

class CompileError extends Error {
  constructor(message, line = 1, col = 1) {
    super(`Line ${line}:${col}: ${message}`);
    this.name = 'CompileError';
    this.line = line;
    this.col = col;
    this.rawMessage = message;
  }
}

// =========================================================================
// 1. Tokenizer (with exact line/col tracking)
// =========================================================================
const KEYWORDS = new Set([
  'export', 'default', 'const', 'let', 'var', 'function',
  'if', 'else', 'for', 'while', 'break', 'continue', 'return',
  'true', 'false', 'null',
]);

const MULTI_OPS = [
  '===', '!==', '==', '!=', '<=', '>=', '&&', '||',
  '+=', '-=', '*=', '/=', '%=', '++', '--', '=>', '**',
];

function tokenize(src) {
  const tokens = [];
  let i = 0;
  let line = 1;
  let col = 1;
  const n = src.length;

  const advance = (k = 1) => {
    for (let j = 0; j < k; j++) {
      if (src[i] === '\n') { line++; col = 1; }
      else col++;
      i++;
    }
  };

  while (i < n) {
    const ch = src[i];
    if (ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n') {
      advance();
      continue;
    }
    if (ch === '/' && src[i + 1] === '/') {
      while (i < n && src[i] !== '\n') advance();
      continue;
    }
    if (ch === '/' && src[i + 1] === '*') {
      const sLine = line, sCol = col;
      advance(2);
      while (i < n && !(src[i] === '*' && src[i + 1] === '/')) advance();
      if (i >= n) throw new CompileError('Unterminated block comment', sLine, sCol);
      advance(2);
      continue;
    }

    const tLine = line, tCol = col;

    // String literal
    if (ch === '"' || ch === "'" || ch === '`') {
      const quote = ch;
      advance();
      let val = '';
      while (i < n && src[i] !== quote) {
        if (src[i] === '\\') {
          advance();
          if (i >= n) throw new CompileError('Unterminated string escape', tLine, tCol);
          const esc = src[i];
          if (esc === 'n') val += '\n';
          else if (esc === 't') val += '\t';
          else if (esc === 'r') val += '\r';
          else val += esc;
          advance();
        } else {
          val += src[i];
          advance();
        }
      }
      if (i >= n) throw new CompileError('Unterminated string literal', tLine, tCol);
      advance();
      tokens.push({ type: 'str', value: val, line: tLine, col: tCol });
      continue;
    }

    // Number literal
    if ((ch >= '0' && ch <= '9') || (ch === '.' && src[i + 1] >= '0' && src[i + 1] <= '9')) {
      const start = i;
      if (ch === '0' && (src[i + 1] === 'x' || src[i + 1] === 'X')) {
        advance(2);
        while (i < n && /[0-9a-fA-F]/.test(src[i])) advance();
      } else {
        while (i < n && src[i] >= '0' && src[i] <= '9') advance();
        if (src[i] === '.') {
          advance();
          while (i < n && src[i] >= '0' && src[i] <= '9') advance();
        }
        if (src[i] === 'e' || src[i] === 'E') {
          advance();
          if (src[i] === '+' || src[i] === '-') advance();
          while (i < n && src[i] >= '0' && src[i] <= '9') advance();
        }
      }
      const raw = src.slice(start, i);
      const num = Number(raw);
      if (!Number.isFinite(num)) throw new CompileError(`Invalid number "${raw}"`, tLine, tCol);
      tokens.push({ type: 'num', value: num, raw, line: tLine, col: tCol });
      continue;
    }

    // Identifier / keyword
    if (/[A-Za-z_$]/.test(ch)) {
      const start = i;
      while (i < n && /[A-Za-z0-9_$]/.test(src[i])) advance();
      const val = src.slice(start, i);
      tokens.push({ type: KEYWORDS.has(val) ? 'kw' : 'id', value: val, line: tLine, col: tCol });
      continue;
    }

    // Multi-char operators
    let matchedOp = null;
    for (const op of MULTI_OPS) {
      if (src.startsWith(op, i)) {
        matchedOp = op;
        break;
      }
    }
    if (matchedOp) {
      advance(matchedOp.length);
      tokens.push({ type: 'op', value: matchedOp, line: tLine, col: tCol });
      continue;
    }

    // Single-char punctuation / operators
    if ('+-*/%!<>=&|?:.,;()[]{}'.includes(ch)) {
      advance();
      tokens.push({ type: 'op', value: ch, line: tLine, col: tCol });
      continue;
    }

    throw new CompileError(`Unexpected character "${ch}"`, tLine, tCol);
  }

  tokens.push({ type: 'eof', value: '', line, col });
  return tokens;
}

// =========================================================================
// 2. Recursive-Descent Parser (clean JS subset)
// =========================================================================
class Parser {
  constructor(tokens) {
    this.tokens = tokens;
    this.pos = 0;
  }

  peek(off = 0) {
    return this.tokens[Math.min(this.pos + off, this.tokens.length - 1)];
  }

  next() {
    const t = this.peek();
    if (this.pos < this.tokens.length - 1) this.pos++;
    return t;
  }

  is(type, value = undefined) {
    const t = this.peek();
    return t.type === type && (value === undefined || t.value === value);
  }

  eat(type, value = undefined) {
    if (this.is(type, value)) return this.next();
    return null;
  }

  expect(type, value = undefined) {
    const t = this.peek();
    if (t.type === type && (value === undefined || t.value === value)) return this.next();
    const want = value !== undefined ? `"${value}"` : type;
    throw new CompileError(`Expected ${want}, got "${t.value || t.type}"`, t.line, t.col);
  }

  parseProgram() {
    // Allow optional top-level `const NAME = <expr>;` before:
    //   export const env = { ... };
    //   export default { ... };
    //   const env = { ... };
    //   { ... }
    const topConsts = [];
    while (!this.is('eof')) {
      if (this.eat('op', ';')) continue;
      if (this.eat('kw', 'export')) {
        if (this.eat('kw', 'default')) {
          const obj = this.parseObjectLiteral();
          this.eat('op', ';');
          obj._topConsts = topConsts;
          return obj;
        }
        if (this.is('kw', 'const') || this.is('kw', 'let') || this.is('kw', 'var')) {
          this.next();
          this.expect('id');
          this.expect('op', '=');
          const obj = this.parseObjectLiteral();
          this.eat('op', ';');
          obj._topConsts = topConsts;
          return obj;
        }
        const t = this.peek();
        throw new CompileError('Expected `export const env = { ... }` or `export default { ... }`', t.line, t.col);
      }
      if (this.is('kw', 'const') || this.is('kw', 'let') || this.is('kw', 'var')) {
        const kw = this.next();
        const id = this.expect('id');
        this.expect('op', '=');
        if (this.is('op', '{')) {
          const obj = this.parseObjectLiteral();
          this.eat('op', ';');
          obj._topConsts = topConsts;
          return obj;
        }
        const expr = this.parseExpr();
        this.eat('op', ';');
        topConsts.push({ name: id.value, value: expr, line: kw.line, col: kw.col });
        continue;
      }
      if (this.is('op', '{')) {
        const obj = this.parseObjectLiteral();
        this.eat('op', ';');
        obj._topConsts = topConsts;
        return obj;
      }
      const t = this.peek();
      throw new CompileError('Expected `export const env = { ... }`, top-level `const`, or `{ ... }`', t.line, t.col);
    }
    const t = this.peek();
    throw new CompileError('Expected `export const env = { ... }` or an object literal `{ ... }`', t.line, t.col);
  }

  parseObjectLiteral() {
    const start = this.expect('op', '{');
    const props = [];
    while (!this.is('op', '}') && !this.is('eof')) {
      const keyTok = this.peek();
      let key;
      if (keyTok.type === 'id' || keyTok.type === 'kw' || keyTok.type === 'str') {
        key = this.next().value;
      } else {
        throw new CompileError(`Expected property name, got "${keyTok.value}"`, keyTok.line, keyTok.col);
      }

      if (this.is('op', '(')) {
        // Method shorthand: reset(s) { ... }
        const fn = this.parseFunctionRest(keyTok);
        props.push({ key, value: fn, line: keyTok.line, col: keyTok.col });
      } else if (keyTok.type === 'id' && (this.is('op', ',') || this.is('op', '}'))) {
        // ES6 shorthand property: { reward, done }
        props.push({ key, value: { type: 'Ident', name: key, line: keyTok.line, col: keyTok.col }, line: keyTok.line, col: keyTok.col });
      } else {
        this.expect('op', ':');
        const value = this.parseExpr();
        props.push({ key, value, line: keyTok.line, col: keyTok.col });
      }

      if (!this.eat('op', ',')) break;
    }
    this.expect('op', '}');
    return { type: 'ObjectExpr', props, line: start.line, col: start.col };
  }

  parseFunctionRest(startTok) {
    this.expect('op', '(');
    const params = [];
    while (!this.is('op', ')') && !this.is('eof')) {
      params.push(this.expect('id').value);
      if (!this.eat('op', ',')) break;
    }
    this.expect('op', ')');
    const body = this.parseBlock();
    return { type: 'FunctionExpr', params, body, line: startTok.line, col: startTok.col };
  }

  parseBlock() {
    const start = this.expect('op', '{');
    const stmts = [];
    while (!this.is('op', '}') && !this.is('eof')) {
      if (this.eat('op', ';')) continue;
      stmts.push(this.parseStmt());
    }
    this.expect('op', '}');
    return { type: 'BlockStmt', stmts, line: start.line, col: start.col };
  }

  parseStmt() {
    const t = this.peek();
    if (this.is('op', '{')) return this.parseBlock();
    if (this.is('kw', 'let') || this.is('kw', 'var') || this.is('kw', 'const')) {
      return this.parseVarDecl(true);
    }
    if (this.is('kw', 'if')) return this.parseIfStmt();
    if (this.is('kw', 'for')) return this.parseForStmt();
    if (this.is('kw', 'while')) return this.parseWhileStmt();
    if (this.is('kw', 'return')) {
      this.next();
      let expr = null;
      if (!this.is('op', ';') && !this.is('op', '}')) expr = this.parseExpr();
      this.eat('op', ';');
      return { type: 'ReturnStmt', expr, line: t.line, col: t.col };
    }
    if (this.is('kw', 'break')) {
      this.next();
      this.eat('op', ';');
      return { type: 'BreakStmt', line: t.line, col: t.col };
    }
    if (this.is('kw', 'continue')) {
      this.next();
      this.eat('op', ';');
      return { type: 'ContinueStmt', line: t.line, col: t.col };
    }
    const expr = this.parseExpr();
    this.eat('op', ';');
    return { type: 'ExprStmt', expr, line: t.line, col: t.col };
  }

  parseVarDecl(consumeSemi) {
    const kindTok = this.next();
    const decls = [];
    while (true) {
      const id = this.expect('id');
      let init = null;
      if (this.eat('op', '=')) init = this.parseExpr();
      decls.push({ name: id.value, init, line: id.line, col: id.col });
      if (!this.eat('op', ',')) break;
    }
    if (consumeSemi) this.eat('op', ';');
    return { type: 'VarDecl', kind: kindTok.value, decls, line: kindTok.line, col: kindTok.col };
  }

  parseIfStmt() {
    const start = this.expect('kw', 'if');
    this.expect('op', '(');
    const cond = this.parseExpr();
    this.expect('op', ')');
    const thenBranch = this.parseStmt();
    let elseBranch = null;
    if (this.eat('kw', 'else')) {
      elseBranch = this.parseStmt();
    }
    return { type: 'IfStmt', cond, thenBranch, elseBranch, line: start.line, col: start.col };
  }

  parseForStmt() {
    const start = this.expect('kw', 'for');
    this.expect('op', '(');
    let init = null;
    if (!this.is('op', ';')) {
      if (this.is('kw', 'let') || this.is('kw', 'var') || this.is('kw', 'const')) {
        init = this.parseVarDecl(false);
      } else {
        init = { type: 'ExprStmt', expr: this.parseExpr(), line: this.peek().line, col: this.peek().col };
      }
    }
    this.expect('op', ';');
    let cond = null;
    if (!this.is('op', ';')) cond = this.parseExpr();
    this.expect('op', ';');
    let update = null;
    if (!this.is('op', ')')) update = this.parseExpr();
    this.expect('op', ')');
    const body = this.parseStmt();
    return { type: 'ForStmt', init, cond, update, body, line: start.line, col: start.col };
  }

  parseWhileStmt() {
    const start = this.expect('kw', 'while');
    this.expect('op', '(');
    const cond = this.parseExpr();
    this.expect('op', ')');
    const body = this.parseStmt();
    return { type: 'WhileStmt', cond, body, line: start.line, col: start.col };
  }

  parseExpr() {
    return this.parseAssign();
  }

  parseAssign() {
    // Check arrow function: (a, b) => ... or a => ...
    if (this.is('op', '(') && this._looksLikeArrowParams()) {
      return this.parseArrowFn();
    }
    if (this.is('id') && this.peek(1).type === 'op' && this.peek(1).value === '=>') {
      const p = this.next();
      this.expect('op', '=>');
      const body = this.is('op', '{')
        ? this.parseBlock()
        : { type: 'BlockStmt', stmts: [{ type: 'ReturnStmt', expr: this.parseExpr(), line: p.line, col: p.col }], line: p.line, col: p.col };
      return { type: 'FunctionExpr', params: [p.value], body, line: p.line, col: p.col };
    }

    const left = this.parseTernary();
    const t = this.peek();
    if (t.type === 'op' && ['=', '+=', '-=', '*=', '/=', '%='].includes(t.value)) {
      this.next();
      const right = this.parseAssign();
      return { type: 'AssignExpr', op: t.value, left, right, line: t.line, col: t.col };
    }
    return left;
  }

  _looksLikeArrowParams() {
    let k = 1;
    while (true) {
      const t = this.peek(k);
      if (t.type === 'op' && t.value === ')') {
        const after = this.peek(k + 1);
        return after.type === 'op' && after.value === '=>';
      }
      if (t.type !== 'id') return false;
      k++;
      const sep = this.peek(k);
      if (sep.type === 'op' && sep.value === ',') { k++; continue; }
      if (sep.type === 'op' && sep.value === ')') continue;
      return false;
    }
  }

  parseArrowFn() {
    const start = this.expect('op', '(');
    const params = [];
    while (!this.is('op', ')') && !this.is('eof')) {
      params.push(this.expect('id').value);
      if (!this.eat('op', ',')) break;
    }
    this.expect('op', ')');
    this.expect('op', '=>');
    const body = this.is('op', '{')
      ? this.parseBlock()
      : { type: 'BlockStmt', stmts: [{ type: 'ReturnStmt', expr: this.parseExpr(), line: start.line, col: start.col }], line: start.line, col: start.col };
    return { type: 'FunctionExpr', params, body, line: start.line, col: start.col };
  }

  parseTernary() {
    const cond = this.parseOr();
    if (this.eat('op', '?')) {
      const thenExpr = this.parseAssign();
      this.expect('op', ':');
      const elseExpr = this.parseAssign();
      return { type: 'TernaryExpr', cond, thenExpr, elseExpr, line: cond.line, col: cond.col };
    }
    return cond;
  }

  parseOr() {
    let left = this.parseAnd();
    while (this.is('op', '||')) {
      const op = this.next();
      const right = this.parseAnd();
      left = { type: 'BinaryExpr', op: op.value, left, right, line: op.line, col: op.col };
    }
    return left;
  }

  parseAnd() {
    let left = this.parseEq();
    while (this.is('op', '&&')) {
      const op = this.next();
      const right = this.parseEq();
      left = { type: 'BinaryExpr', op: op.value, left, right, line: op.line, col: op.col };
    }
    return left;
  }

  parseEq() {
    let left = this.parseRel();
    while (this.is('op', '==') || this.is('op', '!=') || this.is('op', '===') || this.is('op', '!==')) {
      const op = this.next();
      const right = this.parseRel();
      left = { type: 'BinaryExpr', op: op.value, left, right, line: op.line, col: op.col };
    }
    return left;
  }

  parseRel() {
    let left = this.parseAdd();
    while (this.is('op', '<') || this.is('op', '<=') || this.is('op', '>') || this.is('op', '>=')) {
      const op = this.next();
      const right = this.parseAdd();
      left = { type: 'BinaryExpr', op: op.value, left, right, line: op.line, col: op.col };
    }
    return left;
  }

  parseAdd() {
    let left = this.parseMul();
    while (this.is('op', '+') || this.is('op', '-')) {
      const op = this.next();
      const right = this.parseMul();
      left = { type: 'BinaryExpr', op: op.value, left, right, line: op.line, col: op.col };
    }
    return left;
  }

  parseMul() {
    let left = this.parseUnary();
    while (this.is('op', '*') || this.is('op', '/') || this.is('op', '%')) {
      const op = this.next();
      const right = this.parseUnary();
      left = { type: 'BinaryExpr', op: op.value, left, right, line: op.line, col: op.col };
    }
    return left;
  }

  parseUnary() {
    const t = this.peek();
    if (t.type === 'op' && (t.value === '-' || t.value === '+' || t.value === '!' || t.value === '++' || t.value === '--')) {
      this.next();
      const arg = this.parseUnary();
      if (t.value === '++' || t.value === '--') {
        return { type: 'UpdateExpr', op: t.value, prefix: true, arg, line: t.line, col: t.col };
      }
      return { type: 'UnaryExpr', op: t.value, arg, line: t.line, col: t.col };
    }
    return this.parsePow();
  }

  parsePow() {
    const left = this.parsePostfix();
    if (this.is('op', '**')) {
      const op = this.next();
      const right = this.parseUnary();
      return { type: 'BinaryExpr', op: '**', left, right, line: op.line, col: op.col };
    }
    return left;
  }

  parsePostfix() {
    let expr = this.parsePrimary();
    while (true) {
      if (this.eat('op', '.')) {
        const prop = this.peek();
        if (prop.type !== 'id' && prop.type !== 'kw') {
          throw new CompileError(`Expected property name after "."`, prop.line, prop.col);
        }
        this.next();
        expr = { type: 'MemberExpr', obj: expr, prop: prop.value, line: prop.line, col: prop.col };
      } else if (this.eat('op', '[')) {
        const index = this.parseExpr();
        this.expect('op', ']');
        expr = { type: 'IndexExpr', obj: expr, index, line: index.line, col: index.col };
      } else if (this.eat('op', '(')) {
        const args = [];
        while (!this.is('op', ')') && !this.is('eof')) {
          args.push(this.parseExpr());
          if (!this.eat('op', ',')) break;
        }
        this.expect('op', ')');
        expr = { type: 'CallExpr', callee: expr, args, line: expr.line, col: expr.col };
      } else if (this.is('op', '++') || this.is('op', '--')) {
        const op = this.next();
        expr = { type: 'UpdateExpr', op: op.value, prefix: false, arg: expr, line: op.line, col: op.col };
      } else {
        break;
      }
    }
    return expr;
  }

  parsePrimary() {
    const t = this.peek();
    if (t.type === 'num') {
      this.next();
      return { type: 'NumLit', value: t.value, line: t.line, col: t.col };
    }
    if (t.type === 'str') {
      this.next();
      return { type: 'StrLit', value: t.value, line: t.line, col: t.col };
    }
    if (t.type === 'kw' && (t.value === 'true' || t.value === 'false')) {
      this.next();
      return { type: 'BoolLit', value: t.value === 'true', line: t.line, col: t.col };
    }
    if (t.type === 'kw' && t.value === 'function') {
      this.next();
      if (this.is('id')) this.next(); // optional fn name
      return this.parseFunctionRest(t);
    }
    if (t.type === 'id') {
      this.next();
      return { type: 'Ident', name: t.value, line: t.line, col: t.col };
    }
    if (this.eat('op', '(')) {
      const expr = this.parseExpr();
      this.expect('op', ')');
      return expr;
    }
    if (this.eat('op', '[')) {
      const elems = [];
      while (!this.is('op', ']') && !this.is('eof')) {
        elems.push(this.parseExpr());
        if (!this.eat('op', ',')) break;
      }
      this.expect('op', ']');
      return { type: 'ArrayExpr', elems, line: t.line, col: t.col };
    }
    if (this.is('op', '{')) {
      return this.parseObjectLiteral();
    }
    throw new CompileError(`Unexpected token "${t.value || t.type}"`, t.line, t.col);
  }
}

// =========================================================================
// 3. Static Constant Evaluator (for metadata, config, state defaults)
// =========================================================================
function evalStatic(node, constEnv = null) {
  if (!node) return undefined;
  switch (node.type) {
    case 'NumLit': return node.value;
    case 'StrLit': return node.value;
    case 'BoolLit': return node.value;
    case 'Ident':
      if (constEnv && constEnv.has(node.name)) return constEnv.get(node.name);
      if (node.name === 'PI') return Math.PI;
      if (node.name === 'TAU') return Math.PI * 2;
      if (node.name === 'E') return Math.E;
      throw new CompileError(`Unsupported identifier "${node.name}" in static config/state`, node.line, node.col);
    case 'MemberExpr':
      if (node.obj.type === 'Ident' && node.obj.name === 'Math') {
        if (node.prop === 'PI') return Math.PI;
        if (node.prop === 'E') return Math.E;
      }
      break;
    case 'UnaryExpr': {
      const v = evalStatic(node.arg, constEnv);
      if (node.op === '-') return -v;
      if (node.op === '+') return +v;
      if (node.op === '!') return !v;
      break;
    }
    case 'BinaryExpr': {
      const l = evalStatic(node.left, constEnv);
      const r = evalStatic(node.right, constEnv);
      if (node.op === '+') return l + r;
      if (node.op === '-') return l - r;
      if (node.op === '*') return l * r;
      if (node.op === '/') return l / r;
      if (node.op === '%') return l % r;
      if (node.op === '**') return Math.pow(l, r);
      break;
    }
    case 'CallExpr': {
      const args = node.args.map((a) => evalStatic(a, constEnv));
      let name = null;
      if (node.callee.type === 'Ident') name = node.callee.name;
      else if (node.callee.type === 'MemberExpr' && node.callee.obj.type === 'Ident' && node.callee.obj.name === 'Math') name = node.callee.prop;
      if (name && typeof Math[name] === 'function') return Math[name](...args);
      break;
    }
    case 'ArrayExpr':
      return node.elems.map((e) => evalStatic(e, constEnv));
    case 'ObjectExpr': {
      const o = {};
      for (const p of node.props) o[p.key] = evalStatic(p.value, constEnv);
      return o;
    }
  }
  throw new CompileError(`Expected constant value in config/state`, node.line, node.col);
}

function fmtF32(v) {
  if (!Number.isFinite(v)) return '0.0';
  if (Object.is(v, -0)) return '0.0';
  const s = String(v);
  if (s.includes('.') || s.includes('e') || s.includes('E')) return s;
  return `${s}.0`;
}

// =========================================================================
// 4. WGSL Code Generator
// =========================================================================
const WGSL_MATH_1 = new Set([
  'abs', 'sqrt', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan',
  'sinh', 'cosh', 'tanh', 'exp', 'exp2', 'log', 'log2',
  'floor', 'ceil', 'round', 'trunc', 'fract', 'sign',
]);
const WGSL_MATH_2 = new Set(['min', 'max', 'pow', 'atan2', 'step']);
const WGSL_MATH_3 = new Set(['clamp', 'mix', 'smoothstep']);

function wgslIdent(name) {
  return String(name).replace(/\$/g, '_d_');
}

class WgslEmitter {
  constructor({ obsDim, actDim, continuous, stateMap, helperMap, constEnv }) {
    this.obsDim = obsDim;
    this.actDim = actDim;
    this.continuous = continuous;
    this.stateMap = stateMap;   // name -> fieldSlotInfo
    this.helperMap = helperMap; // name -> { name, fnNode, takesExplicitState, argParams }
    this.constEnv = constEnv || new Map();
    this.tmpCounter = 0;
    this.loopCounter = 0;
  }

  isStateParam(name) {
    if (name === this.stateParam) return true;
    return this.mode === 'helper' && !this.helperExplicitState && (name === 'state' || name === 's');
  }

  compileFunction(fnNode, mode, extraParams = []) {
    // mode: 'reset' | 'step' | 'observe' | 'helper'
    this.mode = mode;
    if (mode === 'helper') {
      const takesExplicitState = fnNode.params.length > 0 && (fnNode.params[0] === 'state' || fnNode.params[0] === 's');
      this.helperExplicitState = takesExplicitState;
      this.stateParam = takesExplicitState ? fnNode.params[0] : 'state';
      this.actParam = null;
      this.prevActParam = null;
      this.obsParam = null;
      this.helperParams = new Set(takesExplicitState ? fnNode.params.slice(1) : fnNode.params);
    } else {
      this.helperExplicitState = false;
      this.stateParam = fnNode.params[0] || 'state';
      this.actParam = mode === 'step' ? (fnNode.params[1] || 'action') : null;
      this.prevActParam = mode === 'step' ? (fnNode.params[2] || null) : null;
      this.obsParam = mode === 'observe' ? (fnNode.params[1] || 'observations') : null;
      this.helperParams = new Set();
    }
    this.scopes = [new Map()];
    this.lines = [];
    this.indent = 1;
    this.usedLogEpisode = false;
    this.inShortCircuit = false;

    // Copy helper parameters into mutable local vars so users can reassign params in JS style
    for (const [k, t] of extraParams) {
      this.scopes[0].set(k, t);
      if (mode === 'helper') {
        const w = wgslIdent(k);
        this.lines.push(`${this.pad()}var _v_${w}: ${t} = _p_${w};`);
      }
    }

    for (const st of fnNode.body.stmts) {
      this.emitStmt(st);
    }
    return this.lines.join('\n');
  }

  pad() {
    return '    '.repeat(this.indent);
  }

  pushScope() {
    this.scopes.push(new Map());
  }

  popScope() {
    this.scopes.pop();
  }

  declareVar(name, type, kind, line, col) {
    const cur = this.scopes[this.scopes.length - 1];
    if (cur.has(name)) {
      if (kind === 'var' && cur.get(name) === type) {
        return false; // reuse existing local var
      }
      throw new CompileError(`Variable "${name}" is already declared in this scope`, line, col);
    }
    cur.set(name, type);
    return true;
  }

  lookupVar(name) {
    for (let i = this.scopes.length - 1; i >= 0; i--) {
      if (this.scopes[i].has(name)) return this.scopes[i].get(name);
    }
    return null;
  }

  asF32(res) {
    return res.type === 'bool' ? `select(0.0, 1.0, ${res.code})` : res.code;
  }

  asBool(res) {
    return res.type === 'bool' ? res.code : `((${res.code}) != 0.0)`;
  }

  emitBlock(blockNode) {
    this.pushScope();
    for (const st of blockNode.stmts) this.emitStmt(st);
    this.popScope();
  }

  emitScopedBranch(node) {
    if (node.type === 'BlockStmt') {
      this.emitBlock(node);
    } else {
      this.pushScope();
      this.emitStmt(node);
      this.popScope();
    }
  }

  emitStmt(node) {
    switch (node.type) {
      case 'BlockStmt':
        this.lines.push(`${this.pad()}{`);
        this.indent++;
        this.emitBlock(node);
        this.indent--;
        this.lines.push(`${this.pad()}}`);
        return;

      case 'VarDecl':
        for (const d of node.decls) {
          const val = d.init ? this.emitExpr(d.init) : { code: '0.0', type: 'f32' };
          const wgslType = val.type === 'bool' ? 'bool' : 'f32';
          const isNew = this.declareVar(d.name, wgslType, node.kind, d.line, d.col);
          const w = wgslIdent(d.name);
          if (isNew) {
            this.lines.push(`${this.pad()}var _v_${w}: ${wgslType} = ${val.code};`);
          } else {
            this.lines.push(`${this.pad()}_v_${w} = ${val.code};`);
          }
        }
        return;

      case 'IfStmt': {
        const cond = this.asBool(this.emitExpr(node.cond));
        this.lines.push(`${this.pad()}if (${cond}) {`);
        this.indent++;
        this.emitScopedBranch(node.thenBranch);
        this.indent--;
        if (node.elseBranch) {
          this.lines.push(`${this.pad()}} else {`);
          this.indent++;
          this.emitScopedBranch(node.elseBranch);
          this.indent--;
        }
        this.lines.push(`${this.pad()}}`);
        return;
      }

      case 'WhileStmt': {
        const gid = ++this.loopCounter;
        this.lines.push(`${this.pad()}{`);
        this.indent++;
        this.lines.push(`${this.pad()}var _lg${gid}: u32 = 0u;`);
        this.lines.push(`${this.pad()}loop {`);
        this.indent++;
        const cond = this.asBool(this.emitExpr(node.cond));
        this.lines.push(`${this.pad()}if (!(${cond})) { break; }`);
        this.lines.push(`${this.pad()}_lg${gid} = _lg${gid} + 1u; if (_lg${gid} > 4096u) { break; }`);
        this.emitScopedBranch(node.body);
        this.indent--;
        this.lines.push(`${this.pad()}}`);
        this.indent--;
        this.lines.push(`${this.pad()}}`);
        return;
      }

      case 'ForStmt': {
        const gid = ++this.loopCounter;
        this.lines.push(`${this.pad()}{`);
        this.indent++;
        this.pushScope();
        if (node.init) this.emitStmt(node.init);
        this.lines.push(`${this.pad()}var _lg${gid}: u32 = 0u;`);
        this.lines.push(`${this.pad()}loop {`);
        this.indent++;
        const cond = node.cond ? this.asBool(this.emitExpr(node.cond)) : 'true';
        this.lines.push(`${this.pad()}if (!(${cond})) { break; }`);
        this.lines.push(`${this.pad()}_lg${gid} = _lg${gid} + 1u; if (_lg${gid} > 4096u) { break; }`);
        this.emitScopedBranch(node.body);
        if (node.update) {
          this.lines.push(`${this.pad()}continuing {`);
          this.indent++;
          this.emitExprStmt(node.update);
          this.indent--;
          this.lines.push(`${this.pad()}}`);
        }
        this.indent--;
        this.lines.push(`${this.pad()}}`);
        this.popScope();
        this.indent--;
        this.lines.push(`${this.pad()}}`);
        return;
      }

      case 'BreakStmt':
        this.lines.push(`${this.pad()}break;`);
        return;

      case 'ContinueStmt':
        this.lines.push(`${this.pad()}continue;`);
        return;

      case 'ReturnStmt': {
        if (this.mode === 'step') {
          if (!node.expr) {
            this.lines.push(`${this.pad()}*episode_logged_ptr = episode_logged; return vec2<f32>(0.0, 0.0);`);
            return;
          }
          if (node.expr.type === 'ArrayExpr' && node.expr.elems.length >= 2) {
            const r = this.asF32(this.emitExpr(node.expr.elems[0]));
            const d = this.asF32(this.emitExpr(node.expr.elems[1]));
            this.lines.push(`${this.pad()}*episode_logged_ptr = episode_logged; return vec2<f32>(${r}, ${d});`);
            return;
          }
          if (node.expr.type === 'ObjectExpr') {
            let r = '0.0', d = '0.0';
            for (const p of node.expr.props) {
              if (p.key === 'reward' || p.key === 'rew') r = this.asF32(this.emitExpr(p.value));
              if (p.key === 'done' || p.key === 'terminal') d = this.asF32(this.emitExpr(p.value));
            }
            this.lines.push(`${this.pad()}*episode_logged_ptr = episode_logged; return vec2<f32>(${r}, ${d});`);
            return;
          }
          throw new CompileError('step() must return [reward, done] or { reward, done }', node.line, node.col);
        }
        if (this.mode === 'helper') {
          if (!node.expr) {
            this.lines.push(`${this.pad()}return 0.0;`);
          } else {
            const v = this.asF32(this.emitExpr(node.expr));
            this.lines.push(`${this.pad()}return ${v};`);
          }
          return;
        }
        this.lines.push(`${this.pad()}return;`);
        return;
      }

      case 'ExprStmt':
        this.emitExprStmt(node.expr);
        return;
    }
    throw new CompileError(`Unsupported statement type "${node.type}"`, node.line, node.col);
  }

  emitExprStmt(expr) {
    if (expr.type === 'AssignExpr') {
      this.emitAssignStmt(expr);
      return;
    }
    if (expr.type === 'UpdateExpr') {
      this.emitAssignStmt({
        type: 'AssignExpr',
        op: '+=',
        left: expr.arg,
        right: { type: 'NumLit', value: expr.op === '++' ? 1 : -1, line: expr.line, col: expr.col },
        line: expr.line,
        col: expr.col,
      });
      return;
    }
    if (expr.type === 'CallExpr' && expr.callee.type === 'Ident' && expr.callee.name === 'logEpisode') {
      this.emitLogEpisode(expr);
      return;
    }
    if (expr.type === 'CallExpr' && expr.callee.type === 'Ident' && expr.callee.name === 'reset') {
      this.lines.push(`${this.pad()}game_reset(state);`);
      return;
    }
    const r = this.emitExpr(expr);
    this.lines.push(`${this.pad()}_ = ${r.code};`);
  }

  emitLogEpisode(call) {
    this.usedLogEpisode = true;
    const args = call.args.map((a) => this.asF32(this.emitExpr(a)));
    const sc = args[0] || '0.0';
    const pf = args[1] || `clamp(${sc}, 0.0, 1.0)`;
    const ln = args[2] || 'f32((*state).int_4 + 1)';
    this.lines.push(`${this.pad()}(*state).log_score = (*state).log_score + (${sc});`);
    this.lines.push(`${this.pad()}(*state).log_performance = (*state).log_performance + (${pf});`);
    this.lines.push(`${this.pad()}(*state).log_length = (*state).log_length + (${ln});`);
    this.lines.push(`${this.pad()}(*state).log_count = (*state).log_count + 1.0;`);
    if (this.mode === 'step') {
      this.lines.push(`${this.pad()}episode_logged = true;`);
    }
  }

  emitAssignStmt(expr) {
    const { op, left, right, line, col } = expr;
    const rhs = this.emitExpr(right);

    const combine = (curExpr, rhsExpr) => {
      if (op === '=') return rhsExpr;
      const binOp = op[0];
      return `((${curExpr}) ${binOp} (${rhsExpr}))`;
    };

    // State field assignment: state.field = ...
    if (left.type === 'MemberExpr' && left.obj.type === 'Ident' && this.isStateParam(left.obj.name)) {
      const info = this.stateMap.get(left.prop);
      if (!info) {
        const known = Array.from(this.stateMap.keys()).join(', ');
        throw new CompileError(`Unknown state field "${left.obj.name}.${left.prop}". Declared fields: ${known}`, left.line, left.col);
      }
      const val = combine(info.readWgsl, this.asF32(rhs));
      this.lines.push(`${this.pad()}${info.writeWgsl(val)}`);
      return;
    }

    // Observation write: observations[index] = ...
    if (this.mode === 'observe' && left.type === 'IndexExpr' && left.obj.type === 'Ident' && left.obj.name === this.obsParam) {
      const idx = this.asF32(this.emitExpr(left.index));
      const safeIdx = `min(u32(max(0.0, ${idx})), ${this.obsDim - 1}u)`;
      const slot = `observations[environment_index * ${this.obsDim}u + ${safeIdx}]`;
      const val = combine(slot, this.asF32(rhs));
      this.lines.push(`${this.pad()}${slot} = ${val};`);
      return;
    }

    // Local variable assignment
    if (left.type === 'Ident') {
      const vType = this.lookupVar(left.name);
      if (!vType) {
        throw new CompileError(`Assignment to undeclared variable "${left.name}" (use \`let ${left.name} = ...\`)`, left.line, left.col);
      }
      const target = `_v_${wgslIdent(left.name)}`;
      if (vType === 'bool') {
        if (op !== '=') throw new CompileError(`Cannot use "${op}" on boolean variable "${left.name}"`, line, col);
        this.lines.push(`${this.pad()}${target} = ${this.asBool(rhs)};`);
      } else {
        const val = combine(target, this.asF32(rhs));
        this.lines.push(`${this.pad()}${target} = ${val};`);
      }
      return;
    }

    throw new CompileError('Unsupported assignment target', left.line, left.col);
  }

  emitExpr(node) {
    switch (node.type) {
      case 'NumLit':
        return { code: fmtF32(node.value), type: 'f32' };
      case 'BoolLit':
        return { code: node.value ? 'true' : 'false', type: 'bool' };

      case 'Ident': {
        if (node.name === 'PI') return { code: 'PI', type: 'f32' };
        if (node.name === 'TAU') return { code: '(2.0 * PI)', type: 'f32' };
        if (node.name === 'E') return { code: '2.718281828', type: 'f32' };
        if (this.mode === 'step' && node.name === this.actParam) {
          if (this.continuous) {
            return { code: `_get_cont_act(environment_index, 0u)`, type: 'f32' };
          }
          return { code: 'action_input', type: 'f32' };
        }
        if (this.mode === 'step' && this.prevActParam && node.name === this.prevActParam) {
          if (this.continuous) {
            return { code: `_get_prev_cont_act(state, 0u)`, type: 'f32' };
          }
          return { code: '(*state).previous_action', type: 'f32' };
        }
        const vt = this.lookupVar(node.name);
        if (vt) return { code: `_v_${wgslIdent(node.name)}`, type: vt };
        if (this.constEnv.has(node.name)) {
          const cv = this.constEnv.get(node.name);
          if (typeof cv === 'boolean') return { code: cv ? 'true' : 'false', type: 'bool' };
          if (typeof cv === 'number') return { code: fmtF32(cv), type: 'f32' };
        }
        throw new CompileError(`Unknown identifier "${node.name}"`, node.line, node.col);
      }

      case 'MemberExpr': {
        // State field read: state.field
        if (node.obj.type === 'Ident' && this.isStateParam(node.obj.name)) {
          const info = this.stateMap.get(node.prop);
          if (!info) {
            const known = Array.from(this.stateMap.keys()).join(', ');
            throw new CompileError(`Unknown state field "${node.obj.name}.${node.prop}". Declared fields: ${known}`, node.line, node.col);
          }
          return { code: info.readWgsl, type: 'f32' };
        }
        if (node.obj.type === 'Ident' && node.obj.name === 'Math') {
          if (node.prop === 'PI') return { code: 'PI', type: 'f32' };
          if (node.prop === 'E') return { code: '2.718281828', type: 'f32' };
        }
        throw new CompileError(`Unsupported member access ".${node.prop}"`, node.line, node.col);
      }

      case 'IndexExpr': {
        // Continuous action read: action[dim]
        if (this.mode === 'step' && node.obj.type === 'Ident' && node.obj.name === this.actParam) {
          const idx = this.asF32(this.emitExpr(node.index));
          if (this.continuous) {
            return { code: `_get_cont_act(environment_index, min(u32(max(0.0, ${idx})), ${this.actDim - 1}u))`, type: 'f32' };
          }
          return { code: 'action_input', type: 'f32' };
        }
        // Continuous previous action read: previousAction[dim]
        if (this.mode === 'step' && this.prevActParam && node.obj.type === 'Ident' && node.obj.name === this.prevActParam) {
          const idx = this.asF32(this.emitExpr(node.index));
          if (this.continuous) {
            return { code: `_get_prev_cont_act(state, min(u32(max(0.0, ${idx})), ${this.actDim - 1}u))`, type: 'f32' };
          }
          return { code: '(*state).previous_action', type: 'f32' };
        }
        if (this.mode === 'observe' && node.obj.type === 'Ident' && node.obj.name === this.obsParam) {
          const idx = this.asF32(this.emitExpr(node.index));
          return { code: `observations[environment_index * ${this.obsDim}u + min(u32(max(0.0, ${idx})), ${this.obsDim - 1}u)]`, type: 'f32' };
        }
        throw new CompileError('Indexing is only supported on observations[index] and continuous action[index]/previousAction[index]', node.line, node.col);
      }

      case 'UpdateExpr': {
        if (this.inShortCircuit) {
          throw new CompileError(`Cannot use "${node.op}" inside a conditional/short-circuit expression`, node.line, node.col);
        }
        const delta = node.op === '++' ? '1.0' : '-1.0';
        const tmp = `_t${++this.tmpCounter}`;
        if (node.arg.type === 'Ident') {
          const vt = this.lookupVar(node.arg.name);
          if (vt !== 'f32') throw new CompileError(`Cannot apply "${node.op}" to "${node.arg.name}"`, node.line, node.col);
          const target = `_v_${wgslIdent(node.arg.name)}`;
          if (node.prefix) {
            this.lines.push(`${this.pad()}${target} = ${target} + (${delta});`);
            this.lines.push(`${this.pad()}let ${tmp}: f32 = ${target};`);
          } else {
            this.lines.push(`${this.pad()}let ${tmp}: f32 = ${target};`);
            this.lines.push(`${this.pad()}${target} = ${target} + (${delta});`);
          }
          return { code: tmp, type: 'f32' };
        }
        if (node.arg.type === 'MemberExpr' && node.arg.obj.type === 'Ident' && this.isStateParam(node.arg.obj.name)) {
          const info = this.stateMap.get(node.arg.prop);
          if (!info) throw new CompileError(`Unknown state field "${this.stateParam}.${node.arg.prop}"`, node.line, node.col);
          if (node.prefix) {
            this.lines.push(`${this.pad()}${info.writeWgsl(`(${info.readWgsl}) + (${delta})`)}`);
            this.lines.push(`${this.pad()}let ${tmp}: f32 = ${info.readWgsl};`);
          } else {
            this.lines.push(`${this.pad()}let ${tmp}: f32 = ${info.readWgsl};`);
            this.lines.push(`${this.pad()}${info.writeWgsl(`(${tmp}) + (${delta})`)}`);
          }
          return { code: tmp, type: 'f32' };
        }
        throw new CompileError(`Unsupported target for "${node.op}"`, node.line, node.col);
      }

      case 'UnaryExpr': {
        const a = this.emitExpr(node.arg);
        if (node.op === '!') return { code: `(!(${this.asBool(a)}))`, type: 'bool' };
        if (node.op === '-') return { code: `(-(${this.asF32(a)}))`, type: 'f32' };
        if (node.op === '+') return { code: `(${this.asF32(a)})`, type: 'f32' };
        throw new CompileError(`Unsupported unary operator "${node.op}"`, node.line, node.col);
      }

      case 'BinaryExpr': {
        const op = node.op === '===' ? '==' : (node.op === '!==' ? '!=' : node.op);
        if (op === '&&' || op === '||') {
          const l = this.emitExpr(node.left);
          const prevSC = this.inShortCircuit;
          this.inShortCircuit = true;
          const r = this.emitExpr(node.right);
          this.inShortCircuit = prevSC;
          return { code: `((${this.asBool(l)}) ${op} (${this.asBool(r)}))`, type: 'bool' };
        }
        const l = this.emitExpr(node.left);
        const r = this.emitExpr(node.right);
        if (op === '**') {
          return { code: `_pow(${this.asF32(l)}, ${this.asF32(r)})`, type: 'f32' };
        }
        if (['<', '<=', '>', '>='].includes(op)) {
          return { code: `((${this.asF32(l)}) ${op} (${this.asF32(r)}))`, type: 'bool' };
        }
        if (op === '==' || op === '!=') {
          if (l.type === 'bool' && r.type === 'bool') {
            return { code: `((${l.code}) ${op} (${r.code}))`, type: 'bool' };
          }
          return { code: `((${this.asF32(l)}) ${op} (${this.asF32(r)}))`, type: 'bool' };
        }
        if (['+', '-', '*', '/', '%'].includes(op)) {
          return { code: `((${this.asF32(l)}) ${op} (${this.asF32(r)}))`, type: 'f32' };
        }
        throw new CompileError(`Unsupported binary operator "${node.op}"`, node.line, node.col);
      }

      case 'TernaryExpr': {
        const c = this.asBool(this.emitExpr(node.cond));
        const prevSC = this.inShortCircuit;
        this.inShortCircuit = true;
        const t = this.emitExpr(node.thenExpr);
        const e = this.emitExpr(node.elseExpr);
        this.inShortCircuit = prevSC;
        if (t.type === 'bool' && e.type === 'bool') {
          return { code: `select(${e.code}, ${t.code}, ${c})`, type: 'bool' };
        }
        return { code: `select(${this.asF32(e)}, ${this.asF32(t)}, ${c})`, type: 'f32' };
      }

      case 'CallExpr':
        return this.emitCall(node);
    }
    throw new CompileError(`Unsupported expression "${node.type}"`, node.line, node.col);
  }

  emitCall(node) {
    let name = null;
    if (node.callee.type === 'Ident') {
      name = node.callee.name;
    } else if (node.callee.type === 'MemberExpr' && node.callee.obj.type === 'Ident' && node.callee.obj.name === 'Math') {
      name = node.callee.prop;
    } else if (node.callee.type === 'MemberExpr' && node.callee.obj.type === 'Ident' && node.callee.obj.name === 'helpers') {
      name = node.callee.prop;
    }
    if (!name) {
      throw new CompileError('Unsupported function call target', node.line, node.col);
    }

    // Handle helper calls BEFORE emitting args so explicit `s` first-arg is recognized cleanly
    if (this.helperMap.has(name)) {
      const h = this.helperMap.get(name);
      let rawArgs = node.args;
      if (h.takesExplicitState && rawArgs.length > 0 && rawArgs[0].type === 'Ident' && this.isStateParam(rawArgs[0].name)) {
        rawArgs = rawArgs.slice(1);
      }
      const expected = h.argParams.length;
      if (rawArgs.length !== expected) {
        throw new CompileError(`Helper ${name}() expects ${expected} numeric arg(s), got ${rawArgs.length}`, node.line, node.col);
      }
      const callArgs = ['state', ...rawArgs.map((a) => this.asF32(this.emitExpr(a)))];
      return { code: `_h_${wgslIdent(name)}(${callArgs.join(', ')})`, type: 'f32' };
    }

    const args = node.args.map((a) => this.emitExpr(a));

    if (name === 'rand' || name === 'random') {
      return { code: '_rand(state)', type: 'f32' };
    }
    if (name === 'randRange') {
      if (args.length !== 2) throw new CompileError('randRange(low, high) requires 2 arguments', node.line, node.col);
      const a = this.asF32(args[0]), b = this.asF32(args[1]);
      return { code: `((${a}) + _rand(state) * ((${b}) - (${a})))`, type: 'f32' };
    }
    if (name === 'randInt') {
      if (args.length !== 1) throw new CompileError('randInt(count) requires 1 argument', node.line, node.col);
      return { code: `floor(_rand(state) * max(1.0, ${this.asF32(args[0])}))`, type: 'f32' };
    }
    if (name === 'lerp') name = 'mix';
    if (name === 'hypot') {
      if (args.length !== 2) throw new CompileError('hypot(x, y) requires 2 arguments', node.line, node.col);
      return { code: `length(vec2<f32>(${this.asF32(args[0])}, ${this.asF32(args[1])}))`, type: 'f32' };
    }
    if (name === 'pow') {
      if (args.length !== 2) throw new CompileError('pow(x, y) requires 2 arguments', node.line, node.col);
      return { code: `_pow(${this.asF32(args[0])}, ${this.asF32(args[1])})`, type: 'f32' };
    }
    if (name === 'min' || name === 'max') {
      if (args.length < 2) throw new CompileError(`${name}() requires at least 2 arguments`, node.line, node.col);
      let acc = this.asF32(args[0]);
      for (let i = 1; i < args.length; i++) {
        acc = `${name}(${acc}, ${this.asF32(args[i])})`;
      }
      return { code: acc, type: 'f32' };
    }
    if (name === 'select') {
      if (args.length !== 3) throw new CompileError('select(falseVal, trueVal, cond) requires 3 arguments', node.line, node.col);
      return { code: `select(${this.asF32(args[0])}, ${this.asF32(args[1])}, ${this.asBool(args[2])})`, type: 'f32' };
    }
    if (name === 'sqrt' || name === 'log' || name === 'log2' || name === 'asin' || name === 'acos') {
      if (args.length !== 1) throw new CompileError(`${name}() requires 1 argument`, node.line, node.col);
      return { code: `_${name}(${this.asF32(args[0])})`, type: 'f32' };
    }
    if (WGSL_MATH_1.has(name)) {
      if (args.length !== 1) throw new CompileError(`${name}() requires 1 argument`, node.line, node.col);
      return { code: `${name}(${this.asF32(args[0])})`, type: 'f32' };
    }
    if (WGSL_MATH_2.has(name)) {
      if (args.length !== 2) throw new CompileError(`${name}() requires 2 arguments`, node.line, node.col);
      return { code: `${name}(${this.asF32(args[0])}, ${this.asF32(args[1])})`, type: 'f32' };
    }
    if (WGSL_MATH_3.has(name)) {
      if (args.length !== 3) throw new CompileError(`${name}() requires 3 arguments`, node.line, node.col);
      return { code: `${name}(${this.asF32(args[0])}, ${this.asF32(args[1])}, ${this.asF32(args[2])})`, type: 'f32' };
    }
    throw new CompileError(`Unknown function "${name}()"`, node.line, node.col);
  }
}

// =========================================================================
// 5. Safe Bounded AST Evaluator for draw(s, g) (zero eval / zero hang risk)
// =========================================================================
const DRAW_BUILTINS = {
  PI: Math.PI,
  TAU: Math.PI * 2,
  E: Math.E,
  abs: Math.abs,
  min: Math.min,
  max: Math.max,
  clamp: (v, lo, hi) => Math.max(lo, Math.min(hi, v)),
  sqrt: Math.sqrt,
  sin: Math.sin,
  cos: Math.cos,
  tan: Math.tan,
  asin: Math.asin,
  acos: Math.acos,
  atan: Math.atan,
  atan2: Math.atan2,
  sinh: Math.sinh,
  cosh: Math.cosh,
  tanh: Math.tanh,
  hypot: Math.hypot,
  exp: Math.exp,
  exp2: (x) => Math.pow(2, x),
  log: Math.log,
  log2: Math.log2,
  pow: Math.pow,
  floor: Math.floor,
  ceil: Math.ceil,
  round: Math.round,
  trunc: Math.trunc,
  fract: (x) => x - Math.floor(x),
  sign: Math.sign,
  mix: (a, b, t) => a + (b - a) * t,
  lerp: (a, b, t) => a + (b - a) * t,
  step: (e, x) => (x < e ? 0 : 1),
  smoothstep: (e0, e1, x) => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0 || 1)));
    return t * t * (3 - 2 * t);
  },
  select: (f, t, c) => (c ? t : f),
  Math,
};

function buildDrawRunner(drawFnNode, stateFields, constEnv = null, helperMap = null) {
  const fieldList = stateFields.map((f) => ({ name: f.name, wordOffset: f.wordOffset }));

  if (!drawFnNode) {
    // Clean automatic state bar fallback when no draw(s, g) is defined
    return (viewF32, numEnvs, countsOut, cmdsOut, maxCmds = 64) => {
      const n = Math.min(numEnvs, countsOut.length);
      const show = Math.min(fieldList.length, 10);
      for (let i = 0; i < n; i++) {
        let count = 0;
        const baseCmd = i * maxCmds * 8;
        const baseF = i * 64;
        const push = (kind, x, y, w, h, r, gr, b) => {
          if (count >= maxCmds) return;
          const o = baseCmd + count * 8;
          cmdsOut[o] = kind; cmdsOut[o + 1] = x; cmdsOut[o + 2] = y;
          cmdsOut[o + 3] = w; cmdsOut[o + 4] = h;
          cmdsOut[o + 5] = r; cmdsOut[o + 6] = gr; cmdsOut[o + 7] = b;
          count++;
        };
        for (let k = 0; k < show; k++) {
          const val = viewF32[baseF + fieldList[k].wordOffset] || 0;
          const norm = 0.5 + 0.45 * Math.tanh(val);
          const y = 0.08 + (k / Math.max(1, show)) * 0.84;
          const bh = 0.7 / Math.max(1, show);
          push(1, 0.08, y, 0.84 * Math.max(0.02, norm), bh, 0.1, 0.75, 0.85);
        }
        countsOut[i] = count;
      }
    };
  }

  const stateParam = drawFnNode.params[0] || 's';
  const gfxParam = drawFnNode.params[1] || 'g';

  const evalDrawBlock = (stmts, env, budget) => {
    for (const st of stmts) {
      const sig = evalDrawStmt(st, env, budget);
      if (sig) return sig;
    }
    return null;
  };

  const getVar = (env, name) => {
    for (let i = env.length - 1; i >= 0; i--) {
      if (Object.prototype.hasOwnProperty.call(env[i], name)) return env[i][name];
    }
    if (constEnv && constEnv.has(name)) return constEnv.get(name);
    if (Object.prototype.hasOwnProperty.call(DRAW_BUILTINS, name)) return DRAW_BUILTINS[name];
    return 0;
  };

  const setVar = (env, name, val) => {
    for (let i = env.length - 1; i >= 0; i--) {
      if (Object.prototype.hasOwnProperty.call(env[i], name)) {
        env[i][name] = val;
        return;
      }
    }
    env[env.length - 1][name] = val;
  };

  const evalDrawStmt = (node, env, budget) => {
    if (++budget.steps > 2500) return 'return';
    switch (node.type) {
      case 'BlockStmt': {
        env.push({});
        const sig = evalDrawBlock(node.stmts, env, budget);
        env.pop();
        return sig;
      }
      case 'VarDecl':
        for (const d of node.decls) {
          env[env.length - 1][d.name] = d.init ? evalDrawExpr(d.init, env, budget) : 0;
        }
        return null;
      case 'IfStmt': {
        const c = evalDrawExpr(node.cond, env, budget);
        if (c) return evalDrawStmt(node.thenBranch, env, budget);
        if (node.elseBranch) return evalDrawStmt(node.elseBranch, env, budget);
        return null;
      }
      case 'WhileStmt': {
        while (evalDrawExpr(node.cond, env, budget)) {
          if (++budget.steps > 2500) return 'return';
          const sig = evalDrawStmt(node.body, env, budget);
          if (sig === 'break') break;
          if (sig === 'return') return 'return';
        }
        return null;
      }
      case 'ForStmt': {
        env.push({});
        if (node.init) evalDrawStmt(node.init, env, budget);
        while (!node.cond || evalDrawExpr(node.cond, env, budget)) {
          if (++budget.steps > 2500) { env.pop(); return 'return'; }
          const sig = evalDrawStmt(node.body, env, budget);
          if (sig === 'break') break;
          if (sig === 'return') { env.pop(); return 'return'; }
          if (node.update) evalDrawExpr(node.update, env, budget);
        }
        env.pop();
        return null;
      }
      case 'BreakStmt': return 'break';
      case 'ContinueStmt': return 'continue';
      case 'ReturnStmt': return 'return';
      case 'ExprStmt':
        evalDrawExpr(node.expr, env, budget);
        return null;
    }
    return null;
  };

  const evalDrawExpr = (node, env, budget) => {
    if (++budget.steps > 2500) return 0;
    switch (node.type) {
      case 'NumLit': return node.value;
      case 'StrLit': return node.value;
      case 'BoolLit': return node.value;
      case 'Ident': return getVar(env, node.name);
      case 'ArrayExpr': return node.elems.map((e) => evalDrawExpr(e, env, budget));
      case 'IndexExpr': {
        const obj = evalDrawExpr(node.obj, env, budget);
        const idx = Math.trunc(Number(evalDrawExpr(node.index, env, budget)) || 0);
        if (Array.isArray(obj) && idx >= 0 && idx < obj.length) return obj[idx];
        return 0;
      }
      case 'MemberExpr': {
        const obj = evalDrawExpr(node.obj, env, budget);
        if (obj && typeof obj === 'object' && Object.prototype.hasOwnProperty.call(obj, node.prop)) {
          return obj[node.prop];
        }
        return 0;
      }
      case 'UnaryExpr': {
        const v = evalDrawExpr(node.arg, env, budget);
        if (node.op === '-') return -v;
        if (node.op === '+') return +v;
        if (node.op === '!') return !v;
        return v;
      }
      case 'UpdateExpr': {
        if (node.arg.type === 'Ident') {
          const cur = Number(getVar(env, node.arg.name)) || 0;
          const next = node.op === '++' ? cur + 1 : cur - 1;
          setVar(env, node.arg.name, next);
          return node.prefix ? next : cur;
        }
        return 0;
      }
      case 'BinaryExpr': {
        if (node.op === '&&') return evalDrawExpr(node.left, env, budget) && evalDrawExpr(node.right, env, budget);
        if (node.op === '||') return evalDrawExpr(node.left, env, budget) || evalDrawExpr(node.right, env, budget);
        const l = evalDrawExpr(node.left, env, budget);
        const r = evalDrawExpr(node.right, env, budget);
        switch (node.op) {
          case '+': return l + r;
          case '-': return l - r;
          case '*': return l * r;
          case '/': return r === 0 ? 0 : l / r;
          case '%': return r === 0 ? 0 : l % r;
          case '**': return Math.pow(l, r);
          case '<': return l < r;
          case '<=': return l <= r;
          case '>': return l > r;
          case '>=': return l >= r;
          case '==': case '===': return l == r;
          case '!=': case '!==': return l != r;
        }
        return 0;
      }
      case 'TernaryExpr':
        return evalDrawExpr(node.cond, env, budget)
          ? evalDrawExpr(node.thenExpr, env, budget)
          : evalDrawExpr(node.elseExpr, env, budget);
      case 'AssignExpr': {
        const r = evalDrawExpr(node.right, env, budget);
        if (node.left.type === 'Ident') {
          const cur = getVar(env, node.left.name);
          const v = node.op === '=' ? r : node.op === '+=' ? cur + r : node.op === '-=' ? cur - r : node.op === '*=' ? cur * r : node.op === '/=' ? (r === 0 ? 0 : cur / r) : (r === 0 ? 0 : cur % r);
          setVar(env, node.left.name, v);
          return v;
        }
        return r;
      }
      case 'CallExpr': {
        const args = node.args.map((a) => evalDrawExpr(a, env, budget));
        if (node.callee.type === 'MemberExpr') {
          const obj = evalDrawExpr(node.callee.obj, env, budget);
          const fn = obj && typeof obj === 'object' && Object.prototype.hasOwnProperty.call(obj, node.callee.prop)
            ? obj[node.callee.prop]
            : null;
          if (typeof fn === 'function') return fn(...args);
          return 0;
        }
        if (helperMap && node.callee.type === 'Ident' && helperMap.has(node.callee.name)) {
          const h = helperMap.get(node.callee.name);
          const hScope = {};
          let aIdx = 0;
          if (h.takesExplicitState) {
            hScope[h.stateParamName] = getVar(env, stateParam);
            if (node.args[0]?.type === 'Ident' && node.args[0].name === stateParam) aIdx = 1;
          } else {
            hScope.state = getVar(env, stateParam);
            hScope.s = getVar(env, stateParam);
          }
          for (let k = 0; k < h.argParams.length; k++) {
            hScope[h.argParams[k]] = Number(args[aIdx + k]) || 0;
          }
          const hEnv = [hScope];
          for (const st of h.fnNode.body.stmts) {
            if (++budget.steps > 2500) break;
            if (st.type === 'ReturnStmt') return st.expr ? evalDrawExpr(st.expr, hEnv, budget) : 0;
            const sig = evalDrawStmt(st, hEnv, budget);
            if (sig === 'return') break;
          }
          return 0;
        }
        const fn = evalDrawExpr(node.callee, env, budget);
        if (typeof fn === 'function') return fn(...args);
        return 0;
      }
    }
    return 0;
  };

  return (viewF32, numEnvs, countsOut, cmdsOut, maxCmds = 64) => {
    const n = Math.min(numEnvs, countsOut.length);
    for (let i = 0; i < n; i++) {
      let count = 0;
      const baseCmd = i * maxCmds * 8;
      const baseF = i * 64;
      const sObj = {};
      for (let k = 0; k < fieldList.length; k++) {
        const v = viewF32[baseF + fieldList[k].wordOffset];
        sObj[fieldList[k].name] = Number.isFinite(v) ? v : 0;
      }

      const push = (kind, x, y, w, h, r, gr, b) => {
        if (count >= maxCmds) return;
        const o = baseCmd + count * 8;
        cmdsOut[o] = kind;
        cmdsOut[o + 1] = Number.isFinite(x) ? x : 0;
        cmdsOut[o + 2] = Number.isFinite(y) ? y : 0;
        cmdsOut[o + 3] = Number.isFinite(w) ? w : 0;
        cmdsOut[o + 4] = Number.isFinite(h) ? h : 0;
        cmdsOut[o + 5] = Number.isFinite(r) ? r : 1;
        cmdsOut[o + 6] = Number.isFinite(gr) ? gr : 1;
        cmdsOut[o + 7] = Number.isFinite(b) ? b : 1;
        count++;
      };

      const gObj = {
        bg: (r = 0.03, gr = 0.08, b = 0.1) => push(5, 0, 0, 1, 1, r, gr, b),
        rect: (x, y, w, h, r = 1, gr = 1, b = 1) => push(1, x, y, w, h, r, gr, b),
        rectOutline: (x, y, w, h, r = 1, gr = 1, b = 1) => push(4, x, y, w, h, r, gr, b),
        circle: (x, y, rad, r = 1, gr = 1, b = 1) => push(2, x, y, rad, 0, r, gr, b),
        line: (x1, y1, x2, y2, r = 1, gr = 1, b = 1) => push(3, x1, y1, x2, y2, r, gr, b),
        bar: (x, y, w, h, frac, r = 0.2, gr = 0.9, b = 0.6) => {
          const f = Math.max(0, Math.min(1, Number(frac) || 0));
          push(1, x, y, w, h, 0.12, 0.18, 0.22);
          if (f > 0.001) push(1, x, y, w * f, h, r, gr, b);
        },
      };

      const budget = { steps: 0 };
      evalDrawBlock(drawFnNode.body.stmts, [{ [stateParam]: sObj, [gfxParam]: gObj }], budget);
      countsOut[i] = count;
    }
  };
}

// =========================================================================
// 6. Main Public Entry: compilePufferGame(source)
// =========================================================================
export function compilePufferGame(source) {
  const t0 = performance.now();
  const tokens = tokenize(String(source || ''));
  const parser = new Parser(tokens);
  const rootObj = parser.parseProgram();

  const constEnv = new Map();
  for (const tc of (rootObj._topConsts || [])) {
    constEnv.set(tc.name, evalStatic(tc.value, constEnv));
  }

  const propMap = new Map();
  for (const p of rootObj.props) propMap.set(p.key, p);

  const name = propMap.has('name') ? String(evalStatic(propMap.get('name').value, constEnv)) : 'Custom GPU Game';
  if (!propMap.has('obs')) throw new CompileError('Missing required property `obs` (number of observation floats)', rootObj.line, rootObj.col);
  if (!propMap.has('actions')) throw new CompileError('Missing required property `actions` (number of actions)', rootObj.line, rootObj.col);

  const obsDim = Math.round(Number(evalStatic(propMap.get('obs').value, constEnv)));
  const actDim = Math.round(Number(evalStatic(propMap.get('actions').value, constEnv)));
  const continuous = propMap.has('continuous') ? !!evalStatic(propMap.get('continuous').value, constEnv) : false;

  if (!Number.isInteger(obsDim) || obsDim < 1 || obsDim > 256) {
    throw new CompileError(`obs=${obsDim} must be an integer in [1, 256]`, propMap.get('obs').line, propMap.get('obs').col);
  }
  if (continuous) {
    if (!Number.isInteger(actDim) || actDim < 1 || actDim > 4) {
      throw new CompileError(`continuous actions=${actDim} must be an integer in [1, 4]`, propMap.get('actions').line, propMap.get('actions').col);
    }
  } else {
    if (!Number.isInteger(actDim) || actDim < 2 || actDim > 32) {
      throw new CompileError(`discrete actions=${actDim} must be an integer in [2, 32]`, propMap.get('actions').line, propMap.get('actions').col);
    }
  }

  const userConfig = propMap.has('config') ? evalStatic(propMap.get('config').value, constEnv) : {};

  // Parse state fields
  const stateFields = [];
  const stateMap = new Map();
  if (propMap.has('state')) {
    const stObj = evalStatic(propMap.get('state').value, constEnv);
    if (!stObj || typeof stObj !== 'object' || Array.isArray(stObj)) {
      throw new CompileError('`state` must be an object of `{ fieldName: initialNumber }`', propMap.get('state').line, propMap.get('state').col);
    }
    const keys = Object.keys(stObj);
    if (keys.length > MAX_STATE_FIELDS) {
      throw new CompileError(`Too many state fields (${keys.length} > max ${MAX_STATE_FIELDS})`, propMap.get('state').line, propMap.get('state').col);
    }
    keys.forEach((k, idx) => {
      const initVal = Number(stObj[k]);
      const info = { name: k, initVal: Number.isFinite(initVal) ? initVal : 0, ...fieldSlotInfo(idx) };
      stateFields.push(info);
      stateMap.set(k, info);
    });
  }

  // Parse helpers
  const helperMap = new Map();
  if (propMap.has('helpers')) {
    const hVal = propMap.get('helpers').value;
    if (hVal.type !== 'ObjectExpr') {
      throw new CompileError('`helpers` must be an object of functions', hVal.line, hVal.col);
    }
    for (const hp of hVal.props) {
      if (hp.value.type !== 'FunctionExpr') {
        throw new CompileError(`Helper "${hp.key}" must be a function`, hp.line, hp.col);
      }
      const takesExplicitState = hp.value.params.length > 0 && (hp.value.params[0] === 'state' || hp.value.params[0] === 's');
      const stateParamName = takesExplicitState ? hp.value.params[0] : 'state';
      const argParams = takesExplicitState ? hp.value.params.slice(1) : hp.value.params.slice();
      helperMap.set(hp.key, { name: hp.key, fnNode: hp.value, takesExplicitState, stateParamName, argParams });
    }
  }

  const reqFn = (key) => {
    if (!propMap.has(key)) throw new CompileError(`Missing required method \`${key}()\``, rootObj.line, rootObj.col);
    const v = propMap.get(key).value;
    if (v.type !== 'FunctionExpr') throw new CompileError(`\`${key}\` must be a function`, v.line, v.col);
    return v;
  };

  const resetFn = reqFn('reset');
  const stepFn = reqFn('step');
  const observeFn = reqFn('observe');
  const drawFn = propMap.has('draw') && propMap.get('draw').value.type === 'FunctionExpr'
    ? propMap.get('draw').value
    : null;

  const emitter = new WgslEmitter({ obsDim, actDim, continuous, stateMap, helperMap, constEnv });

  // Emit helpers
  const helperWgsl = [];
  for (const [hName, h] of helperMap) {
    const sigParams = ['state: ptr<function, EnvState>', ...h.argParams.map((p) => `_p_${wgslIdent(p)}: f32`)];
    const body = emitter.compileFunction(
      h.fnNode,
      'helper',
      h.argParams.map((p) => [p, 'f32']),
    );
    helperWgsl.push(`fn _h_${wgslIdent(hName)}(${sigParams.join(', ')}) -> f32 {\n${body}\n    return 0.0;\n}`);
  }

  const initLines = stateFields.map((f) => `    ${f.writeWgsl(fmtF32(f.initVal))}`).join('\n');
  const resetBody = emitter.compileFunction(resetFn, 'reset');
  const stepBody = emitter.compileFunction(stepFn, 'step');
  const observeBody = emitter.compileFunction(observeFn, 'observe');

  const contHelper = continuous ? `
fn _get_cont_act(environment_index: u32, dimension_index: u32) -> f32 {
    let raw_value = actions[environment_index * ${actDim}u + dimension_index];
    return clamp(select(0.0, raw_value, raw_value == raw_value), -1.0, 1.0);
}

fn _get_prev_cont_act(state: ptr<function, EnvState>, dimension_index: u32) -> f32 {
    if (dimension_index == 0u) { return (*state).previous_action; }
    if (dimension_index == 1u) { return bitcast<f32>((*state).mask_0); }
    if (dimension_index == 2u) { return bitcast<f32>((*state).mask_1); }
    return bitcast<f32>((*state).mask_2);
}

fn _save_prev_cont_act(environment_index: u32, state: ptr<function, EnvState>) {
    (*state).previous_action = _get_cont_act(environment_index, 0u);
    ${actDim > 1 ? '(*state).mask_0 = bitcast<u32>(_get_cont_act(environment_index, 1u));' : ''}
    ${actDim > 2 ? '(*state).mask_1 = bitcast<u32>(_get_cont_act(environment_index, 2u));' : ''}
    ${actDim > 3 ? '(*state).mask_2 = bitcast<u32>(_get_cont_act(environment_index, 3u));' : ''}
}` : '';

  const resetPrevContLines = continuous
    ? `    (*state).mask_0 = bitcast<u32>(0.0);\n    (*state).mask_1 = bitcast<u32>(0.0);\n    (*state).mask_2 = bitcast<u32>(0.0);\n`
    : '';

  const savePrevActLine = continuous
    ? '    _save_prev_cont_act(environment_index, state);'
    : '    (*state).previous_action = action_input;';

  const wgslBody = `// Auto-generated WebGPU compute shader for "${name}" (obs=${obsDim}, act=${actDim}${continuous ? ', continuous' : ''})
fn _rand(state: ptr<function, EnvState>) -> f32 {
    (*state).random_state = xorshift32((*state).random_state);
    return random_float((*state).random_state);
}

fn _sqrt(value: f32) -> f32 { return sqrt(max(value, 0.0)); }
fn _log(value: f32) -> f32 { return log(max(value, 1e-30)); }
fn _log2(value: f32) -> f32 { return log2(max(value, 1e-30)); }
fn _asin(value: f32) -> f32 { return asin(clamp(value, -1.0, 1.0)); }
fn _acos(value: f32) -> f32 { return acos(clamp(value, -1.0, 1.0)); }

fn _pow(base_value: f32, exponent_value: f32) -> f32 {
    if (base_value >= 0.0) {
        if (base_value == 0.0 && exponent_value == 0.0) { return 1.0; }
        return pow(base_value, exponent_value);
    }
    let rounded_exponent = round(exponent_value);
    if (abs(exponent_value - rounded_exponent) < 1e-5) {
        let power_value = pow(-base_value, rounded_exponent);
        return select(power_value, -power_value, (abs(rounded_exponent) % 2.0) > 0.5);
    }
    return 0.0;
}${contHelper}

${helperWgsl.join('\n\n')}

fn game_reset(state: ptr<function, EnvState>) {
${initLines}
    (*state).previous_action = 0.0;
${resetPrevContLines}    (*state).mask_3 = bitcast<u32>(0.0);
    (*state).int_4 = 0;
${resetBody}
}

fn game_observe(environment_index: u32, state: ptr<function, EnvState>) {
    for (var observation_index: u32 = 0u; observation_index < ${obsDim}u; observation_index = observation_index + 1u) {
        observations[environment_index * ${obsDim}u + observation_index] = 0.0;
    }
${observeBody}
    for (var observation_index: u32 = 0u; observation_index < ${obsDim}u; observation_index = observation_index + 1u) {
        let observation_value = observations[environment_index * ${obsDim}u + observation_index];
        observations[environment_index * ${obsDim}u + observation_index] = select(0.0, clamp(observation_value, -1e4, 1e4), observation_value == observation_value && abs(observation_value) < 1e30);
    }
}

fn game_step(environment_index: u32, state: ptr<function, EnvState>, action_input: f32) -> vec2<f32> {
    var episode_logged: bool = false;
    let step_result = _game_step_inner(environment_index, state, action_input, &episode_logged);
    let step_reward = select(0.0, clamp(step_result.x, -1e4, 1e4), step_result.x == step_result.x && abs(step_result.x) < 1e30);
    let is_done = step_result.y > 0.5;
    let return_accumulator = bitcast<f32>((*state).mask_3) + step_reward;
    (*state).mask_3 = bitcast<u32>(return_accumulator);
    (*state).int_4 = (*state).int_4 + 1;
${savePrevActLine}
    if (is_done && !episode_logged) {
        (*state).log_score = (*state).log_score + return_accumulator;
        (*state).log_performance = (*state).log_performance + clamp(return_accumulator, 0.0, 1.0);
        (*state).log_length = (*state).log_length + f32((*state).int_4);
        (*state).log_count = (*state).log_count + 1.0;
    }
    return vec2<f32>(step_reward, select(0.0, 1.0, is_done));
}

fn _game_step_inner(environment_index: u32, state: ptr<function, EnvState>, action_input: f32, episode_logged_ptr: ptr<function, bool>) -> vec2<f32> {
    var episode_logged: bool = false;
${stepBody}
    *episode_logged_ptr = episode_logged;
    return vec2<f32>(0.0, 0.0);
}

@compute @workgroup_size(64, 1, 1)
fn env_reset(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state: EnvState;
    initialize_environment_base(&state, environment_index);
    game_reset(&state);
    game_observe(environment_index, &state);
    rewards[environment_index] = 0.0;
    terminals[environment_index] = 0.0;
    environments[environment_index] = state;
}

@compute @workgroup_size(64, 1, 1)
fn env_step(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state = environments[environment_index];
    let current_action = ${continuous ? '0.0' : 'actions[environment_index]'};
    let step_result = game_step(environment_index, &state, current_action);
    rewards[environment_index] = step_result.x;
    terminals[environment_index] = step_result.y;
    if (step_result.y > 0.5) {
        game_reset(&state);
    }
    game_observe(environment_index, &state);
    environments[environment_index] = state;
}
`;

  const fixedWgslBody = wgslBody;

  const renderViewEnvs = buildDrawRunner(drawFn, stateFields, constEnv, helperMap);
  const compileMs = performance.now() - t0;

  return {
    name,
    obsDim,
    actDim,
    continuous,
    userConfig,
    stateFields,
    wgslBody: fixedWgslBody,
    renderViewEnvs,
    compileMs,
  };
}

// =========================================================================
// 7. Curated GPU Starter Games for Teaching RL
// =========================================================================
export const STARTER_GPU_GAMES = [
  {
    id: 'gpu-target-chase',
    name: 'Target Chase (GPU)',
    mode: 'game',
    source: `/* ============================================================================
 * PUFFERWEB GPU RL GAME — LLM GENERATION PROMPT & COMPILER SPEC (.puf.js)
 * ============================================================================
 * Copy-paste this entire file into an LLM and ask:
 *   "Turn this PufferWeb .puf.js template into a playable, RL-trainable <GAME>
 *    (e.g. Snake, Asteroids, Dodgeball, Soccer, Ski Slalom, Lunar Lander) that
 *    learns fast with PPO and looks crisp in a 4x4 grid. Output ONLY the code."
 *
 * COMPILER CONTRACT (compiles directly to native WebGPU WGSL in the browser):
 * 1. Top-level: optional numeric/boolean const NAME = value; + ONE
 *    export const env = { name, obs, actions, continuous, config, state,
 *    helpers, reset, step, observe, draw };.
 * 2. Dimensions:
 *    - obs: integer 1..256 (normalized floats, ideally 4..24 in [-1, 1]).
 *    - actions: integer 2..32 if continuous: false, or 1..4 if true.
 *    - state: flat object of <= 48 named scalar floats ONLY (NO arrays,
 *      NO nested objects, NO strings — name multiple entities explicitly like
 *      hazard_1_x, hazard_1_y, hazard_2_x, ...).
 * 3. Allowed JS inside reset, step, observe, helpers:
 *    - let/const/var scalar floats & bools; if/else, for, while,
 *      break, continue, return, ternary ? :, arithmetic/comparisons/
 *      &&/||/!, +=/-=/*=//=/++/--.
 *    - Constants: PI, TAU, E.
 *    - RNG: rand(), randRange(low, high), randInt(count).
 *    - Math: abs, sqrt, sin, cos, tan, asin, acos, atan,
 *      atan2, sinh, cosh, tanh, exp, exp2, log, log2,
 *      floor, ceil, round, trunc, fract, sign, min, max,
 *      pow, hypot, clamp(v, lo, hi), lerp(a, b, t)/mix,
 *      smoothstep(e0, e1, x), select(falseVal, trueVal, cond).
 *    - DISALLOWED: JS arrays (except observations[i], continuous action[i]/
 *      previousAction[i], and return [reward, episode_done]), objects,
 *      strings, switch, bitwise ops (&, |, <<, >>), nested/arrow
 *      functions, for..of, classes, destructuring, ++/-- inside ? :.
 *    - Use clear descriptive variable names (no single-character shorthand).
 * 4. Methods:
 *    - helpers: optional helper functions name(state, arg_a, ...) { return num; }.
 *      Put reward logic in helpers.computeReward(state, ..., action, previousAction).
 *    - reset(state): randomize spawns/targets so PPO generalizes.
 *    - step(state, action, previousAction): update physics, call
 *      logEpisode(true_score, clamp(perf_0_to_1, 0, 1), state.step_count) when
 *      episode_done is true, and return [reward, episode_done];.
 *    - observe(state, observations): write normalized observations[0..obs-1]
 *      including relative offsets/velocities to goals & hazards.
 * 5. RL LEARNABILITY TIPS (learns cleanly in 10-30s on WebGPU PPO):
 *    - Keep episodes ~60-300 steps; include smooth progress shaping + clear
 *      terminal win/crash reward; log the TRUE game score in logEpisode.
 *    - Good default config: totalAgents: 2048, horizon: 32..64, hiddenSize: 64,
 *      numLayers: 2, learningRate: 0.015..0.03, gamma: 0.99, entCoef: 0.01.
 * 6. VISUAL RENDERING — draw(state, graphics):
 *    - Canvas is normalized [0, 1] x [0, 1] ((0,0)=top-left, (1,1)=bottom-right),
 *      max 64 primitives/frame, RGB floats in [0, 1]:
 *        graphics.bg(r, g, b)                      // clear background first
 *        graphics.rect(x, y, w, h, r, g, b)        // filled rect
 *        graphics.rectOutline(x, y, w, h, r, g, b) // box border
 *        graphics.circle(cx, cy, radius, r, g, b)  // filled circle
 *        graphics.line(x1, y1, x2, y2, r, g, b)    // line segment
 *        graphics.bar(x, y, w, h, frac, r, g, b)   // HUD progress bar [0..1]
 *    - Make it look crisp in a 4x4 grid: dark background, subtle arena border,
 *      bold high-contrast silhouettes (cyan player, gold goal, red hazards),
 *      heading/velocity/aim lines, and a compact HUD score/health bar.
 * ============================================================================ */

// Starter Example: Target Chase (press Ctrl+S or Run to compile & train on GPU)
export const env = {
  name: "Target Chase",
  obs: 6,           // [player_x, player_y, velocity_x, velocity_y, delta_x, delta_y]
  actions: 5,       // 0:coast, 1:left, 2:right, 3:up, 4:down
  continuous: false,

  config: {
    totalAgents: 2048,
    horizon: 32,
    hiddenSize: 64,
    numLayers: 2,
    learningRate: 0.03,
    gamma: 0.99,
    entCoef: 0.01,
  },

  // Up to 48 named state floats (packed automatically into GPU EnvState)
  state: {
    player_x: 0.5,
    player_y: 0.5,
    velocity_x: 0.0,
    velocity_y: 0.0,
    target_x: 0.7,
    target_y: 0.3,
    score: 0.0,
    step_count: 0.0,
  },

  helpers: {
        computeReward(state, distance, collected_target, action, previousAction) {
      let reward = -distance * 0.025;
      if (collected_target > 0.5) {
        reward += 1.0;
      }
      return reward;
    },
  },

  reset(state) {
    state.player_x = 0.5;
    state.player_y = 0.5;
    state.velocity_x = 0.0;
    state.velocity_y = 0.0;
    state.target_x = randRange(0.12, 0.88);
    state.target_y = randRange(0.12, 0.88);
    state.score = 0.0;
    state.step_count = 0.0;
  },

  step(state, action, previousAction) {
    let acceleration_x = 0.0;
    let acceleration_y = 0.0;
    if (action == 1) { acceleration_x = -0.016; }
    if (action == 2) { acceleration_x =  0.016; }
    if (action == 3) { acceleration_y = -0.016; }
    if (action == 4) { acceleration_y =  0.016; }

    state.velocity_x = clamp(state.velocity_x * 0.85 + acceleration_x, -0.055, 0.055);
    state.velocity_y = clamp(state.velocity_y * 0.85 + acceleration_y, -0.055, 0.055);
    state.player_x = clamp(state.player_x + state.velocity_x, 0.04, 0.96);
    state.player_y = clamp(state.player_y + state.velocity_y, 0.04, 0.96);
    state.step_count += 1;

    let delta_x = state.target_x - state.player_x;
    let delta_y = state.target_y - state.player_y;
    let distance = sqrt(delta_x * delta_x + delta_y * delta_y);
    let collected_target = distance < 0.075;

    let reward = computeReward(state, distance, collected_target, action, previousAction);

    if (collected_target) {
      state.score += 1.0;
      state.target_x = randRange(0.12, 0.88);
      state.target_y = randRange(0.12, 0.88);
    }

    let episode_done = state.step_count >= 160;
    if (episode_done) {
      logEpisode(state.score, min(state.score / 12.0, 1.0), state.step_count);
    }
    return [reward, episode_done];
  },

  observe(state, observations) {
    observations[0] = state.player_x * 2.0 - 1.0;
    observations[1] = state.player_y * 2.0 - 1.0;
    observations[2] = state.velocity_x * 18.0;
    observations[3] = state.velocity_y * 18.0;
    observations[4] = state.target_x - state.player_x;
    observations[5] = state.target_y - state.player_y;
  },

  draw(state, graphics) {
    graphics.bg(0.03, 0.07, 0.10);
    graphics.rectOutline(0.04, 0.04, 0.92, 0.92, 0.12, 0.35, 0.42);
    graphics.line(state.player_x, state.player_y, state.target_x, state.target_y, 0.14, 0.38, 0.44);
    graphics.circle(state.target_x, state.target_y, 0.045, 1.0, 0.84, 0.20);
    graphics.circle(state.player_x, state.player_y, 0.038, 0.12, 0.95, 0.86);
    graphics.bar(0.06, 0.955, 0.88, 0.025, state.score / 12.0, 0.25, 0.95, 0.55);
  },
};
`,
  },
  {
    id: 'gpu-rocket-lander',
    name: 'Rocket Lander (GPU)',
    mode: 'game',
    source: `// Rocket Lander — 2D Thrust & Soft Landing RL Playground
// Try tweaking computeReward(), gravity, fuel penalty, or landing pad width!
export const env = {
  name: "Rocket Lander",
  obs: 8,           // [rocket_x, rocket_y, velocity_x, velocity_y, pad_x, fuel, pad_offset_x, altitude]
  actions: 4,       // 0:coast, 1:main thrust, 2:left thruster, 3:right thruster
  continuous: false,

  config: {
    totalAgents: 2048,
    horizon: 64,
    hiddenSize: 64,
    numLayers: 2,
    learningRate: 0.015,
    gamma: 0.99,
    entCoef: 0.01,
  },

  state: {
    rocket_x: 0.5,
    rocket_y: 0.15,
    velocity_x: 0.0,
    velocity_y: 0.0,
    pad_x: 0.5,
    fuel: 1.0,
    thruster_mode: 0.0,
    score: 0.0,
    step_count: 0.0,
  },

  helpers: {
        computeReward(state, pad_distance_x, speed, fuel_used, landed_softly, crashed, out_of_bounds, action, previousAction) {
      let reward = -pad_distance_x * 0.03 - fuel_used * 0.2;
      if (landed_softly > 0.5) {
        reward += 5.0 + state.fuel * 3.0;
      } else if (crashed > 0.5) {
        reward -= 2.0 + pad_distance_x * 3.0 + speed * 40.0;
      } else if (out_of_bounds > 0.5) {
        reward -= 2.0;
      }
      return reward;
    },
  },

  reset(state) {
    state.rocket_x = randRange(0.20, 0.80);
    state.rocket_y = randRange(0.10, 0.22);
    state.velocity_x = randRange(-0.008, 0.008);
    state.velocity_y = 0.0;
    state.pad_x = randRange(0.22, 0.78);
    state.fuel = 1.0;
    state.thruster_mode = 0.0;
    state.score = 0.0;
    state.step_count = 0.0;
  },

  step(state, action, previousAction) {
    let gravity = 0.00085;
    let acceleration_x = 0.0;
    let acceleration_y = gravity;
    let fuel_used = 0.0;
    state.thruster_mode = 0.0;

    if (state.fuel > 0.0) {
      if (action == 1) { acceleration_y -= 0.0019; fuel_used = 0.008; state.thruster_mode = 1.0; }
      if (action == 2) { acceleration_x -= 0.0012; fuel_used = 0.004; state.thruster_mode = 2.0; }
      if (action == 3) { acceleration_x += 0.0012; fuel_used = 0.004; state.thruster_mode = 3.0; }
    }
    state.fuel = max(0.0, state.fuel - fuel_used);

    state.velocity_x = clamp(state.velocity_x + acceleration_x, -0.04, 0.04);
    state.velocity_y = clamp(state.velocity_y + acceleration_y, -0.04, 0.04);
    state.rocket_x += state.velocity_x;
    state.rocket_y += state.velocity_y;
    state.step_count += 1;

    let pad_distance_x = abs(state.rocket_x - state.pad_x);
    let speed = sqrt(state.velocity_x * state.velocity_x + state.velocity_y * state.velocity_y);
    let touched_ground = state.rocket_y >= 0.88;
    let landed_softly = touched_ground && pad_distance_x < 0.09 && speed < 0.015;
    let crashed = touched_ground && !landed_softly;
    let out_of_bounds = !touched_ground && (state.rocket_x < 0.03 || state.rocket_x > 0.97 || state.rocket_y < 0.02 || state.step_count >= 200);
    let episode_done = touched_ground || out_of_bounds;
    let performance = 0.0;

    if (landed_softly) {
      state.score = 5.0 + state.fuel * 3.0;
      performance = 1.0;
    } else if (crashed) {
      state.score = max(0.0, 1.0 - pad_distance_x * 2.0);
    }

    let reward = computeReward(state, pad_distance_x, speed, fuel_used, landed_softly, crashed, out_of_bounds, action, previousAction);

    if (episode_done) {
      logEpisode(state.score, performance, state.step_count);
    }
    return [reward, episode_done];
  },

  observe(state, observations) {
    observations[0] = state.rocket_x * 2.0 - 1.0;
    observations[1] = state.rocket_y * 2.0 - 1.0;
    observations[2] = state.velocity_x * 25.0;
    observations[3] = state.velocity_y * 25.0;
    observations[4] = state.pad_x * 2.0 - 1.0;
    observations[5] = state.fuel;
    observations[6] = state.pad_x - state.rocket_x;
    observations[7] = 0.88 - state.rocket_y;
  },

  draw(state, graphics) {
    graphics.bg(0.02, 0.04, 0.08);
    graphics.rect(0.0, 0.88, 1.0, 0.12, 0.12, 0.16, 0.20);                        // ground
    graphics.rect(state.pad_x - 0.09, 0.87, 0.18, 0.025, 0.20, 0.95, 0.50);       // landing pad
    if (state.thruster_mode == 1) {
      graphics.circle(state.rocket_x, state.rocket_y + 0.045, 0.022, 1.0, 0.55, 0.12); // main flame
    }
    graphics.rect(state.rocket_x - 0.025, state.rocket_y - 0.035, 0.05, 0.06, 0.88, 0.94, 0.98);
    graphics.bar(0.04, 0.03, 0.26, 0.025, state.fuel, 1.0, 0.78, 0.20);           // fuel bar
  },
};
`,
  },
  {
    id: 'gpu-pendulum-cont',
    name: 'Pendulum Swing-Up (Continuous GPU)',
    mode: 'game',
    source: `// Continuous Control Pendulum Swing-Up (1D Continuous Torque on WebGPU!)
// Demonstrates continuous action spaces (action[0] and previousAction[0] in [-1, 1]).
export const env = {
  name: "Pendulum Swing-Up",
  obs: 3,           // [cos(angle), sin(angle), angular_velocity / 8]
  actions: 1,       // 1D continuous torque in [-1, 1]
  continuous: true,

  config: {
    totalAgents: 2048,
    horizon: 64,
    hiddenSize: 64,
    numLayers: 2,
    learningRate: 0.01,
    gamma: 0.99,
    entCoef: 0.001,
  },

  state: {
    angle: 3.14159,
    angular_velocity: 0.0,
    applied_torque: 0.0,
    episode_return: 0.0,
    step_count: 0.0,
  },

  helpers: {
        computeReward(state, angle, angular_velocity, torque_input, action_value, previous_action_valueue) {
      let reward = cos(angle) - 0.05 * angular_velocity * angular_velocity - 0.01 * torque_input * torque_input;
      return reward;
    },
  },

  reset(state) {
    state.angle = randRange(-PI, PI);
    state.angular_velocity = randRange(-1.0, 1.0);
    state.applied_torque = 0.0;
    state.episode_return = 0.0;
    state.step_count = 0.0;
  },

  step(state, action, previousAction) {
    let action_value = clamp(action[0], -1.0, 1.0);
    let previous_action_valueue = previousAction[0];
    let torque_input = action_value * 2.0;
    state.applied_torque = torque_input;
    let gravity = 10.0;
    let time_step = 0.05;

    let angular_velocity = clamp(
      state.angular_velocity + (3.0 * gravity / 2.0 * sin(state.angle) + 3.0 * torque_input) * time_step,
      -8.0,
      8.0
    );
    let angle = state.angle + angular_velocity * time_step;
    // Wrap angle to [-PI, PI]
    if (angle > PI) { angle -= TAU; }
    if (angle < -PI) { angle += TAU; }

    state.angle = angle;
    state.angular_velocity = angular_velocity;
    state.step_count += 1;

    let reward = computeReward(state, angle, angular_velocity, torque_input, action_value, previous_action_valueue);
    state.episode_return += reward;

    let episode_done = state.step_count >= 200;
    if (episode_done) {
      logEpisode(state.episode_return, clamp((state.episode_return + 150.0) / 350.0, 0.0, 1.0), state.step_count);
    }
    return [reward, episode_done];
  },

  observe(state, observations) {
    observations[0] = cos(state.angle);
    observations[1] = sin(state.angle);
    observations[2] = state.angular_velocity / 8.0;
  },

  draw(state, graphics) {
    graphics.bg(0.03, 0.06, 0.09);
    let pivot_x = 0.5;
    let pivot_y = 0.52;
    let arm_length = 0.34;
    let bob_x = pivot_x + sin(state.angle) * arm_length;
    let bob_y = pivot_y - cos(state.angle) * arm_length;
    graphics.line(pivot_x, pivot_y - arm_length - 0.05, pivot_x, pivot_y - arm_length + 0.05, 0.25, 0.85, 0.55); // upright target
    graphics.line(pivot_x, pivot_y, bob_x, bob_y, 0.85, 0.92, 0.95);
    graphics.circle(pivot_x, pivot_y, 0.025, 0.45, 0.65, 0.75);
    graphics.circle(bob_x, bob_y, 0.045, 0.15, 0.92, 0.85);
    graphics.bar(0.30, 0.92, 0.40, 0.025, (state.applied_torque + 2.0) * 0.25, 0.95, 0.60, 0.20);
  },
};
`,
  },
  {
    id: 'gpu-lava-grid',
    name: 'Lava Maze Grid (GPU)',
    mode: 'game',
    source: `// Lava Maze Grid — Classic 7x7 Gridworld with Hazards & Goal
// Great for experimenting with computeReward(), gamma, and entCoef!
export const env = {
  name: "Lava Maze Grid",
  obs: 6,           // [agent_column, agent_row, goal_column, goal_row, delta_column, delta_row]
  actions: 4,       // 0:left, 1:right, 2:up, 3:down
  continuous: false,

  config: {
    totalAgents: 2048,
    horizon: 32,
    hiddenSize: 64,
    numLayers: 2,
    learningRate: 0.03,
    gamma: 0.97,
    entCoef: 0.02,
  },

  state: {
    agent_column: 0,
    agent_row: 3,
    goal_column: 6,
    goal_row: 3,
    score: 0,
    step_count: 0,
  },

  helpers: {
        computeReward(state, hit_lava, reached_goal, action, previousAction) {
      let reward = -0.02;
      if (hit_lava > 0.5) {
        reward = -1.0;
      } else if (reached_goal > 0.5) {
        reward = 2.0;
      }
      return reward;
    },
  },

  reset(state) {
    state.agent_column = 0;
    state.agent_row = randInt(7);
    state.goal_column = 6;
    state.goal_row = randInt(7);
    state.score = 0;
    state.step_count = 0;
  },

  step(state, action, previousAction) {
    if (action == 0) { state.agent_column = max(0, state.agent_column - 1); }
    if (action == 1) { state.agent_column = min(6, state.agent_column + 1); }
    if (action == 2) { state.agent_row = max(0, state.agent_row - 1); }
    if (action == 3) { state.agent_row = min(6, state.agent_row + 1); }
    state.step_count += 1;

    // Two vertical lava walls with narrow gaps
    let in_lava_wall_1 = (state.agent_column == 2) && (state.agent_row >= 1) && (state.agent_row <= 4);
    let in_lava_wall_2 = (state.agent_column == 4) && (state.agent_row >= 2) && (state.agent_row <= 5);
    let hit_lava = in_lava_wall_1 || in_lava_wall_2;
    let reached_goal = (state.agent_column == state.goal_column) && (state.agent_row == state.goal_row);

    let reward = computeReward(state, hit_lava, reached_goal, action, previousAction);
    let episode_done = false;
    let performance = 0.0;

    if (hit_lava) {
      episode_done = true;
    } else if (reached_goal) {
      state.score = 1.0;
      performance = 1.0;
      episode_done = true;
    } else if (state.step_count >= 60) {
      episode_done = true;
    }

    if (episode_done) {
      logEpisode(state.score, performance, state.step_count);
    }
    return [reward, episode_done];
  },

  observe(state, observations) {
    observations[0] = state.agent_column / 6.0;
    observations[1] = state.agent_row / 6.0;
    observations[2] = state.goal_column / 6.0;
    observations[3] = state.goal_row / 6.0;
    observations[4] = (state.goal_column - state.agent_column) / 6.0;
    observations[5] = (state.goal_row - state.agent_row) / 6.0;
  },

  draw(state, graphics) {
    graphics.bg(0.03, 0.06, 0.08);
    let grid_margin = 0.08;
    let cell_size = 0.84 / 7.0;
    // Grid cells + lava walls
    for (let grid_column = 0; grid_column < 7; grid_column++) {
      for (let grid_row = 0; grid_row < 7; grid_row++) {
        let is_lava = (grid_column == 2 && grid_row >= 1 && grid_row <= 4) || (grid_column == 4 && grid_row >= 2 && grid_row <= 5);
        if (is_lava) {
          graphics.rect(grid_margin + grid_column * cell_size + 0.005, grid_margin + grid_row * cell_size + 0.005, cell_size - 0.01, cell_size - 0.01, 0.92, 0.22, 0.16);
        } else {
          graphics.rectOutline(grid_margin + grid_column * cell_size + 0.003, grid_margin + grid_row * cell_size + 0.003, cell_size - 0.006, cell_size - 0.006, 0.10, 0.26, 0.30);
        }
      }
    }
    // Goal & Agent
    graphics.rect(grid_margin + state.goal_column * cell_size + 0.012, grid_margin + state.goal_row * cell_size + 0.012, cell_size - 0.024, cell_size - 0.024, 1.0, 0.85, 0.20);
    graphics.circle(grid_margin + (state.agent_column + 0.5) * cell_size, grid_margin + (state.agent_row + 0.5) * cell_size, cell_size * 0.34, 0.15, 0.95, 0.85);
  },
};
`,
  },
];
