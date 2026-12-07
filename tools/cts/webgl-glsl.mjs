// WebGL shader restrictions on top of ESSL (WebGL 1.0 sections 6.x and Appendix A of ESSL 1.00, which WebGL makes
// mandatory): checked on the source of a shader that compiled, at the token level, by the WebGL layer of the CTS
// harness. GL46 implements the ESSL rules themselves; these are the ones only WebGL imposes.

const TOKEN = /[A-Za-z_][A-Za-z0-9_]*|\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|\+\+|--|<=|>=|==|!=|&&|\|\||\^\^|\+=|-=|\*=|\/=|\S/g;
const PREDEFINED_MACROS = new Set(['__LINE__', '__FILE__', '__VERSION__']);
const TYPES = new Set(['void', 'bool', 'int', 'float', 'vec2', 'vec3', 'vec4', 'bvec2', 'bvec3', 'bvec4', 'ivec2', 'ivec3', 'ivec4',
  'mat2', 'mat3', 'mat4', 'sampler2D', 'samplerCube']);
const PRECISIONS = new Set(['lowp', 'mediump', 'highp']);
const DERIVATIVES = new Set(['dFdx', 'dFdy', 'fwidth']);
// Built-in constants usable in constant expressions (ESSL 1.00 section 7.4) and the constructors / functions a constant
// expression may call.
const CONST_BUILTINS = /^(gl_Max\w+|true|false)$/;
const CONST_CALLS = new Set([...TYPES, 'radians', 'degrees', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'pow', 'exp', 'log', 'exp2', 'log2',
  'sqrt', 'inversesqrt', 'abs', 'sign', 'floor', 'ceil', 'fract', 'mod', 'min', 'max', 'clamp', 'mix', 'step', 'smoothstep', 'length',
  'distance', 'dot', 'cross', 'normalize', 'faceforward', 'reflect', 'refract', 'matrixCompMult', 'lessThan', 'lessThanEqual',
  'greaterThan', 'greaterThanEqual', 'equal', 'notEqual', 'any', 'all', 'not']);
const MAX_STRUCT_NESTING = 4;

/** Comments removed (newlines kept), directives split from the code tokens. */
function lex(src) {
  const text = String(src).replace(/\/\*[\s\S]*?\*\//g, (c) => c.replace(/[^\n]/g, ' ')).replace(/\/\/[^\n]*/g, '');
  const directives = [];
  const code = [];
  for (const line of text.split('\n')) {
    if (/^\s*#/.test(line)) directives.push(line.trim());
    else code.push(line);
  }
  // Object-like macros are expanded (loop bounds are often #defined); function-like macro calls stay as calls.
  const macros = new Map();
  const fnMacros = new Set();
  for (const d of directives) {
    const m = /^#\s*define\s+([A-Za-z_]\w*)(\(?)(.*)$/.exec(d);
    if (m && !m[2]) macros.set(m[1], (m[3].replace(/\/\/.*$/, '').match(TOKEN) ?? []));
    else if (m) fnMacros.add(m[1]);
  }
  let tokens = code.join('\n').match(TOKEN) ?? [];
  for (let pass = 0; pass < 8 && macros.size && tokens.some((t) => macros.has(t)); pass++) tokens = tokens.flatMap((t) => macros.get(t) ?? [t]);
  return { directives, tokens, fnMacros };
}

/**
 * Checks a compiled shader. Returns { error } (a message: the compile fails) or the facts the link check needs
 * ({ invariant: Set of invariant outputs / inputs, varyings: Set, globalInvariant }).
 * opts: { webgl1, stage: 'vertex' | 'fragment', extensions: Set of enabled WebGL extension names }.
 */
export function checkWebGLShader(src, opts) {
  const { directives, tokens, fnMacros } = lex(src);
  const webgl1 = !!opts.webgl1;
  const fail = (m) => ({ error: `ERROR: ${m}` });
  const ext = new Map();
  let globalInvariant = false;
  for (const d of directives) {
    let m = /^#\s*extension\s+(\w+)\s*:\s*(\w+)/.exec(d);
    if (m) ext.set(m[1], m[2]);
    m = /^#\s*version\s+(\d+)/.exec(d);
    if (m && webgl1 && m[1] !== '100') return fail(`#version ${m[1]} is not supported by WebGL 1.0`);
    if (/^#\s*pragma\s+STDGL\s+invariant\s*\(\s*all\s*\)/.test(d)) globalInvariant = true;
  }
  const blendEnabled = opts.extensions?.has('WEBGL_blend_func_extended');
  const secondaryLayout = tokens.some((t, i) => t === 'layout' && tokens[i + 1] === '('
    && tokens.slice(i + 2, tokens.indexOf(')', i + 2)).some((v, j, layout) => v === 'index' && layout[j + 1] === '='));
  if (!blendEnabled && (tokens.includes('gl_SecondaryFragColorEXT') || tokens.includes('gl_SecondaryFragDataEXT') || secondaryLayout)) {
    return fail('secondary fragment outputs require WEBGL_blend_func_extended');
  }
  // WebGL does not expose the native extension's API for binding fragment
  // output locations. Multiple ESSL 3.00 outputs must declare their locations.
  if (!webgl1 && opts.stage === 'fragment') {
    const outputs = [];
    let depth = 0, statement = [];
    for (const t of tokens) {
      if (t === '{') { depth++; statement = []; }
      else if (t === '}') { depth--; statement = []; }
      else if (depth === 0 && t === ';') {
        let parens = 0, out = -1, location = false;
        for (let i = 0; i < statement.length; i++) {
          if (statement[i] === '(') parens++;
          else if (statement[i] === ')') parens--;
          else if (statement[i] === 'out' && parens === 0) out = i;
          else if (statement[i] === 'location' && parens > 0 && statement[i + 1] === '=') location = true;
        }
        // Depth is a built-in output, outside the color-location namespace.
        if (out >= 0 && !statement.slice(out + 1).includes('(') && !statement.slice(out + 1).includes('gl_FragDepth')) {
          const count = 1 + statement.slice(out + 1).filter((v) => v === ',').length;
          for (let i = 0; i < count; i++) outputs.push(location);
        }
        statement = [];
      } else if (depth === 0) statement.push(t);
    }
    if (outputs.length > 1 && outputs.some((located) => !located)) {
      return fail('multiple fragment outputs require explicit layout locations');
    }
  }
  // Reserved identifiers (WebGL 1.0 section 6.20 / 2.0 section 5.x): webgl_ / _webgl_ prefixes; ESSL reserves names
  // with two leading underscores.
  for (const t of tokens) {
    if (/^(webgl_|_webgl_)/.test(t)) return fail(`'${t}': identifiers starting with webgl_ or _webgl_ are reserved`);
    if (t.startsWith('__') && !PREDEFINED_MACROS.has(t)) return fail(`'${t}': identifiers starting with __ are reserved`);
  }
  // WebGL 2.0 requires deterministic uniform-block layouts across implementations.
  if (!webgl1) {
    for (let i = 0; i < tokens.length; i++) {
      if (tokens[i] !== 'layout' || tokens[i + 1] !== '(') continue;
      for (let j = i + 2; j < tokens.length && tokens[j] !== ')'; j++) {
        if (tokens[j] === 'shared' || tokens[j] === 'packed') return fail(`layout(${tokens[j]}) is not allowed in WebGL`);
      }
    }
  }
  if (webgl1) {
    // OES_standard_derivatives: the built-ins need the extension enabled in the context and in the shader.
    // (A name the shader declares itself - a function or variable named fwidth - is not the built-in.)
    const declaredHere = (n) => tokens.some((t, i) => t === n && /^[A-Za-z_]\w*$/.test(tokens[i - 1] ?? '') && !['return', 'else'].includes(tokens[i - 1]));
    const derivUse = tokens.findIndex((t, i) => DERIVATIVES.has(t) && tokens[i + 1] === '(' && !declaredHere(t));
    if (derivUse >= 0) {
      const b = ext.get('GL_OES_standard_derivatives');
      if (!b || b === 'disable' || !opts.extensions?.has('OES_standard_derivatives')) {
        return fail(`'${tokens[derivUse]}' requires the GL_OES_standard_derivatives extension`);
      }
    }
    const e = webgl1Structure(tokens, opts.stage, fnMacros);
    if (e) return fail(e);
    // Uniform and varying storage (WebGL 1.0 section 6.x requires the ESSL 1.00 packing limits to be enforced).
    const maxU = opts.stage === 'vertex' ? opts.maxVertexUniformVectors : opts.maxFragmentUniformVectors;
    if (maxU && !packingFits(declaredForPacking(tokens, 'uniform'), maxU)) return fail('too many uniforms (the uniform vectors do not fit)');
    if (opts.maxVaryingVectors && !packingFits(declaredForPacking(tokens, 'varying'), opts.maxVaryingVectors)) return fail('too many varyings (the varying vectors do not fit)');
  }
  // Invariance facts (ESSL 1.00 section 4.6): `invariant varying` declarations, and `invariant name;` of declared names.
  const invariant = new Set();
  const declared = new Set();
  if (directives.some((d) => /^#\s*version\s+3/.test(d))) return { invariant, varyings: declared, globalInvariant: false };
  for (let i = 0; i < tokens.length; i++) {
    if (tokens[i] === 'varying') {
      const names = [];
      let j = i + 1;
      while (j < tokens.length && tokens[j] !== ';') {
        if (/^[A-Za-z_]\w*$/.test(tokens[j]) && (tokens[j + 1] === ';' || tokens[j + 1] === ',' || tokens[j + 1] === '[')) names.push(tokens[j]);
        j++;
      }
      for (const n of names) declared.add(n);
      if (tokens[i - 1] === 'invariant') for (const n of names) invariant.add(n);
    } else if (tokens[i] === 'invariant' && tokens[i + 1] !== 'varying' && /^[A-Za-z_]\w*$/.test(tokens[i + 1] ?? '')) {
      for (let j = i + 1; j < tokens.length && tokens[j] !== ';'; j++) {
        const n = tokens[j];
        if (n === ',') continue;
        if (n === 'gl_FrontFacing') return fail(`'gl_FrontFacing' cannot be invariant`);
        if (!n.startsWith('gl_') && !declared.has(n)) return fail(`'${n}': invariant redeclaration of an undeclared varying`);
        invariant.add(n);
      }
    }
  }
  if (globalInvariant && opts.stage === 'vertex') {
    for (const v of declared) invariant.add(v);
    invariant.add('gl_Position');
    invariant.add('gl_PointSize');
  }
  return { invariant, varyings: declared, globalInvariant };
}

/** WebGL 1.0 restrictions on structure and control flow (ESSL 1.00 Appendix A, WebGL 1.0 section 6.x). */
function webgl1Structure(tokens, stage, fnMacros = new Set()) {
  const isId = (t) => /^[A-Za-z_]\w*$/.test(t ?? '');
  // Names declared const (constant expressions may use them), attributes / varyings / functions (global initializers).
  const consts = new Set();
  const inputs = new Set();
  const functions = new Set();
  let depth = 0, paren = 0;
  const structs = new Map(); // name -> member type names
  let structStack = [];
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t === '(') paren++;
    else if (t === ')') paren--;
    else if (t === '{') depth++;
    else if (t === '}') {
      depth--;
      if (structStack.length && structStack[structStack.length - 1].depth === depth) structStack.pop();
    }
    if (t === 'while') return `'while' and 'do' loops are not allowed in WebGL 1.0`;
    if (t === 'struct') {
      if (paren > 0) return 'structure definitions are not allowed in function parameters';
      if (structStack.length) return 'embedded structure definitions are not allowed';
      const name = isId(tokens[i + 1]) && tokens[i + 1] !== '{' ? tokens[i + 1] : `<anon${i}>`;
      structs.set(name, []);
      structStack.push({ name, depth });
    } else if (structStack.length && depth === structStack[structStack.length - 1].depth + 1 && isId(t) && (tokens[i - 1] === ';' || tokens[i - 1] === '{' || PRECISIONS.has(tokens[i - 1]))) {
      if (!PRECISIONS.has(t)) structs.get(structStack[structStack.length - 1].name).push(t);
    }
    if (t === 'const') {
      for (let j = i + 1; j < tokens.length && tokens[j] !== ';'; j++) if (isId(tokens[j]) && (tokens[j + 1] === '=' || tokens[j + 1] === '[')) consts.add(tokens[j]);
    }
    if ((t === 'attribute' || t === 'varying') && depth === 0) {
      for (let j = i + 1; j < tokens.length && tokens[j] !== ';'; j++) if (isId(tokens[j]) && (tokens[j + 1] === ';' || tokens[j + 1] === ',' || tokens[j + 1] === '[')) inputs.add(tokens[j]);
    }
    if (depth === 0 && paren === 0 && isId(t) && tokens[i + 1] === '(' && isId(tokens[i - 1]) && !['return'].includes(tokens[i - 1])) functions.add(t);
  }
  // Structure nesting depth (WebGL 1.0 section 6.x: at most 4 levels).
  const nest = (name, seen = new Set()) => {
    if (!structs.has(name) || seen.has(name)) return 0;
    seen.add(name);
    return 1 + Math.max(0, ...structs.get(name).map((m) => nest(m, new Set(seen))));
  };
  for (const n of structs.keys()) if (nest(n) > MAX_STRUCT_NESTING) return `structure '${n}' nests more than ${MAX_STRUCT_NESTING} levels`;

  const constExpr = (from, to) => {
    for (let j = from; j < to; j++) {
      const t = tokens[j];
      if (!isId(t)) continue;
      if (consts.has(t) || CONST_BUILTINS.test(t)) continue;
      if ((CONST_CALLS.has(t) || fnMacros.has(t)) && tokens[j + 1] === '(') continue;
      if (tokens[j - 1] === '.') continue; // swizzles / fields of constants
      return false;
    }
    return true;
  };
  // for loops (ESSL 1.00 Appendix A section 4): for (type index = constant; index relop constant; index update)
  for (let i = 0; i < tokens.length; i++) {
    if (tokens[i] !== 'for' || tokens[i + 1] !== '(') continue;
    let j = i + 2, p = 1;
    const parts = [[]];
    for (; j < tokens.length && p > 0; j++) {
      const t = tokens[j];
      if (t === '(') p++;
      else if (t === ')' && --p === 0) break;
      if (t === ';' && p === 1) parts.push([]);
      else parts[parts.length - 1].push(j);
    }
    if (parts.length !== 3) return 'invalid for loop header';
    const [init, cond, upd] = parts;
    let k = 0;
    while (k < init.length && PRECISIONS.has(tokens[init[k]])) k++;
    const type = tokens[init[k]];
    const index = tokens[init[k + 1]];
    if (!(type === 'int' || type === 'float') || !isId(index) || tokens[init[k + 2]] !== '=' || init.length < k + 4) return 'the for loop index must be declared and initialized in the loop header';
    if (!constExpr(init[k + 3], init[init.length - 1] + 1)) return 'the for loop index must be initialized with a constant expression';
    if (cond.length < 3 || tokens[cond[0]] !== index || !['<', '>', '<=', '>=', '==', '!='].includes(tokens[cond[1]])) return 'the for loop condition must compare the loop index';
    if (!constExpr(cond[2], cond[cond.length - 1] + 1)) return 'the for loop condition must compare the index with a constant expression';
    const u = upd.map((x) => tokens[x]);
    const okUpd = (u.length === 2 && ((u[0] === index && (u[1] === '++' || u[1] === '--')) || ((u[0] === '++' || u[0] === '--') && u[1] === index)))
      || (u.length >= 3 && u[0] === index && (u[1] === '+=' || u[1] === '-=') && constExpr(upd[2], upd[upd.length - 1] + 1));
    if (!okUpd) return 'the for loop update must increment or decrement the index by a constant';
  }
  // Global variable initializers (WebGL 1.0 section 6.x: ESSL 1.00 constant-like expressions without inputs, texture
  // lookups, user functions or side effects).
  depth = 0;
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t === '{') depth++;
    else if (t === '}') depth--;
    if (depth !== 0 || t !== '=' || !isId(tokens[i - 1])) continue;
    // A declaration's initializer: up to ';' or ',' outside parentheses.
    let p = 0, j = i + 1;
    for (; j < tokens.length; j++) {
      const x = tokens[j];
      if (x === '(' || x === '[') p++;
      else if (x === ')' || x === ']') p--;
      else if (p === 0 && (x === ';' || x === ',')) break;
      if (['=', '+=', '-=', '*=', '/=', '++', '--'].includes(x)) return 'a global variable initializer cannot have side effects';
      if (inputs.has(x)) return `'${x}': a global variable initializer cannot use an attribute or varying`;
      if (/^gl_/.test(x) && !CONST_BUILTINS.test(x) && x !== 'gl_DepthRange') return `'${x}': a global variable initializer cannot use a built-in variable`;
      if (isId(x) && tokens[j + 1] === '(' && (functions.has(x) || /^texture/.test(x))) return `'${x}': a global variable initializer cannot call it`;
    }
  }
  return null;
}

/** Columns per row and rows per element of the ESSL 1.00 packing (Appendix A section 7). */
const PACK = {
  float: [1, 1], int: [1, 1], bool: [1, 1], vec2: [2, 1], ivec2: [2, 1], bvec2: [2, 1], vec3: [3, 1], ivec3: [3, 1], bvec3: [3, 1],
  vec4: [4, 1], ivec4: [4, 1], bvec4: [4, 1], mat2: [4, 2], mat3: [3, 3], mat4: [4, 4],
};

/**
 * ESSL 1.00 Appendix A section 7 packing: variables ({ cols, rows } per element, count elements) packed into maxRows
 * rows of 4 components: 4-column ones from the top, 3-column ones from the bottom, then 2- and 1-column ones in the
 * first free column range with enough consecutive rows. Returns whether they fit.
 */
export function packingFits(vars, maxRows) {
  const order = (v) => [v.cols === 4 && v.rows === 4 ? 0 : v.cols === 4 && v.rows === 2 ? 1 : v.cols === 4 ? 2 : v.rows === 3 ? 3 : v.cols === 3 ? 4 : v.cols === 2 ? 5 : 6];
  const list = [...vars].sort((a, b) => order(a) - order(b) || b.count - a.count);
  const used = Array.from({ length: maxRows }, () => [false, false, false, false]);
  let top = 0, bottom = maxRows - 1;
  for (const v of list) {
    const n = v.rows * v.count;
    if (v.cols === 4) {
      if (top + n > bottom + 1) return false;
      for (let r = top; r < top + n; r++) used[r].fill(true);
      top += n;
    } else if (v.cols === 3) {
      if (bottom - n + 1 < top) return false;
      for (let r = bottom - n + 1; r <= bottom; r++) for (let c = 0; c < 3; c++) used[r][c] = true;
      bottom -= n;
    } else {
      // 2 / 1 columns: the first column (pair) with n free consecutive rows.
      let placed = false;
      const starts = v.cols === 2 ? [0, 2] : [0, 1, 2, 3];
      for (const c0 of starts) {
        let run = 0;
        for (let r = 0; r < maxRows && !placed; r++) {
          const free = used[r].slice(c0, c0 + v.cols).every((x) => !x);
          run = free ? run + 1 : 0;
          if (run === n) {
            for (let k = r - n + 1; k <= r; k++) for (let c = c0; c < c0 + v.cols; c++) used[k][c] = true;
            placed = true;
          }
        }
        if (placed) break;
      }
      if (!placed) return false;
    }
  }
  return true;
}

/** The uniforms / varyings a shader declares, as packing entries (struct members expanded; samplers excluded). */
function declaredForPacking(tokens, qualifier) {
  const isId = (t) => /^[A-Za-z_]\w*$/.test(t ?? '');
  const structs = new Map();
  const consts = new Map();
  for (let i = 0; i < tokens.length; i++) {
    if (tokens[i] === 'const') {
      for (let j = i + 1; j < tokens.length && tokens[j] !== ';'; j++) if (isId(tokens[j]) && tokens[j + 1] === '=' && /^\d+$/.test(tokens[j + 2] ?? '')) consts.set(tokens[j], Number(tokens[j + 2]));
    }
    if (tokens[i] === 'struct' && isId(tokens[i + 1]) && tokens[i + 2] === '{') {
      const members = [];
      let j = i + 3;
      while (j < tokens.length && tokens[j] !== '}') {
        while (PRECISIONS.has(tokens[j])) j++;
        const type = tokens[j++];
        while (j < tokens.length && tokens[j] !== ';') {
          if (isId(tokens[j])) {
            let count = 1;
            if (tokens[j + 1] === '[') count = Number(tokens[j + 2]) || consts.get(tokens[j + 2]) || 1;
            members.push({ type, count });
          }
          j++;
        }
        j++;
      }
      structs.set(tokens[i + 1], members);
    }
  }
  // Only the variables the shader uses count (ESSL 1.00 Appendix A section 7: statically used variables).
  const uses = new Map();
  for (const t of tokens) if (isId(t)) uses.set(t, (uses.get(t) ?? 0) + 1);
  const out = [];
  const add = (type, count, depth = 0) => {
    if (PACK[type]) { out.push({ cols: PACK[type][0], rows: PACK[type][1], count }); return; }
    const m = structs.get(type);
    if (m && depth < 8) for (let k = 0; k < count; k++) for (const f of m) add(f.type, f.count, depth + 1);
  };
  let depth = 0;
  for (let i = 0; i < tokens.length; i++) {
    if (tokens[i] === '{') depth++;
    else if (tokens[i] === '}') depth--;
    if (depth || tokens[i] !== qualifier) continue;
    let j = i + 1;
    while (PRECISIONS.has(tokens[j])) j++;
    const type = tokens[j++];
    for (; j < tokens.length && tokens[j] !== ';'; j++) {
      if (!isId(tokens[j]) || (tokens[j - 1] !== ',' && tokens[j - 1] !== type)) continue;
      if ((uses.get(tokens[j]) ?? 0) < 2) continue;
      let count = 1;
      if (tokens[j + 1] === '[') count = Number(tokens[j + 2]) || consts.get(tokens[j + 2]) || 1;
      add(type, count);
    }
  }
  return out;
}

/** Link-time invariance matching (ESSL 1.00 section 4.6.4). Returns an error message or null. */
export function linkWebGLShaders(vs, fs) {
  if (!vs || !fs) return null;
  for (const v of fs.varyings) {
    if (!vs.varyings.has(v)) continue;
    if (vs.invariant.has(v) !== fs.invariant.has(v)) return `varying '${v}': invariance differs between the vertex and the fragment shader`;
  }
  if (fs.invariant.has('gl_FragCoord') && !vs.invariant.has('gl_Position')) return 'gl_FragCoord is invariant but gl_Position is not';
  if (fs.invariant.has('gl_PointCoord') && !vs.invariant.has('gl_PointSize')) return 'gl_PointCoord is invariant but gl_PointSize is not';
  return null;
}
