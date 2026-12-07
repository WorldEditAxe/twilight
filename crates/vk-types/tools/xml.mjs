// A small, dependency-free XML reader, enough for vk.xml: elements, attributes, text, comments, entities.
// Element nodes are { tag, attrs, children }; text children are plain strings (whitespace kept, because the
// registry mixes text and elements inside <member>/<param>).

const ENTITIES = { lt: '<', gt: '>', amp: '&', quot: '"', apos: "'" };

function decode(s) {
  if (s.indexOf('&') < 0) return s;
  return s.replace(/&(#x[0-9a-fA-F]+|#[0-9]+|[a-zA-Z]+);/g, (m, e) => {
    if (e[0] === '#') return String.fromCodePoint(e[1] === 'x' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10));
    return e in ENTITIES ? ENTITIES[e] : m;
  });
}

export function parseXml(src) {
  const root = { tag: '#document', attrs: {}, children: [] };
  const stack = [root];
  const n = src.length;
  let i = 0;
  while (i < n) {
    const lt = src.indexOf('<', i);
    if (lt < 0) break;
    if (lt > i) stack[stack.length - 1].children.push(decode(src.slice(i, lt)));
    i = lt;
    if (src.startsWith('<!--', i)) {
      const e = src.indexOf('-->', i + 4);
      if (e < 0) throw new Error('unterminated comment');
      i = e + 3;
    } else if (src.startsWith('<![CDATA[', i)) {
      const e = src.indexOf(']]>', i);
      stack[stack.length - 1].children.push(src.slice(i + 9, e));
      i = e + 3;
    } else if (src.startsWith('<?', i) || src.startsWith('<!', i)) {
      i = src.indexOf('>', i) + 1;
    } else if (src[i + 1] === '/') {
      const e = src.indexOf('>', i);
      const name = src.slice(i + 2, e).trim();
      const top = stack.pop();
      if (top.tag !== name) throw new Error(`mismatched </${name}> for <${top.tag}>`);
      i = e + 1;
    } else {
      let j = i + 1;
      while (j < n && !/[\s/>]/.test(src[j])) j++;
      const node = { tag: src.slice(i + 1, j), attrs: {}, children: [] };
      for (;;) {
        while (j < n && /\s/.test(src[j])) j++;
        if (src[j] === '>') { j++; break; }
        if (src[j] === '/' && src[j + 1] === '>') { j += 2; node.selfClosed = true; break; }
        let k = j;
        while (k < n && src[k] !== '=' && !/\s/.test(src[k])) k++;
        const an = src.slice(j, k);
        while (/\s/.test(src[k])) k++;
        if (src[k] !== '=') throw new Error(`bad attribute near ${src.slice(j, j + 40)}`);
        k++;
        while (/\s/.test(src[k])) k++;
        const q = src[k];
        const e = src.indexOf(q, k + 1);
        node.attrs[an] = decode(src.slice(k + 1, e));
        j = e + 1;
      }
      stack[stack.length - 1].children.push(node);
      if (!node.selfClosed) stack.push(node);
      i = j;
    }
  }
  if (stack.length !== 1) throw new Error('unclosed element ' + stack[stack.length - 1].tag);
  return root;
}

export const isEl = (c) => typeof c !== 'string';
export const kids = (node, tag) => node.children.filter((c) => isEl(c) && (tag === undefined || c.tag === tag));
export const kid = (node, tag) => node.children.find((c) => isEl(c) && c.tag === tag);
/** Concatenated text of a node, skipping <comment> children. */
export function textOf(node) {
  let s = '';
  for (const c of node.children) {
    if (typeof c === 'string') s += c;
    else if (c.tag !== 'comment') s += textOf(c);
  }
  return s;
}
