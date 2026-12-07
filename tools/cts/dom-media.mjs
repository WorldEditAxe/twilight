// DOM media for the conformance pages under jsdom: decoded <img> elements, a small software
// 2D canvas, ImageData / ImageBitmap, and conversion of any of them to tightly packed RGBA8
// (rows top to bottom, not premultiplied) for texture uploads.
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import pngjs from 'pngjs';
import jpeg from 'jpeg-js';
import { installVideo } from './dom-video.mjs';

const { PNG } = pngjs;

/** Decode PNG or JPEG bytes to { width, height, data: Uint8Array RGBA }. */
export function decodeImage(bytes) {
  const b = Buffer.from(bytes.buffer ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength) : bytes);
  if (b[0] === 0x89 && b[1] === 0x50) {
    const png = PNG.sync.read(b);
    const out = { width: png.width, height: png.height, data: new Uint8Array(png.data.buffer, png.data.byteOffset, png.data.byteLength) };
    // 16-bit PNGs also keep their full precision (uploads into >8-bit formats use it).
    if (png.depth === 16) {
      const raw = PNG.sync.read(b, { skipRescale: true }).data;
      if (raw.length === png.width * png.height * 4) out.data16 = Uint16Array.from(raw);
    }
    return out;
  }
  if (b[0] === 0xff && b[1] === 0xd8) {
    const img = jpeg.decode(b, { useTArray: true, formatAsRGBA: true });
    // Images are shown (and uploaded) in their EXIF orientation (CSS image-orientation: from-image).
    return orient({ width: img.width, height: img.height, data: new Uint8Array(img.data) }, jpegOrientation(b));
  }
  const head = b.subarray(0, 512).toString('utf8');
  if (/<svg[\s>]/.test(head) || /^\s*<\?xml/.test(head)) return rasterizeSVG(b.toString('utf8'));
  throw new Error('unsupported image format');
}

/** The EXIF Orientation (1 - 8) of a JPEG (1 without one). */
export function jpegOrientation(b) {
  let p = 2;
  while (p + 4 <= b.length && b[p] === 0xff) {
    const marker = b[p + 1];
    const len = (b[p + 2] << 8) | b[p + 3];
    if (marker === 0xda || marker === 0xd9) break;
    if (marker === 0xe1 && b.toString('latin1', p + 4, p + 10) === 'Exif\0\0') {
      const t = p + 10;
      const le = b[t] === 0x49;
      const u16 = (o) => (le ? b.readUInt16LE(o) : b.readUInt16BE(o));
      const u32 = (o) => (le ? b.readUInt32LE(o) : b.readUInt32BE(o));
      const ifd = t + u32(t + 4);
      const n = u16(ifd);
      for (let i = 0; i < n; i++) {
        const e = ifd + 2 + i * 12;
        if (u16(e) === 0x0112) { const v = u16(e + 8); return v >= 1 && v <= 8 ? v : 1; }
      }
      return 1;
    }
    p += 2 + len;
  }
  return 1;
}

/** Apply an EXIF orientation to RGBA pixels (top row first). */
export function orient(img, o) {
  if (o === 1) return img;
  const { width: w, height: h, data } = img;
  const swap = o >= 5;
  const W = swap ? h : w, H = swap ? w : h;
  const out = new Uint8Array(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      // Source pixel shown at (x, y).
      let sx, sy;
      switch (o) {
        case 2: sx = w - 1 - x; sy = y; break;
        case 3: sx = w - 1 - x; sy = h - 1 - y; break;
        case 4: sx = x; sy = h - 1 - y; break;
        case 5: sx = y; sy = x; break;
        case 6: sx = y; sy = h - 1 - x; break;
        case 7: sx = w - 1 - y; sy = h - 1 - x; break;
        default: sx = w - 1 - y; sy = x; break; // 8
      }
      out.set(data.subarray((sy * w + sx) * 4, (sy * w + sx) * 4 + 4), (y * W + x) * 4);
    }
  }
  return { width: W, height: H, data: out };
}

/**
 * Minimal SVG rasterizer: an <svg> with width/height (or viewBox) containing <rect> and <circle>
 * elements with solid fills (enough for the conformance resources). Pixels are sampled at their centers.
 */
export function rasterizeSVG(text, size = null) {
  const attrs = (tag) => Object.fromEntries([...tag.matchAll(/([\w:-]+)\s*=\s*("([^"]*)"|'([^']*)')/g)].map((m) => [m[1], m[3] ?? m[4]]));
  const root = /<svg\b[^>]*>/.exec(text);
  if (!root) throw new Error('not an SVG document');
  const ra = attrs(root[0]);
  const vb = ra.viewBox?.trim().split(/[\s,]+/).map(Number);
  // An SVG without width / height has no natural size (an <img> shows it at the size the element is given).
  if (!size && ra.width === undefined && ra.height === undefined) return { width: 0, height: 0, data: new Uint8Array(0), svg: text };
  const width = size ? size[0] : Math.round(parseFloat(ra.width ?? (vb ? vb[2] : 300)));
  const height = size ? size[1] : Math.round(parseFloat(ra.height ?? (vb ? vb[3] : 150)));
  if (!(width > 0 && height > 0)) throw new Error('SVG without a size');
  const [vx, vy, vw, vh] = vb && vb.length === 4 ? vb : [0, 0, width, height];
  const sx = width / vw, sy = height / vh;
  const data = new Uint8Array(width * height * 4);
  const num = (v, d = 0) => (v === undefined ? d : parseFloat(v));
  const blend = (i, c, a) => {
    const da = data[i + 3] / 255, oa = a + da * (1 - a);
    for (let k = 0; k < 3; k++) data[i + k] = oa ? Math.round((c[k] * a + data[i + k] * da * (1 - a)) / oa) : 0;
    data[i + 3] = Math.round(oa * 255);
  };
  for (const m of text.matchAll(/<(rect|circle)\b[^>]*>/g)) {
    const a = attrs(m[0]);
    const style = Object.fromEntries((a.style ?? '').split(';').map((d) => d.split(':').map((x) => x.trim())).filter((d) => d.length === 2));
    const fill = style.fill ?? a.fill ?? 'black';
    if (fill === 'none') continue;
    const c = parseColor(fill);
    const alpha = (c[3] / 255) * num(style['fill-opacity'] ?? a['fill-opacity'], 1) * num(style.opacity ?? a.opacity, 1);
    let inside;
    if (m[1] === 'rect') {
      const x = num(a.x), y = num(a.y), w = num(a.width), h = num(a.height);
      inside = (px, py) => px >= x && px < x + w && py >= y && py < y + h;
    } else {
      const cx = num(a.cx), cy = num(a.cy), r = num(a.r);
      inside = (px, py) => (px - cx) ** 2 + (py - cy) ** 2 <= r * r;
    }
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (inside(vx + (x + 0.5) / sx, vy + (y + 0.5) / sy)) blend((y * width + x) * 4, c, alpha);
      }
    }
  }
  return { width, height, data, svg: text };
}

function encodePNG(width, height, rgba) {
  const png = new PNG({ width, height });
  png.data = Buffer.from(rgba);
  return PNG.sync.write(png);
}

function readURL(window, url) {
  const u = new URL(url, window.document.baseURI);
  if (u.protocol === 'file:') return fs.readFileSync(fileURLToPath(u));
  if (u.protocol === 'data:') {
    const m = /^data:([^,]*?)(;base64)?,(.*)$/s.exec(url);
    if (!m) throw new Error('bad data URL');
    return m[2] ? Buffer.from(m[3], 'base64') : Buffer.from(decodeURIComponent(m[3]), 'latin1');
  }
  if (u.protocol === 'blob:' && window.__blobs?.has(url)) return window.__blobs.get(url);
  throw new Error(`cannot load ${url}`);
}

// ---------------------------------------------------------------------------
// Colors

const NAMED = {
  black: [0, 0, 0], white: [255, 255, 255], red: [255, 0, 0], lime: [0, 255, 0], green: [0, 128, 0], blue: [0, 0, 255],
  yellow: [255, 255, 0], cyan: [0, 255, 255], aqua: [0, 255, 255], magenta: [255, 0, 255], fuchsia: [255, 0, 255],
  gray: [128, 128, 128], grey: [128, 128, 128], transparent: [0, 0, 0, 0],
};

function parseColor(s) {
  s = String(s).trim().toLowerCase();
  if (NAMED[s]) { const c = NAMED[s]; return [c[0], c[1], c[2], c.length > 3 ? c[3] : 255]; }
  let m = /^#([0-9a-f]{3,8})$/.exec(s);
  if (m) {
    const h = m[1];
    if (h.length === 3 || h.length === 4) return [...h].map((x) => parseInt(x + x, 16)).concat(h.length === 3 ? [255] : []);
    const v = [0, 2, 4, 6].slice(0, h.length / 2).map((i) => parseInt(h.slice(i, i + 2), 16));
    return v.length === 3 ? [...v, 255] : v;
  }
  m = /^rgba?\(([^)]*)\)$/.exec(s);
  if (m) {
    const p = m[1].split(/[\s,/]+/).filter(Boolean);
    const ch = (x) => (x.endsWith('%') ? Math.round(parseFloat(x) * 2.55) : Math.round(parseFloat(x)));
    const a = p.length > 3 ? (p[3].endsWith('%') ? parseFloat(p[3]) / 100 : parseFloat(p[3])) : 1;
    return [ch(p[0]), ch(p[1]), ch(p[2]), Math.round(Math.min(1, Math.max(0, a)) * 255)];
  }
  return [0, 0, 0, 255];
}

// ---------------------------------------------------------------------------
// Software 2D context (enough for the texture upload tests)

class Context2D {
  constructor(canvas, window) {
    this.canvas = canvas;
    this.window = window;
    this.fillStyle = '#000000';
    this.strokeStyle = '#000000';
    this.globalAlpha = 1;
    this.globalCompositeOperation = 'source-over';
    this.imageSmoothingEnabled = true;
    this.font = '10px sans-serif';
    this.lineWidth = 1;
    this.m = [1, 0, 0, 1, 0, 0];
    this.stack = [];
    this.path = [];
  }
  /** Backing store (unpremultiplied RGBA), reallocated (cleared) when the canvas size changes. */
  get buf() {
    const w = this.canvas.width, h = this.canvas.height;
    if (!this._buf || this._w !== w || this._h !== h) {
      this._buf = new Uint8ClampedArray(w * h * 4);
      this._w = w;
      this._h = h;
    }
    return this._buf;
  }
  save() { this.stack.push({ m: [...this.m], fillStyle: this.fillStyle, globalAlpha: this.globalAlpha, op: this.globalCompositeOperation }); }
  restore() {
    const s = this.stack.pop();
    if (!s) return;
    this.m = s.m; this.fillStyle = s.fillStyle; this.globalAlpha = s.globalAlpha; this.globalCompositeOperation = s.op;
  }
  setTransform(a, b, c, d, e, f) { this.m = typeof a === 'object' ? [a.a, a.b, a.c, a.d, a.e, a.f] : [a, b, c, d, e, f]; }
  resetTransform() { this.m = [1, 0, 0, 1, 0, 0]; }
  transform(a, b, c, d, e, f) {
    const [A, B, C, D, E, F] = this.m;
    this.m = [A * a + C * b, B * a + D * b, A * c + C * d, B * c + D * d, A * e + C * f + E, B * e + D * f + F];
  }
  translate(x, y) { this.transform(1, 0, 0, 1, x, y); }
  scale(x, y) { this.transform(x, 0, 0, y, 0, 0); }
  rotate(r) { const c = Math.cos(r), s = Math.sin(r); this.transform(c, s, -s, c, 0, 0); }

  /** Device-space axis-aligned rectangle of a user-space rectangle (rotation is not supported). */
  deviceRect(x, y, w, h) {
    const [a, b, c, d, e, f] = this.m;
    const xs = [x, x + w].flatMap((px) => [y, y + h].map((py) => a * px + c * py + e));
    const ys = [x, x + w].flatMap((px) => [y, y + h].map((py) => b * px + d * py + f));
    return { x0: Math.min(...xs), y0: Math.min(...ys), x1: Math.max(...xs), y1: Math.max(...ys), flipX: a < 0, flipY: d < 0 };
  }

  blendPixel(buf, i, r, g, b, a) {
    a *= this.globalAlpha;
    if (this.globalCompositeOperation === 'copy') { buf[i] = r; buf[i + 1] = g; buf[i + 2] = b; buf[i + 3] = a; return; }
    const sa = a / 255, da = buf[i + 3] / 255;
    const oa = sa + da * (1 - sa);
    if (oa <= 0) { buf[i] = buf[i + 1] = buf[i + 2] = buf[i + 3] = 0; return; }
    buf[i] = (r * sa + buf[i] * da * (1 - sa)) / oa;
    buf[i + 1] = (g * sa + buf[i + 1] * da * (1 - sa)) / oa;
    buf[i + 2] = (b * sa + buf[i + 2] * da * (1 - sa)) / oa;
    buf[i + 3] = oa * 255;
  }
  fillRect(x, y, w, h) {
    const [r, g, b, a] = parseColor(this.fillStyle);
    const R = this.deviceRect(x, y, w, h);
    const buf = this.buf, W = this._w, H = this._h;
    for (let py = Math.max(0, Math.round(R.y0)); py < Math.min(H, Math.round(R.y1)); py++) {
      for (let px = Math.max(0, Math.round(R.x0)); px < Math.min(W, Math.round(R.x1)); px++) this.blendPixel(buf, (py * W + px) * 4, r, g, b, a);
    }
  }
  clearRect(x, y, w, h) {
    const R = this.deviceRect(x, y, w, h);
    const buf = this.buf, W = this._w, H = this._h;
    for (let py = Math.max(0, Math.round(R.y0)); py < Math.min(H, Math.round(R.y1)); py++) {
      buf.fill(0, (py * W + Math.max(0, Math.round(R.x0))) * 4, (py * W + Math.min(W, Math.round(R.x1))) * 4);
    }
  }
  beginPath() { this.path = []; }
  rect(x, y, w, h) { this.path.push([x, y, w, h]); }
  fill() { for (const r of this.path) this.fillRect(...r); }
  closePath() {}
  moveTo() {}
  lineTo() {}
  arc() {}
  stroke() {}
  strokeRect() {}
  clip() {}
  /** Crude text: each character is a box outline with a bar, enough for "something was drawn" checks. */
  fillText(text, x, y) {
    const m = /([\d.]+)(px|pt)/.exec(this.font ?? '');
    const size = m ? parseFloat(m[1]) * (m[2] === 'pt' ? 4 / 3 : 1) : 10;
    const adv = size * 0.6, gh = size * 0.7, stroke = Math.max(1, size * 0.1);
    const str = String(text);
    const total = adv * str.length;
    const align = this.textAlign ?? 'start';
    let x0 = align === 'center' ? x - total / 2 : align === 'right' || align === 'end' ? x - total : x;
    const base = this.textBaseline ?? 'alphabetic';
    const top = base === 'middle' ? y - gh / 2 : base === 'top' || base === 'hanging' ? y : base === 'bottom' || base === 'ideographic' ? y - gh : y - gh;
    for (const ch of str) {
      if (ch.trim()) {
        const gx = x0 + adv * 0.1, gw = adv * 0.8;
        this.fillRect(gx, top, gw, stroke);
        this.fillRect(gx, top + gh - stroke, gw, stroke);
        this.fillRect(gx, top, stroke, gh);
        this.fillRect(gx + gw - stroke, top + gh / 2, stroke, gh / 2);
      }
      x0 += adv;
    }
  }
  strokeText() {}
  measureText(t) { return { width: String(t).length * 6 }; }
  createLinearGradient() { return { addColorStop() {} }; }
  createImageData(w, h) {
    if (typeof w === 'object') ({ width: w, height: h } = w);
    return new this.window.ImageData(w, h);
  }
  getImageData(sx, sy, sw, sh) {
    if (this.canvas.__originClean === false) throw new this.window.DOMException('Canvas is not origin clean', 'SecurityError');
    const out = new this.window.ImageData(sw, sh);
    const buf = this.buf, W = this._w, H = this._h;
    for (let y = 0; y < sh; y++) {
      for (let x = 0; x < sw; x++) {
        const X = sx + x, Y = sy + y;
        if (X < 0 || Y < 0 || X >= W || Y >= H) continue;
        const s = (Y * W + X) * 4, d = (y * sw + x) * 4;
        for (let k = 0; k < 4; k++) out.data[d + k] = buf[s + k];
      }
    }
    return out;
  }
  putImageData(img, dx, dy, dirtyX = 0, dirtyY = 0, dirtyW = img.width, dirtyH = img.height) {
    const buf = this.buf, W = this._w, H = this._h;
    for (let y = dirtyY; y < dirtyY + dirtyH; y++) {
      for (let x = dirtyX; x < dirtyX + dirtyW; x++) {
        const X = dx + x, Y = dy + y;
        if (X < 0 || Y < 0 || X >= W || Y >= H || x >= img.width || y >= img.height) continue;
        const s = (y * img.width + x) * 4, d = (Y * W + X) * 4;
        for (let k = 0; k < 4; k++) buf[d + k] = img.data[s + k];
      }
    }
    // Optional debug dump of the comparison images the test framework displays.
    const dir = process.env.CTS_DUMP;
    if (dir) {
      const n = (globalThis.__ctsDumpN = (globalThis.__ctsDumpN ?? 0) + 1);
      const tc = String(this.window._currentTestName ?? 'img').replace(/[^\w.]+/g, '_');
      fs.writeFileSync(`${dir}/${tc}.${n}.png`, encodePNG(img.width, img.height, img.data));
    }
  }
  drawImage(src, ...a) {
    // (A WebGL canvas: its drawing buffer, also after compositing cleared it: preserveDrawingBuffer false.)
    const read = this.window.__readGLCanvas;
    const s = toRGBA(src, this.window, read && ((c) => read(c, true)), true);
    if (!s) return;
    let sx = 0, sy = 0, sw = s.width, sh = s.height, dx, dy, dw, dh;
    if (a.length === 2) [dx, dy] = a, dw = sw, dh = sh;
    else if (a.length === 4) [dx, dy, dw, dh] = a;
    else [sx, sy, sw, sh, dx, dy, dw, dh] = a;
    const R = this.deviceRect(dx, dy, dw, dh);
    const buf = this.buf, W = this._w, H = this._h;
    if (src.__originClean === false) this.canvas.__originClean = false;
    const x0 = Math.round(R.x0), y0 = Math.round(R.y0), x1 = Math.round(R.x1), y1 = Math.round(R.y1);
    for (let py = Math.max(0, y0); py < Math.min(H, y1); py++) {
      for (let px = Math.max(0, x0); px < Math.min(W, x1); px++) {
        let u = (px + 0.5 - R.x0) / (R.x1 - R.x0), v = (py + 0.5 - R.y0) / (R.y1 - R.y0);
        if (R.flipX) u = 1 - u;
        if (R.flipY) v = 1 - v;
        const X = Math.min(s.width - 1, Math.floor(sx + u * sw)), Y = Math.min(s.height - 1, Math.floor(sy + v * sh));
        const i = (Y * s.width + X) * 4;
        this.blendPixel(buf, (py * W + px) * 4, s.data[i], s.data[i + 1], s.data[i + 2], s.data[i + 3]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Sources -> RGBA

/**
 * Pixels of a DOM texture source: { width, height, data (RGBA8, top row first, unpremultiplied), bitmap }.
 * Returns null if `src` is not a DOM source. `readGL(canvas)` reads a WebGL canvas.
 */
export function toRGBA(src, window, readGL, allowTainted = false) {
  if (!src || typeof src !== 'object' || ArrayBuffer.isView(src)) return null;
  if (src.__offscreenPlaceholder) {
    const offscreen = src.__offscreenPlaceholder;
    if (!allowTainted && offscreen.__originClean === false) throw new window.DOMException('Source is not origin clean', 'SecurityError');
    return src.__offscreenPresented ?? { width: src.width, height: src.height, data: new Uint8Array(src.width * src.height * 4) };
  }
  if (window.OffscreenCanvas && src instanceof window.OffscreenCanvas) src = src.__canvas;
  if (!allowTainted && src.__originClean === false) throw new window.DOMException('Source is not origin clean', 'SecurityError');
  if (window.HTMLImageElement && src instanceof window.HTMLImageElement) {
    if (!src.__rgba) return { width: 0, height: 0, data: new Uint8Array(0) };
    // (An SVG without a natural size: drawn at the element's width / height, 0x0 without them.)
    // (SVG images are drawn at the element's width / height when set, re-rasterized.)
    if (src.__rgba.svg) {
      const w = src.hasAttribute('width') ? src.width : src.__rgba.width, h = src.hasAttribute('height') ? src.height : src.__rgba.height;
      if (!(w > 0 && h > 0)) return { width: 0, height: 0, data: new Uint8Array(0) };
      if (w === src.__rgba.width && h === src.__rgba.height) return { width: w, height: h, data: src.__rgba.data };
      return rasterizeSVG(src.__rgba.svg, [w, h]);
    }
    return { width: src.__rgba.width, height: src.__rgba.height, data: src.__rgba.data, data16: src.__rgba.data16 };
  }
  if (window.HTMLCanvasElement && src instanceof window.HTMLCanvasElement) {
    if (src.__gl && readGL) return readGL(src);
    const ctx = src.__2d;
    if (!ctx) return { width: src.width, height: src.height, data: new Uint8Array(src.width * src.height * 4) };
    return { width: src.width, height: src.height, data: new Uint8Array(ctx.buf.buffer.slice(0)) };
  }
  if (src.__bitmap) return { ...src.__bitmap, bitmap: true };
  if (src.data && typeof src.width === 'number' && typeof src.height === 'number' && src.data.length === src.width * src.height * 4) {
    return { width: src.width, height: src.height, data: new Uint8Array(src.data.buffer, src.data.byteOffset, src.data.byteLength) };
  }
  if (window.HTMLVideoElement && src instanceof window.HTMLVideoElement) {
    if (!src.__rgba) throw new window.DOMException('Video has no decoded frame', 'InvalidStateError');
    return src.__rgba;
  }
  return null;
}

// ---------------------------------------------------------------------------

/** Install image decoding, the 2D context, ImageData and createImageBitmap into a jsdom window. */
export function installMedia(window) {
  installVideo(window, decodeImage);
  // jsdom's postMessage does not set event.source; webgl-test-utils' setZeroTimeout relies on it.
  window.postMessage = function (data) {
    setTimeout(() => window.dispatchEvent(new window.MessageEvent('message', { data, source: window, origin: window.location.origin })), 0);
  };
  if (!window.ImageData) {
    window.ImageData = class ImageData {
      constructor(a, b, c) {
        if (typeof a === 'number') { this.width = a; this.height = b; this.data = new window.Uint8ClampedArray(a * b * 4); }
        else { this.data = a; this.width = b; this.height = c ?? a.length / 4 / b; }
      }
    };
  }

  // <img>: decode on src assignment, then fire load / error.
  const IP = window.HTMLImageElement.prototype;
  const srcDesc = Object.getOwnPropertyDescriptor(IP, 'src');
  const widthDesc = Object.getOwnPropertyDescriptor(IP, 'width');
  const heightDesc = Object.getOwnPropertyDescriptor(IP, 'height');
  const load = (img, url) => {
    img.__rgba = null;
    img.__complete = false;
    const loadId = img.__loadId = (img.__loadId ?? 0) + 1;
    setTimeout(async () => {
      try {
        const u = new URL(url, window.document.baseURI);
        let bytes, originClean = true;
        if (u.protocol === 'http:' || u.protocol === 'https:') {
          const cors = img.hasAttribute('crossorigin');
          const response = await fetch(u, { headers: cors ? { Origin: window.location.origin } : {}, signal: AbortSignal.timeout(15000) });
          if (!response.ok) throw new Error(`Image HTTP status ${response.status}`);
          const crossOrigin = new URL(response.url).origin !== window.location.origin;
          const allowed = response.headers.get('access-control-allow-origin');
          if (cors && crossOrigin && !(allowed === window.location.origin || (allowed === '*' && img.crossOrigin !== 'use-credentials'))) throw new Error('Image CORS check failed');
          if (cors && crossOrigin && img.crossOrigin === 'use-credentials' && response.headers.get('access-control-allow-credentials') !== 'true') throw new Error('Image CORS credentials check failed');
          originClean = !crossOrigin || cors;
          bytes = new Uint8Array(await response.arrayBuffer());
        } else bytes = readURL(window, url);
        if (img.__loadId !== loadId) return;
        img.__rgba = decodeImage(bytes);
        img.__originClean = originClean;
        img.__complete = true;
        img.dispatchEvent(new window.Event('load'));
      } catch (e) {
        if (img.__loadId !== loadId) return;
        img.__complete = true;
        if (process.env.CTS_VERBOSE) console.error('image load failed:', url, e.message);
        img.dispatchEvent(new window.Event('error'));
      }
    }, 0);
  };
  Object.defineProperty(IP, 'src', {
    configurable: true, enumerable: true,
    get() { return srcDesc.get.call(this); },
    set(v) { srcDesc.set.call(this, v); load(this, String(v)); },
  });
  const origSetAttr = window.Element.prototype.setAttribute;
  window.Element.prototype.setAttribute = function (name, value) {
    origSetAttr.call(this, name, value);
    if (this instanceof window.HTMLImageElement && String(name).toLowerCase() === 'src') load(this, String(value));
  };
  for (const [name, desc, key] of [['width', widthDesc, 'width'], ['height', heightDesc, 'height']]) {
    Object.defineProperty(IP, name, {
      configurable: true, enumerable: true,
      get() { return this.hasAttribute(name) ? desc.get.call(this) : this.__rgba?.[key] ?? 0; },
      set(v) { desc.set.call(this, v); },
    });
  }
  Object.defineProperty(IP, 'naturalWidth', { configurable: true, get() { return this.__rgba?.width ?? 0; } });
  Object.defineProperty(IP, 'naturalHeight', { configurable: true, get() { return this.__rgba?.height ?? 0; } });
  Object.defineProperty(IP, 'complete', { configurable: true, get() { return this.__complete ?? !this.getAttribute('src'); } });
  IP.decode = function () {
    return new Promise((resolve, reject) => {
      if (this.__complete) return this.__rgba ? resolve() : reject(new Error('decode failed'));
      this.addEventListener('load', () => resolve(), { once: true });
      this.addEventListener('error', () => reject(new Error('decode failed')), { once: true });
    });
  };

  // Blobs / object URLs (ImageBitmap from Blob, images from blob URLs).
  window.__blobs = new Map();
  const origCreate = window.URL.createObjectURL;
  const origRevoke = window.URL.revokeObjectURL;
  window.URL.createObjectURL = function (blob) {
    const url = origCreate ? origCreate.call(window.URL, blob) : `blob:cts/${Math.random().toString(36).slice(2)}`;
    blobBytes(window, blob).then((b) => window.__blobs.set(url, b), () => {});
    return url;
  };
  window.URL.revokeObjectURL = (url) => { window.__blobs.delete(url); origRevoke?.call(window.URL, url); };

  // fetch() of local resources (file:, data:, blob: URLs).
  if (!window.fetch) {
    window.fetch = async (input) => {
      const url = String(input?.url ?? input);
      let bytes;
      try {
        bytes = readURL(window, url);
      } catch (e) {
        throw new window.TypeError(`fetch failed: ${e.message}`);
      }
      const type = /\.png$/i.test(url) ? 'image/png' : /\.jpe?g$/i.test(url) ? 'image/jpeg' : /\.svg$/i.test(url) ? 'image/svg+xml' : '';
      const ab = () => new Uint8Array(bytes).buffer;
      return {
        ok: true, status: 200, url,
        arrayBuffer: async () => ab(),
        blob: async () => new window.Blob([new window.Uint8Array(bytes)], { type }),
        text: async () => bytes.toString('utf8'),
        json: async () => JSON.parse(bytes.toString('utf8')),
      };
    };
  }

  // jsdom has no layout: a canvas's client size is its CSS pixel size (style width / height), else its own size.
  for (const [dim, attr] of [['clientWidth', 'width'], ['clientHeight', 'height']]) {
    Object.defineProperty(window.HTMLCanvasElement.prototype, dim, {
      configurable: true,
      get() {
        const css = /^\s*([\d.]+)px\s*$/.exec(this.style?.[attr] ?? '');
        return css ? Math.round(parseFloat(css[1])) : this[attr];
      },
    });
  }

  // Canvas toDataURL / toBlob from the software 2D context.
  const CP = window.HTMLCanvasElement.prototype;
  CP.toDataURL = function () {
    const s = toRGBA(this, window, window.__readGLCanvas);
    return `data:image/png;base64,${encodePNG(s.width, s.height, s.data).toString('base64')}`;
  };
  CP.toBlob = function (cb) {
    const s = toRGBA(this, window, window.__readGLCanvas);
    setTimeout(() => cb(new window.Blob([encodePNG(s.width, s.height, s.data)], { type: 'image/png' })), 0);
  };

  // ImageBitmap.
  class ImageBitmap {
    close() { this.__bitmap = { width: 0, height: 0, data: new Uint8Array(0) }; this.width = 0; this.height = 0; }
  }
  window.ImageBitmap = ImageBitmap;
  // Offscreen contexts use the same actual drawing stores and GL bridge as
  // onscreen canvases. Keep the hidden element so resizing and readback retain
  // their existing behavior, while exposing the proper context.canvas identity.
  window.OffscreenCanvas = class OffscreenCanvas extends window.EventTarget {
    constructor(width, height) {
      super();
      if (arguments.length < 2) throw new window.TypeError('OffscreenCanvas requires width and height');
      Object.defineProperty(this, '__canvas', { value: window.document.createElement('canvas') });
      this.width = width;
      this.height = height;
    }
    get width() { return this.__canvas.width; }
    set width(value) { this.__canvas.width = value; }
    get height() { return this.__canvas.height; }
    set height(value) { this.__canvas.height = value; }
    get isConnected() { return this.__placeholder?.isConnected ?? false; }
    get __originClean() { return this.__canvas.__originClean; }
    set __originClean(value) { this.__canvas.__originClean = value; }
    get __gl() { return this.__canvas.__gl; }
    get __glSource() { return this.__canvas.__glSource; }
    set __glSource(value) { this.__canvas.__glSource = value; }
    getContext(type, attrs) {
      const canvas = this.__canvas;
      if (canvas.__offscreenContextType && canvas.__offscreenContextType !== type) return null;
      const context = canvas.getContext(type, attrs);
      if (context) {
        canvas.__offscreenContextType = type;
        context.canvas = this;
      }
      return context;
    }
    transferToImageBitmap() {
      const canvas = this.__canvas;
      if (!canvas.__offscreenContextType || !this.width || !this.height) throw new window.DOMException('Canvas has no drawing store', 'InvalidStateError');
      const s = toRGBA(this, window, (c) => window.__readGLCanvas(c, true), true);
      const bitmap = new ImageBitmap();
      bitmap.width = s.width;
      bitmap.height = s.height;
      bitmap.__originClean = this.__originClean;
      bitmap.__bitmap = { ...s, data: new Uint8Array(s.data) };
      if (canvas.__2d) canvas.__2d._buf = undefined;
      if (canvas.__gl) {
        const gl = canvas.__gl;
        const split = !!gl.drawBuffers;
        const draw = gl.getParameter(split ? gl.DRAW_FRAMEBUFFER_BINDING : gl.FRAMEBUFFER_BINDING);
        const color = gl.getParameter(gl.COLOR_CLEAR_VALUE);
        const depth = gl.getParameter(gl.DEPTH_CLEAR_VALUE);
        const stencil = gl.getParameter(gl.STENCIL_CLEAR_VALUE);
        const colorMask = gl.getParameter(gl.COLOR_WRITEMASK);
        const depthMask = gl.getParameter(gl.DEPTH_WRITEMASK);
        const frontMask = gl.getParameter(gl.STENCIL_WRITEMASK);
        const backMask = gl.getParameter(gl.STENCIL_BACK_WRITEMASK);
        const scissor = gl.isEnabled(gl.SCISSOR_TEST);
        const target = split ? gl.DRAW_FRAMEBUFFER : gl.FRAMEBUFFER;
        gl.bindFramebuffer(target, null);
        gl.disable(gl.SCISSOR_TEST);
        gl.colorMask(true, true, true, true);
        gl.depthMask(true);
        gl.stencilMask(0xffffffff);
        gl.clearColor(0, 0, 0, 0);
        gl.clearDepth(1);
        gl.clearStencil(0);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
        gl.clearColor(...color);
        gl.clearDepth(depth);
        gl.clearStencil(stencil);
        gl.colorMask(...colorMask);
        gl.depthMask(depthMask);
        gl.stencilMaskSeparate(gl.FRONT, frontMask);
        gl.stencilMaskSeparate(gl.BACK, backMask);
        if (scissor) gl.enable(gl.SCISSOR_TEST);
        gl.bindFramebuffer(target, draw);
        gl.__presented = null;
      }
      return bitmap;
    }
    async convertToBlob() {
      if (!this.width || !this.height) throw new window.DOMException('Canvas has no pixels', 'IndexSizeError');
      const s = toRGBA(this, window, window.__readGLCanvas);
      return new window.Blob([encodePNG(s.width, s.height, s.data)], { type: 'image/png' });
    }
  };
  window.HTMLCanvasElement.prototype.transferControlToOffscreen = function () {
    if (this.__gl || this.__2d || this.__offscreenPlaceholder) throw new window.DOMException('Canvas already has a context or was transferred', 'InvalidStateError');
    const offscreen = new window.OffscreenCanvas(this.width, this.height);
    offscreen.__placeholder = this;
    this.__offscreenPlaceholder = offscreen;
    return offscreen;
  };
  window.createImageBitmap = async (src, ...rest) => {
    let opts = {};
    let rect = null;
    if (rest.length >= 4) { rect = rest.slice(0, 4); opts = rest[4] ?? {}; } else opts = rest[0] ?? {};
    let s;
    if (window.Blob && src instanceof window.Blob) {
      try {
        s = decodeImage(await blobBytes(window, src));
      } catch (e) {
        throw new window.DOMException(`createImageBitmap: cannot decode blob (${e.message})`, 'InvalidStateError');
      }
    }
    else {
      if (window.HTMLImageElement && src instanceof window.HTMLImageElement && !src.__complete) await src.decode();
      s = toRGBA(src, window, window.__readGLCanvas);
    }
    if (!s) throw new window.TypeError('unsupported ImageBitmap source');
    let { width, height, data } = s;
    if (rect) {
      const [sx, sy, sw, sh] = rect;
      const out = new Uint8Array(Math.abs(sw) * Math.abs(sh) * 4);
      for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
        const X = sx + x, Y = sy + y;
        if (X < 0 || Y < 0 || X >= width || Y >= height) continue;
        out.set(data.subarray((Y * width + X) * 4, (Y * width + X) * 4 + 4), (y * sw + x) * 4);
      }
      ({ width, height, data } = { width: sw, height: sh, data: out });
    } else data = new Uint8Array(data);
    if (opts.imageOrientation === 'flipY') data = flipRows(data, width, height);
    // ImageBitmap pixels stay unpremultiplied unless asked; uploads ignore the UNPACK_* flags.
    if (opts.premultiplyAlpha === 'premultiply') premultiply(data);
    const bmp = new ImageBitmap();
    bmp.width = width;
    bmp.height = height;
    bmp.__bitmap = { width, height, data, premultiplied: opts.premultiplyAlpha === 'premultiply' };
    return bmp;
  };

  return {
    context2d(canvas) {
      if (!canvas.__2d) canvas.__2d = new Context2D(canvas, window);
      return canvas.__2d;
    },
  };
}

/** Contents of a (jsdom) Blob (jsdom's Blob may lack arrayBuffer()). */
function blobBytes(window, blob) {
  if (typeof blob.arrayBuffer === 'function') return blob.arrayBuffer().then((ab) => Buffer.from(ab));
  return new Promise((resolve, reject) => {
    const r = new window.FileReader();
    r.onload = () => resolve(Buffer.from(r.result));
    r.onerror = () => reject(r.error);
    r.readAsArrayBuffer(blob);
  });
}

export function flipRows(data, width, height) {
  const out = new data.constructor(data.length);
  const row = width * 4;
  for (let y = 0; y < height; y++) out.set(data.subarray(y * row, (y + 1) * row), (height - 1 - y) * row);
  return out;
}

/** Divide 8-bit RGB by alpha in place (premultiplied -> straight; alpha 0 stays 0). */
export function unpremultiply(data) {
  for (let i = 0; i < data.length; i += 4) {
    const a = data[i + 3];
    if (a === 0 || a === 255) continue;
    for (let k = 0; k < 3; k++) data[i + k] = Math.min(255, Math.round((data[i + k] * 255) / a));
  }
}

export function premultiply(data) {
  if (data instanceof Float32Array) {
    for (let i = 0; i < data.length; i += 4) for (let k = 0; k < 3; k++) data[i + k] *= data[i + 3];
    return;
  }
  for (let i = 0; i < data.length; i += 4) {
    const a = data[i + 3];
    data[i] = Math.round((data[i] * a) / 255);
    data[i + 1] = Math.round((data[i + 1] * a) / 255);
    data[i + 2] = Math.round((data[i + 2] * a) / 255);
  }
}
