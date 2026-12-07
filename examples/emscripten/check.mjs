// Headless check of the built demo (dist/): serves it (serve.py), opens it in Chromium on SwiftShader WebGPU (no GPU
// needed), and checks that the Emscripten program got an OpenGL 4.6 core context from Twilight, reached its main loop
// without a GL error, and draws a picture that changes from frame to frame (test-results/frame-a.png, frame-b.png).
//
//   ./build.sh && NODE_PATH=<a node_modules with playwright> node check.mjs
//
// CHROME=<executable> uses that browser (default: Playwright's Chromium); CHECK_CHROME_ARGS replaces the flags.
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
let chromium;
for (const name of ['playwright', 'playwright-core']) {
  try {
    ({ chromium } = require(name));
    break;
  } catch {}
}
if (!chromium) {
  console.error('check.mjs needs Playwright: npm i playwright (or set NODE_PATH to a node_modules that has it)');
  process.exit(2);
}
if (!existsSync(join(here, 'dist/index.html'))) {
  console.error('dist/ is missing: run ./build.sh');
  process.exit(2);
}
const results = join(here, 'test-results');
mkdirSync(results, { recursive: true });

// SwiftShader for WebGPU (Vulkan) and for the compositor: a WebGPU canvas is presented without a GPU.
const ARGS = process.env.CHECK_CHROME_ARGS?.split(/\s+/).filter(Boolean) ?? [
  '--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--enable-features=Vulkan,UseSkiaRenderer,WebAssemblyJSPI',
  '--use-vulkan=swiftshader', '--use-webgpu-adapter=swiftshader', '--use-gl=angle', '--use-angle=swiftshader',
];

let failures = 0;
const check = (name, ok, detail = '') => {
  if (!ok) failures++;
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail ? ` (${detail})` : ''}`);
};

const server = spawn('python3', [join(here, 'serve.py'), '0'], { env: { ...process.env, DEMO_QUIET: '1' }, stdio: ['ignore', 'pipe', 'inherit'] });
const base = await new Promise((resolve, reject) => {
  server.stdout.once('data', (d) => resolve(String(d).trim()));
  server.once('exit', (code) => reject(new Error(`serve.py exited (${code})`)));
});

let browser;
try {
  browser = await chromium.launch({ executablePath: process.env.CHROME || undefined, args: ARGS });
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const pageErrors = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') pageErrors.push(m.text()); });
  await page.goto(base);
  await page.waitForFunction(() => window.demo && (window.demo.presented >= 5 || window.demo.error), null, { timeout: 300000, polling: 250 });

  const state = await page.evaluate(() => ({
    error: window.demo.error, presented: window.demo.presented, frames: window.demo.module?._frame_count?.() ?? -1,
    log: document.getElementById('log').innerText, status: document.getElementById('status').textContent,
  }));
  console.log(state.log.split('\n').map((l) => `# ${l}`).join('\n'));
  check('the page reports no error', !state.error && !pageErrors.length, state.error ?? pageErrors.join('; '));
  check('the program got an OpenGL 4.6 core context from Twilight', /GL_VERSION : 4\.6[^\n]*/.test(state.log) && /GLSL\s*: 4\.60/.test(state.log), (state.log.match(/GL_VERSION[^\n]*/) ?? [''])[0]);
  check('the program reached its main loop ("ready", no shader or GL error)', /^ready:/m.test(state.log) && !/error/i.test(state.log));
  check('the program drew frames', state.frames >= 5, `${state.frames} program frames, ${state.presented} presented`);

  /** The canvas as the page shows it (a screenshot of the element), analyzed in the page. */
  const snapshot = async () => {
    const png = await page.locator('#canvas').screenshot();
    const stats = await page.evaluate(async (b64) => {
      const img = new Image();
      img.src = `data:image/png;base64,${b64}`;
      await img.decode();
      const c = new OffscreenCanvas(img.width, img.height);
      const ctx = c.getContext('2d');
      ctx.drawImage(img, 0, 0);
      const d = ctx.getImageData(0, 0, img.width, img.height).data;
      const colors = new Set();
      let bright = 0, hash = 0;
      const hues = [0, 0, 0]; // pixels that are mostly blue, green, orange: the three classes
      for (let i = 0; i < d.length; i += 4) {
        const [r, g, b] = [d[i], d[i + 1], d[i + 2]];
        if (i % (4 * 7) === 0) colors.add((r >> 3 << 10) | (g >> 3 << 5) | (b >> 3));
        if (r + g + b > 240) bright++;
        if (b > 120 && b > r * 1.5 && b > g) hues[0]++;
        if (g > 120 && g > r * 1.5 && g > b) hues[1]++;
        if (r > 140 && r > b * 2 && r > g) hues[2]++;
        hash = (Math.imul(hash, 31) + r + 3 * g + 7 * b) | 0;
      }
      return { width: img.width, height: img.height, colors: colors.size, bright, hues, hash };
    }, png.toString('base64'));
    return { png, ...stats };
  };
  const a = await snapshot();
  await page.waitForTimeout(1500);
  const b = await snapshot();
  writeFileSync(join(results, 'frame-a.png'), a.png);
  writeFileSync(join(results, 'frame-b.png'), b.png);
  check('the picture has detail (floor, lit particles)', a.colors > 60, `${a.colors} distinct colors`);
  check('particles of all three classes are drawn (gl_DrawID colors)', a.hues.every((n) => n > 20), `blue ${a.hues[0]}, green ${a.hues[1]}, orange ${a.hues[2]} pixels`);
  check('the picture animates', a.hash !== b.hash);
} finally {
  await browser?.close();
  server.kill();
}
if (failures) {
  console.error(`${failures} check(s) failed`);
  process.exit(1);
}
console.log('all checks passed');
