// Headless check of the built demo (dist/): serves it (serve.py), opens it in Playwright's Chromium on SwiftShader WebGPU
// (no GPU needed), and checks that the Emscripten program gets its WebGL 2 context from Twilight, reports no error, and
// draws a lit, textured, depth-tested picture that changes from frame to frame (test-results/frame-*.png).
//
//   ./build.sh && NODE_PATH=<dir with playwright in node_modules> node check.mjs
//
// CHECK_CHROME_ARGS replaces the browser flags (default: SwiftShader). The full Chromium build is used
// (`channel: 'chromium'`): Playwright's headless shell crashes on WebAssembly memory traps.
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
let chromium;
try {
  ({ chromium } = require('playwright'));
} catch {
  try {
    ({ chromium } = require('playwright-core'));
  } catch {
    console.error('check.mjs needs Playwright: npm i playwright (or set NODE_PATH to a node_modules that has it)');
    process.exit(2);
  }
}
if (!existsSync(join(here, 'dist/examples/emscripten/index.html'))) { console.error('dist/ is missing: run ./build.sh'); process.exit(2); }
const results = join(here, 'test-results');
mkdirSync(results, { recursive: true });

const ARGS = process.env.CHECK_CHROME_ARGS?.split(/\s+/).filter(Boolean)
  ?? ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-webgpu-adapter=swiftshader', '--disable-vulkan-surface'];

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
  browser = await chromium.launch({ channel: 'chromium', args: ARGS });
  const context = await browser.newContext({ viewport: { width: 900, height: 900 } });
  const page = await context.newPage();
  const pageErrors = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));
  await page.goto(base);
  await page.waitForFunction(() => window.demo && (window.demo.presented >= 3 || window.demo.error), null, { timeout: 180000, polling: 200 });

  const state = await page.evaluate(() => ({
    error: window.demo.error, presented: window.demo.presented, frames: window.demo.module?._frame_count?.() ?? -1,
    log: document.getElementById('log').innerText, status: document.getElementById('status').textContent,
  }));
  console.log(state.log.split('\n').map((l) => `# ${l}`).join('\n'));
  check('the page reports no error', !state.error && !pageErrors.length, state.error ?? pageErrors.join('; '));
  check('the program printed GL_VERSION through Twilight', /GL_VERSION\s*:\s*OpenGL ES 3\.0 \(WebGL 2\.0 \(OpenGL ES 3\.0 Twilight\)\)/.test(state.log), state.log.split('\n')[0]);
  check('the program reached its main loop ("ready", no shader or GL error)', /\nready\b/.test(`\n${state.log}`) && !/error/i.test(state.log));
  check('the program drew frames', state.frames >= 2, `${state.frames} program frames, ${state.presented} presented`);

  /** The picture: size, distinct colors, the clear color at the corner, and a hash of the pixels. */
  const snapshot = () => page.evaluate(() => {
    const c = document.getElementById('canvas');
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    const colors = new Set();
    let lit = 0, hash = 0;
    for (let i = 0; i < d.length; i += 4) {
      if (i % (4 * 13) === 0) colors.add((d[i] << 16) | (d[i + 1] << 8) | d[i + 2]);
      if (d[i] + d[i + 1] + d[i + 2] > 150) lit++;
      hash = (Math.imul(hash, 31) + d[i] + 3 * d[i + 1] + 7 * d[i + 2]) | 0;
    }
    const px = (x, y) => Array.from(d.slice((y * c.width + x) * 4, (y * c.width + x) * 4 + 3));
    return { width: c.width, height: c.height, colors: colors.size, lit, hash, corner: px(2, 2), url: c.toDataURL('image/png') };
  });
  const a = await snapshot();
  await page.waitForTimeout(700);
  const b = await snapshot();
  writeFileSync(join(results, 'frame-a.png'), Buffer.from(a.url.split(',')[1], 'base64'));
  writeFileSync(join(results, 'frame-b.png'), Buffer.from(b.url.split(',')[1], 'base64'));
  // clearColor(0.04, 0.05, 0.12): (10, 13, 31)
  check('the corner is the clear color (the default framebuffer was cleared)', Math.abs(a.corner[0] - 10) <= 2 && Math.abs(a.corner[1] - 13) <= 2 && Math.abs(a.corner[2] - 31) <= 2, a.corner.join(','));
  check('cubes are drawn: many colors (lit, textured, hue per instance)', a.colors > 40, `${a.colors} sampled colors`);
  check('lit pixels cover part of the picture', a.lit > a.width * a.height * 0.04 && a.lit < a.width * a.height * 0.9, `${a.lit} of ${a.width * a.height}`);
  check('the picture animates (uniform buffer updated every frame)', a.hash !== b.hash);
  const errors = await page.evaluate(() => document.getElementById('log').querySelectorAll('.error').length);
  check('nothing was logged as an error', errors === 0, `${errors} error lines`);
} finally {
  await browser?.close();
  server.kill();
}
if (failures) { console.error(`${failures} check(s) failed`); process.exit(1); }
console.log('all checks passed');
