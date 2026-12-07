#!/usr/bin/env node
/*
 * Captures the demo thumbnails: real screenshots of each live demo, rendered on this machine's GPU by a
 * headless Chromium (driven over CDP, see ./cdp.mjs), written as WebP to static/thumbs/:
 *
 *   <id>.webp       960×540  the poster on cards and demo pages
 *   <id>-480.webp   480×270  the small poster
 *   <id>-<n>.webp   480×270  stills cross-faded on hover (n = 1..3, see src/lib/demos/thumbnails.ts)
 *
 * Usage (with the dev server running):
 *   node scripts/thumbs.mjs                     every demo
 *   node scripts/thumbs.mjs horai coral-reef    some of them
 *   BASE=http://127.0.0.1:5173 CHROMIUM=/path/to/chrome node scripts/thumbs.mjs
 *   CDP_PORT=9666 node scripts/thumbs.mjs quake  in a Chromium already running (with GPU_FLAGS of ./cdp.mjs)
 *
 * Nanite demos are captured after their run finishes (commands are typed into the shells); the Twilight
 * showcases a few seconds apart during their opening film, with their on-screen controls hidden. Twilight
 * demos accept dev-only URL parameters (e.g. ?reef-time=62) that pick a moment of the film; the ports (vkQuake,
 * Filament) are driven through the handles their pages expose in development (window.quake, window.__filament).
 */
import { mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { launch, sleep } from './cdp.mjs';

const BASE = process.env.BASE ?? 'http://127.0.0.1:5173';
const OUT = join(dirname(fileURLToPath(import.meta.url)), '..', 'static', 'thumbs');
const HOST = '[data-demo-host]';

/** Text on the terminal screen (xterm's DOM renderer). */
const screenText = `(document.querySelector('${HOST}')?.textContent ?? '').replace(/\\s+/g, ' ')`;
/** The machine's status in NaniteTerminal's title bar. */
const isRunning = `[...document.querySelectorAll('${HOST} [aria-live=polite]')].some(e => /running/.test(e.textContent))`;
/** Clicks the first button in the demo whose text matches. */
const clickButton = (re) =>
	`(() => { const b = [...document.querySelectorAll('${HOST} button')].find(b => ${re}.test(b.textContent)); if (!b) return false; b.click(); return true; })()`;

/**
 * Hides everything in the demo but its main canvas (the largest): controls, hints, overlays. The canvas's
 * ancestors stay visible (some demos pause rendering when their frame is hidden). Run again before each
 * still, since controls can mount later.
 */
const HIDE_OVERLAYS = `(() => {
	const main = [...document.querySelectorAll('${HOST} canvas')].sort((a, b) => b.clientWidth * b.clientHeight - a.clientWidth * a.clientHeight)[0];
	if (!main) return;
	for (const el of document.querySelectorAll('${HOST} *'))
		if (el !== main && !el.contains(main)) el.style.setProperty('visibility', 'hidden', 'important');
})()`;

/**
 * Keeps the dev server's hot reloads out of the capture (other people's edits would restart the demo): Vite's client
 * gets a WebSocket that never connects, so it neither updates nor reloads the page.
 */
const NO_HMR = `(() => {
	const Real = WebSocket;
	window.WebSocket = function (url, protocols) {
		if ([].concat(protocols ?? []).some((p) => /vite-hmr/.test(p))) return Object.assign(new EventTarget(), { readyState: 0, send() {}, close() {} });
		return new Real(url, protocols);
	};
	Object.assign(window.WebSocket, Real);
	window.WebSocket.prototype = Real.prototype;
})()`;

/** Shows the demo's overlays again (to click its controls between stills). */
const SHOW_OVERLAYS = `document.querySelectorAll('${HOST} *').forEach((el) => el.style.removeProperty('visibility'))`;

/** Waits until the demo's picture is no longer (mostly) black: loading screens and fades. */
async function waitForPicture(page, timeout = 60000) {
	const end = Date.now() + timeout;
	while (Date.now() < end && (await brightness(await grab(page))) < 32) await sleep(1000);
}

/** Drags in Filament's viewer (its orbit manipulator): dx, dy in pixels of its canvas. */
async function orbit(page, dx, dy) {
	await page.eval(`(async () => {
		const v = window.__filament, c = document.querySelector('${HOST} canvas');
		if (!v || !window.__thumbs) throw new Error('the page reloaded');
		const x = c.width / 2, y = c.height / 2, n = 12;
		v.pointer(0, x, y);
		for (let i = 1; i <= n; i++) { v.pointer(1, x + ${dx} * i / n, y + ${dy} * i / n); await new Promise((r) => setTimeout(r, 30)); }
		v.pointer(2, x + ${dx}, y + ${dy});
	})()`);
}

/** A wheel step towards Filament's model (its manipulator's scroll delta). */
const ZOOM = Number(process.env.FILAMENT_ZOOM ?? -10);

/** Runs a console command in vkQuake. */
const quake = (page, command) => page.eval(`window.quake.command(${JSON.stringify(command)})`);

async function typeInto(page, text) {
	await page.eval(`document.querySelector('${HOST} .xterm-helper-textarea')?.focus()`);
	await page.send('Input.insertText', { text });
	await page.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r' });
	await page.send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
}

/** Makes a Nanite terminal exactly 16:9 (it reads its height from --demo-h on the demo page). */
async function fitTerminal(page) {
	await page.eval(`(async () => {
		const host = document.querySelector('${HOST}');
		let h = 400;
		for (let i = 0; i < 4; i++) {
			host.style.setProperty('--demo-h', h + 'px');
			await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
			h += Math.round(host.clientWidth * 9 / 16) - host.scrollHeight;
		}
	})()`);
}

const nanite = {
	viewport: { width: 760, height: 900, scale: 2 },
	hideUi: false
};
const twilight = {
	viewport: { width: 1600, height: 1000, scale: 1 },
	hideUi: true
};

/** Each demo: where to load it, how to start it, and when to take the stills (the poster is `poster`). */
const DEMOS = {
	'nanite-alpine-shell': {
		...nanite,
		async run(page, still) {
			await fitTerminal(page);
			await page.waitFor(isRunning, 90000);
			await sleep(2500);
			await still();
			await typeInto(page, 'uname -m; head -2 /etc/os-release; ls /');
			await sleep(2500);
			await still();
			await typeInto(page, 'clear; apk add -q figlet && figlet -w 76 nanite x86-64; head -3 /etc/os-release; apk --version; ls /');
			await page.waitFor(`${screenText}.includes('apk-tools')`, 60000).catch(() => {});
			await sleep(1500);
			await still();
		},
		poster: 2
	},
	'nanite-ubuntu-shell': {
		...nanite,
		async run(page, still) {
			await fitTerminal(page);
			await page.waitFor(clickButton('/Boot it|Start/'), 30000);
			await sleep(4000);
			await still();
			await page.waitFor(isRunning, 180000);
			await sleep(3000);
			await typeInto(page, 'head -4 /etc/os-release; bash --version | head -1; dpkg -l | wc -l');
			await sleep(4000);
			await still();
			await typeInto(page, 'uname -m; ls -C /usr/bin | head -12');
			await sleep(3000);
			await still();
		},
		poster: 1
	},
	'nanite-five-architectures': {
		...nanite,
		async run(page, still) {
			await fitTerminal(page);
			await page.waitFor(clickButton('/Run on all five/'), 30000);
			await sleep(9000);
			await still();
			await page.waitFor(`/booting|running|downloading/.test(document.querySelector('${HOST}').textContent) && document.querySelectorAll('${HOST} .lucide-check, ${HOST} svg.text-nanite').length >= 3`, 240000).catch(() => {});
			await still();
			await page.waitFor(`/identical results|results differ/.test(document.querySelector('${HOST}').textContent)`, 300000);
			await sleep(1500);
			await still();
		},
		poster: 2
	},
	'nanite-c-compiler': {
		...nanite,
		async run(page, still) {
			await fitTerminal(page);
			await page.waitFor(clickButton('/Boot it|Start/'), 30000);
			await page.waitFor(`${screenText}.includes('apk add')`, 120000);
			await sleep(2500);
			await still();
			await page.waitFor(`${screenText}.includes('tcc -o mandel')`, 180000).catch(() => {});
			await sleep(800);
			await still();
			await page.waitFor(`${screenText}.includes('edit it with vi')`, 180000);
			await sleep(1500);
			await still();
		},
		poster: 2
	},
	'nanite-netsurf-desktop': {
		...nanite,
		// The canvas alone (16:10, cropped to 16:9), on a page that NetSurf renders well: its own site.
		target: `${HOST} canvas`,
		query: `?nanite-sm=1&netsurf-url=${encodeURIComponent('https://www.netsurf-browser.org/')}`,
		async run(page, still) {
			await page.waitFor(clickButton('/Boot the desktop/'), 60000);
			await page.waitFor(isRunning, 300000);
			// NetSurf fetches the page and its images through the relay once the desktop is up.
			await sleep(20000);
			await still();
			await sleep(10000);
			await still();
			// Fluxbox's root menu, from a right-click on the desktop's background (bottom right, beside NetSurf's window).
			const at = await page.eval(`(() => { const r = document.querySelector('${HOST} canvas').getBoundingClientRect(); return { x: r.right - 40, y: r.bottom - 120 }; })()`);
			for (const type of ['mousePressed', 'mouseReleased'])
				await page.send('Input.dispatchMouseEvent', { type, x: at.x, y: at.y, button: 'right', clickCount: 1 });
			await sleep(3000);
			await still();
		},
		poster: 1
	},
	quake: {
		...twilight,
		// The attract-mode demos are LibreQuake's camera shots (each a still view for some 18 s): the first demo's three,
		// from a fresh start of it, without the status bar, crosshair and messages.
		async run(page, still) {
			await page.waitFor(clickButton('/^\\s*Play/'), 60000);
			await page.waitFor('!!window.quake', 180000);
			await quake(page, 'viewsize 120; crosshair 0; con_notifytime 0; scr_centertime 0; playdemo demo1');
			await page.eval(HIDE_OVERLAYS);
			let last = null;
			for (let i = 0; i < 3; i++) {
				await sleep(i ? 8000 : 9000);
				await page.eval(HIDE_OVERLAYS);
				await waitForPicture(page);
				// The next camera shot: wait (up to 40 s) for the view to change.
				for (let k = 0; k < 20 && last && !(await differs(last, await grab(page))); k++) await sleep(2000);
				last = await grab(page);
				await still();
			}
			await quake(page, 'viewsize 100; crosshair 1; con_notifytime 3; scr_centertime 2');
		},
		poster: 0
	},
	filament: {
		...twilight,
		// The glTF viewer's materials: the Flight Helmet (leather, cloth, glass, brass) under an open sky, the Damaged
		// Helmet's worn metal in the studio, and the Toy Car's clear-coat and transmission at sunrise, each turned to a three-quarter view.
		// (Not the Venice Sunset environment: it has passers-by in it.)
		target: `${HOST} canvas`,
		async run(page, still) {
			await page.waitFor(clickButton('/Start/'), 60000);
			await page.waitFor('!!window.__filament', 240000);
			const shots = [
				{ model: null, ibl: /Kloofendal Sky/, dx: -140, dy: 30, zoom: ZOOM },
				{ model: /Damaged Helmet/, ibl: /Studio/, dx: 160, dy: 20, zoom: ZOOM },
				{ model: /Toy Car/, ibl: /Spruit Sunrise/, dx: -200, dy: 40, zoom: 0 }
			];
			for (const shot of shots) {
				await page.eval(SHOW_OVERLAYS);
				if (shot.model) await page.eval(clickButton(shot.model));
				if (shot.ibl) await page.eval(clickButton(shot.ibl));
				await page.eval(`window.__filament.set(12, 1)`); // the home view, then the turn
				await sleep(shot.model ? 8000 : 2000);
				await orbit(page, shot.dx, shot.dy);
				if (shot.zoom) await page.eval(`(() => { const c = document.querySelector('${HOST} canvas'); window.__filament.scroll(c.width / 2, c.height / 2, ${shot.zoom}); })()`);
				await page.eval(HIDE_OVERLAYS);
				await waitForPicture(page);
				await sleep(2500); // TAA and the auto-exposure settle
				await still();
			}
		},
		poster: 0
	},
	horai: { ...twilight, start: /Enter/, at: [10, 20, 32], poster: 1 },
	'autumn-river': { ...twilight, start: /Enter/, at: [4, 12, 20], poster: 1 },
	'neon-rain': { ...twilight, start: /Enter/, at: [4, 12, 20], poster: 2 },
	'coral-reef': { ...twilight, query: '?reef-time=62', start: /Dive in/, at: [4, 11, 18], poster: 1 }
};

/** The mean brightness (0..255) of a PNG: a black frame is a demo still loading. */
async function brightness(png) {
	const { channels } = await sharp(png).stats();
	return channels.slice(0, 3).reduce((a, c) => a + c.mean, 0) / 3;
}

/** Whether two PNGs show different pictures (not the same view, give or take some motion). */
async function differs(a, b) {
	const small = (png) => sharp(png).resize(32, 18, { fit: 'fill' }).greyscale().raw().toBuffer();
	const [x, y] = await Promise.all([small(a), small(b)]);
	let d = 0;
	for (let i = 0; i < x.length; i++) d += Math.abs(x[i] - y[i]);
	return d / x.length > 12;
}

/** A PNG of the demo's frame, cropped to 16:9 around its centre. */
async function grab(page, target = HOST) {
	// The demos' owners may be editing them: a hot reload resets the page, so the capture starts over.
	if (!(await page.eval('!!window.__thumbs'))) throw new Error('the page reloaded');
	// In a shared Chromium, a tab in the background gets few animation frames: keep ours in front.
	await page.send('Page.bringToFront');
	const box = await page.eval(`(() => { const r = document.querySelector('${target}').getBoundingClientRect(); return { x: r.left + scrollX, y: r.top + scrollY, width: r.width, height: r.height }; })()`);
	let { x, y, width, height } = box;
	const want = width * 9 / 16;
	if (height > want) {
		y += (height - want) / 2;
		height = want;
	} else {
		const w = height * 16 / 9;
		x += (width - w) / 2;
		width = w;
	}
	return page.screenshot({ clip: { x: Math.round(x), y: Math.round(y), width: Math.round(width), height: Math.round(height) } });
}

async function capture(browser, id, spec) {
	const page = await browser.newPage(spec.viewport);
	const stills = [];
	try {
		await page.send('Page.bringToFront');
		await page.send('Page.addScriptToEvaluateOnNewDocument', { source: NO_HMR });
		await page.goto(`${BASE}/demos/${id}${spec.query ?? ''}`, 2000);
		// The site's sticky header would cover the stage: hide it, and scroll the stage to the top of the window.
		await page.eval(`(() => { const s = document.createElement('style'); s.textContent = '.site-header { visibility: hidden !important }'; document.head.append(s); })()`);
		await page.eval(`scrollTo({ top: document.querySelector('${HOST}').getBoundingClientRect().top + scrollY - 16, behavior: 'instant' })`);
		await page.waitFor(`document.querySelector('${HOST}') && !/Loading the demo/.test(document.querySelector('${HOST}').textContent)`, 60000);
		await page.eval('window.__thumbs = true');
		const still = async () => {
			stills.push(await grab(page, spec.target));
			process.stdout.write('.');
		};
		if (spec.run) await spec.run(page, still);
		else {
			await page.waitFor(clickButton(spec.start), 60000);
			// Running: the canvas is shown (and the poster's button gone).
			await page.waitFor(`!${clickButton(spec.start).replace('b.click(); return true;', 'return true;')}`, 120000).catch(() => {});
			if (spec.hideUi)
				await page.eval(HIDE_OVERLAYS);
			// Loading and shader compilation take a while: start the clock once there is a picture.
			const end = Date.now() + 120000;
			while (Date.now() < end && (await brightness(await grab(page))) < 32) await sleep(1000);
			await sleep(2000);
			const t0 = Date.now();
			for (const t of spec.at) {
				await sleep(Math.max(0, t * 1000 - (Date.now() - t0)));
				if (spec.hideUi) await page.eval(HIDE_OVERLAYS);
				// A film can fade through black between shots: wait for the picture to come back.
				let png = await grab(page);
				for (let k = 0; k < 8 && (await brightness(png)) < 32; k++) {
					await sleep(1000);
					png = await grab(page);
				}
				stills.push(png);
				process.stdout.write('.');
			}
		}
	} finally {
		const errors = page.logs.filter((l) => /\[(error|exception)\]/.test(l));
		if (errors.length) console.log(`\n  ${id}: ${errors.length} console errors, e.g. ${errors[0].slice(0, 200)}`);
		await page.close();
	}
	if (!stills.length) throw new Error('no stills');
	const poster = stills[Math.min(spec.poster ?? stills.length - 1, stills.length - 1)];
	await sharp(poster).resize(960, 540, { fit: 'cover' }).webp({ quality: 82, effort: 6 }).toFile(join(OUT, `${id}.webp`));
	await sharp(poster).resize(480, 270, { fit: 'cover' }).webp({ quality: 76, effort: 6 }).toFile(join(OUT, `${id}-480.webp`));
	for (const [i, png] of stills.entries())
		await sharp(png).resize(480, 270, { fit: 'cover' }).webp({ quality: 72, effort: 6 }).toFile(join(OUT, `${id}-${i + 1}.webp`));
	return stills.length;
}

const wanted = process.argv.slice(2).filter((a) => !a.startsWith('-'));
const ids = wanted.length ? wanted : Object.keys(DEMOS);
for (const id of ids) if (!DEMOS[id]) throw new Error(`Unknown demo "${id}". Known: ${Object.keys(DEMOS).join(', ')}`);

mkdirSync(OUT, { recursive: true });
const browser = await launch();
const failed = [];
try {
	const gpu = await (async () => {
		const p = await browser.newPage();
		await p.goto(`${BASE}/`, 300);
		const r = await p.eval(`(async () => { const a = await navigator.gpu?.requestAdapter(); return a ? (a.info?.vendor + ' ' + a.info?.architecture) : 'no WebGPU adapter'; })()`);
		await p.close();
		return r;
	})();
	console.log(`GPU: ${gpu}`);
	for (const id of ids) {
		process.stdout.write(`${id} `);
		const t = Date.now();
		for (let attempt = 1; ; attempt++) {
			try {
				const n = await capture(browser, id, DEMOS[id]);
				console.log(` ${n} stills, ${((Date.now() - t) / 1000).toFixed(0)} s`);
				break;
			} catch (e) {
				if (attempt < 6 && /reloaded|navigated or closed/.test(e.message)) {
					process.stdout.write(' (reloaded, again) ');
					continue;
				}
				failed.push(id);
				console.log(` FAILED: ${e.message}`);
				break;
			}
		}
	}
} finally {
	await browser.close();
}
if (failed.length) {
	console.log(`Failed: ${failed.join(', ')}`);
	process.exitCode = 1;
}
