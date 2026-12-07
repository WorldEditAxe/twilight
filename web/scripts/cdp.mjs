// A tiny Chrome DevTools Protocol client for the site's scripts (thumbs.mjs): launches one headless
// Chromium (or, with CDP_PORT=<port>, attaches to one already running with --remote-debugging-port), opens
// pages, evaluates code and takes screenshots. Needs only the `ws` package.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, rmSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import WebSocket from 'ws';

/** The flags that give headless Chromium the real GPU (WebGL through ANGLE on EGL, WebGPU, Vulkan) and JSPI. */
export const GPU_FLAGS = [
	'--headless=new',
	'--use-angle=gl-egl',
	'--ignore-gpu-blocklist',
	'--enable-unsafe-webgpu',
	'--enable-features=WebAssemblyJSPI,Vulkan'
];

function findChromium() {
	const env = process.env.CHROMIUM;
	if (env) return env;
	for (const p of ['/snap/bin/chromium', '/usr/bin/chromium', '/usr/bin/chromium-browser', '/usr/bin/google-chrome'])
		if (existsSync(p)) return p;
	throw new Error('No Chromium found: set CHROMIUM=/path/to/chrome');
}

/** The browser endpoint of a Chromium already listening on 127.0.0.1:<port>. */
async function attachTo(port) {
	const res = await fetch(`http://127.0.0.1:${port}/json/version`);
	if (!res.ok) throw new Error(`No Chromium on CDP port ${port}`);
	return (await res.json()).webSocketDebuggerUrl;
}

export async function launch({ flags = [], width = 1440, height = 900 } = {}) {
	const attach = process.env.CDP_PORT;
	const { proc, wsUrl } = attach ? { proc: null, wsUrl: await attachTo(attach) } : await spawnChromium(flags, width, height);
	return connect(wsUrl, proc, { width, height });
}

async function spawnChromium(flags, width, height) {
	// Snap's Chromium only writes under ~/snap, so the profile lives there.
	const profile = process.env.CHROMIUM_PROFILE ?? join(homedir(), 'snap/chromium/common/site-scripts-profile');
	mkdirSync(profile, { recursive: true });
	rmSync(join(profile, 'DevToolsActivePort'), { force: true });
	const proc = spawn(
		findChromium(),
		[
			...GPU_FLAGS,
			'--remote-debugging-port=0',
			`--user-data-dir=${profile}`,
			`--window-size=${width},${height}`,
			'--ozone-platform=headless',
			'--ozone-override-screen-size=2560,1440',
			'--noerrdialogs',
			'--no-first-run',
			'--no-default-browser-check',
			'--hide-scrollbars',
			'--mute-audio',
			'--autoplay-policy=no-user-gesture-required',
			...flags,
			'about:blank'
		],
		{ stdio: 'ignore' }
	);
	// Snap's wrapper swallows stderr, so the endpoint is read from DevToolsActivePort in the profile.
	const portFile = join(profile, 'DevToolsActivePort');
	const wsUrl = await (async () => {
		let exited = null;
		proc.on('exit', (c) => (exited = c));
		for (let i = 0; i < 300; i++) {
			if (exited !== null) throw new Error(`Chromium exited (${exited})`);
			if (existsSync(portFile)) {
				const [port, path] = readFileSync(portFile, 'utf8').trim().split('\n');
				if (port && path) return `ws://127.0.0.1:${port}${path}`;
			}
			await sleep(100);
		}
		throw new Error('Chromium did not start');
	})();
	return { proc, wsUrl };
}

/** A client on the browser endpoint; `proc` is the Chromium we launched (null when attached to someone else's). */
async function connect(wsUrl, proc, { width, height }) {
	const opened = new Set();
	const ws = new WebSocket(wsUrl, { perMessageDeflate: false, maxPayload: 512 * 1024 * 1024 });
	await new Promise((r, j) => (ws.once('open', r), ws.once('error', j)));
	let id = 0;
	const pending = new Map();
	const listeners = new Set();
	ws.on('message', (data) => {
		const msg = JSON.parse(data.toString());
		if (msg.id && pending.has(msg.id)) {
			const { resolve, reject } = pending.get(msg.id);
			pending.delete(msg.id);
			msg.error ? reject(new Error(msg.error.message)) : resolve(msg.result);
		} else for (const l of listeners) l(msg);
	});
	// If Chromium goes away, fail every pending call instead of hanging.
	ws.on('close', () => {
		for (const { reject } of pending.values()) reject(new Error('Chromium closed the connection'));
		pending.clear();
	});
	const send = (method, params = {}, sessionId) =>
		new Promise((resolve, reject) => {
			if (ws.readyState !== WebSocket.OPEN) return reject(new Error('Chromium is gone'));
			const n = ++id;
			pending.set(n, { resolve, reject });
			ws.send(JSON.stringify({ id: n, method, params, sessionId }));
		});

	async function newPage({ width: w = width, height: h = height, scale = 1, mobile = false } = {}) {
		const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
		opened.add(targetId);
		const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
		// A navigation (a dev server's hot reload, say) drops the calls in flight without an answer: fail them instead.
		const inFlight = new Set();
		const s = (m, p) => {
			const call = {};
			const promise = new Promise((resolve, reject) => {
				call.reject = reject;
				inFlight.add(call);
				send(m, p, sessionId).then(resolve, reject).finally(() => inFlight.delete(call));
			});
			promise.catch(() => {}); // a call nobody waits for (a page closing) may fail quietly
			return promise;
		};
		const logs = [];
		let navigating = false; // in goto(), where the navigation is ours
		let reloads = 0; // navigations that were not
		listeners.add((msg) => {
			if (msg.sessionId !== sessionId) return;
			if (msg.method === 'Runtime.executionContextsCleared' && !navigating) {
				reloads++;
				for (const call of inFlight) call.reject(new Error('the page reloaded'));
			}
			if (msg.method === 'Runtime.consoleAPICalled')
				logs.push(`[${msg.params.type}] ` + msg.params.args.map((a) => a.value ?? a.description ?? '').join(' '));
			if (msg.method === 'Runtime.exceptionThrown') logs.push('[exception] ' + msg.params.exceptionDetails.exception?.description);
		});
		await s('Page.enable');
		await s('Runtime.enable');
		const page = {
			logs,
			send: s,
			async viewport(vw, vh, sc = scale, mob = mobile) {
				await s('Emulation.setDeviceMetricsOverride', { width: vw, height: vh, deviceScaleFactor: sc, mobile: mob });
				if (mob) await s('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 });
			},
			async goto(url, settle = 1500) {
				navigating = true;
				const loaded = new Promise((r) => {
					const l = (msg) => {
						if (msg.sessionId === sessionId && msg.method === 'Page.loadEventFired') (listeners.delete(l), r());
					};
					listeners.add(l);
				});
				await s('Page.navigate', { url });
				await Promise.race([loaded, sleep(45000)]);
				await sleep(settle);
				navigating = false;
			},
			async eval(expr) {
				const r = await s('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true, userGesture: true });
				if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
				return r.result.value;
			},
			/** Waits until `expr` is truthy (polling), or throws after `timeout` ms. */
			async waitFor(expr, timeout = 60000, every = 500) {
				const end = Date.now() + timeout;
				const before = reloads;
				while (Date.now() < end) {
					if (reloads !== before) throw new Error('the page reloaded');
					try {
						if (await page.eval(expr)) return true;
					} catch {
						/* not yet */
					}
					await sleep(every);
				}
				throw new Error(`Timed out waiting for: ${expr}`);
			},
			async click(x, y) {
				for (const type of ['mousePressed', 'mouseReleased'])
					await s('Input.dispatchMouseEvent', { type, x, y, button: 'left', clickCount: 1 });
			},
			/** A PNG of the page (fullPage) or of a clip {x, y, width, height} in CSS pixels. */
			async screenshot({ clip, fullPage = false } = {}) {
				const params = { format: 'png', captureBeyondViewport: fullPage };
				if (clip) params.clip = { ...clip, scale: 1 };
				else if (fullPage) {
					const { cssContentSize: c } = await s('Page.getLayoutMetrics');
					params.clip = { x: 0, y: 0, width: c.width, height: Math.min(c.height, 16000), scale: 1 };
				}
				const { data } = await s('Page.captureScreenshot', params);
				return Buffer.from(data, 'base64');
			},
			// (Kept in `opened`: a busy page can survive a close, so close() at the end asks again.)
			close: () => send('Target.closeTarget', { targetId }).catch(() => {})
		};
		await page.viewport(w, h, scale, mobile);
		return page;
	}

	/** Closes our pages; and the browser, if we launched it (a shared one is left running). */
	async function close() {
		if (!proc) {
			for (const targetId of opened) await send('Target.closeTarget', { targetId }).catch(() => {});
			ws.close();
			return;
		}
		try {
			await send('Browser.close');
		} catch {
			/* already gone */
		}
		ws.close();
		await Promise.race([new Promise((r) => proc.once('exit', r)), sleep(5000)]);
		if (proc.exitCode === null) proc.kill('SIGKILL');
	}
	process.once('SIGINT', async () => {
		if (proc) proc.kill('SIGKILL');
		else for (const targetId of opened) await send('Target.closeTarget', { targetId }).catch(() => {});
		process.exit(130);
	});
	return { send, newPage, close };
}

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
