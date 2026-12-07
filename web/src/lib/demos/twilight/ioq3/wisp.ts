// UDP for ioquake3 through a WISP proxy: the page side of ports/ioq3/web/net_web.c (the imports of module "wisp").
//
// A page has no UDP sockets. WISP (https://github.com/MercuryWorkshop/wisp-protocol) multiplexes TCP and UDP streams
// over one WebSocket to a proxy that opens the real sockets: here one UDP stream (type 0x02) per remote address, each
// DATA packet one datagram, both ways. The proxy is the one the router at wisp.q13x.com picks for this visitor
// (GET /closest: `proxy`, then `alternatives` in order if it cannot be reached). Without a proxy (the router
// unreachable, every server down) the imports still work: sends are dropped and nothing arrives, so local games and
// bots run as before.
//
// Names (the master servers, a server typed in the console) are resolved by a DNS query (an A record) sent to
// 1.1.1.1:53 the same way, while the program waits (a suspending import, JSPI).

/** JavaScript Promise Integration (not yet in TypeScript's lib.dom). */
const JSPI = WebAssembly as unknown as { Suspending: new (f: (...args: any[]) => any) => (...args: any[]) => any };

const ROUTER = 'https://wisp.q13x.com';
const DNS_SERVER = '1.1.1.1';
/** A stream nothing went through for this long is closed (the server-list pings open hundreds). */
const IDLE_MS = 120_000;
const MAX_QUEUED = 4096;

const enum Packet {
	Connect = 1,
	Data = 2,
	Continue = 3,
	Close = 4,
	Info = 5
}

export interface WispServer {
	name: string;
	url: string;
	region: string;
	up?: boolean;
}

export type WispState =
	| { kind: 'connecting' }
	| { kind: 'connected'; server: WispServer }
	| { kind: 'off'; reason: string };

interface Stream {
	id: number;
	ip: number;
	port: number;
	used: number;
	/** Datagrams of a DNS query in flight go to its resolver instead of the program. */
	onData?: (data: Uint8Array) => void;
}

const ipString = (ip: number) => `${ip >>> 24}.${(ip >>> 16) & 255}.${(ip >>> 8) & 255}.${ip & 255}`;

export class WispNet {
	state: WispState = { kind: 'connecting' };
	onState?: (state: WispState) => void;

	private ws: WebSocket | null = null;
	private ready: Promise<boolean>;
	private nextId = 1;
	private streams = new Map<string, Stream>();
	private byId = new Map<number, Stream>();
	private queue: { ip: number; port: number; data: Uint8Array }[] = [];
	private sweep: ReturnType<typeof setInterval>;
	private closed = false;

	constructor() {
		this.ready = this.connect();
		this.sweep = setInterval(() => this.closeIdle(), 10_000);
	}

	private setState(state: WispState) {
		this.state = state;
		this.onState?.(state);
	}

	/** Picks a server with the router and opens the WebSocket: the router's choice first, then its alternatives. */
	private async connect(): Promise<boolean> {
		let servers: WispServer[];
		try {
			const res = await fetch(`${ROUTER}/closest`, { headers: { Accept: 'application/json' }, cache: 'no-store' });
			if (!res.ok) throw new Error(`HTTP ${res.status}`);
			const answer = await res.json();
			if (!answer?.proxy || typeof answer.proxy.url !== 'string') throw new Error('no server in the answer');
			servers = [answer.proxy, ...((answer.alternatives ?? []) as WispServer[]).filter((s) => s.up !== false && typeof s.url === 'string')];
		} catch (e) {
			this.setState({ kind: 'off', reason: `the WISP router is unreachable (${e instanceof Error ? e.message : e})` });
			return false;
		}
		for (const server of servers) {
			if (this.closed) return false;
			const ws = await this.open(server.url);
			if (ws) {
				this.ws = ws;
				ws.onmessage = (e) => this.receive(new Uint8Array(e.data as ArrayBuffer));
				ws.onclose = () => {
					if (this.ws !== ws) return;
					this.ws = null;
					this.streams.clear();
					this.byId.clear();
					if (!this.closed) this.setState({ kind: 'off', reason: `the connection to the WISP server (${server.region}) closed` });
				};
				console.log(`[ioq3] WISP: ${server.url} (${server.region})`);
				this.setState({ kind: 'connected', server });
				return true;
			}
		}
		this.setState({ kind: 'off', reason: 'no WISP server could be reached' });
		return false;
	}

	private open(url: string): Promise<WebSocket | null> {
		return new Promise((resolve) => {
			let ws: WebSocket;
			try {
				ws = new WebSocket(url);
			} catch {
				return resolve(null);
			}
			ws.binaryType = 'arraybuffer';
			const timer = setTimeout(() => {
				ws.close();
				resolve(null);
			}, 8000);
			ws.onopen = () => {
				clearTimeout(timer);
				resolve(ws);
			};
			ws.onerror = ws.onclose = () => {
				clearTimeout(timer);
				resolve(null);
			};
		});
	}

	private packet(type: Packet, id: number, payload: Uint8Array): Uint8Array<ArrayBuffer> {
		const out = new Uint8Array(5 + payload.byteLength);
		out[0] = type;
		new DataView(out.buffer).setUint32(1, id, true);
		out.set(payload, 5);
		return out;
	}

	private receive(b: Uint8Array) {
		if (b.byteLength < 5) return;
		const id = new DataView(b.buffer, b.byteOffset).getUint32(1, true);
		switch (b[0]) {
			case Packet.Data: {
				const s = this.byId.get(id);
				if (!s) return;
				s.used = performance.now();
				const data = b.slice(5);
				if (s.onData) s.onData(data);
				else if (this.queue.length < MAX_QUEUED) this.queue.push({ ip: s.ip, port: s.port, data });
				return;
			}
			case Packet.Close: {
				const s = this.byId.get(id);
				if (s) {
					this.byId.delete(id);
					this.streams.delete(`${s.ip}:${s.port}`);
				}
				return;
			}
			case Packet.Info:
				// A WISP v2 server introduces itself: answer as a v2 client with no extensions (version 2.0).
				this.ws?.send(this.packet(Packet.Info, 0, new Uint8Array([2, 0])));
				return;
			case Packet.Continue: // flow control is for TCP streams
			default:
				return;
		}
	}

	/** The UDP stream to ip:port, opened on first use. */
	private stream(ip: number, port: number): Stream | null {
		if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return null;
		const key = `${ip}:${port}`;
		let s = this.streams.get(key);
		if (!s) {
			s = { id: this.nextId++, ip, port, used: performance.now() };
			const host = new TextEncoder().encode(ipString(ip));
			const connect = new Uint8Array(3 + host.byteLength);
			connect[0] = 0x02; // UDP
			new DataView(connect.buffer).setUint16(1, port, true);
			connect.set(host, 3);
			this.ws.send(this.packet(Packet.Connect, s.id, connect));
			this.streams.set(key, s);
			this.byId.set(s.id, s);
		}
		return s;
	}

	private sendTo(ip: number, port: number, data: Uint8Array): Stream | null {
		const s = this.stream(ip, port);
		if (!s) return null;
		s.used = performance.now();
		this.ws!.send(this.packet(Packet.Data, s.id, data));
		return s;
	}

	private closeIdle() {
		const now = performance.now();
		for (const [key, s] of this.streams) {
			if (s.onData || now - s.used < IDLE_MS) continue;
			this.ws?.send(this.packet(Packet.Close, s.id, new Uint8Array([0x02]))); // voluntary
			this.streams.delete(key);
			this.byId.delete(s.id);
		}
	}

	/** An A record of `host`, from 1.1.1.1 through the proxy: the address as a number, or null. */
	async resolve(host: string): Promise<number | null> {
		if (!(await this.ready)) return null;
		const ask = (): Promise<number | null> =>
			new Promise((resolve) => {
				const txid = (Math.random() * 65536) | 0;
				const labels = host.replace(/\.$/, '').split('.');
				const q: number[] = [txid >> 8, txid & 255, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0];
				for (const l of labels) {
					const b = new TextEncoder().encode(l);
					if (!b.length || b.length > 63) return resolve(null);
					q.push(b.length, ...b);
				}
				q.push(0, 0, 1, 0, 1); // type A, class IN
				// A stream of its own (a source port of its own on the proxy), so the answer is not taken for a game packet.
				const dnsIp = DNS_SERVER.split('.').reduce((a, o) => a * 256 + Number(o), 0);
				const s: Stream = { id: this.nextId++, ip: dnsIp, port: 53, used: performance.now() };
				const timer = setTimeout(() => done(null), 4000);
				const done = (v: number | null) => {
					clearTimeout(timer);
					this.byId.delete(s.id);
					this.ws?.send(this.packet(Packet.Close, s.id, new Uint8Array([0x02])));
					resolve(v);
				};
				s.onData = (d) => {
					if (d.length < 12 || ((d[0] << 8) | d[1]) !== txid) return;
					done(parseA(d));
				};
				if (!this.ws) return done(null);
				this.byId.set(s.id, s);
				const dnsHost = new TextEncoder().encode(DNS_SERVER);
				const connect = new Uint8Array(3 + dnsHost.byteLength);
				connect[0] = 0x02;
				new DataView(connect.buffer).setUint16(1, 53, true);
				connect.set(dnsHost, 3);
				this.ws.send(this.packet(Packet.Connect, s.id, connect));
				this.ws.send(this.packet(Packet.Data, s.id, new Uint8Array(q)));
			});
		return (await ask()) ?? (await ask());
	}

	/** The imports of module "wisp" (net_web.c), on the program's memory. */
	imports(memory: WebAssembly.Memory): WebAssembly.ModuleImports {
		const bytes = () => new Uint8Array(memory.buffer);
		const readIp = (p: number) => {
			const m = bytes();
			return ((m[p] << 24) | (m[p + 1] << 16) | (m[p + 2] << 8) | m[p + 3]) >>> 0;
		};
		const writeIp = (p: number, ip: number) => bytes().set([ip >>> 24, (ip >>> 16) & 255, (ip >>> 8) & 255, ip & 255], p);
		return {
			resolve: new JSPI.Suspending(async (hostPtr: number, ipPtr: number) => {
				const m = bytes();
				const end = m.indexOf(0, hostPtr);
				const host = new TextDecoder().decode(m.slice(hostPtr, end));
				const ip = await this.resolve(host);
				if (ip === null) return 0;
				writeIp(ipPtr, ip);
				return 1;
			}),
			send: (ipPtr: number, port: number, data: number, len: number) => {
				this.sendTo(readIp(ipPtr), port & 0xffff, bytes().slice(data, data + len));
			},
			recv: (ipPtr: number, portPtr: number, buf: number, max: number) => {
				const p = this.queue.shift();
				if (!p) return 0;
				const n = Math.min(max, p.data.byteLength);
				bytes().set(p.data.subarray(0, n), buf);
				writeIp(ipPtr, p.ip);
				new DataView(memory.buffer).setInt32(portPtr, p.port, true);
				return n;
			}
		};
	}

	close() {
		this.closed = true;
		clearInterval(this.sweep);
		this.ws?.close();
		this.ws = null;
	}
}

/** The first A record of a DNS answer, as a number. */
function parseA(d: Uint8Array): number | null {
	if ((d[3] & 15) !== 0) return null; // rcode
	const qd = (d[4] << 8) | d[5];
	const an = (d[6] << 8) | d[7];
	let i = 12;
	const skipName = () => {
		while (i < d.length) {
			const n = d[i];
			if (n === 0) return void i++;
			if ((n & 0xc0) === 0xc0) return void (i += 2);
			i += n + 1;
		}
	};
	for (let k = 0; k < qd; k++) {
		skipName();
		i += 4;
	}
	for (let k = 0; k < an && i < d.length; k++) {
		skipName();
		const type = (d[i] << 8) | d[i + 1];
		const len = (d[i + 8] << 8) | d[i + 9];
		i += 10;
		if (type === 1 && len === 4) return ((d[i] << 24) | (d[i + 1] << 16) | (d[i + 2] << 8) | d[i + 3]) >>> 0;
		i += len;
	}
	return null;
}
