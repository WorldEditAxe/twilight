// The C library's system calls (WASI preview 1, what wasi-libc imports) over an in-memory file system.
//
// vkQuake is a wasi-libc program: fopen, readdir, stat, clock_gettime... end in these imports. The files are a tree of
// byte arrays in the page: /quake/id1/pak0.pak (the game data, downloaded), and whatever the engine writes (config.cfg,
// saves, screenshots), which is kept in IndexedDB and put back at the next start. stdout and stderr are lines of the
// console. There is one preopened directory, "/" (fd 3), so absolute paths work as on a desktop.

/** A file of the tree: its bytes grow in place (capacity doubles), `size` is its length. */
interface FileNode { kind: 'file'; data: Uint8Array; size: number; mtime: bigint; persist: boolean }
interface DirNode { kind: 'dir'; mtime: bigint }
type Node = FileNode | DirNode;

interface Handle {
	path: string;
	node: Node;
	pos: number;
	append: boolean;
	writable: boolean;
	dirty: boolean;
	/** fd_readdir: the listing as it was when the directory was opened. */
	entries?: string[];
}

const ERRNO = { SUCCESS: 0, BADF: 8, EXIST: 20, INVAL: 28, IO: 29, ISDIR: 31, NOENT: 44, NOSYS: 52, NOTDIR: 54, NOTEMPTY: 55 } as const;
const FILETYPE = { CHARACTER_DEVICE: 2, DIRECTORY: 3, REGULAR_FILE: 4 } as const;
const now = (): bigint => BigInt(Date.now()) * 1_000_000n;

/** The process ended (proc_exit): its status. */
export class WasiExit extends Error {
	constructor(readonly code: number) {
		super(`exit(${code})`);
		this.name = 'WasiExit';
	}
}

// -- persistence --------------------------------------------------------------------------------------------------------

/** The IndexedDB database of the saved files, unless WasiOptions.db names another (each port keeps its own). */
const DB = 'vkquake-web';
const STORE = 'files';

function openDb(name: string): Promise<IDBDatabase | null> {
	return new Promise((resolve) => {
		try {
			const req = indexedDB.open(name, 1);
			req.onupgradeneeded = () => req.result.createObjectStore(STORE);
			req.onsuccess = () => resolve(req.result);
			req.onerror = () => resolve(null);
		} catch {
			resolve(null);
		}
	});
}

/** The files the engine wrote in earlier visits (path -> bytes). Nothing when IndexedDB is unavailable. */
async function loadSaved(name: string): Promise<Map<string, Uint8Array>> {
	const db = await openDb(name);
	const out = new Map<string, Uint8Array>();
	if (!db) return out;
	await new Promise<void>((resolve) => {
		const tx = db.transaction(STORE, 'readonly');
		const req = tx.objectStore(STORE).openCursor();
		req.onsuccess = () => {
			const c = req.result;
			if (!c) return resolve();
			if (c.value instanceof Uint8Array) out.set(String(c.key), c.value);
			c.continue();
		};
		req.onerror = () => resolve();
	});
	db.close();
	return out;
}

/** Writes and deletions, in order, one transaction at a time. */
class Saver {
	private db: Promise<IDBDatabase | null> | null = null;
	private chain: Promise<void> = Promise.resolve();
	constructor(private readonly name: string) {}
	put(path: string, bytes: Uint8Array | null): void {
		this.db ??= openDb(this.name);
		const db = this.db;
		this.chain = this.chain.then(async () => {
			const d = await db;
			if (!d) return;
			await new Promise<void>((resolve) => {
				const tx = d.transaction(STORE, 'readwrite');
				if (bytes) tx.objectStore(STORE).put(bytes, path);
				else tx.objectStore(STORE).delete(path);
				tx.oncomplete = tx.onerror = tx.onabort = () => resolve();
			});
		});
	}
	async close(): Promise<void> {
		await this.chain;
		(await this.db)?.close();
	}
}

// -- the file system and the calls ----------------------------------------------------------------------------------------

export interface WasiOptions {
	args: string[];
	memory: () => WebAssembly.Memory;
	/** A line the program wrote to stdout (1) or stderr (2). */
	print: (stream: 1 | 2, line: string) => void;
	/** Paths under these prefixes that the program writes are kept in IndexedDB. */
	persist: string[];
	/** The IndexedDB database the persisted files are kept in (default 'vkquake-web'). */
	db?: string;
	/** Environment variables (environ_get), e.g. HOME. */
	env?: Record<string, string>;
}

export class Wasi {
	private nodes = new Map<string, Node>();
	private fds = new Map<number, Handle>();
	private nextFd = 4;
	private saver: Saver;
	private lines: Record<1 | 2, string> = { 1: '', 2: '' };
	private dec = new TextDecoder();
	private enc = new TextEncoder();
	readonly imports: Record<string, (...args: any[]) => any>;

	constructor(private readonly opts: WasiOptions) {
		this.saver = new Saver(opts.db ?? DB);
		this.nodes.set('/', { kind: 'dir', mtime: now() });
		this.imports = this.makeImports();
	}

	/** Adds a read-only file (game data): its bytes are used as they are, never copied. */
	addFile(path: string, data: Uint8Array, persist = false): void {
		this.mkdirs(parent(path));
		this.nodes.set(path, { kind: 'file', data, size: data.length, mtime: now(), persist });
	}

	mkdirs(path: string): void {
		const parts = path.split('/').filter(Boolean);
		let at = '';
		for (const p of parts) {
			at += '/' + p;
			if (!this.nodes.has(at)) this.nodes.set(at, { kind: 'dir', mtime: now() });
		}
	}

	/** Puts back what the engine wrote in earlier visits. */
	async restore(): Promise<number> {
		const saved = await loadSaved(this.opts.db ?? DB);
		for (const [path, bytes] of saved) if (this.persisted(path)) this.addFile(path, bytes, true);
		return saved.size;
	}

	/** Lets pending IndexedDB writes finish. */
	async close(): Promise<void> {
		this.flushLines();
		await this.saver.close();
	}

	flushLines(): void {
		for (const s of [1, 2] as const) if (this.lines[s]) { this.opts.print(s, this.lines[s]); this.lines[s] = ''; }
	}

	private persisted(path: string): boolean {
		return this.opts.persist.some((p) => path.startsWith(p));
	}

	// -- helpers ----------------------------------------------------------------------------------------------------------
	private view(): DataView {
		return new DataView(this.opts.memory().buffer);
	}
	private bytes(p: number, n: number): Uint8Array {
		return new Uint8Array(this.opts.memory().buffer, p, n);
	}
	private str(p: number, n: number): string {
		return this.dec.decode(this.bytes(p, n).slice());
	}
	private resolve(dirfd: number, rel: string): string | null {
		const dir = dirfd === 3 ? '/' : this.fds.get(dirfd)?.path;
		if (dir === undefined) return null;
		return normalize(rel.startsWith('/') ? rel : `${dir}/${rel}`);
	}
	private save(path: string, node: FileNode): void {
		if (!node.persist) return;
		this.saver.put(path, node.data.slice(0, node.size));
	}
	private writeStat(p: number, node: Node, ino: number): void {
		const dv = this.view();
		dv.setBigUint64(p, 1n, true);
		dv.setBigUint64(p + 8, BigInt(ino), true);
		dv.setUint8(p + 16, node.kind === 'dir' ? FILETYPE.DIRECTORY : FILETYPE.REGULAR_FILE);
		dv.setBigUint64(p + 24, 1n, true);
		dv.setBigUint64(p + 32, BigInt(node.kind === 'file' ? node.size : 0), true);
		dv.setBigUint64(p + 40, node.mtime, true);
		dv.setBigUint64(p + 48, node.mtime, true);
		dv.setBigUint64(p + 56, node.mtime, true);
	}
	private inode(path: string): number {
		let h = 2166136261;
		for (let i = 0; i < path.length; i++) h = Math.imul(h ^ path.charCodeAt(i), 16777619);
		return h >>> 0;
	}
	private write(h: Handle, src: Uint8Array): void {
		const node = h.node as FileNode;
		if (h.append) h.pos = node.size;
		const end = h.pos + src.length;
		if (end > node.data.length) {
			const grown = new Uint8Array(Math.max(end, node.data.length * 2, 4096));
			grown.set(node.data.subarray(0, node.size));
			node.data = grown;
		}
		node.data.set(src, h.pos);
		h.pos = end;
		if (end > node.size) node.size = end;
		node.mtime = now();
		h.dirty = true;
	}
	private children(path: string): string[] {
		const prefix = path === '/' ? '/' : path + '/';
		const out: string[] = [];
		for (const p of this.nodes.keys()) {
			if (p !== path && p.startsWith(prefix) && !p.slice(prefix.length).includes('/')) out.push(p.slice(prefix.length));
		}
		return out.sort();
	}

	// -- the imports ------------------------------------------------------------------------------------------------------
	private makeImports(): Record<string, (...args: any[]) => any> {
		const w = this;
		const args = this.opts.args.map((a) => this.enc.encode(a + '\0'));
		const env = Object.entries(this.opts.env ?? {}).map(([k, v]) => this.enc.encode(`${k}=${v}\0`));
		return {
			args_sizes_get(argc: number, size: number) {
				const dv = w.view();
				dv.setUint32(argc, args.length, true);
				dv.setUint32(size, args.reduce((n, a) => n + a.length, 0), true);
				return ERRNO.SUCCESS;
			},
			args_get(argv: number, buf: number) {
				let at = buf;
				args.forEach((a, i) => {
					w.view().setUint32(argv + 4 * i, at, true);
					w.bytes(at, a.length).set(a);
					at += a.length;
				});
				return ERRNO.SUCCESS;
			},
			environ_sizes_get(count: number, size: number) {
				w.view().setUint32(count, env.length, true);
				w.view().setUint32(size, env.reduce((n, e) => n + e.length, 0), true);
				return ERRNO.SUCCESS;
			},
			environ_get(environ: number, buf: number) {
				let at = buf;
				env.forEach((e, i) => {
					w.view().setUint32(environ + 4 * i, at, true);
					w.bytes(at, e.length).set(e);
					at += e.length;
				});
				return ERRNO.SUCCESS;
			},
			clock_time_get(id: number, _precision: bigint, out: number) {
				// 0 realtime, 1 monotonic, 2 and 3 CPU time (taken as monotonic)
				const ns = id === 0 ? BigInt(Date.now()) * 1_000_000n : BigInt(Math.round(performance.now() * 1e6));
				w.view().setBigUint64(out, ns, true);
				return ERRNO.SUCCESS;
			},
			clock_res_get(_id: number, out: number) {
				w.view().setBigUint64(out, 1000n, true);
				return ERRNO.SUCCESS;
			},
			random_get(p: number, n: number) {
				crypto.getRandomValues(w.bytes(p, n) as Uint8Array<ArrayBuffer>);
				return ERRNO.SUCCESS;
			},
			sched_yield() {
				return ERRNO.SUCCESS;
			},
			proc_exit(code: number) {
				w.flushLines();
				throw new WasiExit(code);
			},
			fd_write(fd: number, iovs: number, count: number, written: number) {
				let total = 0;
				const h = w.fds.get(fd);
				for (let i = 0; i < count; i++) {
					const p = w.view().getUint32(iovs + 8 * i, true);
					const n = w.view().getUint32(iovs + 8 * i + 4, true);
					if (fd === 1 || fd === 2) {
						const text = w.lines[fd] + w.dec.decode(w.bytes(p, n).slice(), { stream: true });
						const parts = text.split('\n');
						w.lines[fd] = parts.pop() ?? '';
						for (const line of parts) w.opts.print(fd, line);
					} else if (h && h.node.kind === 'file' && h.writable) {
						w.write(h, w.bytes(p, n));
					} else return ERRNO.BADF;
					total += n;
				}
				w.view().setUint32(written, total, true);
				return ERRNO.SUCCESS;
			},
			fd_read(fd: number, iovs: number, count: number, read: number) {
				const h = w.fds.get(fd);
				if (fd === 0) { w.view().setUint32(read, 0, true); return ERRNO.SUCCESS; }
				if (!h || h.node.kind !== 'file') return ERRNO.BADF;
				const node = h.node;
				let total = 0;
				for (let i = 0; i < count; i++) {
					const p = w.view().getUint32(iovs + 8 * i, true);
					const n = w.view().getUint32(iovs + 8 * i + 4, true);
					const take = Math.max(0, Math.min(n, node.size - h.pos));
					if (take) w.bytes(p, take).set(node.data.subarray(h.pos, h.pos + take));
					h.pos += take;
					total += take;
					if (take < n) break;
				}
				w.view().setUint32(read, total, true);
				return ERRNO.SUCCESS;
			},
			fd_pread(fd: number, iovs: number, count: number, offset: bigint, read: number) {
				const h = w.fds.get(fd);
				if (!h || h.node.kind !== 'file') return ERRNO.BADF;
				const pos = h.pos;
				h.pos = Number(offset);
				const r = w.imports.fd_read(fd, iovs, count, read);
				h.pos = pos;
				return r;
			},
			fd_seek(fd: number, offset: bigint, whence: number, out: number) {
				const h = w.fds.get(fd);
				if (!h) return ERRNO.BADF;
				if (h.node.kind !== 'file') return ERRNO.ISDIR;
				const base = whence === 0 ? 0 : whence === 1 ? h.pos : h.node.size;
				const pos = base + Number(offset);
				if (pos < 0) return ERRNO.INVAL;
				h.pos = pos;
				w.view().setBigUint64(out, BigInt(pos), true);
				return ERRNO.SUCCESS;
			},
			fd_tell(fd: number, out: number) {
				const h = w.fds.get(fd);
				if (!h) return ERRNO.BADF;
				w.view().setBigUint64(out, BigInt(h.pos), true);
				return ERRNO.SUCCESS;
			},
			fd_close(fd: number) {
				const h = w.fds.get(fd);
				if (!h) return fd <= 3 ? ERRNO.SUCCESS : ERRNO.BADF;
				w.fds.delete(fd);
				if (h.dirty && h.node.kind === 'file') w.save(h.path, h.node);
				return ERRNO.SUCCESS;
			},
			fd_sync() {
				return ERRNO.SUCCESS;
			},
			fd_datasync() {
				return ERRNO.SUCCESS;
			},
			fd_fdstat_get(fd: number, p: number) {
				const dv = w.view();
				const h = w.fds.get(fd);
				let type: number;
				if (fd <= 2) type = FILETYPE.CHARACTER_DEVICE;
				else if (fd === 3) type = FILETYPE.DIRECTORY;
				else if (h) type = h.node.kind === 'dir' ? FILETYPE.DIRECTORY : FILETYPE.REGULAR_FILE;
				else return ERRNO.BADF;
				dv.setUint8(p, type);
				dv.setUint16(p + 2, h?.append ? 1 : 0, true);
				dv.setBigUint64(p + 8, 0xffffffffffffffffn, true);
				dv.setBigUint64(p + 16, 0xffffffffffffffffn, true);
				return ERRNO.SUCCESS;
			},
			fd_fdstat_set_flags() {
				return ERRNO.SUCCESS;
			},
			fd_filestat_get(fd: number, p: number) {
				const h = w.fds.get(fd);
				if (fd === 3) { w.writeStat(p, w.nodes.get('/')!, 1); return ERRNO.SUCCESS; }
				if (!h) {
					if (fd <= 2) { w.bytes(p, 64).fill(0); w.view().setUint8(p + 16, FILETYPE.CHARACTER_DEVICE); return ERRNO.SUCCESS; }
					return ERRNO.BADF;
				}
				w.writeStat(p, h.node, w.inode(h.path));
				return ERRNO.SUCCESS;
			},
			fd_filestat_set_size(fd: number, size: bigint) {
				const h = w.fds.get(fd);
				if (!h || h.node.kind !== 'file') return ERRNO.BADF;
				const n = Number(size);
				if (n > h.node.data.length) {
					const grown = new Uint8Array(n);
					grown.set(h.node.data.subarray(0, h.node.size));
					h.node.data = grown;
				}
				h.node.size = n;
				h.dirty = true;
				return ERRNO.SUCCESS;
			},
			fd_filestat_set_times() {
				return ERRNO.SUCCESS;
			},
			fd_prestat_get(fd: number, p: number) {
				if (fd !== 3) return ERRNO.BADF;
				w.view().setUint8(p, 0);
				w.view().setUint32(p + 4, 1, true);
				return ERRNO.SUCCESS;
			},
			fd_prestat_dir_name(fd: number, p: number, n: number) {
				if (fd !== 3) return ERRNO.BADF;
				if (n >= 1) w.bytes(p, 1)[0] = 0x2f; // "/"
				return ERRNO.SUCCESS;
			},
			fd_readdir(fd: number, buf: number, len: number, cookie: bigint, used: number) {
				const h = w.fds.get(fd);
				if (!h || h.node.kind !== 'dir') return ERRNO.BADF;
				h.entries ??= ['.', '..', ...w.children(h.path)];
				let at = 0;
				for (let i = Number(cookie); i < h.entries.length; i++) {
					const name = w.enc.encode(h.entries[i]);
					const child = h.entries[i] === '.' || h.entries[i] === '..' ? null : w.nodes.get(normalize(`${h.path}/${h.entries[i]}`));
					const header = new Uint8Array(24);
					const dv = new DataView(header.buffer);
					dv.setBigUint64(0, BigInt(i + 1), true);
					dv.setBigUint64(8, BigInt(w.inode(h.entries[i])), true);
					dv.setUint32(16, name.length, true);
					dv.setUint8(20, !child || child.kind === 'dir' ? FILETYPE.DIRECTORY : FILETYPE.REGULAR_FILE);
					const entry = new Uint8Array(24 + name.length);
					entry.set(header);
					entry.set(name, 24);
					const room = len - at;
					w.bytes(buf + at, Math.min(room, entry.length)).set(entry.subarray(0, room));
					at += Math.min(room, entry.length);
					if (at >= len) break;
				}
				w.view().setUint32(used, at, true);
				return ERRNO.SUCCESS;
			},
			path_open(dirfd: number, _dirflags: number, p: number, n: number, oflags: number, rights: bigint, _inherit: bigint, fdflags: number, out: number) {
				const path = w.resolve(dirfd, w.str(p, n));
				if (!path) return ERRNO.BADF;
				let node = w.nodes.get(path);
				const creat = oflags & 1, directory = oflags & 2, excl = oflags & 4, trunc = oflags & 8;
				// fd_write (1 << 6) or fd_allocate / truncate rights: opened for writing
				const writable = (rights & ((1n << 6n) | (1n << 9n) | (1n << 22n))) !== 0n || !!creat || !!trunc;
				if (node && creat && excl) return ERRNO.EXIST;
				if (!node) {
					if (!creat) return ERRNO.NOENT;
					const dir = w.nodes.get(parent(path));
					if (!dir) return ERRNO.NOENT;
					if (dir.kind !== 'dir') return ERRNO.NOTDIR;
					node = { kind: 'file', data: new Uint8Array(0), size: 0, mtime: now(), persist: w.persisted(path) };
					w.nodes.set(path, node);
				}
				if (directory && node.kind !== 'dir') return ERRNO.NOTDIR;
				if (node.kind === 'file') {
					if (writable && !node.persist && w.persisted(path)) node.persist = true;
					if (trunc) { node.size = 0; node.mtime = now(); }
				}
				const fd = w.nextFd++;
				w.fds.set(fd, { path, node, pos: 0, append: !!(fdflags & 1), writable, dirty: !!trunc || (!!creat && node.kind === 'file' && node.size === 0) });
				w.view().setUint32(out, fd, true);
				return ERRNO.SUCCESS;
			},
			path_filestat_get(dirfd: number, _flags: number, p: number, n: number, out: number) {
				const path = w.resolve(dirfd, w.str(p, n));
				const node = path ? w.nodes.get(path) : undefined;
				if (!path || !node) return ERRNO.NOENT;
				w.writeStat(out, node, w.inode(path));
				return ERRNO.SUCCESS;
			},
			path_filestat_set_times() {
				return ERRNO.SUCCESS;
			},
			path_create_directory(dirfd: number, p: number, n: number) {
				const path = w.resolve(dirfd, w.str(p, n));
				if (!path) return ERRNO.BADF;
				if (w.nodes.has(path)) return ERRNO.EXIST;
				if (w.nodes.get(parent(path))?.kind !== 'dir') return ERRNO.NOENT;
				w.nodes.set(path, { kind: 'dir', mtime: now() });
				return ERRNO.SUCCESS;
			},
			path_remove_directory(dirfd: number, p: number, n: number) {
				const path = w.resolve(dirfd, w.str(p, n));
				const node = path ? w.nodes.get(path) : undefined;
				if (!path || !node) return ERRNO.NOENT;
				if (node.kind !== 'dir') return ERRNO.NOTDIR;
				if (w.children(path).length) return ERRNO.NOTEMPTY;
				w.nodes.delete(path);
				return ERRNO.SUCCESS;
			},
			path_unlink_file(dirfd: number, p: number, n: number) {
				const path = w.resolve(dirfd, w.str(p, n));
				const node = path ? w.nodes.get(path) : undefined;
				if (!path || !node) return ERRNO.NOENT;
				if (node.kind === 'dir') return ERRNO.ISDIR;
				w.nodes.delete(path);
				if (node.persist) w.saver.put(path, null);
				return ERRNO.SUCCESS;
			},
			path_rename(fd: number, p: number, n: number, fd2: number, p2: number, n2: number) {
				const from = w.resolve(fd, w.str(p, n));
				const to = w.resolve(fd2, w.str(p2, n2));
				const node = from ? w.nodes.get(from) : undefined;
				if (!from || !to || !node) return ERRNO.NOENT;
				if (node.kind === 'dir') return ERRNO.NOSYS;
				w.nodes.delete(from);
				w.nodes.set(to, node);
				if (node.persist) w.saver.put(from, null);
				node.persist = w.persisted(to);
				w.save(to, node);
				return ERRNO.SUCCESS;
			},
			path_readlink() {
				return ERRNO.NOENT;
			},
			path_symlink() {
				return ERRNO.NOSYS;
			},
			path_link() {
				return ERRNO.NOSYS;
			},
			poll_oneoff() {
				return ERRNO.NOSYS;
			},
			fd_advise() {
				return ERRNO.SUCCESS;
			},
			fd_allocate() {
				return ERRNO.SUCCESS;
			},
			fd_renumber() {
				return ERRNO.NOSYS;
			},
			sock_accept() {
				return ERRNO.NOSYS;
			},
			sock_recv() {
				return ERRNO.NOSYS;
			},
			sock_send() {
				return ERRNO.NOSYS;
			},
			sock_shutdown() {
				return ERRNO.NOSYS;
			}
		};
	}
}

function parent(path: string): string {
	const i = path.lastIndexOf('/');
	return i <= 0 ? '/' : path.slice(0, i);
}

function normalize(path: string): string {
	const out: string[] = [];
	for (const part of path.split('/')) {
		if (!part || part === '.') continue;
		if (part === '..') out.pop();
		else out.push(part);
	}
	return '/' + out.join('/');
}
