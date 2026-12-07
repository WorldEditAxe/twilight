// The C library's system calls (WASI preview 1, what wasi-libc imports) over an in-memory file system.
//
// RBDOOM-3-BFG is a wasi-libc program: fopen, readdir, stat, clock_gettime... end in these imports. The files are a tree
// in the page: the game data under /doom3/base (thousands of files, most of them only listed: a file's bytes are fetched
// when it is first opened, see `addLazyFile`), and whatever the engine writes (its config, saves, the images and models
// it converts on first use), kept in IndexedDB and put back at the next start. stdout and stderr are lines of the
// console. There is one preopened directory, "/" (fd 3), so absolute paths work as on a desktop.
//
// After the vkQuake port's wasi.ts, with three additions for a game that has a large tree of data: lazy files (the
// first read of a file whose bytes are not here yet returns a promise, and the page imports fd_read through JSPI so
// the program waits for them), names matched without regard to case when there is no exact match (Doom 3's data and its
// declarations disagree on case here and there, which Windows never noticed), and an index of each directory's
// entries (the engine lists folders often).

/** Fetches the bytes of a lazy file. */
export type FileSource = () => Promise<Uint8Array>;

/** A file of the tree: its bytes grow in place (capacity doubles), `size` is its length. A lazy file has no bytes until
 *  it is opened (`source`), and gives them back when its last handle closes, unless it was written. */
interface FileNode { kind: 'file'; data: Uint8Array | null; size: number; mtime: bigint; persist: boolean; source?: FileSource; opens?: number }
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

const DB = 'rbdoom3-web';
const STORE = 'files';

function openDb(): Promise<IDBDatabase | null> {
	return new Promise((resolve) => {
		try {
			const req = indexedDB.open(DB, 1);
			req.onupgradeneeded = () => req.result.createObjectStore(STORE);
			req.onsuccess = () => resolve(req.result);
			req.onerror = () => resolve(null);
		} catch {
			resolve(null);
		}
	});
}

/** The files the engine wrote in earlier visits (path -> bytes). Nothing when IndexedDB is unavailable. */
async function loadSaved(): Promise<Map<string, Uint8Array>> {
	const db = await openDb();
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
	put(path: string, bytes: Uint8Array | null): void {
		this.db ??= openDb();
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
}

export class Wasi {
	private nodes = new Map<string, Node>();
	/** Lower-case path -> the path as stored, for lookups that miss. */
	private folded = new Map<string, string>();
	/** Directory -> the names in it. */
	private entries = new Map<string, Set<string>>();
	/** Bytes of lazy files fetched so far, and how many files. */
	readonly fetched = { files: 0, bytes: 0 };
	/** Called with each lazy file the program first reads (a trace for tools/make-data.py --order). */
	onRead: ((path: string) => void) | null = null;
	private fds = new Map<number, Handle>();
	private nextFd = 4;
	private saver = new Saver();
	private lines: Record<1 | 2, string> = { 1: '', 2: '' };
	private dec = new TextDecoder();
	private enc = new TextEncoder();
	readonly imports: Record<string, (...args: any[]) => any>;

	constructor(private readonly opts: WasiOptions) {
		this.nodes.set('/', { kind: 'dir', mtime: now() });
		this.entries.set('/', new Set());
		this.imports = this.makeImports();
	}

	/** Adds a read-only file (game data): its bytes are used as they are, never copied. */
	addFile(path: string, data: Uint8Array, persist = false): void {
		this.mkdirs(parent(path));
		this.setNode(path, { kind: 'file', data, size: data.length, mtime: now(), persist });
	}

	/** Adds a file whose bytes are fetched when it is opened (`size` is what stat says meanwhile). */
	addLazyFile(path: string, size: number, source: FileSource): void {
		this.mkdirs(parent(path));
		// Time 0: the engine then takes the images and models it converted earlier (generated/) for current whatever the
		// file's date (renderer/BinaryImage.cpp, LoadFromGeneratedFile).
		this.setNode(path, { kind: 'file', data: null, size, mtime: 0n, persist: false, source, opens: 0 });
	}

	mkdirs(path: string): void {
		const parts = path.split('/').filter(Boolean);
		let at = '';
		for (const p of parts) {
			at += '/' + p;
			if (!this.nodes.has(at)) this.setNode(at, { kind: 'dir', mtime: now() });
		}
	}

	private setNode(path: string, node: Node): void {
		if (!this.nodes.has(path)) {
			const dir = parent(path);
			let set = this.entries.get(dir);
			if (!set) this.entries.set(dir, (set = new Set()));
			set.add(path.slice(dir === '/' ? 1 : dir.length + 1));
			if (!this.folded.has(path.toLowerCase())) this.folded.set(path.toLowerCase(), path);
		}
		if (node.kind === 'dir' && !this.entries.has(path)) this.entries.set(path, new Set());
		this.nodes.set(path, node);
	}

	private deleteNode(path: string): void {
		if (!this.nodes.delete(path)) return;
		const dir = parent(path);
		this.entries.get(dir)?.delete(path.slice(dir === '/' ? 1 : dir.length + 1));
		if (this.folded.get(path.toLowerCase()) === path) this.folded.delete(path.toLowerCase());
		this.entries.delete(path);
	}

	/** The node at a path, matched exactly or, failing that, without regard to case. */
	private find(path: string): [string, Node] | null {
		const exact = this.nodes.get(path);
		if (exact) return [path, exact];
		const other = this.folded.get(path.toLowerCase());
		const node = other ? this.nodes.get(other) : undefined;
		return other && node ? [other, node] : null;
	}

	/** A lazy file's bytes, fetched (once at a time) when it is opened. */
	private loads = new Map<FileNode, Promise<void>>();
	/** Paths of the lazy files being fetched now (the program waits for them). */
	readonly loading = new Set<string>();
	private load(node: FileNode): Promise<void> | null {
		if (node.data || !node.source) return null;
		let p = this.loads.get(node);
		if (!p) {
			p = node.source().then((data) => {
				node.data = data;
				node.size = data.length;
				this.fetched.files++;
				this.fetched.bytes += data.length;
				this.loads.delete(node);
			});
			this.loads.set(node, p);
		}
		return p;
	}

	/** The files under `prefix` that the program wrote (tools: the images and models it converts, for the archive). */
	written(prefix: string): [string, Uint8Array][] {
		const out: [string, Uint8Array][] = [];
		for (const [path, node] of this.nodes) {
			if (node.kind === 'file' && !node.source && node.data && path.startsWith(prefix)) out.push([path, node.data.subarray(0, node.size)]);
		}
		return out;
	}

	/** Puts back what the engine wrote in earlier visits. */
	async restore(): Promise<number> {
		const saved = await loadSaved();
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
		if (!node.persist || !node.data) return;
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
		node.data ??= new Uint8Array(0);
		node.source = undefined; // written: its own bytes from now on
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
		return [...(this.entries.get(path) ?? [])].sort();
	}

	// -- the imports ------------------------------------------------------------------------------------------------------
	private makeImports(): Record<string, (...args: any[]) => any> {
		const w = this;
		const args = this.opts.args.map((a) => this.enc.encode(a + '\0'));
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
				w.view().setUint32(count, 0, true);
				w.view().setUint32(size, 0, true);
				return ERRNO.SUCCESS;
			},
			environ_get() {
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
			// May return a promise (the first read of a lazy file fetches it): imported through JSPI
			// (WebAssembly.Suspending). Opening a file does not fetch it, so the engine's many opens just to learn a
			// file's size or date cost nothing.
			fd_read(fd: number, iovs: number, count: number, read: number): number | Promise<number> {
				const h = w.fds.get(fd);
				if (fd === 0) { w.view().setUint32(read, 0, true); return ERRNO.SUCCESS; }
				if (!h || h.node.kind !== 'file') return ERRNO.BADF;
				const node = h.node;
				if (!node.data) {
					const loading = w.load(node);
					if (!loading) return ERRNO.IO;
					const at = h.path;
					w.loading.add(at);
					w.onRead?.(at);
					return loading.then(() => w.imports.fd_read(fd, iovs, count, read) as number, (e) => {
						console.error(`[wasi] ${at}:`, e);
						return ERRNO.IO;
					}).finally(() => w.loading.delete(at));
				}
				let total = 0;
				for (let i = 0; i < count; i++) {
					const p = w.view().getUint32(iovs + 8 * i, true);
					const n = w.view().getUint32(iovs + 8 * i + 4, true);
					const take = Math.max(0, Math.min(n, node.size - h.pos));
					if (take) w.bytes(p, take).set(node.data!.subarray(h.pos, h.pos + take));
					h.pos += take;
					total += take;
					if (take < n) break;
				}
				w.view().setUint32(read, total, true);
				return ERRNO.SUCCESS;
			},
			fd_pread(fd: number, iovs: number, count: number, offset: bigint, read: number): number | Promise<number> {
				const h = w.fds.get(fd);
				if (!h || h.node.kind !== 'file') return ERRNO.BADF;
				const pos = h.pos;
				h.pos = Number(offset);
				const r = w.imports.fd_read(fd, iovs, count, read);
				if (typeof r === 'number') { h.pos = pos; return r; }
				return r.then((v: number) => { h.pos = pos; return v; });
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
				if (h.node.kind === 'file') {
					if (h.dirty) w.save(h.path, h.node);
					// a lazy file that was only read gives its bytes back (it is fetched again, from the cache, if reopened)
					if (h.node.source && h.node.opens !== undefined && --h.node.opens <= 0) h.node.data = null;
				}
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
				h.node.data ??= new Uint8Array(0);
				h.node.source = undefined;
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
					const child = h.entries[i] === '.' || h.entries[i] === '..' ? null : w.nodes.get(h.path === '/' ? `/${h.entries[i]}` : `${h.path}/${h.entries[i]}`);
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
				let path = w.resolve(dirfd, w.str(p, n));
				if (!path) return ERRNO.BADF;
				const found = w.find(path);
				if (found) path = found[0];
				let node = found?.[1];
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
					w.setNode(path, node);
				}
				if (directory && node.kind !== 'dir') return ERRNO.NOTDIR;
				const opened = (): number => {
					const nd = node!;
					if (nd.kind === 'file') {
						if (writable && !nd.persist && w.persisted(path!)) nd.persist = true;
						if (trunc) { nd.data ??= new Uint8Array(0); nd.source = undefined; nd.size = 0; nd.mtime = now(); }
						if (nd.source && nd.opens !== undefined) nd.opens++;
					}
					const fd = w.nextFd++;
					w.fds.set(fd, { path: path!, node: nd, pos: 0, append: !!(fdflags & 1), writable, dirty: !!trunc || (!!creat && nd.kind === 'file' && nd.size === 0) });
					w.view().setUint32(out, fd, true);
					return ERRNO.SUCCESS;
				};
				return opened();
			},
			path_filestat_get(dirfd: number, _flags: number, p: number, n: number, out: number) {
				const path = w.resolve(dirfd, w.str(p, n));
				const found = path ? w.find(path) : null;
				if (!found) return ERRNO.NOENT;
				w.writeStat(out, found[1], w.inode(found[0]));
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
				w.setNode(path, { kind: 'dir', mtime: now() });
				return ERRNO.SUCCESS;
			},
			path_remove_directory(dirfd: number, p: number, n: number) {
				const path = w.resolve(dirfd, w.str(p, n));
				const node = path ? w.nodes.get(path) : undefined;
				if (!path || !node) return ERRNO.NOENT;
				if (node.kind !== 'dir') return ERRNO.NOTDIR;
				if (w.children(path).length) return ERRNO.NOTEMPTY;
				w.deleteNode(path);
				return ERRNO.SUCCESS;
			},
			path_unlink_file(dirfd: number, p: number, n: number) {
				const path = w.resolve(dirfd, w.str(p, n));
				const node = path ? w.nodes.get(path) : undefined;
				if (!path || !node) return ERRNO.NOENT;
				if (node.kind === 'dir') return ERRNO.ISDIR;
				w.deleteNode(path);
				if (node.persist) w.saver.put(path, null);
				return ERRNO.SUCCESS;
			},
			path_rename(fd: number, p: number, n: number, fd2: number, p2: number, n2: number) {
				const from = w.resolve(fd, w.str(p, n));
				const to = w.resolve(fd2, w.str(p2, n2));
				const node = from ? w.nodes.get(from) : undefined;
				if (!from || !to || !node) return ERRNO.NOENT;
				if (node.kind === 'dir') return ERRNO.NOSYS;
				w.deleteNode(from);
				w.deleteNode(to);
				w.setNode(to, node);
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
