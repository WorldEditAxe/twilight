// A port's files (ports/pack-store.mjs) read from its FragmentedFS store: static/ports/<name>/store/, blobs/<hex> of at
// most 4 MiB plus metadata.pack.0, the documents of every file (size, SHA-256, its blobs and theirs).
//
// - Lazy: opening the store fetches the metadata pack only; a file's blobs are fetched when it is read.
// - Verified: each blob is checked against its size and SHA-256 (fragmentedfs `verify`, on); a mismatch fails the read.
// - Parallel and streaming: a file is read in pieces, all asked for at once, so its blobs arrive side by side, and each
//   piece is there as soon as its own bytes have arrived (the store streams blobs).
// - Cached: blobs are kept in the Cache Storage, in a cache named after the metadata pack's hash. A blob is never
//   rewritten under its name, so a hit needs no request; a new pack (a repacked store) starts a new cache and the old
//   ones are deleted. The pack itself is revalidated on each visit (`cache: 'no-cache'`, a 304 when unchanged).
import { fragmentedFS, httpFragmentStore, type FragmentedFileSystem, type FragmentedNode } from 'fragmentedfs';

/** Bytes per read: the unit of progress and of streaming (a blob holds 4 of them). */
const PIECE = 1 << 20;

export interface PortFile {
	readonly path: string;
	readonly size: number;
}

export interface ReadOptions {
	/** Called with each piece's length as it arrives (from the network or the cache). */
	onBytes?: (n: number) => void;
}

export interface PortStore {
	readonly fs: FragmentedFileSystem;
	/** A file's size, from the metadata. */
	stat(path: string): Promise<PortFile>;
	/** The whole file, its blobs fetched side by side. */
	readFile(path: string, opts?: ReadOptions): Promise<Uint8Array>;
	/** The file in order, each piece as soon as it is here (the later ones are already on their way). */
	stream(path: string, opts?: ReadOptions): ReadableStream<Uint8Array>;
	readJson<T>(path: string): Promise<T>;
}

export interface PortStoreOptions {
	/** The cache is `${cachePrefix}<pack hash>`; other caches starting with it (or with `staleCaches`) are deleted. */
	cachePrefix: string;
	/** Prefixes of caches an older loader kept, deleted as well. */
	staleCaches?: string[];
}

const hex = (buf: ArrayBuffer) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');

async function openCache(name: string, prefixes: string[]): Promise<Cache | null> {
	try {
		for (const key of await caches.keys()) if (key !== name && prefixes.some((p) => key.startsWith(p))) void caches.delete(key);
		return await caches.open(name);
	} catch {
		return null; // no Cache Storage (not a secure context, storage blocked): the network and the HTTP cache
	}
}

/** The fetch the store uses: the pack revalidated, the blobs through the Cache Storage. */
function cachingFetch(opts: PortStoreOptions): typeof fetch {
	const prefixes = [opts.cachePrefix, ...(opts.staleCaches ?? [])];
	let cache: Promise<Cache | null> | undefined;
	return async (input, init) => {
		const url = input instanceof Request ? input.url : String(input);
		if (/\/metadata\.pack\.\d+$/.test(url)) {
			const res = await fetch(url, { ...init, cache: 'no-cache' });
			if (!res.ok || !url.endsWith('.pack.0')) return res;
			// Segment 0 holds the SHA-256 of the whole pack: its hash names this version of the store.
			const bytes = await res.arrayBuffer();
			cache = openCache(`${opts.cachePrefix}${hex(await crypto.subtle.digest('SHA-256', bytes)).slice(0, 16)}`, prefixes);
			return new Response(bytes, { status: res.status, statusText: res.statusText, headers: res.headers });
		}
		if (!/\/blobs\/[0-9a-f]+$/.test(url)) return fetch(input, init);
		const store = await (cache ??= openCache(`${opts.cachePrefix}unpacked`, prefixes));
		const hit = await store?.match(url).catch(() => undefined);
		if (hit) return hit;
		const res = await fetch(url, init);
		// The copy fills the cache while the original streams to the reader; a full quota only means no cache.
		if (res.ok && store) store.put(url, res.clone()).catch(() => {});
		return res;
	};
}

export async function openPortStore(base: string, opts: PortStoreOptions): Promise<PortStore> {
	const url = new URL(base, typeof location === 'undefined' ? 'http://localhost/' : location.href);
	const fs = await fragmentedFS(httpFragmentStore(url, { fetch: cachingFetch(opts) }), { readOnly: true, verify: true });

	async function lookup(path: string): Promise<FragmentedNode> {
		let node: FragmentedNode = fs.root;
		for (const name of path.split('/').filter(Boolean)) {
			const next = await fs.lookup(node, name);
			if (!next) throw new Error(`${url}: no ${path} in the store (run ports/pack-store.mjs)`);
			node = next;
		}
		return node;
	}

	/** Every piece of the file, each a promise of its bytes, all asked for now. */
	async function pieces(path: string, opts: ReadOptions = {}) {
		const node = await lookup(path);
		const size = Number((await fs.getattr(node)).size);
		const handle = await fs.open!(node, 0);
		const reads: Promise<Uint8Array>[] = [];
		for (let at = 0; at < size; at += PIECE) {
			const length = Math.min(PIECE, size - at);
			reads.push(
				Promise.resolve(fs.read!(node, handle, BigInt(at), length)).then((data) => {
					if (data.byteLength !== length) throw new Error(`${path}: short read at ${at}`);
					opts.onBytes?.(length);
					return data;
				})
			);
		}
		const done = Promise.allSettled(reads).then(() => fs.release?.(node, handle));
		// The later pieces' failures surface where they are awaited; these handlers keep them from being "unhandled".
		for (const r of reads) r.catch(() => {});
		return { size, reads, done };
	}

	async function readFile(path: string, opts?: ReadOptions): Promise<Uint8Array> {
		const { size, reads, done } = await pieces(path, opts);
		const out = new Uint8Array(size);
		let at = 0;
		for (const r of reads) {
			const data = await r;
			out.set(data, at);
			at += data.byteLength;
		}
		await done;
		return out;
	}

	return {
		fs,
		readFile,
		async stat(path) {
			return { path, size: Number((await fs.getattr(await lookup(path))).size) };
		},
		stream(path, opts) {
			let started: ReturnType<typeof pieces> | undefined;
			let i = 0;
			return new ReadableStream<Uint8Array>({
				async pull(controller) {
					const { reads } = await (started ??= pieces(path, opts));
					if (i >= reads.length) return controller.close();
					controller.enqueue(await reads[i++]);
				}
			});
		},
		async readJson<T>(path: string) {
			return JSON.parse(new TextDecoder().decode(await readFile(path))) as T;
		}
	};
}
