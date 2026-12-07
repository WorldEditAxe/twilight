#!/usr/bin/env node
// Packs a port's build output into a FragmentedFS store that the page reads with httpFragmentStore.
//
//   node ports/pack-store.mjs quake          # static/ports/quake/    -> static/ports/quake/store/
//   node ports/pack-store.mjs filament       # static/ports/filament/ -> static/ports/filament/store/
//   node ports/pack-store.mjs quake --from <build output> --to <store> --max-mb 4
//
// The store is plain static files: blobs/<hex> (the files cut into blobs of at most --max-mb MiB, default 4, each with
// its SHA-256 in the metadata) and metadata.pack.0 (every file and directory document in one binary file; more
// segments of at most 8 MiB if it grows). Blobs are never rewritten under the same name, so they can be cached forever.
// What goes in: every file of the build output except the licence and credit texts (*.txt, served as they are for the
// page's links) and anything already a store. Quake's pak, which build.sh writes gzipped in parts (pak0.pak.gz.NN), goes
// in whole as <path>.gz (id1/pak0.pak.gz), the name the page reads. The store is checked against what was packed
// (every blob's hash, every file hashed again) before it replaces the previous one.
//
// Needs the fragmentedfs package (website/vendor, `npm install` in website/).
import { copyFile, mkdir, mkdtemp, readFile, readdir, rename, rm, writeFile, appendFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
	DEFAULT_SEGMENT_BYTES,
	compareDirectory,
	compareMetadata,
	fragmentedFS,
	metadataSegmentName,
	nodeDirectoryFragmentStore,
	packDirectory,
	packMetadata,
	verifyFragmentedFS
} from 'fragmentedfs';

const HERE = dirname(fileURLToPath(import.meta.url));
const STATIC = resolve(HERE, '../static/ports');

const args = process.argv.slice(2);
const take = (flag) => {
	const at = args.indexOf(flag);
	return at < 0 ? undefined : args.splice(at, 2)[1];
};
const from = take('--from');
const to = take('--to');
const maxMb = Number(take('--max-mb') ?? 4);
const [port] = args;
if (!port || !/^[a-z0-9-]+$/.test(port) || !(maxMb > 0)) {
	console.error('usage: node ports/pack-store.mjs <port> [--from <build output>] [--to <store>] [--max-mb N]');
	process.exit(2);
}
const source = resolve(from ?? join(STATIC, port));
const target = resolve(to ?? join(source, 'store'));
const MB = (n) => (n / 1048576).toFixed(1);

/** Kept as plain files next to the store (licences and credits the page links to). */
const plain = (name) => name.endsWith('.txt');
const skipped = new Set([target, `${target}.tmp`, join(source, 'store'), join(source, 'store.tmp')]);

// -- stage what goes into the store -----------------------------------------------------------------------------------
const staging = await mkdtemp(join(tmpdir(), `pack-store-${port}-`));
try {
	const gzipParts = /^(.*)\.gz\.\d+$/;
	const joined = new Map(); // <path>.gz in the store -> the parts, in order
	let manifest;
	try {
		manifest = JSON.parse(await readFile(join(source, 'manifest.json'), 'utf8'));
	} catch {
		throw new Error(`${source}/manifest.json is missing: run ports/${port}/build.sh first`);
	}
	// Quake's manifest names each data file's gzip parts.
	for (const f of manifest.files ?? []) if (f.gzip?.length) joined.set(`${f.path}.gz`, f.gzip.map((p) => join(source, p.file)));
	const partOfJoined = new Set([...joined.values()].flat());

	let files = 0;
	async function stage(folder, prefix) {
		for (const entry of await readdir(folder, { withFileTypes: true })) {
			const host = join(folder, entry.name);
			if (skipped.has(host)) continue;
			const name = prefix ? `${prefix}/${entry.name}` : entry.name;
			if (entry.isDirectory()) {
				await mkdir(join(staging, name), { recursive: true });
				await stage(host, name);
			} else if (entry.isFile()) {
				if (partOfJoined.has(host)) continue;
				if (gzipParts.test(entry.name)) throw new Error(`${host}: a gzip part the manifest does not name`);
				if (!prefix && plain(entry.name)) continue;
				await copyFile(host, join(staging, name));
				files++;
			}
		}
	}
	await stage(source, '');
	for (const [name, parts] of joined) {
		await mkdir(dirname(join(staging, name)), { recursive: true });
		await writeFile(join(staging, name), new Uint8Array(0));
		for (const part of parts) await appendFile(join(staging, name), await readFile(part));
		files++;
	}

	// -- pack into a temporary store next to the target, then check it ---------------------------------------------------
	const temporary = `${target}.tmp`;
	await rm(temporary, { recursive: true, force: true });
	await mkdir(temporary, { recursive: true });
	const fs = await fragmentedFS(nodeDirectoryFragmentStore(temporary), { maxFragmentMB: maxMb });
	const packed = await packDirectory(staging, fs);
	await fs.close();

	// Every document in one binary file (segments of at most 8 MiB): one request opens the store.
	const documents = nodeDirectoryFragmentStore(temporary, { readOnly: true });
	const pack = await packMetadata(documents, { maxSegmentBytes: DEFAULT_SEGMENT_BYTES });
	for (const [index, segment] of pack.segments.entries()) await writeFile(join(temporary, metadataSegmentName(index)), segment);
	await compareMetadata(documents, nodeDirectoryFragmentStore(temporary, { readOnly: true }));
	await rm(join(temporary, 'metadata'), { recursive: true, force: true });

	const store = nodeDirectoryFragmentStore(temporary, { readOnly: true });
	const verified = await verifyFragmentedFS(store);
	const compared = await compareDirectory(staging, store);
	const problems = [...verified.errors, ...verified.orphans.map((o) => `unused blob ${o}`), ...compared.mismatches];
	if (problems.length) throw new Error(`the new store is not what was packed:\n  ${problems.join('\n  ')}`);
	if (files !== packed.files) throw new Error(`staged ${files} files but packed ${packed.files}`);

	await rm(target, { recursive: true, force: true });
	await rename(temporary, target);
	const blobs = await readdir(join(target, 'blobs'));
	console.log(
		`${target}: ${packed.files} files (${MB(packed.bytes)} MiB) in ${blobs.length} blobs of at most ${maxMb} MiB, ` +
			`metadata ${pack.segments.length} segment${pack.segments.length === 1 ? '' : 's'} (${pack.bytes} bytes); ` +
			`verified (${verified.fragments} fragments, ${compared.files} files hashed again)`
	);
} finally {
	await rm(staging, { recursive: true, force: true });
}
