import { error } from '@sveltejs/kit';
import { demos, findDemo } from '#lib/demos/index.ts';
import type { EntryGenerator, PageLoad } from './$types';

export const entries: EntryGenerator = () => demos.map((d) => ({ id: d.id }));

export const load: PageLoad = ({ params }) => {
	const demo = findDemo(params.id);
	if (!demo) error(404, `No demo called "${params.id}"`);
	return { demo };
};
