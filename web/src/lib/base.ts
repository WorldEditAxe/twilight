import { resolve } from '$app/paths';

/** The site's base path ('' at a domain's root, '/twilight-data' on GitHub Pages), for URLs of static files. */
export const base = resolve('/').slice(0, -1);
