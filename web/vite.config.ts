import tailwindcss from '@tailwindcss/vite';
import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vite';

export default defineConfig({
	server: {
		// Allow Cloudflare quick tunnels (cloudflared tunnel --url ...) in dev.
		allowedHosts: ['.trycloudflare.com'],
		// NO_HMR=1: no hot reload, so an edit never reloads a page somebody has open (changes show on the next reload).
		...(process.env.NO_HMR ? { hmr: false } : {})
	},
	ssr: {
		// Lucide ships .svelte components behind the "svelte" export condition; Node
		// cannot load those when Vite externalizes the package for SSR.
		noExternal: ['@lucide/svelte']
	},
	plugins: [
		tailwindcss(),
		sveltekit({
			compilerOptions: {
				// Force runes mode for the project, except for libraries. Can be removed in svelte 6.
				runes: ({ filename }) =>
					filename.split(/[/\\]/).includes('node_modules') ? undefined : true
			},
			adapter: adapter({ fallback: '404.html' }),
			// BASE_PATH=/twilight-data for GitHub Pages (a project site lives under the repository's name).
			paths: { base: (process.env.BASE_PATH ?? '') as '' | `/${string}` },
			prerender: { handleHttpError: 'warn' }
		})
	]
});
