# Twilight demos

A static site with the Twilight demos: Hōrai (OpenGL 4.6), Autumn River (OpenGL ES 3.2), Neon Rain and Coral Reef
(Vulkan), and ports of vkQuake, RBDOOM-3-BFG, Google Filament and vkmark (Vulkan), PrBoom+, ioquake3 and glmark2 (OpenGL). `/` lists them; `/demos/<id>/` runs one
fullscreen. It needs a browser with WebGPU.

    npm install
    npm run build      # static site in build/
    npm run dev        # development server

The site uses `@worldeditaxe/twilight-web` from `vendor/` (the npm package of this repository's `packages/web`).

This repository holds no data. The statically served files (thumbnails, the ports' licence texts and game data) live in
[WorldEditAxe/twilight-data](https://github.com/WorldEditAxe/twilight-data), which is also the published site (GitHub Pages,
built with `BASE_PATH=/twilight-data npm run build`). Before building, fill `static/` from it:

    scripts/fetch-static.sh             # thumbnails, licences and the ports' game data (about 860 MB)
    scripts/fetch-static.sh --no-stores # without the game data

A port rebuilt with `ports/<name>/build.sh` writes its files into `static/ports/<name>/` and its store, packed with
`ports/pack-store.mjs`, into `static/ports/<name>/store/` (see each port's README); copy them into twilight-data to publish.
