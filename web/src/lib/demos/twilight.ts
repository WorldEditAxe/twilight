import type { Demo } from './types';
import { horaiDemo } from './twilight/horai/meta.ts';
import { autumnRiverDemo } from './twilight/autumn-river/meta.ts';
import { neonRainDemo } from './twilight/neon-rain/meta.ts';
import { coralReefDemo } from './twilight/coral-reef/meta.ts';
import { quakeDemo } from './twilight/quake/meta.ts';
import { filamentDemo } from './twilight/filament/meta.ts';
import { rbdoom3Demo } from './twilight/rbdoom3/meta.ts';
import { prboomDemo } from './twilight/prboom/meta.ts';
import { glmark2Demo } from './twilight/glmark2/meta.ts';
import { vkmarkDemo } from './twilight/vkmark/meta.ts';
import { ioq3Demo } from './twilight/ioq3/meta.ts';

/*
 * The Twilight demos, in display order (4), one per API: Hōrai (OpenGL 4.6), Autumn River (OpenGL ES 3.2), Neon Rain
 * (Vulkan) and Coral Reef (Vulkan). Each is written directly against the core API of @worldeditaxe/twilight-web and lives
 * in its own folder with a meta.ts that lists its sources. The /twilight page's hero background (an OpenGL 4.6 dusk
 * landscape, src/lib/twilight/demos/dusk/) is not listed here. Ports of existing open-source programs follow the four
 * showcases: vkQuake with the Quake shareware (Episode 1), Google Filament and RBDOOM-3-BFG with the Doom 3 demo (all on Vulkan).
 */
/** Ports of existing programs (games and tools) running on Twilight. */
export const portDemos: Demo[] = [quakeDemo, rbdoom3Demo, filamentDemo, glmark2Demo, vkmarkDemo, prboomDemo, ioq3Demo];
/** Scenes written for Twilight, one per API. */
export const showcaseDemos: Demo[] = [horaiDemo, autumnRiverDemo, neonRainDemo, coralReefDemo];
export const twilightDemos: Demo[] = [...portDemos, ...showcaseDemos];
