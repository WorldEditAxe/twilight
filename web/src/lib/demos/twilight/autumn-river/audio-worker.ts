// Synthesizes the soundscape's buffers (audio.ts) off the main thread and hands them back without copying.

import { synthesizeAll } from './audio';

const sounds = synthesizeAll();
const buffers = [...sounds.river, ...sounds.falls, ...sounds.wind, ...sounds.rustle, ...sounds.birds, ...Object.values(sounds.steps).flat(), ...sounds.landing].map((a) => a.buffer);
(self as unknown as Worker).postMessage(sounds, [...new Set(buffers)]);
