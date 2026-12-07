// The footsteps (footsteps.ts), synthesized off the main thread and handed back without copying.
import { synthesizeSteps } from './footsteps';

const sounds = synthesizeSteps();
(self as unknown as Worker).postMessage(sounds, [...Object.values(sounds.steps).flat(), ...sounds.landing].map((a) => a.buffer));
