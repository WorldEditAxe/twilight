import type { Demo, Project } from './types';
import { portDemos, showcaseDemos } from './twilight';
import { withThumbs } from './thumbnails';

export * from './types';

/** Every demo that runs in this site, in display order. */
/** Demos: ports of real games and tools, listed first. */
export const ports: Demo[] = portDemos.map(withThumbs);
/** Showcases: scenes written for Twilight. */
export const showcases: Demo[] = showcaseDemos.map(withThumbs);
export const demos: Demo[] = [...ports, ...showcases];

export const demosBy = (project: Project): Demo[] => demos.filter((d) => d.project === project);

export const findDemo = (id: string): Demo | undefined => demos.find((d) => d.id === id);
