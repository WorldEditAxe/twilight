// Loaded by the in-process engine (src/inproc.cpp) inside the program: imports server.mjs in in-process mode (it
// serves connections through globalThis.__twilightInproc instead of a socket).
'use strict';
const path = require('node:path');
const { pathToFileURL } = require('node:url');

const api = globalThis.__twilightInproc;
import(pathToFileURL(path.join(__dirname, 'server.mjs')).href).then(
  () => { if (!api.ready) api.error = 'server.mjs did not start in in-process mode'; },
  (e) => { api.error = String(e?.stack ?? e); },
);
