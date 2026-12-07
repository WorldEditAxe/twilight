# WebGL conformance harness

Runs Khronos WebGL conformance pages (WebGL 1 `conformance/`, WebGL 2 `conformance2/`, dEQP-GLES3 via WebGL) on
twilight in Node, without a browser:

```
run-all.mjs     test lists / pages -> one run-deqp.mjs process per page (--jobs, --timeout, --exclude, --out results.json)
run-deqp.mjs    one page in jsdom: js-test-pre / webgl-test-utils hooks, results and uncaught errors -> JSON
proxy.mjs       WebGLRenderingContext / WebGL2RenderingContext classes for jsdom: calls go (synchronously) to a worker
gl-worker.mjs   worker thread owning the Dawn device: one WebGL2Adapter + GL46 per context
webgl2-adapter.mjs  WebGL 1 / 2 semantics on GL46 (WebGL error rules, extensions, ES 2.0 / 3.0 tables, limits)
webgl-glsl.mjs  WebGL shader restrictions checked on shaders the ESSL compiler accepted (reserved names, ESSL 1.00
                Appendix A loops, packing limits, OES_standard_derivatives, structures, global initializers, invariance)
dom-media.mjs   image decoding (PNG, JPEG with EXIF orientation, simple SVG), a software 2D canvas, ImageData,
                ImageBitmap, toDataURL / toBlob, fetch / blob URLs of local files
```

```sh
node tools/cts/run-all.mjs <WebGL>/sdk/tests/conformance/00_test_list.txt --webgl-version=1.0.4 --jobs=4 --out=webgl1.json
node tools/cts/run-all.mjs <WebGL>/sdk/tests/conformance/canvas/buffer-preserve-test.html --webgl-version=1.0.4
```

Canvases: a WebGL canvas used as an image source (`drawImage`, `texImage2D`, `createImageBitmap`, `toDataURL`) is read
back from its drawing buffer (premultiplied canvases give straight alpha). Compositing happens at each
`requestAnimationFrame` tick for canvases in the document (without `preserveDrawingBuffer` their drawing buffer is then
cleared; texture uploads still see the presented frame). Drawing buffers larger than `MAX_VIEWPORT_DIMS` are scaled
down keeping the canvas's aspect ratio. jsdom has no layout: a canvas's `clientWidth` / `clientHeight` are its CSS
pixel size (`style.width` / `height`), else its own size.

## Limits of the harness (not of twilight)

These WebGL 1 pages cannot run in jsdom; they are expected not to pass here:

| page(s) | why |
| --- | --- |
| `textures/image_bitmap_from_video/*`, `textures/misc/texture-corner-case-videos`, `texture-npot-video`, `video-rotation` | no media decoding (`HTMLMediaElement` play / pause, no video frames) |
| `context/context-release-with-workers` | no `Worker` with WebGL in jsdom pages |
| `context/context-release-upon-reload` | page reloads (iframes reloading themselves) |
| `textures/misc/origin-clean-conformance*` | no cross-origin image loading (single local origin) |

The GL worker is drained (`__idle`: flush, `onSubmittedWorkDone`) before it is terminated after each page: terminating it
with Dawn callbacks pending made `dawn.node` abort the process (fatal `napi_throw`), losing the page's results
(many-draw-calls, intermittently copy-tex-image-crash).

## Conflicting pages

`glsl/misc/shader-with-reserved-words` (WebGL 1.0.2+) expects `foo__bar` to be rejected, `glsl/misc/shader-with-double-underscore`
(1.0.4+) expects it to compile. We follow the newer page and GLSL ES 3.00 / the WebGL 1.0.4 behavior of browsers: only names
starting with `__` are reserved, so the 4 `foo__bar` cases of the older page fail. The newer page itself also declares an
`attribute` in its fragment shader, which ESSL 1.00 (section 4.3.3) forbids and every ESSL compiler rejects: its fragment shader
case fails here as in browsers.
