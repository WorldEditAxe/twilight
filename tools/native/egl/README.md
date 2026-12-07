# dEQP-EGL with X11 pixmap surfaces

Upstream VK-GL-CTS' X11 EGL platform (`framework/platform/lnx/X11/tcuLnxX11EglDisplayFactory.cpp`) leaves its pixmap
factory disabled (`#if 0` and a commented `registerFactory`), so every dEQP-EGL case that needs a native pixmap
(about 490: `*_pixmap`, `native_color_mapping`, `native_coord_mapping`, `multithread.*pixmap*`, ...) reports
"No factory supporting EGL 'pixmap' type" and is skipped. `deqp-egl-x11-pixmap.patch` enables it: an X11 `Pixmap` /
`PixmapFactory` that creates the pixmap with the depth of the config's native visual (`createPixmap` per config),
hands out the XID for `eglCreatePixmapSurface` / `eglCreatePlatformPixmapSurfaceEXT`, and reads it back with `XGetImage`
(an XImage of a pixmap carries no visual: the channel masks are those of the default visual).

```sh
cd <VK-GL-CTS> && patch -p0 framework/platform/lnx/X11/tcuLnxX11EglDisplayFactory.cpp < <twilight>/tools/native/egl/deqp-egl-x11-pixmap.patch
ninja -C <egl-build> deqp-egl          # keep the stock binary as deqp-egl.stock to compare
```

With it the pixmap cases exercise Twilight's EGL pixmap surfaces (configs: only the 8-bit fixed-point ones carry
`EGL_PIXMAP_BIT`, as on a driver that lists the configs of the screen's visuals).
