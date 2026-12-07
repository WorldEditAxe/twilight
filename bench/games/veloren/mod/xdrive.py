#!/usr/bin/env python3
"""xdrive.py SCRIPT...: synthetic X input (XTest) for the benchmark harness, python3 stdlib only (ctypes on libX11 and libXtst).

Steps (one argument each):
  wait:SECONDS            sleep
  move:X,Y                move the pointer (root coordinates; the Xvfb has no window manager, the window is at 0,0)
  click:X,Y               move, press and release button 1
  key:NAME                press and release a key by X keysym name (Return, Tab, Escape, w, space, ...)
  hold:NAME,SECONDS       hold a key down
  type:TEXT               type ASCII text
  log:FILE,REGEX,SECONDS  wait until FILE has a line matching REGEX (at most SECONDS; a timeout is reported and the run goes on)
Environment: DISPLAY (default :99). Exits 0 when every step ran.
"""
import ctypes
import ctypes.util
import os
import re
import sys
import time

x11 = ctypes.CDLL(ctypes.util.find_library("X11") or "libX11.so.6")
xtst = ctypes.CDLL(ctypes.util.find_library("Xtst") or "libXtst.so.6")
x11.XOpenDisplay.restype = ctypes.c_void_p
x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
x11.XStringToKeysym.restype = ctypes.c_ulong
x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
x11.XKeysymToKeycode.restype = ctypes.c_ubyte
x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
x11.XFlush.argtypes = [ctypes.c_void_p]
x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
xtst.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
xtst.XTestFakeButtonEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
xtst.XTestFakeMotionEvent.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulong]

dpy = x11.XOpenDisplay(os.environ.get("DISPLAY", ":99").encode())
if not dpy:
    sys.exit("xdrive: cannot open the display")


def keycode(name):
    sym = x11.XStringToKeysym(name.encode())
    if not sym:
        sys.exit("xdrive: unknown key " + name)
    return x11.XKeysymToKeycode(dpy, sym)


def key(name, down_s=0.05):
    kc = keycode(name)
    xtst.XTestFakeKeyEvent(dpy, kc, 1, 0)
    x11.XFlush(dpy)
    time.sleep(down_s)
    xtst.XTestFakeKeyEvent(dpy, kc, 0, 0)
    x11.XFlush(dpy)
    time.sleep(0.05)


def move(x, y):
    xtst.XTestFakeMotionEvent(dpy, -1, int(x), int(y), 0)
    x11.XFlush(dpy)
    time.sleep(0.15)


def click(x, y):
    move(x, y)
    move(x + 1, y + 1)   # a second motion: some UIs only hover-highlight after a movement event
    xtst.XTestFakeButtonEvent(dpy, 1, 1, 0)
    x11.XFlush(dpy)
    time.sleep(0.1)
    xtst.XTestFakeButtonEvent(dpy, 1, 0, 0)
    x11.XFlush(dpy)
    time.sleep(0.2)


def wait_log(path, regex, limit):
    pat = re.compile(regex)
    end = time.time() + limit
    while time.time() < end:
        try:
            with open(path, errors="replace") as f:
                if any(pat.search(line) for line in f):
                    return True
        except OSError:
            pass
        time.sleep(0.5)
    print("xdrive: no line matching %r in %s after %s s" % (regex, path, limit), flush=True)
    return False


t0 = time.time()
for step in sys.argv[1:]:
    print("xdrive: +%.1fs %s" % (time.time() - t0, step), flush=True)
    cmd, _, arg = step.partition(":")
    if cmd == "log":
        path, regex, limit = arg.split(",", 2)
        wait_log(path, regex, float(limit))
    elif cmd == "wait":
        time.sleep(float(arg))
    elif cmd == "move":
        move(*map(float, arg.split(",")))
    elif cmd == "click":
        click(*map(float, arg.split(",")))
    elif cmd == "key":
        key(arg)
    elif cmd == "hold":
        name, secs = arg.split(",")
        kc = keycode(name)
        xtst.XTestFakeKeyEvent(dpy, kc, 1, 0)
        x11.XFlush(dpy)
        time.sleep(float(secs))
        xtst.XTestFakeKeyEvent(dpy, kc, 0, 0)
        x11.XFlush(dpy)
    elif cmd == "type":
        for ch in arg:
            key({" ": "space", "-": "minus", ".": "period"}.get(ch, ch))
    else:
        sys.exit("xdrive: unknown step " + step)
    x11.XSync(dpy, 0)
