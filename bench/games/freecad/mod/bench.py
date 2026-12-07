# FreeCAD macro of the twb benchmark: opens a bundled example, then orbits the camera around the model, one step per presented frame.
#
# Run by launch.sh as the file argument of the GUI: FreeCAD imports it once the application is up; the work is done from Qt timers
# afterwards. Diagnostics go to the process's stdout (lines starting with "[twb-fc]"), which twb keeps in the run's log (FreeCAD
# replaces sys.stdout with its report-view stream, so os.write is used).
#
# The probe must not count the frames of the start-up (a GUI swaps hundreds of times while it loads). libtwb_gate.so (gate.c) holds
# it back: the macro calls twb_gate_open() when the model is on screen, and from then on the probe's frame i is the gate's swap
# number i (twb_gate_count). The camera is a function of that number, not of time: the step taken after swap i puts it at angle
# (i - TWB_WARMUP) * TWB_FC_STEP degrees around the vertical axis through the model's centre (the angle is zero at the first
# measured frame, and the same work is done in every run). The camera is stepped from a Qt timer, so the frame a step shows
# is not always the next one: the pictures of two targets can differ by some angle. One revolution is 600 frames (0.6 degrees per
# frame), the default number of measured frames.
#
# Environment (all optional): TWB_FC_SCENE (example file name without .FCStd, default EngineBlock), TWB_FC_STEP (degrees per frame),
# TWB_FC_DOCKS=0 (hide the combo view and the report view: a larger 3D view), TWB_FC_VERBOSE=0 (quiet).
import ctypes
import math
import os
import sys

import FreeCAD as App
import FreeCADGui as Gui
from PySide6 import QtCore, QtWidgets

W = int(os.environ.get("TWB_DISPLAY_W", "1280"))
H = int(os.environ.get("TWB_DISPLAY_H", "720"))
WARMUP = int(os.environ.get("TWB_WARMUP", "100"))
SCENE = os.environ.get("TWB_FC_SCENE", "EngineBlock")
STEP = float(os.environ.get("TWB_FC_STEP", "0.6"))
VERBOSE = os.environ.get("TWB_FC_VERBOSE", "1") != "0"


def log(*a):
    if VERBOSE:
        os.write(1, ("[twb-fc] " + " ".join(str(x) for x in a) + "\n").encode())


def gate_function(name, restype=None):
    """A function of libtwb_gate.so (preloaded by launch.sh); None when the gate is not loaded."""
    try:
        fn = getattr(ctypes.CDLL(None), name)
        fn.restype = restype
        fn.argtypes = []
        return fn
    except (AttributeError, OSError):
        return None


def swap_counter():
    """The swaps since the gate opened; None when the gate is not loaded."""
    return gate_function("twb_gate_count", ctypes.c_ulong)


def top_levels():
    return [(type(w).__name__, w.windowTitle(), w.width(), w.height()) for w in QtWidgets.QApplication.topLevelWidgets() if w.isVisible()]


def rotated(q, v):
    """q applied to the vector v (pivy returns the result of SbRotation.multVec; older bindings fill a second argument)."""
    from pivy import coin

    try:
        r = q.multVec(v)
        if r is not None:
            return r
    except TypeError:
        pass
    dst = coin.SbVec3f()
    q.multVec(v, dst)
    return dst


def scene_centre(doc):
    """The centre of the bounding box of the visible shapes of the document (None when there is none)."""
    bb = App.BoundBox()
    for o in doc.Objects:
        try:
            if o.ViewObject is not None and o.ViewObject.Visibility and hasattr(o, "Shape") and not o.Shape.isNull():
                bb.add(o.Shape.BoundBox)
        except Exception:
            pass
    return bb.Center if bb.isValid() else None


class Orbit:
    def __init__(self, view, doc):
        from pivy import coin

        self.coin = coin
        self.cam = view.getCameraNode()
        self.p0 = self.cam.position.getValue()
        self.q0 = self.cam.orientation.getValue()
        look = rotated(self.q0, coin.SbVec3f(0, 0, -1))  # the viewing direction
        dist = self.cam.focalDistance.getValue()
        c = scene_centre(doc)
        if c is not None:
            self.centre = coin.SbVec3f(c.x, c.y, c.z)
        else:
            self.centre = self.p0 + look * dist
        # the camera looks at the centre of the shapes (fitAll centres the whole scene, datum geometry included, which is larger)
        self.p0 = self.centre - look * dist
        self.cam.position.setValue(self.p0)
        self.offset = self.p0 - self.centre
        # which product order turns the camera with the position: R * Q0 or Q0 * R (checked, not assumed)
        r = coin.SbRotation(coin.SbVec3f(0, 0, 1), math.radians(37.0))
        want = rotated(r, look)
        got = rotated(r * self.q0, coin.SbVec3f(0, 0, -1))
        self.left = (got - want).length() < 1e-4
        self.counter = swap_counter()
        self.ticks = self.last = 0
        log("orbit: centre", tuple(round(x, 2) for x in self.centre.getValue()), "radius", round(self.offset.length(), 2),
            "focal distance", round(self.cam.focalDistance.getValue(), 2), "rotation order", "R*Q" if self.left else "Q*R",
            "frame counter", "gate" if self.counter else "ticks (gate not loaded)")

    def frame(self):
        if self.counter:
            return self.counter()
        return self.ticks

    def tick(self):
        self.ticks += 1
        n = self.frame()
        if n == self.last:
            return  # nothing was presented since the last step: the camera stays
        self.last = n
        coin = self.coin
        r = coin.SbRotation(coin.SbVec3f(0, 0, 1), math.radians((n - WARMUP) * STEP))
        self.cam.position.setValue(self.centre + rotated(r, self.offset))
        self.cam.orientation.setValue(r * self.q0 if self.left else self.q0 * r)


def guarded(fn):
    def run(*a):
        try:
            return fn(*a)
        except Exception:
            import traceback

            os.write(1, ("[twb-fc] EXCEPTION in %s:\n%s" % (fn.__name__, traceback.format_exc())).encode())
            raise

    return run


@guarded
def main():
    log("macro start; python", sys.version.split()[0], "freecad", ".".join(App.Version()[:3]))
    mw = Gui.getMainWindow()
    mw.resize(W, H)
    mw.move(0, 0)
    if os.environ.get("TWB_FC_DOCKS", "1") == "0":
        for d in mw.findChildren(QtWidgets.QDockWidget):
            d.hide()
    path = os.path.join(App.getResourceDir(), "examples", SCENE + ".FCStd")
    doc = App.openDocument(path)
    log("opened", path, "objects", len(doc.Objects))
    QtWidgets.QApplication.processEvents()
    view = Gui.ActiveDocument.ActiveView
    view.viewIsometric()
    view.fitAll()
    QtWidgets.QApplication.processEvents()
    log("windows", top_levels())
    orbit = Orbit(view, doc)
    opener = gate_function("twb_gate_open")
    if opener:
        opener()  # from here on the probe counts the frames
    timer = QtCore.QTimer(mw)
    timer.setInterval(0)
    timer.timeout.connect(guarded(orbit.tick))
    timer.start()
    # (kept alive by the main window)
    mw._twb_orbit = (orbit, timer)
    log("orbit started (gate", "opened" if opener else "not loaded", "), warm-up", WARMUP)


QtCore.QTimer.singleShot(0, main)
