#!/usr/bin/env python3
"""mkcfg.py DEST CONFIGDIR [key=value ...]: write Stunt Rally 3's game.cfg and ogre.cfg for the benchmark scenario.

game.cfg starts from DEST/config/game-default.cfg (data of the unpacked game, only read as text) and sets, on top of it:
  * the scenario: autostart on, no Ogre config dialog, no welcome screen, the track / car / laps (options below);
  * one graphics preset of the game (the tables of src/common/GuiCom_Presets.cpp, 0 Lowest .. 7 Ultra), written value by value
    like the game does when the preset is picked in the options;
  * misc.version, without which the game discards the file and writes its defaults (the template has the comment
    "#version form code" instead of the value).
ogre.cfg: OpenGL 3+ render system, window W x H, no vsync, no FSAA, sRGB gamma conversion.

Options: preset=4 track=Jng13-Tropic car=HI laps=2 w=1280 h=720 pre_time=0
"""
import re
import sys

# GuiCom_Presets.cpp: Detail, Lights, Veget (columns in the order of the structs of src/common/settings_com.h)
DETAIL = [
    [0, 0, 1, 5000, 0.2, 0.9, 0, 0, 0, 0, 0, 0, 1, 0, 100, 0, 0, 0, 0, 100, 0.1, 0, 600, 0, 100, 0.1, 0, 0, 0, 0, 0],
    [1, 2, 2, 10000, 0.6, 1.5, 0, 0, 0, 1, 0, 1, 3, 1, 200, 1, 0, 0, 0, 400, 0.2, 0, 60, 1, 300, 0.2, 0, 0, 0, 0, 0],
    [1, 4, 2, 20000, 1.0, 2.0, 0, 0, 1, 1, 1, 2, 3, 1, 300, 2, 1, 1, 0, 700, 0.3, 1, 4, 1, 500, 0.3, 0, 0, 0, 0, 0],
    [2, 4, 2, 40000, 1.2, 2.5, 1, 0, 1, 2, 2, 3, 3, 1, 500, 2, 1, 1, 1, 1000, 0.4, 1, 2, 1, 700, 0.4, 0, 0, 1, 0, 0],
    [2, 4, 3, 60000, 1.5, 3.0, 1, 0, 2, 2, 2, 3, 3, 1, 700, 3, 1, 1, 1, 3000, 0.4, 2, 0, 1, 1000, 0.4, 0, 0, 1, 1, 0],
    [2, 8, 3, 60000, 1.8, 3.5, 2, 1, 3, 3, 3, 3, 3, 1, 1000, 3, 2, 1, 1, 6000, 0.6, 2, 0, 2, 2000, 0.6, 2, 1, 1, 1, 0],
    [2, 16, 3, 60000, 2.4, 4.0, 2, 2, 3, 3, 3, 4, 3, 1, 1300, 4, 3, 1, 1, 20000, 0.8, 3, 0, 3, 20000, 0.8, 2, 1, 1, 1, 0],
    [3, 16, 3, 60000, 2.4, 4.0, 2, 2, 3, 4, 4, 4, 3, 1, 2000, 4, 4, 1, 1, 60000, 1.0, 3, 0, 4, 60000, 1.0, 4, 1, 1, 1, 0],
]
DETAIL_KEYS = [
    "sim.quality", "graph_detail.anisotropy", "graph_detail.tex_filter", "graph_detail.view_dist", "graph_detail.lod_bias",
    "graph_detail.road_dist", "graph_detail.ter_tripl", "graph_detail.tripl_horiz", "graph_detail.horizons",
    "graph_detail.ter_lod", "graph_detail.horiz_lod", "graph_shadow.size", "graph_shadow.count", "graph_shadow.type",
    "graph_shadow.dist", "graph_shadow.filter", "graph_water.map_size", "graph_water.reflect", "graph_water.refract",
    "graph_water.water_dist", "graph_water.lod", "graph_reflect.map_size", "graph_reflect.skip_frames",
    "graph_reflect.faces_once", "graph_reflect.dist", "graph_reflect.lod", "graph_reflect.ibl", "video_eff.ssao",
    "video_eff.lens_flare", "video_eff.sunbeams", "video_eff.hdr"]
LIGHTS = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 1, 0, 0, 0],
    [1, 1, 1, 0, 0, 1, 1, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1, 2], [1, 1, 1, 1, 1, 1, 1, 1, 2], [1, 1, 1, 1, 1, 1, 1, 1, 3]]
LIGHTS_KEYS = ["graph_lights.car", "graph_lights.car_shadows", "graph_lights.brake", "graph_lights.reverse",
               "graph_lights.underglow", "graph_lights.boost", "graph_lights.thrust", "graph_lights.collection",
               "graph_lights.grid_quality"]
VEGET = [
    [0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0],
    [0.5, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1000],
    [1.0, 0.7, 0.5, 0.7, 0.5, 0.7, 0.0, 0.0, 0.0, 0.0, 5000],
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 10000],
    [1.5, 1.2, 1.0, 1.4, 1.0, 1.4, 0.5, 0.0, 0.0, 0.0, 15000],
    [1.5, 1.5, 1.5, 1.7, 1.5, 1.7, 0.6, 0.0, 0.5, 0.1, 20000],
    [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.8, 0.5, 0.5, 0.5, 30000],
    [2.5, 3.0, 2.5, 3.0, 2.5, 3.0, 1.0, 1.0, 1.0, 1.0, 40000]]
VEGET_KEYS = ["graph_veget.trees", "graph_veget.trees_dist", "graph_veget.bushes", "graph_veget.bushes_dist",
              "graph_veget.grass", "graph_veget.grass_dist", "graph_veget.hor_trees", "graph_veget.hor_trees_dist",
              "graph_veget.hor_bushes", "graph_veget.hor_bushes_dist", "graph_veget.limit"]
SIM = {0: (80, 12, 30), 1: (120, 18, 45), 2: (160, 24, 60), 3: (320, 24, 60)}  # game_freq, bullet_iter, dynamics_iter
BOOL_KEYS = {"graph_water.reflect", "graph_water.refract", "video_eff.ssao", "video_eff.lens_flare", "video_eff.sunbeams",
             "video_eff.hdr", "graph_lights.car", "graph_lights.car_shadows", "graph_lights.brake", "graph_lights.reverse",
             "graph_lights.underglow", "graph_lights.boost", "graph_lights.thrust", "graph_lights.collection"}


def fmt(key, v):
    if key in BOOL_KEYS:
        return "on" if v else "off"
    if isinstance(v, float):
        return "%f" % v
    return str(v)


def main():
    dest, outdir = sys.argv[1], sys.argv[2]
    o = dict(a.split("=", 1) for a in sys.argv[3:])
    preset = int(o.get("preset", 4))
    w, h = int(o.get("w", 1280)), int(o.get("h", 720))
    vals = {}  # "section.key" -> text
    for k, v in zip(DETAIL_KEYS, DETAIL[preset]):
        vals[k] = fmt(k, v)
    for k, v in zip(LIGHTS_KEYS, LIGHTS[preset]):
        vals[k] = fmt(k, v)
    for k, v in zip(VEGET_KEYS, VEGET[preset]):
        vals[k] = fmt(k, v)
    fq, bi, di = SIM[DETAIL[preset][0]]
    vals.update({"sim.game_freq": "%f" % fq, "sim.bullet_freq": "%f" % fq, "sim.bullet_iter": str(bi), "sim.dynamics_iter": str(di)})
    vals.update({
        "graph_detail.preset": str(preset),
        "graph_par.particles": "on" if preset >= 1 else "off", "graph_par.trails": "on" if preset >= 1 else "off",
        "misc.autostart": "on", "misc.ogredialog": "off", "misc.show_welcome": "off", "misc.version": "3303",
        "misc.escquit": "off", "misc.mouse_capture": "off", "game.start_in_main": "off",
        "game.track": o.get("track", "Jng13-Tropic"), "game.track_user": "off", "game.trk_reverse": "off",
        "game.local_players": "1", "game.num_laps": o.get("laps", "2"), "game.pre_time": o.get("pre_time", "0.000000"),
        "car1.car": o.get("car", "HI"), "game.champ_num": "-1", "game.chall_num": "-1",
        "replay.record": "on", "replay.ghost": o.get("ghost", "off"), "replay.trackghost": o.get("trackghost", "off"),
        "tweak.fps": o.get("fps", "0"),
    })
    for extra in o.get("set", "").split(","):  # set=section.key:value,...
        if extra:
            k, v = extra.split(":", 1)
            vals[k] = v

    text = open(dest + "/config/game-default.cfg", encoding="utf-8").read()
    out, sect, seen = [], None, set()
    for line in text.split("\n"):
        m = re.match(r"\[ (\S+) \]", line)
        if m:
            sect = m.group(1)
            out.append(line)
            continue
        m = re.match(r"([A-Za-z0-9_]+) = ?(.*)", line)
        if m and sect and ("%s.%s" % (sect, m.group(1))) in vals:
            k = "%s.%s" % (sect, m.group(1))
            out.append("%s = %s" % (m.group(1), vals[k]))
            seen.add(k)
        elif line.startswith("#version form code"):
            out.append("version = 3303")
            seen.add("misc.version")
        else:
            out.append(line)
    # keys the template does not have: append them in their own sections (the game reads any section)
    text = "\n".join(out)
    for k in sorted(set(vals) - seen):
        s, key = k.split(".", 1)
        text += "\n\n[ %s ]\n%s = %s" % (s, key, vals[k])
    text += "\n"
    open(outdir + "/game.cfg", "w", encoding="utf-8").write(text)
    open(outdir + "/ogre.cfg", "w", encoding="utf-8").write(
        "Render System=OpenGL 3+ Rendering Subsystem\n\n[OpenGL 3+ Rendering Subsystem]\n"
        "Colour Depth=32\nDisplay Frequency=N/A\nFSAA=0\nFull Screen=No\nRTT Preferred Mode=FBO\nVSync=No\n"
        "Video Mode=%d x %d\nsRGB Gamma Conversion=Yes\n" % (w, h))


main()
