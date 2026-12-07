// Shared by Hōrai's shaders (#include "common.glsl"): the per-pass uniform block, noise, the sun's shadow, the lighting
// model and what water does to light. The includer has written #version 460 core.

// (FRAGMENT is defined by the renderer when it compiles a fragment shader, SHADOW_PASS for the depth-only programs.)

// Lighting is physically based: a material fills a `Surface` and calls shade(), which applies the Cook-Torrance
// microfacet BRDF (GGX distribution, height-correlated Smith visibility, Schlick Fresnel, energy-conserving Lambert
// with multiple-scattering compensation) to the sun, the planet's fill light and the local lights (lanterns, street
// lamps, windows: see localLights() below), and lights the rest from the sky itself: an environment map rendered from sky.frag as the island sees it (renderer.ts,
// #environment), convolved into irradiance for the diffuse part and into GGX-prefiltered mips for reflections.
//
// What a material may set before calling shade(), besides the Surface's fields (all have defaults):
//   gMetal     0 dielectric .. 1 metal: the specular colour becomes mix(vec3(f0), albedo, gMetal) and the diffuse
//              part scales by 1 - gMetal
//   gSpecOcc   0..1, multiplies reflections of the sky (a crevice, an interior, something under a roof)
//   gEmissive  radiance added as it is (embers, paper lit from inside)
//   gGeomN     the surface's normal without its bump (zero: unknown); reflections that would come from below it
//              are faded out, so that a bump map cannot make a crease glow
//   gReflections  1, or 0 to light the specular part from the irradiance map instead of a reflection lookup (thin,
//              rough things drawn many layers deep: blades, petals)
//   gSsao      0..1, how much of the screen-space ambient occlusion this surface takes (0 for blades and petals,
//              which are too thin and too lively for it)

// One block per pass (main view, the lake's mirror image, the sun's shadow map), bound with glBindBufferRange.
layout(std140, binding = 0) uniform Frame {
  mat4 uViewProj;      // this pass's camera; reverse-Z (depth 1 at the near plane, 0 at infinity) except the shadow pass
  mat4 uShadowMat;     // world -> the shadow map's uv and depth (the first island's: the left half of its texture)
  vec4 uEye;           // xyz, w: time (s)
  vec4 uSunDir;        // xyz towards the sun, w: how much of it the planet leaves visible
  vec4 uSunColor;      // rgb: the sun's light as it arrives (eclipses and sunsets included), w: daylight 0..1
  vec4 uPlanetDir;     // xyz towards the planet, w: its angular radius (radians)
  vec4 uPlanetColor;   // rgb: planetshine, the fill light, w: night 0..1
  vec4 uCamRight;      // xyz, w: tan(fov / 2) * aspect   } the camera's basis: rays for the sky, billboards
  vec4 uCamUp;         // xyz, w: tan(fov / 2)            }
  vec4 uCamFwd;        // xyz, w: near plane
  vec4 uWind;          // xy: direction (x, z), z: strength now 0..1, w: unused
  vec4 uPass;          // x: 0 main, 1 mirror, 2 shadow, 3 a room's mirror; y: the camera is under water; z: quality 0 / 1; w: fade 0..1
  vec4 uRes;           // xy: this pass's target size, zw: 1 / size
  vec4 uAmbient;       // rgb: light from the sky inside the dome, w: exposure
  vec4 uSkyX;          // } rows of the rotation from the island's frame to the stars' (the island orbits)
  vec4 uSkyY;          // }
  vec4 uSkyZ;          // }  w of uSkyX: the orbit's phase 0..1
  vec4 uRingN;         // xyz: the planet's axis and the rings' normal, w: planet distance in planet radii
  vec4 uLights[4];     // [3]: the hearth in the house's room (xyz, w: reach in m), for the room's own glow. [0]: the plane of
                       // the room mirror this pass is drawn for (pass 3: xyz its normal, w: so that dot(P, xyz) + w is the height
                       // over the glass); [1]: the same plane in the main view, [2].x: 1 if that mirror's picture was drawn
  vec4 uLightCol[4];   // [3] rgb. Every local light, the hearth included, is in the Lights buffer below
  vec4 uRipples[8];    // xy: where (x, z), z: when (s), w: strength; rings on the water
  vec4 uPlayer;        // xyz: the walker's feet (grass bends away), w: 1 when walking
  mat4 uPrevViewProj;  // the main camera of the frame before: where a point was on screen when the AO buffer was made
  vec4 uIbl;           // x: the environment map's last mip (roughness 1), y: 1 if the AO buffer may be used in this pass,
                       // z: debug view of the lighting (0 none), w: how much of the sky's light matte surfaces take
  vec4 uGrid;          // the local lights' grid: xy the world (x, z) of its corner, z: 1 / a cell's size (m),
                       // w: 0 by day .. 1 at night: how far the dusk-to-dawn lamps have come on
  vec4 uGrid2;         // x, y: cells along x and z, z: the most lights a fragment loops over, w: 1 if lamps cast shadows
  vec4 uDome2;         // the second island's bubble of air: xyz centre, w: radius
  vec4 uStar;          // x: the star's angular radius, y: 1 in a camera's view, 0 in the environment map (no disc, no
                       // glare: the star is a light of its own), z, w: unused
  mat4 uShadowMat2;    // world -> the second island's shadow map (its own, fitted to it)
  mat4 uShadowMat3;    // world -> the map of the ground round the eye, the right half of the first island's texture
                       // (all zero while the eye is away from that island)
};

layout(binding = 16) uniform sampler2D uLetters;   // the interiors' lettering (lettering.ts): cells of 512 x 64, four across, one string each
layout(binding = 0) uniform sampler2D uNoise;   // 1024x1024 tiling noise: r, g two fbm, b fine grain, a cells (Worley)
#ifndef SHADOW_PASS
layout(binding = 1) uniform sampler2DShadow uShadow;
layout(binding = 13) uniform sampler2DShadow uShadow2;   // the sun's depth over the second island
layout(binding = 18) uniform sampler2D uShadow2Depth;   // the same map read as plain depths (its own sampler: no comparison)
#ifdef FRAGMENT
layout(binding = 7) uniform sampler2D uEnv;            // the sky and the island around us (octahedral), prefiltered: mip = roughness
layout(binding = 8) uniform sampler2D uIrradiance;     // the same, convolved with the cosine lobe (what a matte surface gathers)
layout(binding = 9) uniform sampler2D uBrdfLut;        // split-sum: (N.V, roughness) -> scale and bias of F0
layout(binding = 10) uniform sampler2D uAo;            // last frame's ambient occlusion at half size: r occlusion, g view depth
layout(binding = 12) uniform sampler2D uLampShadow;    // depth as the shadow-casting lamps and the windows see it: six faces each, side by side (lampShadow())
layout(binding = 19) uniform sampler2D uRoomMirror;    // what the room's mirror nearest the eye shows: the room from the eye's mirror image, where the glass is on screen
layout(binding = 17) uniform sampler2D uPrevScene;      // last frame's picture before the water and the tone curve: what mirrors find their reflections in
layout(binding = 14) uniform samplerCube uEnvCube;      // the same two maps as cube maps (uStar.z = 1: the renderer's comparison mode)
layout(binding = 15) uniform samplerCube uIrradianceCube;

// The local lights (lights.ts; renderer.ts builds both buffers once: the lights never move, and writes each light's
// colour as it is this frame: how far the lamp is on, its flame's unrest, the sky outside a window).
struct LocalLight {
  vec4 posRange;       // xyz, w: where its light has faded to nothing (m; 0: the light is off)
  vec4 colorFlicker;   // rgb now, w: unused
  vec4 dirCone;        // a spot: xyz the way it shines, w: the cosine of its half angle (-2: a point light; -3: a window,
                       // xyz then points into the room)
  vec4 params;         // x: a window's area (m2), y: its place in the shadow atlas (-1: none), z: the radius of what
                       // shines (m), w: a window's second place in the atlas
};
// (The first entries are not lights but the zones' headers, one a zone: posRange: the corner of the zone's grid of
// cells and 1 / a cell's width; colorFlicker: cells along x, y, z and where the grid's cells begin in LightGrid;
// dirCone.x: where the zone's lights begin in this buffer.)
layout(std430, binding = 1) readonly buffer Lights { LocalLight lights[]; };
// The grid: the islands seen from above, cut into square cells. Four words a cell: how many lights reach it (low
// byte; the next byte: how many of those are always lit, which come first), then up to twelve light numbers, a byte
// each, the strongest first. After them come the cells of the rooms' own grids, two words each (localLights()
// below; renderer.ts #makeLights, light-grid.ts).
layout(std430, binding = 2) readonly buffer LightGrid { uint cells[]; };
#endif
#endif

const float PI = 3.14159265;
const float TAU = 6.2831853;
const vec3 DOME_CENTRE = vec3(0.0, -6.0, 0.0);
const float DOME_RADIUS = 96.0;
// Water, per metre: what it absorbs (red first) and the colour it scatters back.
const vec3 WATER_ABSORB = vec3(0.36, 0.19, 0.21);
const vec3 WATER_TINT = vec3(0.004, 0.024, 0.024);

float saturate(float x) { return clamp(x, 0.0, 1.0); }
#ifdef FRAGMENT
// The ink of string `id` of the lettering sheet at p, 0..1 over the string's cell (x along the line, y up). The
// gradients are p's own, so that a neighbouring cell or a jump in `id` does not blur the letters.
const vec2 LETTER_CELL = vec2(0.25, 1.0 / 64.0);
float wordsGrad(float id, vec2 p, vec2 px, vec2 py) {
  if (p.x <= 0.0 || p.x >= 1.0 || p.y <= 0.0 || p.y >= 1.0) return 0.0;
  vec2 cell = vec2(mod(id, 4.0), floor(id / 4.0));
  return textureGrad(uLetters, (cell + vec2(p.x, 1.0 - p.y)) * LETTER_CELL, px * LETTER_CELL, py * LETTER_CELL).r;
}
float words(float id, vec2 p) { return wordsGrad(id, p, dFdx(p), dFdy(p)); }
vec2 inBox(vec2 a, float x0, float y0, float x1, float y1) { return (a - vec2(x0, y0)) / vec2(x1 - x0, y1 - y0); }
float hash11(float p);
// Small print: lines of text `pitch` apart over p (p.y grows up the page, in the same unit as p.x), each
// line whole sentences from the sheet's body lines (lettering.ts, 128 to 151) set one after another, every line
// beginning somewhere else. Far away it greys evenly, as print does (the sheet's own mips).
float smallPrint(vec2 p, float pitch, float seed) {
  float row = floor(p.y / pitch), fy = fract(p.y / pitch);
  float width = pitch * 0.74 * (22.0 / 1.28);                    // the length of one string at this size
  float x = p.x / width + hash11(row * 7.3 + seed * 3.1 + 0.7);
  float id = 128.0 + floor(hash11(floor(x) * 3.1 + row * 5.7 + seed * 11.0 + 0.2) * 23.999);
  vec2 q = vec2(fract(x), (fy - 0.13) / 0.74);
  return wordsGrad(id, q, vec2(dFdx(p.x) / width, dFdx(p.y) / (pitch * 0.74)), vec2(dFdy(p.x) / width, dFdy(p.y) / (pitch * 0.74)));
}
// The sheet's pools, by a number that may run past the first lot of each: brands (32), goods (24), prices and their
// tax lines (16 each), titles (48).
float brandWords(float k) { k = mod(k, 32.0); return k < 16.0 ? 60.0 + k : 144.0 + k; }
float goodsWords(float k) { k = mod(k, 24.0); return k < 8.0 ? 76.0 + k : 168.0 + k; }
float priceWords(float k) { k = mod(k, 16.0); return k < 8.0 ? 16.0 + k : 184.0 + k; }
float taxWords(float k) { k = mod(k, 16.0); return k < 8.0 ? 24.0 + k : 192.0 + k; }
float titleWords(float k) { k = mod(k, 48.0); return k < 16.0 ? 84.0 + k : 192.0 + k; }
#endif
float hash11(float p) { p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
vec2 hash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}
vec3 hash33(vec3 p3) {
  p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yxz + 33.33);
  return fract((p3.xxy + p3.yxx) * p3.zyx);
}
float hash13(vec3 p3) {
  p3 = fract(p3 * 0.1031);
  p3 += dot(p3, p3.zyx + 31.32);
  return fract((p3.x + p3.y) * p3.z);
}
mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }

// The wind as the foliage feels it at p: a travelling wave of gusts on top of the frame's strength.
vec2 windAt(vec3 p) {
  float t = uEye.w;
  float along = dot(p.xz, uWind.xy);
  float wave = sin(along * 0.21 - t * 1.3) + 0.6 * sin(along * 0.47 - t * 2.1 + p.y * 0.3) + 0.3 * sin(dot(p.xz, uWind.yx * vec2(1.0, -1.0)) * 0.6 + t * 1.7);
  return uWind.xy * (0.25 + uWind.z) * (0.55 + 0.45 * wave);
}

// Roughly how high the ground is at p (the meadow, the tree's mound, nothing over the lake): for things that fly.
float groundApprox(vec2 p) {
  vec2 d = p - vec2(-27.0, -21.0);
  return (1.3 + 5.2 * exp(-dot(d, d) / 220.0)) * smoothstep(15.0, 22.0, length(p));
}

#if defined(FRAGMENT) && !defined(SHADOW_PASS)
// The sun's shadow: four hardware-filtered comparisons on a rotated cross.
int aptZone(vec3 P);
// The sun's shadow in a room, where it draws the windows on the floor: the star is a disc, so the edge of a patch of
// sun is the wider the further the bar or the frame that casts it is from where it falls (crisp at the sill, a
// hand wide across the room). As for the lamps (lampShadow below): look round for what is in the way and how far
// off, then count how much of a disc of the width that follows is in the open. `s`: P in the second island's map.
float sunShadowSoft(vec3 s) {
  float size = float(textureSize(uShadow2, 0).x), texel = 1.0 / size;
  // (the map's box is 80 m wide and 239 m deep: renderer.ts)
  float blockers = 0.0, sum = 0.0;
  for (int i = 0; i < 3; i++) {
    float a = float(i) * 2.399963 + 0.4, r = sqrt((float(i) + 0.5) / 3.0) * 3.0;
    vec4 z = textureGather(uShadow2Depth, s.xy + r * texel * vec2(cos(a), sin(a)));
    vec4 hit = step(z, vec4(s.z - 0.0005));
    blockers += dot(hit, vec4(1.0));
    sum += dot(hit, z);
  }
  if (blockers < 0.5) return 1.0;
  if (blockers > 11.5) return 0.0;
  float width = clamp((s.z - sum / blockers) * 239.0 * uStar.x * size / 80.0, 0.7, 3.5) * texel;
  float lit = 0.0;
  for (int i = 0; i < 4; i++) {
    float a = float(i) * 2.399963 + 1.1, r = sqrt((float(i) + 0.5) / 4.0) * width;
    lit += texture(uShadow2, vec3(s.xy + r * vec2(cos(a), sin(a)), s.z - 0.0003));
  }
  return lit * 0.25;
}
float sunShadow(vec3 p, vec3 n) {
  // (By night there is no sun to be hidden from: shade() gives it no light on top of the islands.)
  if (uSunDir.y < -0.06 && p.y > -3.0) return 1.0;
  // The second island has a shadow map of its own: tighter, so its texels are finer.
  vec3 s2 = (uShadowMat2 * vec4(p + n * 0.08, 1.0)).xyz;
  if (s2.x > 0.0 && s2.x < 1.0 && s2.y > 0.0 && s2.y < 1.0 && s2.z < 1.0) {
    if (uPass.z > 0.5 && aptZone(p) > 0) return sunShadowSoft(s2);
    float texel2 = 1.0 / float(textureSize(uShadow2, 0).x);
    float a2 = hash12(gl_FragCoord.xy) * TAU;
    vec2 o2 = vec2(cos(a2), sin(a2)) * texel2 * 1.9;
    float z2 = s2.z - 0.0003;   // (7 cm: more and a ceiling a hand under its roof counts as in the sun)
    return 0.25 * (texture(uShadow2, vec3(s2.xy + o2, z2)) + texture(uShadow2, vec3(s2.xy - o2, z2))
                 + texture(uShadow2, vec3(s2.xy + vec2(-o2.y, o2.x), z2)) + texture(uShadow2, vec3(s2.xy - vec2(-o2.y, o2.x), z2)));
  }
  // How much nearer the sun something must be to count as in the way (the maps are 439 m deep): a hand's width on
  // what faces the sun, so that a hen, a fern or a deer's legs throw their shadows and nothing lit floats over its
  // own; more the more the light skims the surface, where one texel of a map spans a long way in depth.
  float c = saturate(dot(normalize(n), uSunDir.xyz));
  float skim = sqrt(1.0 - c * c) / max(c, 0.05);
  vec2 texel = 1.0 / vec2(textureSize(uShadow, 0));
  float a = hash12(gl_FragCoord.xy) * TAU;
  vec2 turn = vec2(cos(a), sin(a));
  // The first island has two maps side by side in one texture: the whole island (8 cm a texel), and the forty
  // metres round where the eye looks (2 cm: renderer.ts), which answers wherever it reaches. Towards its border
  // the two are blended, so that no line shows where the fine shadows end.
  vec3 q = (uShadowMat3 * vec4(p + n * 0.04, 1.0)).xyz;
  float fine = q.z > 0.0 && q.z < 1.0 ? saturate((min(min(q.x - 0.5, 1.0 - q.x) * 2.0, min(q.y, 1.0 - q.y)) - 0.004) / 0.06) : 0.0;
  float near = 1.0;
  if (fine > 0.0) {
    vec2 o = turn * texel * 1.7;
    float z = q.z - (0.02 + min(0.045 * skim, 0.2)) / 439.0;
    near = 0.25 * (texture(uShadow, vec3(q.xy + o, z)) + texture(uShadow, vec3(q.xy - o, z))
                 + texture(uShadow, vec3(q.xy + vec2(-o.y, o.x), z)) + texture(uShadow, vec3(q.xy - vec2(-o.y, o.x), z)));
    if (fine >= 1.0) return near;
  }
  vec3 s = (uShadowMat * vec4(p + n * 0.16, 1.0)).xyz;
  if (s.x < 0.0 || s.x > 0.5 || s.y < 0.0 || s.y > 1.0 || s.z > 1.0) return mix(1.0, near, fine);
  vec2 o = turn * texel * 1.9;   // (a wide penumbra: the star is a large disc)
  float z = s.z - (0.07 + min(0.17 * skim, 0.5)) / 439.0;
  float sum = texture(uShadow, vec3(s.xy + o, z)) + texture(uShadow, vec3(s.xy - o, z))
            + texture(uShadow, vec3(s.xy + vec2(-o.y, o.x), z)) + texture(uShadow, vec3(s.xy - vec2(-o.y, o.x), z));
  return mix(sum * 0.25, near, fine);
}
float sunShadowHard(vec3 p) {
  vec3 s2 = (uShadowMat2 * vec4(p, 1.0)).xyz;
  if (s2.x > 0.0 && s2.x < 1.0 && s2.y > 0.0 && s2.y < 1.0 && s2.z < 1.0) return texture(uShadow2, vec3(s2.xy, s2.z - 0.0008));
  // (The first island: the fine map of the ground round the eye where it reaches, the whole island's elsewhere.)
  vec3 q = (uShadowMat3 * vec4(p, 1.0)).xyz;
  if (q.x > 0.502 && q.x < 0.998 && q.y > 0.002 && q.y < 0.998 && q.z > 0.0 && q.z < 1.0) return texture(uShadow, vec3(q.xy, q.z - 0.00015));
  vec3 s = (uShadowMat * vec4(p, 1.0)).xyz;
  if (s.x < 0.0 || s.x > 0.5 || s.y < 0.0 || s.y > 1.0 || s.z > 1.0) return 1.0;
  return texture(uShadow, vec3(s.xy, s.z - 0.0005));   // (0.2 m: what stands over a tuft of grass shades it)
}

// The dancing net of light on the lake's bed: sunlight focused by the ripples above. Thin bright filaments from a
// few rounds of trigonometric feedback (no texture, so nothing to see repeating up close), gathered into patches.
float caustics(vec2 p) {
  float t = uEye.w * 0.55;
  vec2 q = mod(p * 2.1 + (texture(uNoise, p * 0.021).rg - 0.5) * 2.0, TAU) - 250.0;
  vec2 i = q;
  float c = 1.0;
  for (int n = 0; n < 4; n++) {
    float tt = t * (1.0 - 3.5 / float(n + 1));
    i = q + vec2(cos(tt - i.x) + sin(tt + i.y), sin(tt - i.y) + cos(tt + i.x));
    c += 1.0 / length(vec2(q.x / (sin(i.x + tt) * 200.0), q.y / (cos(i.y + tt) * 200.0)));
  }
  c = 1.17 - pow(c / 4.0, 1.4);
  float patches = 0.45 + 1.1 * texture(uNoise, p * 0.037 + t * 0.013).g;
  return pow(abs(c), 8.0) * patches * 3.0;
}

struct Surface {
  vec3 albedo;
  vec3 N;
  float rough;          // perceptual roughness: the microfacets' GGX width is its square
  float ao;
  float translucency;   // petals, leaves and grass let the sun through
  float f0;             // reflectance at normal incidence of a dielectric (0.04: most things; water 0.02)
};

// What shade() takes besides the Surface (see the top of this file). Set them before the call.
float gMetal = 0.0;
float gSpecOcc = 1.0;
vec3 gEmissive = vec3(0.0);
vec3 gGeomN = vec3(0.0);
float gSsao = 1.0;
float gReflections = 1.0;
// The coverage view (debug view 20, at the end of shade()): a material calls markTextured() once it has given the
// surface all four procedural maps (albedo variation, a roughness that follows it, normal detail, occlusion). What
// has not shows magenta there, what has shows green; markEmissive() is for what only gives off light (grey).
// How much of the sky's light a surface sees (1 in the open). Rooms set it low: indoors the light comes from the
// lamps and through the windows, not from a sky all around.
float gSky = 1.0;
// Cloth: the colour of the sheen its fuzz gives (zero: none) and how wide that sheen spreads from the glancing angle
// (0.3 a tight satin .. 0.8 terry). The lobe is Estevez and Kulla's "Charlie" distribution (2017), made for cloth:
// brightest where the light skims the surface, the opposite of a polished thing's highlight.
vec3 gSheen = vec3(0.0);
float gSheenRough = 0.6;
float gTextured = 0.0;
void markTextured() { gTextured = 1.0; }
void markEmissive() { gTextured = 2.0; }

// The sun is a disc, not a point: it widens every highlight by about its angular radius, which also keeps the
// smoothest surfaces from focusing it into one pixel.
const float SUN_SPREAD = 0.011;
// No highlight is allowed more than this many times its light's colour: beyond it the screen is white anyway, and a
// single-pixel glint that bright would only feed the bloom a flickering star.
const float SPEC_MAX = 5.0;

// The microfacet BRDF's parts. a2 is the fourth power of the perceptual roughness.
float distributionGGX(float NdotH, float a2) {
  float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / (PI * d * d + 1e-7);
}
// (The old name, for whoever calls it: a is roughness squared.)
float ggx(float NdotH, float a) { return distributionGGX(NdotH, a * a); }
// Smith's shadowing and masking for GGX, height-correlated, with the BRDF's 1 / (4 N.L N.V) folded in.
float visibilitySmith(float NdotL, float NdotV, float a2) {
  float gv = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
  float gl = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
  return 0.5 / (gv + gl + 1e-5);
}
vec3 fresnelSchlick(vec3 F0, float VdotH) {
  float f = 1.0 - VdotH;
  float f2 = f * f;
  return F0 + (1.0 - F0) * (f2 * f2 * f);
}

// A cloth's sheen towards V from a light in direction L, per unit of gSheen and of the light's colour, N.L included.
float sheenLight(vec3 N, vec3 V, vec3 L) {
  float NdotL = saturate(dot(N, L)), NdotV = abs(dot(N, V)) + 1e-4, NdotH = saturate(dot(N, normalize(L + V)));
  float inv = 1.0 / gSheenRough;
  float D = (2.0 + inv) * pow(max(1.0 - NdotH * NdotH, 1e-4), 0.5 * inv) / TAU;
  // (Neubelt and Pettineo's visibility for cloth, 2013: no shadowing term that would darken the rim)
  return min(D / (4.0 * (NdotL + NdotV - NdotL * NdotV)) * PI * NdotL, 2.0);
}

// The specular light a surface sends towards V from a light in direction L, per unit of the light's colour, N.L
// included. Light colours here are irradiance / PI (so that a white matte surface facing the light shows exactly the
// light's colour), which is why the lobe is multiplied by PI. `a` is roughness squared. F comes back for the diffuse
// part, which gets what was not reflected.
vec3 specularLight(vec3 N, vec3 V, vec3 L, float a, vec3 F0, out vec3 F) {
  vec3 H = normalize(L + V);
  float NdotL = saturate(dot(N, L));
  float NdotV = abs(dot(N, V)) + 1e-4;
  float a2 = a * a;
  F = fresnelSchlick(F0, saturate(dot(V, H)));
  return min(F * (distributionGGX(saturate(dot(N, H)), a2) * visibilitySmith(NdotL, NdotV, a2) * PI * NdotL), vec3(SPEC_MAX));
}

// The environment maps are stored unfolded, as octahedral maps: the sphere of directions is pushed onto an
// octahedron (divide by |x| + |y| + |z|), whose upper half is laid flat as a diamond in the middle of a square and
// whose lower half is folded out into the four corners. One 2D lookup, where a cube map lookup costs several times
// as much through Twilight, and no seams between faces to hide.
// The square's outermost texels have their centres exactly on its border (the map is baked stretched by half a texel
// all round), because the border is where the fold-out meets itself: a lookup can then clamp there and still be
// continuous. `texels`: the size of the mip that is read.
vec2 octUv(vec3 d, float texels) {
  d /= abs(d.x) + abs(d.y) + abs(d.z);
  vec2 o = d.y >= 0.0 ? d.xz : (1.0 - abs(d.zx)) * vec2(d.x >= 0.0 ? 1.0 : -1.0, d.z >= 0.0 ? 1.0 : -1.0);
  return 0.5 + o * (0.5 - 0.5 / texels);
}
vec3 envLookup(vec3 d, float lod) { if (uStar.z > 0.5) return textureLod(uEnvCube, d, lod).rgb; return textureLod(uEnv, octUv(d, float(textureSize(uEnv, 0).x) * exp2(-lod)), lod).rgb; }
vec3 irradianceLookup(vec3 d) { if (uStar.z > 0.5) return textureLod(uIrradianceCube, d, 0.0).rgb; return textureLod(uIrradiance, octUv(d, float(textureSize(uIrradiance, 0).x)), 0.0).rgb; }

// The BRDF integrated over the hemisphere, as a scale and a bias of F0 (the "split sum"). On High from the table the
// renderer bakes (ibl-brdf.frag); on Low from a fitted curve (Karis, 2014).
vec2 envBrdf(float NdotV, float rough) {
  if (uPass.z > 0.5) return textureLod(uBrdfLut, vec2(NdotV, rough), 0.0).rg;
  vec4 r = rough * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
  float a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
  return vec2(-1.04, 1.04) * a004 + r.zw;
}

// Last frame's ambient occlusion where P was on screen then. The buffer has half the screen's size: of the four
// texels around the point only those at the point's own depth count, so that a branch in front of a far lawn takes
// none of the lawn's occlusion and leaves no halo on it.
float screenAo(vec3 P) {
  vec4 c = uPrevViewProj * vec4(P, 1.0);
  if (c.w <= 0.0) return 1.0;
  vec2 uv = c.xy / c.w * 0.5 + 0.5;
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return 1.0;
  vec2 size = vec2(textureSize(uAo, 0));
  vec2 t = uv * size - 0.5;
  vec2 f = fract(t);
  vec2 corner = (floor(t) + 1.0) / size;
  vec4 ao = textureGather(uAo, corner, 0), z = textureGather(uAo, corner, 1);
  vec4 w = vec4((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));   // textureGather's order
  w *= 1.0 - smoothstep(0.02, 0.07, abs(z - c.w) / c.w);
  float sum = w.x + w.y + w.z + w.w;
  // Nothing at this depth (the point was hidden, or off screen): no occlusion known. Fade towards that at the screen's edge.
  vec2 edge = smoothstep(vec2(0.0), vec2(0.03), uv) * smoothstep(vec2(1.0), vec2(0.97), uv);
  return sum > 0.02 ? mix(1.0, dot(ao, w) / sum, edge.x * edge.y) : 1.0;
}

// What a mirror at P shows along R, looked up in the frame before: the ray is marched across last frame's picture
// (whose depths the AO buffer keeps) until it passes behind something drawn there. rgb: what it met; a: how far to
// trust it (0 where the ray left the screen or went behind something without meeting it: only what was on screen can
// be mirrored this way, so whoever calls keeps something for the rest).
vec4 screenReflection(vec3 P, vec3 R) {
  float t = 0.05, before = 0.0;
  for (int i = 0; i < 36; i++) {
    vec4 c = uPrevViewProj * vec4(P + R * t, 1.0);
    if (c.w <= 0.05) break;
    vec2 uv = c.xy / c.w * 0.5 + 0.5;
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0) break;
    float behind = c.w - textureLod(uAo, uv, 0.0).g;
    if (behind > 0.0) {
      if (behind > 0.25 + 0.12 * t) break;       // (it went behind a thing rather than into it: nothing known)
      // Between the last step and this one: halve the interval a few times.
      float lo = before, hi = t;
      for (int k = 0; k < 5; k++) {
        float mid = 0.5 * (lo + hi);
        vec4 m = uPrevViewProj * vec4(P + R * mid, 1.0);
        if (m.w - textureLod(uAo, m.xy / m.w * 0.5 + 0.5, 0.0).g > 0.0) hi = mid; else lo = mid;
      }
      vec4 h = uPrevViewProj * vec4(P + R * hi, 1.0);
      vec2 at = h.xy / h.w * 0.5 + 0.5;
      vec2 edge = smoothstep(vec2(0.0), vec2(0.06), at) * smoothstep(vec2(1.0), vec2(0.94), at);
      return vec4(textureLod(uPrevScene, at, 0.0).rgb, edge.x * edge.y);
    }
    before = t;
    t = t * 1.16 + 0.03;
  }
  return vec4(0.0);
}

// A contact shadow: what the shadow maps are too coarse for, the dark line where a chair's leg meets the floor or a
// cup the table. A short ray from P towards the light is marched across the depths of the frame before (the AO
// buffer keeps them): where it passes just behind something drawn there, the light is hidden. 1 lit .. 0 hidden.
float contactShadow(vec3 P, vec3 N, vec3 L, float reach) {
  if (uIbl.y < 0.5 || uPass.z < 0.5) return 1.0;
  vec4 c0 = uPrevViewProj * vec4(P, 1.0);
  if (c0.w <= 0.05) return 1.0;
  // (How finely the half-size buffer knows a depth here: a surface seen at a slant must not shadow itself.)
  float slack = 0.012 + 0.004 * c0.w + 2.5 * fwidth(c0.w);
  float dither = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  vec3 from = P + N * (0.006 + 0.003 * c0.w);
  float lit = 1.0;
  for (int i = 0; i < 6; i++) {
    float t = reach * (float(i) + 0.35 + 0.65 * dither) / 6.0;
    vec4 c = uPrevViewProj * vec4(from + L * t, 1.0);
    vec2 uv = c.xy / c.w * 0.5 + 0.5;
    if (c.w <= 0.05 || uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0) break;
    float behind = c.w - textureLod(uAo, uv, 0.0).g;
    // (behind something thin enough to be a thing standing here, not a wall a metre nearer the eye)
    if (behind > slack && behind < 0.1 + 0.6 * t) lit = min(lit, 0.15 + 0.85 * t / reach);
  }
  return lit;
}

// A bump map without tangents (Mikkelsen, 2010): N tilted by the slope, as the screen sees it, of a height field h
// that the material computes; `scale` is the relief's depth in metres per unit of h.
vec3 bumpNormal(vec3 P, vec3 N, float h, float scale) {
  vec3 dpx = dFdx(P), dpy = dFdy(P);
  vec3 r1 = cross(dpy, N), r2 = cross(N, dpx);
  float det = dot(dpx, r1);
  vec3 grad = sign(det) * (dFdx(h) * r1 + dFdy(h) * r2);
  return normalize(abs(det) * N - scale * grad);
}

// -- local lights ----------------------------------------------------------------------------------------------
// Lanterns, street lamps, lit windows: there are a couple of hundred, each reaching a few metres. They are static and
// near the ground, so the renderer sorts them once into a grid over the islands (seen from above): a fragment looks
// up its cell and loops over the few lights listed there, not over all of them.

// (A home's lamps are on whenever it is dark outside and switched off by day, when the windows light the room:
// zones 1 to 10 but the lobby. The renderer works out how far each lamp is on; the lamps' shades ask here.)
float homeLamps() { return 1.0 - smoothstep(0.25, 0.6, uSunColor.w); }
bool homeZone(int zone) { return zone >= 1 && zone <= 10 && zone != 3; }
// Inverse-square falloff from a source the size of a lamp (so it stays finite up close), brought smoothly to zero at
// the light's range by a window (Karis, 2013). At 1 m a light shows about half its colour on a white surface.
float lightFalloff(float r2, float range) {
  float w = saturate(1.0 - r2 * r2 / (range * range * range * range));
  return w * w / (r2 + 1.0);
}

// (renderer.ts: a face's size in texels, how many lamps' cubes lie side by side in the atlas, the faces' near plane.)
const float LAMP_TILE = 256.0, LAMP_COLUMNS = 4.0, LAMP_ROWS = 12.0, LAMP_NEAR = 0.28;

// A shadow-casting lamp's shadow at P, 1 lit .. 0 hidden. `v`: from the lamp to P; N: the surface's normal there;
// `source`: the radius of what shines. Each lamp has six depth maps, the faces of a cube round it, side by side in
// the atlas (LAMP_COLUMNS cubes to a row); a face has a border of two texels beyond its 90 degrees.
//
// A lamp is not a point: the further a thing stands from what its shadow falls on, the wider the shadow's edge (a
// chair's leg on the floor is crisp, the lamp shade's rim on the far wall is not). Percentage-closer soft shadows
// (Fernando, 2005): first look around for what stands in the way and how far from the lamp it is on average, which
// says how wide the penumbra is here; then count how much of a disc of that width is in the open. `taps`: looks
// per step, four texels each (0: a lesser lamp, which gets three looks and no search).
//
// All of it happens on the one face P's ray leaves the cube through (a disc that reaches the face's edge is held at
// the edge). The surface is taken for a plane through P, and a plane's depth in a perspective camera's map is linear
// across the map: what counts as "in the way" at each texel is measured from that plane, so a floor the lamp sees
// at a slant does not shadow itself.
float lampShadow(vec3 v, vec3 N, float slot, float range, float source, int taps) {
  vec3 a = abs(v);
  float axis = max(a.x, max(a.y, a.z));
  // The face (GL's order: +x, -x, +y, -y, +z, -z) and its camera's right and up, as the renderer drew it.
  float face;
  vec3 R, U, F;
  if (a.x >= a.y && a.x >= a.z) { face = v.x > 0.0 ? 0.0 : 1.0; F = vec3(sign(v.x), 0.0, 0.0); R = vec3(0.0, 0.0, -F.x); U = vec3(0.0, -1.0, 0.0); }
  else if (a.y >= a.z) { face = v.y > 0.0 ? 2.0 : 3.0; F = vec3(0.0, sign(v.y), 0.0); R = vec3(1.0, 0.0, 0.0); U = vec3(0.0, 0.0, F.y); }
  else { face = v.z > 0.0 ? 4.0 : 5.0; F = vec3(0.0, 0.0, sign(v.z)); R = vec3(F.z, 0.0, 0.0); U = vec3(0.0, -1.0, 0.0); }
  const float FIT = (LAMP_TILE - 4.0) / LAMP_TILE;
  vec2 origin = vec2(mod(slot, LAMP_COLUMNS) * 6.0 + face, floor(slot / LAMP_COLUMNS)) * LAMP_TILE;
  vec2 centre = origin + (0.5 + 0.5 * FIT * vec2(dot(v, R), dot(v, U)) / axis) * LAMP_TILE;
  vec2 atlas = 1.0 / (vec2(LAMP_COLUMNS * 6.0, LAMP_ROWS) * LAMP_TILE);
  // The depth the map holds for something `axis` along the face's axis, a texel's width at P, and the plane's
  // depth from texel to texel (nothing steeper than a plane seen at 80 degrees: beyond that the map knows too little).
  float k = range / (range - LAMP_NEAR);
  float depth0 = k - k * LAMP_NEAR / axis;
  float texel = axis * 2.0 / (FIT * LAMP_TILE);
  float perMetre = k * LAMP_NEAR / (axis * axis);
  // (A lesser lamp's looks are few: it keeps a wider margin.)
  float bias = perMetre * (taps == 0 ? 0.014 + 2.5 * texel : 0.008 + 1.5 * texel);
  float c = dot(N, v);
  vec2 slope = abs(c) > 0.02 * axis ? -k * LAMP_NEAR * vec2(dot(N, R), dot(N, U)) / c * (2.0 / (FIT * LAMP_TILE)) : vec2(0.0);
  slope = clamp(slope, vec2(-5.0 * perMetre * texel), vec2(5.0 * perMetre * texel));
#define LAMP_TAP(at) \
    vec2 t = clamp(at, origin + 1.5, origin + LAMP_TILE - 1.5) - 0.5, b = floor(t), f = t - b; \
    vec4 z = textureGather(uLampShadow, (b + 1.0) * atlas); \
    vec4 plane = depth0 - bias + slope.x * (b.x + vec4(0.5, 1.5, 1.5, 0.5) - centre.x) + slope.y * (b.y + vec4(1.5, 1.5, 0.5, 0.5) - centre.y);
  if (taps == 0) {
    // A lesser lamp: three looks round the point, each four texels blended, turned by a different angle at every
    // pixel: an edge some five texels wide with a fine grain. A plant's shadow thrown large across a room (a texel
    // is a hand wide on the far wall) is then a soft shape, not a staircase of squares or a mottle.
    float turn = TAU * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float lit = 0.0;
    for (int i = 0; i < 3; i++) {
      float ang = turn + float(i) * 2.0943951;
      LAMP_TAP(centre + 2.2 * vec2(cos(ang), sin(ang)))
      lit += dot(step(plane, z), vec4((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y)));
    }
    return lit / 3.0;
  }
  // The looks are few, and laid out the same way at every pixel they show what they are: where a penumbra is
  // wide (a lamp's stand on the sofa beside it) the shadow came out as a mottle of squares. So the layout is turned
  // by a different angle at every pixel, which trades the squares for a fine grain.
  float spin = TAU * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  // (No further than 12 texels: looks scattered wider than that cost more than the softness is worth.)
  float search = clamp(1.6 * source / texel, 2.5, 12.0);
  float n = float(taps), blockers = 0.0, sum = 0.0;
  for (int i = 0; i < taps; i++) {
    float r = sqrt((float(i) + 0.5) / n) * search, ang = float(i) * 2.399963 + spin;
    LAMP_TAP(centre + r * vec2(cos(ang), sin(ang)))
    vec4 hit = step(z, plane);
    blockers += dot(hit, vec4(1.0));
    sum += dot(hit, z);
  }
  if (blockers < 0.5) return 1.0;
  if (blockers > 4.0 * n - 0.5) return 0.0;
  // (the blockers' depth back to metres along the axis; the penumbra's width from similar triangles, in texels)
  float between = k * LAMP_NEAR / (k - sum / blockers);
  float width = clamp(source * (axis - between) / between / texel, 0.8, search);
  // (Only an edge comes this far: it gets a look more, for a smoother grade.)
  float lit = 0.0;
  n += 1.0;
  for (int i = 0; i < taps + 1; i++) {
    float r = sqrt((float(i) + 0.5) / n) * width, ang = float(i) * 2.399963 + spin + 1.3;
    LAMP_TAP(centre + r * vec2(cos(ang), sin(ang)))
    lit += dot(step(plane, z), vec4((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y)));
  }
  return lit / n;
#undef LAMP_TAP
}

// A window's shadow at P, 1 lit .. 0 hidden. `v`: from the window's middle to P; `slots`: its two places in the
// atlas. A pane is a wide source and its shadows are broad and even, so its maps were made smooth once, when they
// were drawn (shaders/lamp-moments.frag): one holds the blurred depth, the other the blurred square of the depth
// (both as fractions of the light's range). Their difference says how unevenly deep the scene is round this
// direction, and Chebyshev's inequality turns that into how much of it can lie nearer the window than P (variance
// shadow maps: Donnelly and Lauritzen, 2006). Two looks, no grain, and nothing for a surface to shadow itself with.
const float WINDOW_FIT = (LAMP_TILE - 20.0) / LAMP_TILE;   // (renderer.ts WINDOW_BORDER)
float windowShadow(vec3 v, vec2 slots, float range) {
  vec3 a = abs(v);
  float axis = max(a.x, max(a.y, a.z)), face;
  vec2 on;
  if (a.x >= a.y && a.x >= a.z) { face = v.x > 0.0 ? 0.0 : 1.0; on = vec2(-sign(v.x) * v.z, -v.y); }
  else if (a.y >= a.z) { face = v.y > 0.0 ? 2.0 : 3.0; on = vec2(v.x, sign(v.y) * v.z); }
  else { face = v.z > 0.0 ? 4.0 : 5.0; on = vec2(sign(v.z) * v.x, -v.y); }
  vec2 t = clamp((0.5 + 0.5 * WINDOW_FIT * on / axis) * LAMP_TILE, vec2(1.5), vec2(LAMP_TILE - 1.5)) - 0.5, b = floor(t), f = t - b;
  vec4 weight = vec4((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));   // textureGather's order
  vec2 atlas = 1.0 / (vec2(LAMP_COLUMNS * 6.0, LAMP_ROWS) * LAMP_TILE);
  vec4 places = vec4(mod(slots, LAMP_COLUMNS) * 6.0 + face, floor(slots / LAMP_COLUMNS)) * LAMP_TILE;
  float mean = dot(textureGather(uLampShadow, (places.xz + b + 1.0) * atlas), weight);
  float gap = axis / range - mean - 0.0015;
  if (gap <= 0.0) return 1.0;
  float square = dot(textureGather(uLampShadow, (places.yw + b + 1.0) * atlas), weight);
  float variance = max(square - mean * mean, 2e-5);
  // (Where two things at different depths both stand in the way, the inequality lets a little light through that
  // is not there: the lowest tenth of its answer is taken for shadow.)
  return smoothstep(0.1, 1.0, variance / (variance + gap * gap));
}

// The rooms one can walk into, as zones (0 everywhere else); lamps carry their zone (lights.ts) and light only it.
// The block of flats (apartments.ts UNITS), by storey and bay: 1 flat 101, 4 flat 102, 3 the lobby; 5 flat 201, 2 flat
// 203, 6 flat 204; 7 flat 301, 8 flat 302. The second island's house (island2.ts): 9 downstairs, 10 upstairs (the
// stairwell belongs to each up to the slab between them). 11: the farmhouse in the hamlet (hamlet.ts). 12: the konbini.
// 13: the mill (mill.ts).
const int BLOCK_ZONE[15] = int[15](1, 1, 4, 4, 3, 5, 5, 2, 2, 6, 7, 7, 7, 8, 8);
int zoneAt(vec3 P) {
  vec3 q = P - vec3(126.0, 2.0, -34.0);
  if (q.x > 2.92 && q.x < 15.08 && q.z > 16.12 && q.z < 20.68) {
    float k = floor(q.y / 3.0), y = q.y - 3.0 * k;
    if (k < 0.0 || k > 2.0 || y < 0.2 || y > 2.95) return 0;
    return BLOCK_ZONE[int(k) * 5 + int(clamp((q.x - 2.8) / 2.48, 0.0, 4.0))];
  }
  if (q.x > -16.32 && q.x < -4.26 && q.z > -12.32 && q.z < -4.15) {
    bool well = q.x > -8.8 && q.x < -7.7 && q.z > -10.25 && q.z < -6.15;
    if (q.y > (well ? 2.9 : 3.42)) return q.y < 5.76 && q.x > -15.14 && q.z > -11.74 ? 10 : 0;
    return q.y > 0.1 && q.y < (well ? 2.9 : 3.02) && q.x < -7.68 && q.z < -5.58 ? 9 : 0;
  }
  // The konbini (island2.ts SHOP): its lamps are its own too.
  if (q.x > 6.2 && q.x < 17.8 && q.z > -11.8 && q.z < -4.07 && q.y > 0.1 && q.y < 3.3) return 12;
  // (The farmhouse stands turned on the first island: into its own frame, x towards its front.)
  vec3 f = P - vec3(-36.0, 2.4535, 32.0);
  vec2 fl = vec2(0.8253 * f.x + 0.5646 * f.z, -0.5646 * f.x + 0.8253 * f.z);
  if (abs(fl.x) < 2.06 && abs(fl.y) < 2.96 && f.y > 0.2 && f.y < 2.5) return 11;
  // The mill on the stream (mill.ts), in its own frame: x downstream, z into the hut; the pit under its floor too.
  vec3 m = P - vec3(32.008, 0.0, 21.7411);
  vec2 ml = vec2(0.87652 * m.x + 0.48136 * m.z, -0.48136 * m.x + 0.87652 * m.z);
  if (abs(ml.x) < 1.48 && ml.y > 1.47 && ml.y < 5.43 && P.y > 0.45 && P.y < 3.72) return 13;
  return 0;
}

// (A fragment asks for its zone in several places, always for its own point: the answer is kept.)
int gZone = -1;
int aptZone(vec3 P) {
  if (gZone < 0) gZone = zoneAt(P);
  return gZone;
}

// How many lights the last localLights() found listed for its cell (for the debug view of the grid).
float gCellLights = 0.0;

// The light of the lamps around P on a surface: the same BRDF as for the sun. `diffuse` and `F0` are the matte and
// the mirror colour, `a` the roughness squared, `multi` the multiple-scattering factor (1 will do), `occlusion` and
// `specOcc` what shade() uses for the sky. For materials that do their own lighting (the lake): shade() calls this.
vec3 localLights(vec3 P, vec3 N, vec3 V, vec3 diffuse, vec3 F0, float a, vec3 multi, float occlusion, float specOcc, float translucency) {
  // (The face P lies on, as it is in the mesh and so in the lamps' depth maps: not the shading normal.)
  vec3 Ng = cross(dFdx(P), dFdy(P));
  Ng = dot(Ng, Ng) > 0.0 ? normalize(Ng) * (dot(Ng, N) < 0.0 ? -1.0 : 1.0) : N;
  // Indoors a lamp lights only its own room, and the lamps outside do not reach in. A room's lamps are not in the
  // grid over the islands: they stand together in the buffer (`first`), and the room has a grid of its own, in three
  // dimensions, whose cells are half a metre wide (light-grid.ts). A cell lists the lights that can reach it and
  // are in sight of it: its windows, then its lamps that are always on, then a home's lamps (off by day), four bits
  // each, counted from `first`. So a fragment asks only the lights of its own corner of its own room.
  int zone = aptZone(P);
  int most = int(uGrid2.z), first = 0, begin = 0, count = 0, cell = 0;
  uint w0 = 0u, w1 = 0u;
  if (zone > 0) {
    vec4 corner = lights[zone].posRange, grid = lights[zone].colorFlicker;
    first = int(lights[zone].dirCone.x);
    ivec3 size = ivec3(grid.xyz);
    ivec3 c = clamp(ivec3((P - corner.xyz) * corner.w), ivec3(0), size - 1);
    int at = int(grid.w) + ((c.z * size.y + c.y) * size.x + c.x) * 2;
    w0 = cells[at];
    w1 = cells[at + 1];
    int panes = int(w0 & 15u);
    count = panes + int((w0 >> 4) & 15u);
    // (In full daylight a home's lamps are off and left unread; by night the windows are dark panes and skipped.)
    if (homeLamps() > 0.0) count += int((w0 >> 8) & 15u);
    if (uSunColor.w < 0.03) begin = panes;
    gCellLights = float(count - begin);
    most = most > 0 ? 14 : 0;
  } else {
    vec2 g = (P.xz - uGrid.xy) * uGrid.z;
    if (g.x < 0.0 || g.y < 0.0 || g.x >= uGrid2.x || g.y >= uGrid2.y) return vec3(0.0);
    cell = (int(g.y) * int(uGrid2.x) + int(g.x)) * 8;
    uint head = cells[cell];
    count = int(head & 255u);
    gCellLights = float(count);
    // By day only the lights that are always lit (they come first in the list).
    if (uGrid.w <= 0.0) count = int((head >> 8) & 255u);
  }
  vec3 sum = vec3(0.0);
  int used = 0;
  int contacts = 0;
  float lampShade = zone == 3 || zone == 12 ? 1.0 - smoothstep(0.45, 0.7, uSunColor.w) : 1.0;   // (the lobby, the shop)
  bool shadows = uGrid2.w > 0.5;
  float best = 0.0, bestSize = 0.0;
  vec3 day = vec3(0.0), bounce = vec3(0.0), bestSky = vec3(0.0), bestAt = vec3(0.0);
  vec4 key = vec4(0.0, 0.0, 0.0, -1.0), keyFrom = vec4(0.0);
  vec2 keyMap = vec2(-1.0);
  for (int i = begin; i < count && used < most; i++) {
    uint at = zone > 0 ? uint(first) + ((i < 5 ? w0 >> (12 + 4 * i) : w1 >> (4 * (i - 5))) & 15u)
                       : (cells[cell + 1 + (i >> 2)] >> ((i & 3) * 8)) & 255u;
    int rank = used++;
    vec4 posRange = lights[at].posRange;
    vec3 d = posRange.xyz - P;
    float r2 = dot(d, d);
    float range = posRange.w;
    if (r2 >= range * range) continue;
    vec4 params = lights[at].params;
    vec4 colorFlicker = lights[at].colorFlicker, dirCone = lights[at].dirCone;
    vec3 L = d * inversesqrt(r2 + 1e-4);
    vec3 glow = colorFlicker.rgb;
    if (dirCone.w < -2.5) {
      // A window: a patch of the sky as bright as the sky outside it is on average, shining into the room as any
      // matte patch does (most straight in, nothing sideways); from close to it fills half of what one sees.
      used--;   // (it is not one of the lamps counted and ranked)
      float out_ = dot(-L, dirCone.xyz);
      float w = saturate(1.0 - r2 * r2 / (range * range * range * range));
      float reach = w * w * params.x / (PI * r2 + params.x);
      // What its light does after it has landed: walls, ceiling and floor send a good part of it on, to everything
      // in the room from every side. (Only the windows in sight of this corner are listed: a room without one stays dim.)
      bounce += glow * reach;
      if (out_ <= 0.0) continue;
      float NdotW = dot(N, L);
      float give = reach * out_ * (saturate((NdotW + 0.12) / 1.12) + translucency * 0.6 * saturate(0.4 - NdotW));
      if (give <= 0.0005) continue;
      // Each window has its own shadow, a very soft one: the pane is a wide source.
      if (params.y >= 0.0 && shadows) give *= windowShadow(-d, params.yw, range);
      // (As bright as the sky outside it, which the renderer has put into its colour: the picture's exposure
      // follows the room, composite.frag. The eye in a room takes the window's light for white: cooler than the
      // sun's, with none of the sky's blue left.)
      vec3 sky = glow * vec3(1.0, 0.985, 0.96);
      day += sky * give;
      // (The window that gives most here is the one mirrored in a polished floor.)
      if (give > best) { best = give; bestSky = sky; bestAt = d; bestSize = params.z; }
      continue;
    }
    float power = lightFalloff(r2, range);
    // A spot's cone, with a soft edge a third of the way in.
    if (dirCone.w > -1.5) power *= smoothstep(dirCone.w, mix(dirCone.w, 1.0, 0.35), dot(-L, dirCone.xyz));
    if (power <= 0.0) continue;
    float NdotL = dot(N, L);
    // The lamp's glass is a hand wide: its light wraps a little around an edge. Thin things let some through.
    float lambert = saturate((NdotL + 0.12) / 1.12) + translucency * 0.45 * saturate(0.3 - NdotL);
    // (What faces away from a lamp has nothing from it, and no shadow to look for.)
    if (lambert <= 0.0) continue;
    // (a room's strongest lamp whose shadow map is not drawn yet throws contact shadows at least: things stand in
    // its light, not on it)
    if (zone > 0 && params.y < 0.0 && contacts++ < 1 && gSsao > 0.5 && NdotL > 0.0) power *= contactShadow(P, N, L, min(0.2, 0.4 * sqrt(r2)));
    // The highlight only for the two strongest lamps of the cell (they come first), and not on leaves and grass:
    // further lamps add their matte light alone. (A lamp is a small sphere: close to, it widens the highlight.)
    vec3 F = F0, spec = vec3(0.0);
    if (rank < 2 && translucency < 0.2 && power > 0.0) spec = specularLight(N, V, L, min(a + 0.08 * inversesqrt(r2 + 0.02), 1.0), F0, F) * multi;
    if (gSheen.r + gSheen.g + gSheen.b > 0.0) spec += gSheen * sheenLight(N, V, L);
    vec3 gives = glow * power * (diffuse * (1.0 - F) * lambert * occlusion + spec * specOcc);
    // Its shadow, unless what it gives here is too little to see one in, or the day has drowned it (a shop's lamps
    // by day). P is moved off its face before the look, by about two and a half of the map's texels there: a
    // rounded cushion's facets then do not shadow one another, which showed as dark blots on cloth. The strongest
    // lamp that reaches P (they come strongest first) is kept for the one soft look below; the others get a plain one.
    if (params.y >= 0.0 && shadows && lampShade > 0.0 && power * lambert * max(glow.r, max(glow.g, glow.b)) > 0.03) {
      // (... and by up to three times that where the lamp's light only skims the face: there a texel of the map
      // spans a long way along it.)
      float facing = abs(dot(Ng, L));
      vec3 from = -d + Ng * (0.012 + 0.022 * sqrt(r2)) * (3.0 - 2.0 * facing);
      // (Where the light only skims the face a texel of the map spans more of it than the map can tell apart, and
      // what it says there is a mottle. The little light a face takes at that angle it is given unshadowed.)
      float sure = lampShade * smoothstep(0.03, 0.15, facing);
      if (key.w < 0.0) { key = vec4(gives, sure); keyFrom = vec4(from, range); keyMap = params.yz; continue; }
      gives *= mix(1.0, lampShadow(from, Ng, params.y, range, params.z, 0), sure);
    }
    sum += gives;
  }
  // The one lamp whose shadow is looked for with its penumbra (lampShadow()'s dearest way), by night; by day, when
  // the windows have had theirs, it gets a plain one like the rest.
  if (key.w >= 0.0) sum += key.rgb * mix(1.0, lampShadow(keyFrom.xyz, Ng, keyMap.x, keyFrom.w, keyMap.y, best > 0.0 ? 0 : 2), key.w);
  if (best > 0.0) {
    // The day through the windows: its matte light is summed above, window by window. The highlight is the
    // brightest window's.
    float r2 = dot(bestAt, bestAt);
    vec3 L = bestAt * inversesqrt(r2 + 1e-4);
    vec3 F = F0, spec = vec3(0.0);
    if (translucency < 0.2) spec = specularLight(N, V, L, min(a + bestSize * inversesqrt(r2 + 0.02), 1.0), F0, F) * multi * (best / max(dot(N, L), 0.05));
    if (gSheen.r + gSheen.g + gSheen.b > 0.0) spec += gSheen * sheenLight(N, V, L) * (best / max(dot(N, L), 0.05));
    sum += diffuse * (1.0 - F) * day * occlusion + bestSky * spec * specOcc;
  }
  // (The light that has bounced about the room: soft, a little warmer than the window's for the wood and the cloth
  // it came off, and kept out of corners and from under things twice over.)
  sum += diffuse * bounce * vec3(0.34, 0.325, 0.30) * occlusion * occlusion;
  return sum;
}

// Sun (key), planetshine (fill), the sky and the ground around (image-based ambient), the lamps. `shadow` is the sun's.
// The day's second bounce in a room on the second island: where the sun falls through a window on the floor, the
// floor lights the walls and the furniture round the patch with its own colour. Four points of the floor round P are
// asked whether the sun reaches them (the shadow map knows); each lit one is a small warm lamp lying on the floor.
vec3 roomBounce(vec3 P, vec3 N) {
  if (uSunDir.y < 0.03 || uPass.z < 0.5) return vec3(0.0);
  int zone = aptZone(P);
  if (zone == 0 || zone == 11 || zone == 13) return vec3(0.0);
  // (the floor of this storey: the flats', the house's two, the shop's)
  float floorY = zone <= 8 ? 2.46 + 3.0 * floor((P.y - 2.2) / 3.0) : zone == 9 ? 2.14 : zone == 10 ? 5.47 : 2.12;
  // (The rooms are all on the second island: its shadow map answers. The map is a flat projection, so a step across
  // the floor is the same step in the map wherever it is taken: P is carried into the map once, the four points
  // round it by adding.)
  // (Only the room's own floor counts: a point beyond its walls is the street, sunlit but not seen from in here.
  // The zone's box is its grid's: localLights() above.)
  vec4 corner = lights[zone].posRange, grid = lights[zone].colorFlicker;
  vec4 walls = vec4(corner.xz + 0.1, corner.xz + grid.xz / corner.w - 0.1);
  vec3 under = (uShadowMat2 * vec4(P.x, floorY + 0.03, P.z, 1.0)).xyz;
  vec3 alongX = uShadowMat2[0].xyz, alongZ = uShadowMat2[2].xyz;
  float drop = P.y - floorY;
  float sum = 0.0;
  for (int i = 0; i < 4; i++) {
    float a = float(i) * 2.399963 + 0.7, r = i == 0 ? 0.0 : 0.6 + 0.4 * float(i);
    vec2 o = vec2(cos(a), sin(a)) * r;
    vec3 d = vec3(o.x, -drop, o.y);
    float l2 = dot(d, d) + 0.35;
    vec3 dir = d * inversesqrt(l2);
    // (as much as the patch's face is turned to P and P's to the patch; a ceiling sees the whole floor)
    float w = saturate(-dir.y) * saturate(dot(N, dir) * 0.85 + 0.15) / l2;
    vec3 q = under + alongX * o.x + alongZ * o.y;
    vec2 at = P.xz + o;
    if (at.x < walls.x || at.y < walls.y || at.x > walls.z || at.y > walls.w) w = 0.0;
    if (w > 0.002) sum += w * texture(uShadow2, vec3(q.xy, q.z - 0.0012));
  }
  return uSunColor.rgb * saturate(uSunDir.y * 1.5) * vec3(0.34, 0.27, 0.19) * sum * 1.05;
}

vec3 shade(Surface s, vec3 P, vec3 V, float shadow) {
  vec3 N = s.N;
  float NdotV = clamp(dot(N, V), 1e-3, 1.0);
  float rough = clamp(s.rough, 0.06, 1.0);
  float a = rough * rough;
  // Specular anti-aliasing (Tokuyoshi and Kaplanyan, 2019): where the normal changes within a pixel, the pixel as a
  // whole is rougher than its centre. Without this, bumps on glossy things sparkle and crawl.
  vec3 dNx = dFdx(N), dNy = dFdy(N);
  a = sqrt(saturate(a * a + min(0.5 * (dot(dNx, dNx) + dot(dNy, dNy)), 0.18)));
  rough = sqrt(a);

  vec3 F0 = mix(vec3(s.f0), s.albedo, gMetal);
  vec3 diffuse = s.albedo * (1.0 - gMetal);
  float occlusion = s.ao;
  float ssao = 1.0;
  if (uIbl.y > 0.5 && gSsao > 0.0) {
    ssao = mix(1.0, screenAo(P), gSsao);
    // (In a room what is occluded is occluded from everything: lamps and the window's light come from few
    // directions, and furniture must sit on its floor. The occlusion counts for more there.)
    if (aptZone(P) > 0) ssao *= ssao * (0.55 + 0.45 * ssao);
    occlusion *= ssao;
  }
  vec2 ab = envBrdf(NdotV, rough);
  float Ess = max(ab.x + ab.y, 0.05);
  // Light that bounces between microfacets more than once is not lost: rough metals keep their brightness (Kulla and Conty, 2017).
  vec3 multi = 1.0 + F0 * (1.0 / Ess - 1.0);

  // The sun.
  vec3 L = uSunDir.xyz;
  // When the star is below the islands' horizon their own bulk hides it from everything on top of them (the shadow
  // maps cannot say so for the crowns of trees at the rim): night is night up there. The rock below still sees it.
  float NdotL = saturate(dot(N, L));
  float sunUp = P.y > -3.0 ? smoothstep(-0.06, 0.07, uSunDir.y) : 1.0;
  vec3 color = vec3(0.0);
  bool cloth = gSheen.r + gSheen.g + gSheen.b > 0.0;
  // (Nothing of all this for what the sun does not reach: the night, a room's depths, the shade.)
  if (sunUp * shadow > 0.0) {
    // (Close to, the sun's shadow has an edge the map cannot draw: a short ray on the screen finds it.)
    if (shadow > 0.05 && NdotL > 0.0 && gSsao > 0.5) shadow *= contactShadow(P, dot(gGeomN, gGeomN) > 0.0 ? gGeomN : N, L, 0.22);
    vec3 sun = uSunColor.rgb * shadow * sunUp;
    vec3 F;
    vec3 spec = specularLight(N, V, L, min(a + SUN_SPREAD, 1.0), F0, F) * multi;
    // (A highlight is the sun's own image: it needs most of the disc in view. This also keeps the pinholes of light
    // that a shadow map lets through a tiled roof from glittering on a polished floor.)
    color = sun * (diffuse * (1.0 - F) * NdotL + spec * smoothstep(0.3, 0.8, shadow));
    if (cloth) color += sun * gSheen * sheenLight(N, V, L);
    // Light through thin things: strongest looking towards the sun.
    float through = saturate(dot(-N, L)) * 0.6 + pow(saturate(dot(-V, L)), 3.0) * 0.7 + 0.25;
    color += sun * diffuse * s.translucency * through * (1.0 - NdotL * 0.6);
  }

  // Planetshine: the planet fills a fifth of the sky, so its light wraps around. Its mirror image is in the
  // environment map (and left out of the irradiance map: this is that light).
  vec3 Lp = uPlanetDir.xyz;
  float wrap = saturate(dot(N, Lp) * 0.6 + 0.4);
  color += uPlanetColor.rgb * diffuse * wrap * wrap * mix(1.0, occlusion, 0.6);

  // The sky, the planet, the rings and the ground around, from the environment maps.
  vec3 R = reflect(-V, N);
  // A reflection that would have to come from under the real surface (the bump tilted it there) comes from the
  // surface itself, which is not in the map: fade it out.
  float horizon = 1.0;
  if (dot(gGeomN, gGeomN) > 0.0) {
    horizon = saturate(1.0 + 1.2 * dot(R, gGeomN));
    horizon *= horizon;
  }
  // What hides the sky from the surface hides more of it from a wide lobe than a narrow one (Lagarde, 2014).
  float specOcc = saturate(pow(NdotV + occlusion, exp2(-16.0 * rough - 1.0)) - 1.0 + occlusion) * gSpecOcc * horizon;
  // (uIbl.w: the island is a lit haven in the dark, so matte surfaces take only part of the sky's fill; mirrors show the sky as it is.)
  vec3 irradiance = irradianceLookup(N) * uIbl.w * gSky;
  // (A rough surface's lobe leans from the mirror direction towards the normal. A lobe that is wide anyway sees
  // much what the matte part sees: thin rough things drawn many layers deep, and everything rough on Low, skip the
  // second lookup.)
  vec3 radiance = gReflections > 0.5 && (uPass.z > 0.5 || rough < 0.6) ? envLookup(mix(R, N, a * a), rough * uIbl.x) * mix(1.0, uIbl.w, rough) : irradiance;
  // Fresnel for a whole lobe: grazing reflection weakens with roughness. Then single and multiple scattering share
  // the light with the diffuse part so that nothing is created or lost (Fdez-Agüera, 2019).
  vec3 kS = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(1.0 - NdotV, 5.0);
  vec3 FssEss = kS * ab.x + ab.y;
  float Ems = 1.0 - Ess;
  vec3 Favg = F0 + (1.0 - F0) / 21.0;
  vec3 FmsEms = Ems * FssEss * Favg / (1.0 - Favg * Ems);
  vec3 kD = diffuse * (1.0 - FssEss - FmsEms);
  vec3 ambientSpec = FssEss * radiance * specOcc;
  vec3 ambientDiff = (FmsEms + kD) * irradiance * occlusion;
  color += ambientSpec + ambientDiff;
  // (The sheen under a whole sky: next to nothing seen square on, strong along the cloth.)
  if (cloth) color += gSheen * irradiance * occlusion * mix(0.1, 0.9, pow(1.0 - NdotV, 2.5));

  color += roomBounce(P, N) * diffuse * occlusion;

  // Lanterns, street lamps, windows, the hearth.
  // (Lamps near a wall or a floor leave the corners darker: the same occlusion, felt half as much.)
  vec3 local = localLights(P, N, V, diffuse, F0, a, multi, mix(1.0, occlusion, 0.6), specOcc, s.translucency);
  color += local;
  color += gEmissive;

  // Debug views of the lighting (renderer.ts: debugView 11..21).
  int view = int(uIbl.z + 0.5);
  if (view != 0) {
    if (view == 1) return irradiance * occlusion;
    if (view == 2) return ambientSpec;
    if (view == 3) return vec3(occlusion) * 2.0;
    if (view == 4) return vec3(ssao) * 2.0;
    if (view == 5) return color - ambientSpec - ambientDiff;
    if (view == 6) return (N * 0.5 + 0.5) * 2.0;
    if (view == 7) return vec3(rough) * 2.0;
    if (view == 8) return s.albedo * 2.5;
    if (view == 9) return ambientSpec + ambientDiff;
    if (view == 12) return local;
    if (view == 11) {
      // The grid: lights listed per cell, from none (dark blue) through green to twelve (red); cell borders drawn.
      float n = gCellLights / 12.0;
      vec2 f = fract((P.xz - uGrid.xy) * uGrid.z);
      float line = step(0.04, min(f.x, f.y));
      return (gCellLights < 0.5 ? vec3(0.02, 0.03, 0.12) : mix(mix(vec3(0.0, 0.25, 0.9), vec3(0.0, 0.9, 0.2), saturate(n * 2.0)), vec3(1.0, 0.1, 0.0), saturate(n * 2.0 - 1.0))) * (0.35 + 0.65 * line) * (0.5 + 0.5 * saturate(dot(N, vec3(0.3, 0.8, 0.5)))) * 2.0;
    }
    // 10 (debugView 20): the materials' coverage. Lit a little by a fixed lamp, so that the relief shows too.
    if (view == 10) return (gTextured > 1.5 ? vec3(0.25) : gTextured > 0.5 ? vec3(0.05, 0.75, 0.10) : vec3(1.0, 0.0, 0.8)) * (0.25 + 0.75 * saturate(dot(N, vec3(0.42, 0.80, 0.42)))) * (0.4 + 0.6 * s.ao);
  }
  return color;
}

// In the coverage view a shader passes what shade() gave straight to the screen: `lit` is its finished colour (with
// emission, water and the rest), `shaded` what shade() returned.
vec3 coverageView(vec3 lit, vec3 shaded) { return int(uIbl.z + 0.5) == 10 ? shaded : lit; }

// What the lake does to the light that reaches a point under its surface (sunlight has crossed the water too).
vec3 underwaterSun(vec3 P) {
  float depth = max(-P.y, 0.0);
  return exp(-WATER_ABSORB * depth * 1.3) * (0.75 + caustics(P.xz + uSunDir.xz * depth) * saturate(depth * 5.0) * exp(-depth * 0.3) * uSunDir.w);
}

// Seen from the air, a point under water is tinted by the water between its surface and the point.
vec3 waterColumn(vec3 color, vec3 P, vec3 V) {
  if (P.y >= 0.0 || uPass.y > 0.5 || P.y < -4.5 || (P.y < -0.9 && dot(P.xz, P.xz) > 24.0 * 24.0)) return color;
  float d = -P.y / max(V.y, 0.3) * 0.75 - P.y * 0.5;
  vec3 through = exp(-WATER_ABSORB * d);
  vec3 scatter = WATER_TINT * (uSunColor.rgb * 0.5 * saturate(uSunDir.y + 0.2) + uAmbient.rgb * 1.5 + uPlanetColor.rgb * 0.5);
  return color * through + scatter * (1.0 - exp(-d * 0.22));
}

// The lake's mirror pass draws only what is above the lake.
void clipMirror(vec3 P) {
  if (uPass.x == 1.0 && P.y < -0.04) discard;
  // (... and a room's mirror shows only what is in front of its glass)
  if (uPass.x == 3.0 && dot(P, uLights[0].xyz) + uLights[0].w < 0.004) discard;
}
#endif
