// What every shader of a frame shares: the camera, the sun, the wind, the shadow cascades (one uniform block, filled
// once per frame), and small functions used everywhere.

precision highp float;
precision highp int;
precision highp sampler2D;
precision highp sampler2DArray;
precision highp sampler2DArrayShadow;
precision highp samplerCube;

layout(std140, binding = 0) uniform Frame {
  mat4 uViewProj;       // with this frame's sub-pixel jitter
  mat4 uInvViewProj;
  mat4 uPrevViewProj;   // last frame's, without jitter: where a point was on screen
  mat4 uView;
  mat4 uProj;
  mat4 uShadow[3];      // world to shadow-map texture space, one per cascade
  vec4 uCamera;         // xyz: eye; w: time in seconds
  vec4 uSun;            // xyz: unit vector towards the sun; w: frame number
  vec4 uSunColor;       // rgb: the sun's light on a surface facing it; w: exposure
  vec4 uScreen;         // width, height, 1/width, 1/height of the scene's render targets
  vec4 uJitter;         // xy: this frame's jitter in UV; zw: last frame's
  vec4 uCascades;       // xyz: where each cascade ends (distance from the eye); w: 1 / shadow map size
  vec4 uWind;           // xy: direction (x, z); z: strength; w: quality (1 high, 0 low)
  vec4 uDepth;          // x: near, y: far
};

#define uTime uCamera.w
const float PI = 3.14159265359;

// -- the river, as a 1D table over z: x of the centre line, water level, half width, speed of the current ---------------
layout(binding = 8) uniform sampler2D uRiver;
const float RIVER_Z0 = -260.0;
const float RIVER_LENGTH = 520.0;
vec4 riverAt(float z) {
  return textureLod(uRiver, vec2((z - RIVER_Z0) / RIVER_LENGTH, 0.5), 0.0);
}

// -- hashes and noise -------------------------------------------------------------------------------------------------
float hash11(float p) {
  p = fract(p * 0.1031);
  p *= p + 33.33;
  p *= p + p;
  return fract(p);
}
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

// A 256x256 tile of random values with smooth mip maps: noise by one texture fetch.
layout(binding = 7) uniform sampler2D uNoise;
float vnoise(vec2 p) { return texture(uNoise, p / 256.0).r; }
vec4 vnoise4(vec2 p) { return texture(uNoise, p / 256.0); }
float vnoiseLod(vec2 p) { return textureLod(uNoise, p / 256.0, 0.0).r; }
// Smooth 3D-ish noise from two fetches of the tile (the green channel is the red one shifted by (37, 17)).
float vnoise3(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  vec2 uv = (i.xy + vec2(37.0, 17.0) * i.z) + f.xy;
  vec2 rg = textureLod(uNoise, (uv + 0.5) / 256.0, 0.0).gr;
  return mix(rg.x, rg.y, f.z);
}
float fbm(vec2 p) {
  float s = 0.0, a = 0.5;
  for (int i = 0; i < 4; i++) {
    s += a * vnoise(p);
    p = mat2(1.6, 1.2, -1.2, 1.6) * p + 19.7;
    a *= 0.5;
  }
  return s / 0.9375;
}

/** A different value for every pixel and frame, evenly spread: the dither behind soft shadows, ambient occlusion
 *  and the light shafts (the temporal filter averages it away). */
float ditherNoise(vec2 pixel) {
  pixel += 5.588238 * mod(uSun.w, 64.0);
  return fract(52.9829189 * fract(0.06711056 * pixel.x + 0.00583715 * pixel.y));
}

// -- encodings --------------------------------------------------------------------------------------------------------
vec2 octEncode(vec3 n) {
  n /= abs(n.x) + abs(n.y) + abs(n.z);
  vec2 e = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  return e * 0.5 + 0.5;
}
vec3 octDecode(vec2 e) {
  e = e * 2.0 - 1.0;
  vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
  float t = max(-n.z, 0.0);
  n.x += n.x >= 0.0 ? -t : t;
  n.y += n.y >= 0.0 ? -t : t;
  return normalize(n);
}

vec3 worldFromDepth(vec2 uv, float depth) {
  vec4 p = uInvViewProj * vec4(vec3(uv, depth) * 2.0 - 1.0, 1.0);
  return p.xyz / p.w;
}
float linearDepth(float depth) {
  float n = uDepth.x, f = uDepth.y;
  return 2.0 * n * f / (f + n - (depth * 2.0 - 1.0) * (f - n));
}
float luminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
