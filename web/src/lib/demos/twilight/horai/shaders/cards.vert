#version 460 core
// Cards: instanced quads carrying a sprite of the atlas (atlas.frag). Blossom and leaf clusters face the camera (in the
// shadow pass: the sun) and sway with the wind; lily pads and petals lie flat; flowers and ferns stand upright.
#include "common.glsl"

layout(location = 0) in vec4 aPosSize;       // xyz centre, w size (m)
layout(location = 1) in vec4 aNormalSprite;  // xyz the normal the light sees, w sprite (cell of the 4x4 atlas)
layout(location = 2) in vec4 aTintMode;      // rgb tint, w: 0 billboard, 1 flat, 2 upright

out vec2 vUv;
out vec3 vWorld;
out vec3 vNormal;
out vec3 vTint;
out float vMode;
out vec4 vBend;   // xyz: across the card (a clump is round: its shading turns with it), w: how near (blossoms show petals)

void main() {
  vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;
  vec3 centre = aPosSize.xyz;
  float size = aPosSize.w;
  float seed = hash12(centre.xz * 7.31 + centre.y);
  int mode = int(aTintMode.w + 0.5);
  vec3 p;
  vec3 n = aNormalSprite.xyz;
  vec2 uvc = c;
  vBend = vec4(0.0);
  if (mode == 0) {
    vec2 w = windAt(centre);
    float flutter = sin(uEye.w * (2.0 + seed * 3.0) + seed * 40.0);
    centre.xz += w * (0.16 + 0.10 * flutter) * smoothstep(0.5, 6.0, centre.y);
    centre.y += 0.05 * flutter * (0.3 + uWind.z);
    vec2 q = rot(seed * TAU + 0.12 * flutter * (0.4 + uWind.z)) * c;
    // Far crowns (the main view only): half the cards, each a third larger, cover the same; the overdraw of the
    // cut-out quads halves.
    if (uPass.x == 0.0) {
      float far = smoothstep(60.0, 100.0, length(uEye.xyz - centre));
      if (seed > 1.0 - 0.5 * far) size = 0.0;
      size *= 1.0 + 0.35 * far;
    }
    p = centre + (uCamRight.xyz * q.x + uCamUp.xyz * q.y) * size * 0.5;
    float near = 1.0 - smoothstep(9.0, 20.0, length(uEye.xyz - centre));
    vBend = vec4(uCamRight.xyz * q.x + uCamUp.xyz * q.y, aNormalSprite.w < 3.5 ? near : 0.0);
  } else if (mode == 1) {
    vec3 t = normalize(cross(n, vec3(0.0, 0.0, 1.0)));
    vec3 b = cross(n, t);
    vec2 q = rot(seed * TAU) * c;
    // On the lake: bob with the ripples, drift a little.
    float afloat = step(centre.y, 0.03);
    centre.xz += afloat * 0.12 * vec2(sin(uEye.w * 0.21 + seed * 30.0), cos(uEye.w * 0.17 + seed * 17.0));
    centre.y += afloat * 0.004 * sin(uEye.w * 1.3 + seed * 20.0);
    p = centre + (t * q.x + b * q.y) * size * 0.5;
  } else {
    vec3 toEye = uPass.x == 2.0 ? uSunDir.xyz : uEye.xyz - centre;
    vec3 right = normalize(cross(vec3(0.0, 1.0, 0.0), toEye));
    p = centre + right * c.x * size * 0.5 + vec3(0.0, c.y * size * 0.5, 0.0);
    vec2 w = windAt(centre);
    p.xz += w * size * 0.22 * (c.y * 0.5 + 0.5) * (0.6 + 0.4 * sin(uEye.w * 3.1 + seed * 25.0));
    n = normalize(vec3(toEye.x, length(toEye.xz) * 1.5, toEye.z));
  }
  float sprite = aNormalSprite.w;
  vec2 cell = vec2(mod(sprite, 4.0), floor(sprite / 4.0));
  vUv = (cell + 0.5 + uvc * 0.485) * 0.25;
  vWorld = p;
  vNormal = n;
  vTint = aTintMode.rgb;
  vMode = aTintMode.w;
  gl_Position = uViewProj * vec4(p, 1.0);
}
