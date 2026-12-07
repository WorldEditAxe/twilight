#version 460 core
// A window's shadow map, made soft once and for all (renderer.ts #bakeLamp). A window is a wide source: what stands in
// its light has a shadow with a broad, even edge, which a handful of looks into a depth map can only give as grain.
// So the six depth maps of a window are turned into two smooth ones (Donnelly and Lauritzen's variance shadow maps,
// 2006): the mean of the depths round each texel and the mean of their squares, blurred with a Gaussian in two passes
// (along x, then along y). From those two numbers a fragment later learns how much of what is around its direction
// lies nearer the window than itself (common.glsl windowShadow()): a soft shadow for two looks, however wide its edge.
//
// Drawn over a strip of six faces. uFrom: the source strip's corner (texels), z: 0 if the source holds the lamp
// camera's depths (then this pass makes the moment: w = 1 the depth itself, as a fraction of the light's range,
// 2 its square), 1 if it holds a moment already. uTo: this strip's corner, z: a face's size. uBlur: xy the direction,
// z: the Gaussian's sigma (texels), w: the lamp camera's near plane as a fraction of the range.
layout(binding = 12) uniform sampler2D uSource;
uniform vec4 uFrom;
uniform vec4 uTo;
uniform vec4 uBlur;

void main() {
  ivec2 q = ivec2(gl_FragCoord.xy) - ivec2(uTo.xy);
  int tile = int(uTo.z), face = q.x / tile;
  ivec2 at = ivec2(q.x - face * tile, q.y), dir = ivec2(uBlur.xy);
  float k = 1.0 / (1.0 - uBlur.w);          // (the lamp camera's depth: k - k * near / distance along the face's axis)
  float sum = 0.0, weights = 0.0;
  for (int i = -8; i <= 8; i++) {
    ivec2 p = clamp(at + dir * i, ivec2(0), ivec2(tile - 1));
    float z = texelFetch(uSource, ivec2(uFrom.xy) + ivec2(face * tile + p.x, p.y), 0).r;
    if (uFrom.z < 0.5) {
      z = min(k * uBlur.w / max(k - z, 1e-5), 1.0);
      if (uFrom.w > 1.5) z *= z;
    }
    float w = exp(-0.5 * float(i * i) / (uBlur.z * uBlur.z));
    sum += w * z;
    weights += w;
  }
  gl_FragDepth = sum / weights;
}
