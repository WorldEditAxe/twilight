#version 460 core
// Screen-space ambient occlusion, at half the screen's size, from the depth buffer alone: how much of the hemisphere
// over each visible point is taken up by what is near it (the foot of a wall, under the eaves, between roots and
// stones). McGuire's "scalable ambient obscurance": ten taps on a spiral within a fixed radius in the world, each
// counting by how far it rises over the point's tangent plane and fading out at the radius, so that nothing far
// behind or in front (the sky behind a branch) casts any. The normal comes from the depth too: the slope towards
// whichever neighbour is nearer in depth, on each axis.
// The result is blurred (ssao-blur.frag) and used by NEXT frame's shade(), which finds each point's place in it with
// last frame's camera: only light from the sky is dimmed, never the sun's.
#include "common.glsl"

layout(binding = 5) uniform sampler2D uDepth;

in vec2 vUv;
out vec4 fragColor;

const float RADIUS = 0.75;   // metres
const int TAPS = 6;

float viewZ(vec2 uv) {
  float d = textureLod(uDepth, uv, 0.0).r;
  return d > 0.0 ? uCamFwd.w / d : 1e5;
}
// In the camera's own axes: x right, y up, z forwards.
vec3 viewPos(vec2 uv) { return vec3((uv * 2.0 - 1.0) * vec2(uCamRight.w, uCamUp.w), 1.0) * viewZ(uv); }

void main() {
  vec2 px = 1.0 / vec2(textureSize(uDepth, 0));
  vec2 uv = vUv + px * 0.5;   // the centre of one of the four depth texels under this pixel
  vec3 p = viewPos(uv);
  float z = p.z;
  float reach = RADIUS / z * 0.5 / uCamUp.w;   // the radius on screen, as a share of its height
  if (z > 150.0 || reach < 2.5 * px.y) {
    fragColor = vec4(1.0, z, 0.0, 1.0);
    return;
  }
  vec3 l = viewPos(uv - vec2(px.x, 0.0)), r = viewPos(uv + vec2(px.x, 0.0));
  vec3 b = viewPos(uv - vec2(0.0, px.y)), t = viewPos(uv + vec2(0.0, px.y));
  vec3 dx = abs(l.z - z) < abs(r.z - z) ? p - l : r - p;
  vec3 dy = abs(b.z - z) < abs(t.z - z) ? p - b : t - p;
  vec3 n = cross(dy, dx);
  n *= inversesqrt(max(dot(n, n), 1e-20));

  reach = min(reach, 0.11);
  float radius = reach * z * 2.0 * uCamUp.w;   // (smaller than RADIUS when very near: the spiral stays within reach of the taps)
  float r2 = radius * radius;
  vec2 scale = vec2(reach * uCamUp.w / uCamRight.w, reach);
  float bias = 0.012 + 0.0025 * z;
  // The spiral is turned by a fixed pattern on the screen (interleaved gradient noise): the blur's width evens it out.
  float turn = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * TAU;
  float sum = 0.0;
  for (int i = 0; i < TAPS; i++) {
    float k = (float(i) + 0.5) / float(TAPS);
    float angle = k * 7.0 * TAU + turn;
    vec3 v = viewPos(uv + vec2(cos(angle), sin(angle)) * k * scale) - p;
    float vv = dot(v, v);
    float f = max(r2 - vv, 0.0);
    sum += f * f * f * max((dot(v, n) - bias) / (vv + 0.01), 0.0);
  }
  float ao = max(0.0, 1.0 - sum * 5.0 / (r2 * r2 * r2 * float(TAPS)));
  ao = mix(clamp(ao, 0.0, 1.0), 1.0, smoothstep(70.0, 150.0, z));
  fragColor = vec4(ao, z, 0.0, 1.0);
}
