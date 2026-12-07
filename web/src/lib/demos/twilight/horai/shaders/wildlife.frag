#version 460 core
// Fur, feathers, horn and eyes. The colour comes with the vertex (and the instance: no two hens are alike); what
// cannot be modelled at this size is painted from the rest pose: a sika's spots, the rows of a bird's feathers.
#include "common.glsl"

in vec3 vWorld;
in vec3 vNormal;
in vec3 vRest;
in vec3 vRestN;
in vec3 vColor;
in vec3 vAccent;
in vec4 vLook;
out vec4 fragColor;

void main() {
  vec3 P = vWorld;
  clipMirror(P);
  // Gone to roost at dusk: the animal thins out (a stipple, so it still writes depth and needs no sorting).
  // (The stipple is fixed to the animal, not to the screen: a screen pattern stays put while the animal and the
  // camera move under it, and reads as a veil dragged over the scene.)
  if (vLook.z < 0.999 && texture(uNoise, vRest.xz * 23.0 + vRest.y * 17.0).b > vLook.z) discard;
  int surface = int(vLook.x + 0.5), feature = int(vLook.y + 0.5);
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uEye.xyz - P);

  Surface s;
  s.N = N;
  s.albedo = vColor;
  s.ao = 1.0;
  s.translucency = 0.0;
  s.f0 = 0.04;
  s.rough = 0.85;
  vec3 R = vRest;
  float id = vLook.w;
  vec4 grain = texture(uNoise, R.xy * 3.1 + R.z * 1.7 + id * 9.0);
  float NdotV = saturate(dot(N, V));
  float relief = grain.b, reliefScale = 0.0008;

  if (surface == 0) {                 // bare skin: a comb, a nose: a little waxy, blood under it
    s.rough = 0.5 + 0.2 * grain.g;
    s.translucency = 0.25;
    s.albedo *= 0.85 + 0.3 * grain.r;
  } else if (surface == 7) {          // fur and feathers
    // The coat lies along the animal: towards the tail and downwards, in the surface (worked out in the rest pose, so
    // that it moves with the animal). Everything below is laid out in those two directions: `along` and `across`.
    vec3 Nr = normalize(vRestN);
    vec3 flow = vec3(0.0, -0.55, -1.0);
    vec3 T = normalize(flow - Nr * dot(flow, Nr) + vec3(0.0, 0.0, 1e-4));
    vec3 B = cross(Nr, T);
    float along = dot(R, T), across = dot(R, B);
    if (feature == 7) {
      // Feathers: overlapping rows, each feather a rounded scale with a shaft down its middle, the rows offset like
      // roof tiles. A feather rises towards its tip and drops onto the next: that step is the relief, and its shadow.
      vec2 q = vec2(across * 52.0, along * 46.0) + (grain.rg - 0.5) * 0.35;
      float row = floor(q.y);
      float u = fract(q.x + 0.5 * mod(row, 2.0)) - 0.5;
      float v = fract(q.y - 1.3 * u * u);                            // 0 at a feather's root .. 1 at its rounded tip
      float fine = 1.0 - smoothstep(0.25, 0.7, fwidth(q.y));         // (too small to draw from afar: fades to the mean)
      float edge = smoothstep(0.78, 1.0, v), root = 1.0 - smoothstep(0.0, 0.25, v);
      float shaft = smoothstep(0.07, 0.0, abs(u)) * (1.0 - edge);
      float barbs = texture(uNoise, vec2(across * 9.0 + abs(u) * 3.0, along * 1.3) * 9.0 + id * 5.0).b;
      float tone = hash12(vec2(row, floor(q.x + 0.5 * mod(row, 2.0))) + id * 37.0);
      s.albedo *= mix(1.0, (0.78 + 0.3 * tone) * (1.0 - 0.3 * root) * (1.0 + 0.16 * edge) * (0.9 + 0.2 * barbs) + 0.12 * shaft, fine);
      relief = mix(0.5, v * 0.8 + 0.2 * barbs + 0.3 * shaft, fine);
      reliefScale = 0.0035;
      s.ao *= mix(1.0, 0.62 + 0.38 * smoothstep(0.0, 0.35, v), fine);
      // Glossy barbs: a satin sheen, more on the dark, oily feathers of a tail.
      s.rough = mix(0.62, 0.42, saturate(1.0 - dot(vColor, vec3(3.0)))) + 0.2 * root + 0.12 * (barbs - 0.5);
      s.f0 = 0.045;
      s.translucency = 0.1;
    } else {
      // Fur: short hairs lying along the animal, each a little lighter or darker than its neighbours. The hair's
      // direction is laid out in three flat views of the rest pose (from the side, from above, from the front), each
      // with one straight direction, and the three are blended by which way the skin faces: nothing in it depends on
      // how the surface curves, so there are no whorls and no rings, only grain.
      vec3 w3 = Nr * Nr;
      w3 /= w3.x + w3.y + w3.z;
      vec2 side = vec2(dot(R.zy, vec2(0.48, -0.88)), dot(R.zy, vec2(0.88, 0.48)));   // (across, along): the coat runs back and down
      vec2 above = R.xz, front = R.xy;
      vec2 hs = vec2(97.0, 5.3), ls = vec2(23.0, 2.1);
      vec4 strands = texture(uNoise, side * hs + id * 5.0) * w3.x + texture(uNoise, above * hs + id * 3.0) * w3.y + texture(uNoise, front * hs + id * 7.0) * w3.z;
      vec4 locks = texture(uNoise, side * ls + id * 2.0) * w3.x + texture(uNoise, above * ls + id * 4.0) * w3.y + texture(uNoise, front * ls + id * 6.0) * w3.z;
      float fine = 1.0 - smoothstep(0.3, 1.2, fwidth(R.x + R.y + R.z) * 97.0 / 2.0);   // (finer than a pixel from afar: fades to its mean)
      float hair = mix(0.5, clamp((strands.b * 0.6 + strands.g * 0.4 - 0.5) * 1.6 + 0.5, 0.0, 1.0), fine);
      s.albedo *= (0.87 + 0.26 * hair) * (0.93 + 0.14 * locks.r);
      if (feature == 4) {
        // A sika's summer coat: pale spots in rows along the back and down the flanks, no two alike: each its own
        // size and a little out of line, some missing, their edges soft and broken by the hairs. A dark line down the spine.
        vec2 cell = vec2(R.z * 11.5 + id * 31.0, atan(R.x, R.y - 0.74) * 4.2);
        cell.x += 0.5 * mod(floor(cell.y), 2.0);
        vec2 ci = floor(cell);
        vec3 rnd = hash33(vec3(ci, id * 17.0));
        vec2 g = fract(cell) - 0.5 - (rnd.xy - 0.5) * 0.45;
        g.x *= 0.9;                                                        // a little longer than tall
        float radius = 0.2 + 0.15 * rnd.z;
        float spot = 1.0 - smoothstep(radius * 0.45, radius, length(g) + (hair - 0.5) * 0.09 + (locks.g - 0.5) * 0.06);
        spot *= step(0.12, rnd.x) * smoothstep(0.5, 0.72, R.y) * smoothstep(0.5, 0.2, R.z) * smoothstep(-0.56, -0.4, R.z);
        s.albedo = mix(s.albedo, vec3(0.46, 0.42, 0.34) * (0.82 + 0.36 * hair), spot * 0.72);
        s.albedo *= 1.0 - 0.45 * smoothstep(0.035, 0.008, abs(R.x)) * smoothstep(0.5, 0.9, Nr.y) * smoothstep(0.45, 0.3, R.z);
      } else if (feature == 5) {
        // A tabby: dark bands across the spine on the body, in rings on the legs and the tail, broken and wavering.
        float body = smoothstep(0.1, 0.17, R.y) * smoothstep(-0.2, -0.17, R.z);
        float band = sin(mix(R.y * 210.0 + R.z * 60.0, R.z * 150.0 + R.y * 25.0 * sign(R.z), body) + 5.0 * locks.g + 2.5 * locks.b) * 0.5 + 0.5;
        float stripes = smoothstep(0.6, 0.85, band) * smoothstep(-0.75, -0.1, Nr.y + 0.3 * locks.b);
        s.albedo *= 1.0 - 0.42 * stripes * (0.7 + 0.3 * hair);
      }
      relief = hair;
      reliefScale = 0.0009;
      // A short coat has a soft sheen that runs with the hair: glossier along the lit ridges of the body, matt where
      // the hairs stand on end; and hair tips catch the light all round the outline.
      s.rough = 0.5 + 0.22 * hair + 0.12 * locks.g;
      s.f0 = 0.045;
      s.ao *= 0.86 + 0.14 * locks.r;
      s.translucency = 0.12;
      s.albedo *= 1.0 + 0.8 * pow(1.0 - NdotV, 3.0);
    }
  } else if (surface == 8) {          // horn, beaks, hooves, legs of birds: growth rings, scales, a dull polish
    float rings = texture(uNoise, vec2(R.x * 3.0 + R.z * 3.0, R.y * 60.0)).r;
    s.albedo *= 0.75 + 0.5 * rings;
    relief = rings;
    reliefScale = 0.0012;
    s.rough = 0.38 + 0.3 * rings;
    s.f0 = 0.05;
  } else if (surface == 9) {          // an eye: wet, with the sky in it
    s.rough = 0.08;
    s.f0 = 0.08;
  }

  s.N = bumpNormal(P, N, relief, reliefScale);
  s.rough = clamp(s.rough, 0.06, 1.0);
  markTextured();

  float shadow = sunShadow(P, N);
  vec3 color = shade(s, P, V, shadow);
  if (P.y < 0.0) color = waterColumn(color * underwaterSun(P), P, V);
  fragColor = vec4(color, 1.0);
}
