#version 460 core
// Space, per pixel and by direction alone (everything out there is too far for the camera's position to matter):
//   stars      three layers of procedural points on a cube-mapped grid, coloured by temperature, plus the Milky Way
//              and nebulae from a cube map baked once (nebula.frag); all of it turns as the island orbits
//   the planet a gas giant, ray-traced as a unit sphere: bands sheared by noise, a great storm, the terminator,
//              the rings' shadow, an air glow at the limb (a ring of fire when it eclipses the sun), auroras and
//              lightning on the night side
//   the rings  the plane through its equator: a radial density profile with gaps, lit from the sunny side or by
//              the light that leaks through, cut by the planet's shadow
//   two moons, the sun
#include "common.glsl"

layout(binding = 6) uniform samplerCube uNebula;

in vec2 vUv;
out vec4 fragColor;

vec3 starLayer(vec3 d, float scale, float density, float gain, float pixel) {
  vec3 a = abs(d);
  vec2 uv;
  float face;
  if (a.x >= a.y && a.x >= a.z) { uv = d.yz / a.x; face = d.x > 0.0 ? 0.0 : 1.0; }
  else if (a.y >= a.z) { uv = d.xz / a.y; face = d.y > 0.0 ? 2.0 : 3.0; }
  else { uv = d.xy / a.z; face = d.z > 0.0 ? 4.0 : 5.0; }
  vec2 g = uv * scale;
  vec2 cell = floor(g);
  vec3 h = hash33(vec3(cell, face * 17.0 + scale));
  if (h.z > density) return vec3(0.0);
  vec2 f = g - cell - (0.2 + 0.6 * h.xy);
  float px = scale * pixel * (1.0 + dot(uv, uv));   // one pixel, in cells
  float sigma = max(px * 0.62, 0.003);
  float core = exp(-dot(f, f) / (sigma * sigma));
  float m = h.z / density;
  // Most stars are faint; a few are a hundred times brighter.
  float bright = gain * (0.006 + 4.0 * pow(m, 24.0) + 0.07 * pow(m, 6.0));
  float temp = hash11(h.x * 91.7 + h.y * 13.1);
  vec3 col = temp < 0.25 ? vec3(0.62, 0.74, 1.0) : temp < 0.7 ? vec3(1.0, 0.97, 0.92) : temp < 0.9 ? vec3(1.0, 0.86, 0.62) : vec3(1.0, 0.62, 0.42);
  float twinkle = 0.86 + 0.14 * sin(uEye.w * (2.0 + 5.0 * h.x) + h.y * 40.0);
  return col * bright * core * twinkle;
}

// How much of the light the rings stop at radius r (planet radii): 0 in the gaps.
float ringDensity(float r) {
  if (r < 1.22 || r > 2.5) return 0.0;
  // Hundreds of ringlets: noise along the radius at four scales that do not line up.
  float n0 = texture(uNoise, vec2(r * 1.7, 0.37)).r;
  float n1 = texture(uNoise, vec2(r * 7.3, 0.71)).g;
  float n2 = texture(uNoise, vec2(r * 29.0, 0.13)).r;
  float n3 = texture(uNoise, vec2(r * 97.0, 0.53)).g;
  float bands = (0.35 + 0.65 * n0) * (0.45 + 0.55 * smoothstep(0.25, 0.7, n1)) * (0.55 + 0.45 * smoothstep(0.3, 0.75, n2)) * (0.7 + 0.3 * n3);
  float d = 0.0;
  d += smoothstep(1.22, 1.34, r) * (1.0 - smoothstep(1.50, 1.53, r)) * 0.16;    // the faint inner ring
  d += smoothstep(1.52, 1.56, r) * (1.0 - smoothstep(1.93, 1.955, r)) * 1.25;   // the bright dense ring
  d += smoothstep(2.02, 2.04, r) * (1.0 - smoothstep(2.27, 2.30, r)) * 0.75;    // beyond the division
  d *= 1.0 - 0.9 * smoothstep(0.006, 0.0, abs(r - 2.19));                        // a narrow gap
  d *= 1.0 - 0.7 * smoothstep(0.012, 0.0, abs(r - 1.72));
  d += smoothstep(0.012, 0.0, abs(r - 2.42)) * 0.4;                              // a thin outer ringlet
  return saturate(d * bands);
}

void main() {
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 d = normalize(uCamFwd.xyz + uCamRight.xyz * ndc.x * uCamRight.w + uCamUp.xyz * ndc.y * uCamUp.w);
  vec3 L = uSunDir.xyz;
  float pixel = 2.0 * uCamUp.w * uRes.w;

  // Stars and the galaxy, in the stars' own frame.
  vec3 ds = vec3(dot(uSkyX.xyz, d), dot(uSkyY.xyz, d), dot(uSkyZ.xyz, d));
  vec3 color = texture(uNebula, ds).rgb;
  // By day the eye (and the exposure) is set for sunlit ground: only the brighter stars come through.
  float seeing = mix(0.4, 1.0, uPlanetColor.w);
  color += (starLayer(ds, 38.0, 0.16, 1.5, pixel) + starLayer(ds.zxy, 97.0, mix(0.08, 0.16, uPlanetColor.w), 0.6, pixel) + starLayer(ds.yzx, 233.0, mix(0.06, 0.22, uPlanetColor.w), 0.28, pixel)) * seeing;

  // The sun: a disc, a corona.
  float mu = dot(d, L);
  // The local star: a K-type dwarf, about 4800 K, 1.3 degrees across. A disc darkened and reddened towards its limb
  // (its outer layers are cooler and seen at a slant), mottled a little; around it the corona: a glow that falls off
  // with distance from the limb, drawn out into streamers; and the glare of the eye or the lens further out. The
  // environment map is rendered without it (uStar.y = 0): there the star is a light of its own.
  vec3 sunTint = uSunColor.rgb / max(max(uSunColor.r, uSunColor.g), max(uSunColor.b, 1e-3));
  vec3 starColor = vec3(1.0, 0.80, 0.58);
  vec3 sun = vec3(0.0), corona = vec3(0.0);
  if (uStar.y > 0.5 && mu > 0.9) {
    float rr = acos(min(mu, 1.0)) / uStar.x;                 // 1 at the limb
    vec3 bx = normalize(cross(L, vec3(0.0, 1.0, 0.1))), by = cross(L, bx);
    float ang = atan(dot(d, by), dot(d, bx));
    if (rr < 1.0) {
      float cosT = sqrt(1.0 - rr * rr);
      vec3 limb = vec3(1.0) - vec3(0.55, 0.70, 0.86) * (1.0 - cosT);   // stronger in blue: the limb is redder
      float mottle = 0.94 + 0.12 * texture(uNoise, vec2(ang * 0.9, rr) * 1.7 + ds.xy * 3.0).r;
      sun = starColor * limb * mottle * 46.0 * smoothstep(1.0, 0.96, rr);
    }
    float out2 = max(rr - 1.0, 0.0);
    float streamers = 0.55 + 0.45 * pow(abs(sin(ang * 2.0 + 0.7)), 3.0) + 0.25 * pow(abs(sin(ang * 5.0 + 2.1)), 6.0);
    corona = mix(vec3(1.0, 0.92, 0.84), starColor, 0.5) * (1.6 / pow(1.0 + out2 * 2.6, 3.0) * streamers + 0.10 / pow(1.0 + out2 * 0.5, 2.0));
    corona *= smoothstep(0.9, 0.999, mu);
  }

  // Two moons.
  for (int i = 0; i < 2; i++) {
    vec3 mdir = i == 0 ? normalize(vec3(-0.62, 0.58, -0.53)) : normalize(vec3(0.72, 0.34, 0.6));
    float msize = i == 0 ? 0.021 : 0.009;
    float md = dot(d, mdir);
    float sin2 = 1.0 - md * md;
    if (md > 0.0 && sin2 < msize * msize) {
      vec3 n = normalize(d * (md - sqrt(msize * msize - sin2)) - mdir);
      vec2 muv = vec2(atan(n.z, n.x) / TAU, n.y * 0.5) * (i == 0 ? 1.0 : 2.0);
      vec4 tex = texture(uNoise, muv * 1.5);
      vec3 albedo = i == 0 ? mix(vec3(0.20, 0.19, 0.18), vec3(0.52, 0.50, 0.47), tex.r) * (1.0 - 0.4 * smoothstep(0.35, 0.6, tex.b))
                           : mix(vec3(0.55, 0.62, 0.66), vec3(0.85, 0.9, 0.92), tex.g);
      float lit = saturate(dot(n, L)) * uSunDir.w;
      color = albedo * (vec3(1.0, 0.96, 0.9) * 2.6 * lit + uPlanetColor.rgb * 0.6 * saturate(dot(n, uPlanetDir.xyz)) + 0.004);
      sun = vec3(0.0);
      corona = vec3(0.0);
    }
  }

  // The planet: a unit sphere at C; the rings in the plane through C.
  vec3 A = uRingN.xyz;
  vec3 C = uPlanetDir.xyz * uRingN.w;
  float b = dot(d, C);
  float c = dot(C, C) - 1.0;
  float disc = b * b - c;
  float tPlanet = disc > 0.0 && b > 0.0 ? b - sqrt(disc) : -1.0;
  vec3 sunlight = vec3(1.0, 0.95, 0.88) * 3.6;

  if (tPlanet > 0.0) {
    vec3 n = d * tPlanet - C;
    float lat = dot(n, A);
    vec3 e1 = normalize(cross(A, vec3(0.0, 0.0, 1.0)));
    vec3 e2 = cross(A, e1);
    float lon = atan(dot(n, e2), dot(n, e1)) / TAU;
    float t = uEye.w;
    // Bands: latitude, sheared by noise that drifts at a different speed in each belt.
    float drift = t * 0.00035 * (1.0 + 2.0 * sin(lat * 11.0));
    vec2 w1 = texture(uNoise, vec2(lon * 3.0 + drift, lat * 1.4)).rg - 0.5;
    vec2 w2 = texture(uNoise, vec2(lon * 9.0 - drift * 2.0, lat * 4.5 + 0.3)).rg - 0.5;
    // Streaks: noise stretched along the latitude circles, at three scales, sheared by the larger eddies.
    vec2 st = vec2(lon + (w1.g * 0.02 + w2.r * 0.006), lat + w1.r * 0.012);
    float streaks = texture(uNoise, vec2(st.x * 14.0 + drift * 5.0, st.y * 21.0)).r * 0.5
                  + texture(uNoise, vec2(st.x * 41.0 + drift * 11.0, st.y * 67.0)).g * 0.3
                  + texture(uNoise, vec2(st.x * 113.0, st.y * 190.0)).b * 0.2;
    float bc = lat * 8.5 + w1.r * 1.1 + w2.g * 0.35 + (streaks - 0.5) * 0.9;
    vec3 deepBlue = vec3(0.035, 0.11, 0.22), teal = vec3(0.07, 0.25, 0.31), cream = vec3(0.62, 0.56, 0.44), lilac = vec3(0.30, 0.29, 0.42);
    vec3 col = mix(deepBlue, teal, 0.5 + 0.5 * sin(bc * 1.3));
    col = mix(col, cream, smoothstep(0.35, 0.9, 0.5 + 0.5 * sin(bc * 2.1 + 1.0)) * 0.8);
    col = mix(col, lilac, smoothstep(0.6, 1.0, 0.5 + 0.5 * sin(bc * 0.7 + 4.0)) * 0.5);
    col = mix(col, vec3(0.75, 0.68, 0.56), smoothstep(0.985, 1.0, sin(bc * 3.3 + 2.0)) * 0.6);   // thin bright jets
    col *= 0.62 + 0.76 * streaks;
    // The great storm, and smaller white ovals.
    vec2 sp = vec2((fract(lon - t * 0.0004 + 0.18) - 0.5) * 5.4, (lat + 0.33) * 9.0);
    float storm = exp(-dot(sp, sp) * 2.2);
    float swirl = texture(uNoise, rot(storm * 5.0) * sp * 0.12 + 0.5).r;
    col = mix(col, mix(vec3(0.72, 0.30, 0.12), vec3(0.92, 0.62, 0.36), swirl), smoothstep(0.15, 0.6, storm));
    col = mix(col, vec3(0.045, 0.10, 0.20), smoothstep(0.72, 0.97, abs(lat)));   // polar hoods

    float ndl = dot(n, L);
    float ndv = saturate(dot(n, -d));
    float day = smoothstep(-0.10, 0.30, ndl);
    // The rings' shadow falls on the cloud tops.
    float tr = -dot(n, A) / (dot(L, A) + 1e-5);
    float ringShade = tr > 0.0 ? 1.0 - 0.9 * ringDensity(length(n + L * tr)) : 1.0;
    vec3 lit = col * sunlight * day * (0.35 + 0.65 * saturate(ndl)) * ringShade * pow(ndv, 0.35);
    // Air at the limb: blue where the sun shines, red at the terminator.
    float rim = pow(1.0 - ndv, 3.0);
    vec3 air = mix(vec3(1.0, 0.42, 0.18), vec3(0.32, 0.58, 1.0), smoothstep(0.0, 0.5, ndl));
    lit += air * rim * smoothstep(-0.3, 0.15, ndl) * 1.6;
    // Night: auroral ovals around both poles, lightning in the storm belts.
    float night = 1.0 - smoothstep(-0.15, 0.1, ndl);
    float oval = exp(-pow((abs(lat) - 0.83 - w1.r * 0.05) / 0.035, 2.0));
    float curtains = texture(uNoise, vec2(lon * 14.0 + t * 0.01, t * 0.02)).r * texture(uNoise, vec2(lon * 37.0 - t * 0.015, 0.5)).g;
    lit += mix(vec3(0.1, 1.0, 0.45), vec3(0.6, 0.2, 1.0), w2.r + 0.5) * oval * curtains * 2.4 * (0.25 + 0.75 * night);
    vec2 lc = vec2(lon * 60.0, lat * 22.0);
    vec2 cellId = floor(lc);
    float tick = floor(t * 7.0);
    float flash = step(0.994, hash13(vec3(cellId, tick))) * hash13(vec3(cellId, 1.0));
    vec2 lf = fract(lc) - 0.5;
    lit += vec3(0.6, 0.72, 1.0) * flash * exp(-dot(lf, lf) * 14.0) * night * 3.0 * (1.0 - abs(lat));
    color = lit;
    sun = vec3(0.0);
    corona = vec3(0.0);
  } else if (b > 0.0) {
    // Just outside the limb: the air, lit from behind when the planet hides the sun.
    float h = sqrt(max(dot(C, C) - b * b, 0.0)) - 1.0;
    vec3 n0 = normalize(d * b - C);
    float lit = smoothstep(-0.35, 0.2, dot(n0, L));
    float forward = pow(saturate(mu), 6.0);
    vec3 glow = mix(vec3(0.30, 0.55, 1.0), vec3(1.0, 0.45, 0.16), forward) * (0.9 * lit + 5.0 * forward * forward);
    color += glow * (exp(-h / 0.010) * 1.4 + exp(-h / 0.05) * 0.12);
  }

  float tRing = dot(C, A) / (dot(d, A) + 1e-6);
  if (tRing > 0.0 && (tPlanet < 0.0 || tRing < tPlanet)) {
    vec3 q = d * tRing - C;
    float r = length(q);
    float dens = ringDensity(r);
    if (dens > 0.0) {
      // The planet's shadow across the rings.
      float along = dot(q, L);
      float miss = length(q - L * along);
      float shadow = along < 0.0 ? smoothstep(0.985, 1.02, miss) : 1.0;
      bool sunny = dot(L, A) * dot(-C, A) > 0.0;
      float tex = texture(uNoise, vec2(r * 5.1, 0.9)).g;
      vec3 ice = mix(vec3(0.62, 0.52, 0.40), vec3(0.95, 0.90, 0.80), tex) * mix(0.75, 1.0, smoothstep(1.5, 1.6, r));
      // Ice grains: brightest seen with the sun behind the viewer, and glowing again when the sun is behind them.
      float back = pow(saturate(dot(d, -L) * 0.5 + 0.5), 2.0);
      float forward = pow(saturate(dot(d, L)), 5.0);
      float through = dens * exp(-dens * 2.2) * 2.4;   // light that leaks through: thin bands glow, dense ones go dark
      float seen = sunny ? dens * (0.5 + 0.5 * back) + through * forward * 1.5 : through * (0.5 + 2.5 * forward);
      vec3 lit = ice * sunlight * shadow * seen * (0.35 + 0.65 * abs(dot(L, A)));
      lit += ice * uPlanetColor.rgb * 0.15 * dens;
      // Seen at a slant the grains hide more of what is behind them.
      float alpha = 1.0 - exp(-dens * 1.6 / max(abs(dot(d, A)), 0.12));
      color = color * (1.0 - alpha) + lit;
      sun *= 1.0 - alpha;
      corona *= 1.0 - alpha;
    }
  }
  // Behind the planet the disc is gone (the planet is drawn over it), but the corona reaches past the limb: the ring
  // of an eclipse. In the open the corona drowns in the disc's glare.
  color += sun + corona * mix(0.55, 1.0, uSunDir.w);
  fragColor = vec4(color, 1.0);
}
