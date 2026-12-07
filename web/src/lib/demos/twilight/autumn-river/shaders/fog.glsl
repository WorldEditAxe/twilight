// The air: a thin haze that lies in the valley and thins out upwards, and mist over the river.

const float HAZE_DENSITY = 0.003;     // per metre at the valley floor
const float HAZE_HEIGHT = 26.0;        // metres over which it thins to 1/e
const float HAZE_FLOOR = 2.0;

float hazeDensity(float y) {
  return HAZE_DENSITY * exp(-max(y - HAZE_FLOOR, -4.0) / HAZE_HEIGHT);
}

// Where the falls throw up spray: xyz centre, w radius.
uniform vec4 uSpray[2];

/** Mist hanging over the water: thickest just above the surface, drifting, ragged. */
float mistDensity(vec3 p) {
  vec4 river = riverAt(p.z);
  float above = p.y - river.y;
  float spray = 0.0;
  for (int i = 0; i < 2; i++) {
    vec3 d = (p - uSpray[i].xyz) / vec3(uSpray[i].w * 1.6, uSpray[i].w, uSpray[i].w);
    spray += exp(-dot(d, d));
  }
  if (spray > 0.02) {
    vec3 q = p * 0.9 + vec3(0.0, -uTime * 0.5, uTime * 0.25);
    spray *= 0.25 + 0.75 * vnoise3(q);
  }
  if (above > 3.5 || above < -0.2) return 0.16 * spray;
  float side = abs(p.x - river.x) - river.z;
  float band = smoothstep(7.0, -1.0, side) * exp(-above * 1.1) * smoothstep(-0.2, 0.15, above);
  if (band < 0.002) return 0.16 * spray;
  vec3 q = p * vec3(0.16, 0.5, 0.16) + vec3(uTime * 0.035, -uTime * 0.01, uTime * 0.05);
  float wisps = vnoise3(q) * 0.65 + vnoise3(q * 2.7 + 5.0) * 0.35;
  return 0.085 * band * smoothstep(0.38, 0.75, wisps) + 0.16 * spray;
}

/** Forward scattering: haze glows towards the sun. */
float hazePhase(float mu) {
  float g = 0.62;
  float hg = (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * mu, 1.5));
  return mix(hg, 1.0 / (4.0 * PI), 0.35);
}

/** Optical depth of the haze alone along a ray of length `len` from `origin` in direction `dir` (exact). */
float hazeDepth(vec3 origin, vec3 dir, float len) {
  float k = dir.y / HAZE_HEIGHT;
  float d0 = hazeDensity(origin.y);
  return abs(k) < 1e-5 ? d0 * len : d0 * (1.0 - exp(-k * len)) / k;
}
