#version 460 core
// Baked once into a cube map (one draw per face): the Milky Way's band with its dust lanes and bulge, the glow of
// stars too faint to resolve, and a few emission nebulae.
uniform int uFace;
in vec2 vUv;
out vec4 fragColor;

float hash13(vec3 p3) {
  p3 = fract(p3 * 0.1031);
  p3 += dot(p3, p3.zyx + 31.32);
  return fract((p3.x + p3.y) * p3.z);
}
float noise3(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  vec3 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash13(i), hash13(i + vec3(1, 0, 0)), u.x), mix(hash13(i + vec3(0, 1, 0)), hash13(i + vec3(1, 1, 0)), u.x), u.y),
             mix(mix(hash13(i + vec3(0, 0, 1)), hash13(i + vec3(1, 0, 1)), u.x), mix(hash13(i + vec3(0, 1, 1)), hash13(i + vec3(1, 1, 1)), u.x), u.y), u.z);
}
float fbm(vec3 p) {
  float s = 0.0, a = 0.5;
  for (int i = 0; i < 6; i++) { s += a * noise3(p); p = p * 2.03 + vec3(11.7, 3.1, 7.9); a *= 0.5; }
  return s;
}

void main() {
  vec2 p = vUv * 2.0 - 1.0;
  vec3 d;
  if (uFace == 0) d = vec3(1.0, -p.y, -p.x);
  else if (uFace == 1) d = vec3(-1.0, -p.y, p.x);
  else if (uFace == 2) d = vec3(p.x, 1.0, p.y);
  else if (uFace == 3) d = vec3(p.x, -1.0, -p.y);
  else if (uFace == 4) d = vec3(p.x, -p.y, 1.0);
  else d = vec3(-p.x, -p.y, -1.0);
  d = normalize(d);

  vec3 pole = normalize(vec3(0.42, 0.62, 0.66));
  vec3 centre = normalize(cross(pole, vec3(0.0, 1.0, 0.0)));
  float lat = dot(d, pole);
  float toCentre = dot(d, centre) * 0.5 + 0.5;
  vec3 warp = vec3(fbm(d * 2.1 + 3.0), fbm(d * 2.1 + 17.0), fbm(d * 2.1 + 31.0)) - 0.5;

  // The band: wider and warmer towards the galaxy's centre.
  float width = mix(0.11, 0.24, pow(toCentre, 3.0));
  float band = exp(-lat * lat / (width * width)) * (0.35 + 0.65 * fbm(d * 3.2 + warp * 1.4));
  float bulge = exp(-(1.0 - dot(d, centre)) * 9.0) * exp(-lat * lat / 0.08);
  float dust = smoothstep(0.42, 0.68, fbm(d * 6.5 + warp * 2.2 + 5.0)) * exp(-lat * lat / (width * width * 0.3));
  dust = max(dust, smoothstep(0.5, 0.7, fbm(d * 13.0 + warp * 3.0)) * exp(-lat * lat / (width * width * 0.6)) * 0.7);
  vec3 milky = mix(vec3(0.42, 0.52, 0.80), vec3(1.0, 0.86, 0.66), toCentre * toCentre) * band * (0.045 + 0.15 * pow(toCentre, 2.0));
  milky += vec3(1.0, 0.82, 0.58) * bulge * 0.2;
  milky *= 1.0 - 0.82 * dust;
  // Unresolved stars: grain that follows the band.
  float grain = 0.6 + 0.8 * noise3(d * 90.0);
  milky *= grain;

  // Nebulae: hydrogen red and oxygen teal, in wisps.
  vec3 color = milky;
  for (int i = 0; i < 4; i++) {
    vec3 at = normalize(vec3(sin(float(i) * 2.4 + 0.3), 0.55 * cos(float(i) * 1.7 + 1.0), cos(float(i) * 2.4 + 0.3)));
    float reach = exp(-(1.0 - dot(d, at)) * (i == 0 ? 3.0 : 7.0));
    float wisps = fbm(d * (3.5 + float(i)) + warp * 2.5 + float(i) * 13.0);
    float cloud = smoothstep(0.42, 0.85, wisps) * reach;
    float veil = pow(1.0 - abs(2.0 * fbm(d * 7.0 + warp * 4.0 + float(i) * 5.0) - 1.0), 5.0) * reach;
    vec3 red = vec3(0.95, 0.16, 0.30), teal = vec3(0.10, 0.62, 0.72), violet = vec3(0.40, 0.22, 0.90);
    vec3 tint = i == 0 ? mix(violet, teal, wisps) : i == 1 ? mix(red, violet, wisps) : i == 2 ? mix(teal, vec3(0.2, 0.4, 1.0), wisps) : mix(red, vec3(1.0, 0.5, 0.2), wisps);
    color += tint * (cloud * 0.10 + veil * 0.09);
  }
  // A faint glow everywhere, so that black is never quite black.
  color += vec3(0.004, 0.005, 0.010) * (0.5 + fbm(d * 1.5));
  fragColor = vec4(color, 1.0);
}
