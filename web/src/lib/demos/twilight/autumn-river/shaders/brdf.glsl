// Physically based shading: GGX microfacets with the Smith visibility term and Schlick's Fresnel, and Lambert for the
// rest of the light (what is not reflected is diffused, so no energy is made up).

float distributionGGX(float nh, float a) {
  float a2 = a * a, d = nh * nh * (a2 - 1.0) + 1.0;
  return a2 / (PI * d * d);
}
float visibilitySmith(float nv, float nl, float a) {
  float a2 = a * a;
  float gv = nl * sqrt(nv * nv * (1.0 - a2) + a2), gl = nv * sqrt(nl * nl * (1.0 - a2) + a2);
  return 0.5 / max(gv + gl, 1e-5);
}
vec3 fresnelSchlick(float vh, vec3 f0) {
  float f = pow(1.0 - vh, 5.0);
  return f0 + (1.0 - f0) * f;
}
vec3 fresnelRough(float nv, vec3 f0, float roughness) {
  return f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(1.0 - nv, 5.0);
}

/** Light leaving a surface towards v, for light arriving from l with `radiance` (already times shadow). */
vec3 shadeDirect(vec3 n, vec3 v, vec3 l, vec3 albedo, float roughness, vec3 f0, vec3 radiance) {
  float nl = max(dot(n, l), 0.0);
  if (nl <= 0.0) return vec3(0.0);
  vec3 h = normalize(v + l);
  float nv = max(dot(n, v), 1e-3), nh = max(dot(n, h), 0.0), vh = max(dot(v, h), 0.0);
  float a = max(roughness * roughness, 0.003);
  vec3 f = fresnelSchlick(vh, f0);
  vec3 specular = f * (distributionGGX(nh, a) * visibilitySmith(nv, nl, a));
  vec3 diffuse = (1.0 - f) * albedo / PI;
  return (diffuse + specular) * radiance * nl;
}

// Radical inverse and Hammersley points, for the integrals done at start-up.
float radicalInverse(uint bits) {
  bits = (bits << 16u) | (bits >> 16u);
  bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
  bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
  bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
  bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
  return float(bits) * 2.3283064365386963e-10;
}
vec2 hammersley(uint i, uint n) {
  return vec2(float(i) / float(n), radicalInverse(i));
}
/** A half vector around n drawn from the GGX distribution of roughness a. */
vec3 importanceGGX(vec2 xi, vec3 n, float a) {
  float phi = 2.0 * PI * xi.x;
  float cosT = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y)), sinT = sqrt(1.0 - cosT * cosT);
  vec3 up = abs(n.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
  vec3 t = normalize(cross(up, n)), b = cross(n, t);
  return normalize(t * (cos(phi) * sinT) + b * (sin(phi) * sinT) + n * cosT);
}
