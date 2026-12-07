#version 460 core
// Turns the environment cube into what shade() looks up: octahedral maps (see octUv in common.glsl), one mip per draw:
//   uMode 0  reflections: the environment as a surface of roughness uParams.y mirrors it, i.e. averaged over the
//            GGX lobe around each direction. Importance sampling: the samples are drawn where the lobe is strong,
//            and each reads a mip of the source as coarse as the solid angle it stands for (Křivánek and Colbert's
//            filtered importance sampling), so that a few dozen samples leave no noise.
//   uMode 1  irradiance: the light a matte surface facing each direction gathers, the cosine-weighted sum over the
//            hemisphere, added up exactly over a 16x16 mip of each source face. The planet's disc is left out: its
//            light on matte things is the fill light in shade().
layout(binding = 11) uniform samplerCube uSource;
uniform int uMode;
uniform vec4 uParams;   // x: the source's size (texels along a face), y: roughness, z: samples, w: the target's size
uniform vec4 uPlanet;   // xyz: towards the planet, w: the cosine of its angular radius
uniform int uFace;      // >= 0: the target is that face of a cube map, not an octahedral map

in vec2 vUv;
out vec4 fragColor;

const float PI = 3.14159265;

vec3 faceDir(int face, vec2 p) {
  if (face == 0) return vec3(1.0, -p.y, -p.x);
  if (face == 1) return vec3(-1.0, -p.y, p.x);
  if (face == 2) return vec3(p.x, 1.0, p.y);
  if (face == 3) return vec3(p.x, -1.0, -p.y);
  if (face == 4) return vec3(p.x, -p.y, 1.0);
  return vec3(-p.x, -p.y, -1.0);
}

// The source is a cube map. Its filtering does not reach across the edge between two faces here, so its faces are
// drawn stretched by half a texel all round (the outermost texels' centres lie on the edges, where both faces hold
// the same value) and a lookup is squeezed by the same amount. `size`: texels along a face at mip 0.
vec3 cubeDir(vec3 d, float lod, float size) {
  vec3 a = abs(d);
  vec3 k = vec3(1.0 - min(exp2(lod) / size, 0.5));
  if (a.x >= a.y && a.x >= a.z) k.x = 1.0;
  else if (a.y >= a.z) k.y = 1.0;
  else k.z = 1.0;
  return d * k;
}
vec3 source(vec3 d, float lod) { return textureLod(uSource, cubeDir(d, lod, uParams.x), lod).rgb; }

float radicalInverse(uint bits) {
  bits = (bits << 16u) | (bits >> 16u);
  bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
  bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
  bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
  bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
  return float(bits) * 2.3283064365386963e-10;
}

void main() {
  // This texel's direction: the octahedral map, folded back up (stretched: the outermost texels' centres are on the border).
  vec2 o = clamp((vUv * 2.0 - 1.0) * uParams.w / (uParams.w - 1.0), -1.0, 1.0);
  vec3 N = vec3(o.x, 1.0 - abs(o.x) - abs(o.y), o.y);
  float fold = max(-N.y, 0.0);
  N.x += N.x >= 0.0 ? -fold : fold;
  N.z += N.z >= 0.0 ? -fold : fold;
  if (uFace >= 0) N = faceDir(uFace, vUv * 2.0 - 1.0);
  N = normalize(N);
  float size = uParams.x;

  if (uMode == 1) {
    const int M = 16;
    float lod = log2(size / float(M));
    vec3 sum = vec3(0.0);
    for (int face = 0; face < 6; face++)
      for (int j = 0; j < M; j++)
        for (int i = 0; i < M; i++) {
          // The source's texels at this mip, at the directions their centres stand for (the outermost on the edges,
          // counting for half as much: the trapezoid rule).
          vec3 d = faceDir(face, vec2(float(i), float(j)) / float(M - 1) * 2.0 - 1.0);
          float l2 = dot(d, d);
          d *= inversesqrt(l2);
          float c = dot(d, N);
          if (c <= 0.0) continue;
          float share = (i == 0 || i == M - 1 ? 0.5 : 1.0) * (j == 0 || j == M - 1 ? 0.5 : 1.0);
          float omega = 4.0 / float((M - 1) * (M - 1)) * share / (l2 * sqrt(l2));   // the texel's solid angle
          float planet = smoothstep(uPlanet.w - 0.03, uPlanet.w + 0.03, dot(d, uPlanet.xyz));
          sum += source(d, lod) * (c * omega * (1.0 - planet));
        }
    fragColor = vec4(sum / PI, 1.0);
    return;
  }

  float rough = uParams.y;
  if (rough < 0.01) {
    fragColor = vec4(source(N, 0.0), 1.0);
    return;
  }
  float a = rough * rough, a2 = a * a;
  vec3 up = abs(N.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 T = normalize(cross(up, N)), B = cross(N, T);
  int count = int(uParams.z);
  float texel = 4.0 * PI / (6.0 * size * size);
  vec3 sum = vec3(0.0);
  float weight = 0.0;
  for (int i = 0; i < 96; i++) {
    if (i >= count) break;
    vec2 xi = vec2((float(i) + 0.5) / float(count), radicalInverse(uint(i)));
    // A microfacet normal H drawn from the GGX distribution; the light direction that mirrors N in it (V = N).
    float cosH = sqrt((1.0 - xi.y) / (1.0 + (a2 - 1.0) * xi.y));
    float sinH = sqrt(max(1.0 - cosH * cosH, 0.0));
    float phi = 2.0 * PI * xi.x;
    vec3 H = T * (sinH * cos(phi)) + B * (sinH * sin(phi)) + N * cosH;
    vec3 L = 2.0 * dot(N, H) * H - N;
    float NdotL = dot(N, L);
    if (NdotL <= 0.0) continue;
    float dd = cosH * cosH * (a2 - 1.0) + 1.0;
    float pdf = a2 / (PI * dd * dd) * 0.25;                       // D * N.H / (4 V.H), with V = N
    float lod = 0.5 * log2(1.0 / (float(count) * pdf + 1e-6) / texel) + 1.0;
    sum += source(L, max(lod, 0.0)) * NdotL;
    weight += NdotL;
  }
  fragColor = vec4(sum / max(weight, 1e-4), 1.0);
}
