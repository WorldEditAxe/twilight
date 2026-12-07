// Reading the painted materials (textures.ts): colour, relief, roughness.

layout(binding = 4) uniform sampler2DArray uMaterials;        // rgb colour (square-root encoded), a height
layout(binding = 5) uniform sampler2DArray uMaterialNormals;  // rg normal, b roughness, a occlusion

struct Material {
  vec3 albedo;
  float height;
  vec3 normal;       // tangent space: x and y along the texture, z out of the surface
  float roughness;
  float occlusion;
};

Material unpackMaterial(vec4 c, vec4 n) {
  Material m;
  m.albedo = c.rgb * c.rgb;
  m.height = c.a;
  vec2 xy = n.xy * 2.0 - 1.0;
  m.normal = vec3(xy, sqrt(max(0.0, 1.0 - dot(xy, xy))));
  m.roughness = n.b;
  m.occlusion = n.a;
  return m;
}

/** One fetch of a layer; uv in tiles. */
Material sampleMaterial(float layer, vec2 uv) {
  return unpackMaterial(texture(uMaterials, vec3(uv, layer)), texture(uMaterialNormals, vec3(uv, layer)));
}

/** A layer without visible repetition: a slow noise picks, per region, one of eight shifted copies of the tile and
 *  blends into the next (after Inigo Quilez's "texture repetition"). Costs two fetches per texture. */
Material sampleMaterialNoTile(float layer, vec2 uv) {
  float k = vnoise(uv * 1.7 + layer * 13.0) * 8.0;
  float i = floor(k), f = fract(k);
  vec2 offA = sin(vec2(3.0, 7.0) * i), offB = sin(vec2(3.0, 7.0) * (i + 1.0));
  vec2 dx = dFdx(uv), dy = dFdy(uv);
  vec4 ca = textureGrad(uMaterials, vec3(uv + offA, layer), dx, dy), cb = textureGrad(uMaterials, vec3(uv + offB, layer), dx, dy);
  float blend = smoothstep(0.2, 0.8, f - 0.1 * (ca.r + ca.g + ca.b - cb.r - cb.g - cb.b));
  vec4 na = textureGrad(uMaterialNormals, vec3(uv + offA, layer), dx, dy), nb = textureGrad(uMaterialNormals, vec3(uv + offB, layer), dx, dy);
  return unpackMaterial(mix(ca, cb, blend), mix(na, nb, blend));
}

Material sampleGround(float layer, vec2 uv, bool near) {
  if (near) return sampleMaterialNoTile(layer, uv);
  vec2 dx = dFdx(uv), dy = dFdy(uv);
  return unpackMaterial(textureGrad(uMaterials, vec3(uv, layer), dx, dy), textureGrad(uMaterialNormals, vec3(uv, layer), dx, dy));
}

/** A layer projected along the three axes and blended by the normal: for stones, which have no texture coordinates.
 *  `p` is in tiles. The returned normal is in the space of `n`. */
Material sampleMaterialTriplanar(float layer, vec3 p, vec3 n) {
  vec3 w = pow(abs(n), vec3(4.0));
  w /= w.x + w.y + w.z;
  Material mx = sampleMaterial(layer, p.zy), my = sampleMaterial(layer, p.xz), mz = sampleMaterial(layer, p.xy);
  Material m;
  m.albedo = mx.albedo * w.x + my.albedo * w.y + mz.albedo * w.z;
  m.height = mx.height * w.x + my.height * w.y + mz.height * w.z;
  m.roughness = mx.roughness * w.x + my.roughness * w.y + mz.roughness * w.z;
  m.occlusion = mx.occlusion * w.x + my.occlusion * w.y + mz.occlusion * w.z;
  // Each projection's bumps, swung into its plane and added to the surface normal.
  m.normal = normalize(n + vec3(0.0, mx.normal.y, mx.normal.x) * w.x + vec3(my.normal.x, 0.0, my.normal.y) * w.y + vec3(mz.normal.xy, 0.0) * w.z);
  return m;
}

/** How wet a point is: 1 under the river's surface and just above it, 0 a hand higher or away from the water. */
float wetness(vec3 world, vec4 river) {
  float side = abs(world.x - river.x) - river.z;
  return smoothstep(0.16, 0.0, world.y - river.y) * smoothstep(2.0, 0.5, side);
}

/** Wet things are darker, more saturated and smoother. */
void applyWetness(inout vec3 albedo, inout float roughness, float wet) {
  albedo = mix(albedo, albedo * albedo * 1.6 + albedo * 0.25, wet * 0.75);
  roughness = mix(roughness, 0.3, wet * 0.85);
}
