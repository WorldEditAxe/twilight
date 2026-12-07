// Materials of the garden's set dressing (decor.ts), ids 40..59: included by props.frag after common.glsl.
// Each fills in `s` (albedo, N, rough, ao, translucency, f0), adds what the thing gives off to `emission`, and calls
// markTextured() once the surface has its four procedural maps (the coverage debug view).
void decorMaterial(int mat, vec3 P, vec3 N, vec3 V, vec2 uv, inout Surface s, inout vec3 emission) {
  vec4 n2 = texture(uNoise, P.xz * 0.43), n3 = texture(uNoise, P.xz * 3.1 + 0.2);
  s.N = N;   // (s.ao comes in as the occlusion baked into the mesh)
  s.f0 = 0.04;
  s.translucency = 0.0;
  if (mat == 40) {
    // Raked gravel: straight furrows the length of the bed, rings around where the stones stand (uv in metres from
    // the bed's corner), grains of pale granite.
    vec2 q = uv - vec2(5.2, 3.2);
    float rings = 9.0;
    float d = min(min(length(q - vec2(-2.6, 0.6)) / 1.0, length(q - vec2(1.4, -0.9)) / 0.7), length(q - vec2(3.1, 1.2)) / 0.5);
    float lines = d < 2.4 ? d * 1.3 * rings / 2.4 * 0.8 : q.y * 9.0;
    float furrow = 0.5 + 0.5 * cos(lines * TAU);
    float grains = n3.b * 0.6 + n3.r * 0.4;
    s.albedo = mix(vec3(0.30, 0.295, 0.28), vec3(0.42, 0.41, 0.39), grains) * (0.72 + 0.28 * furrow) * (0.9 + 0.2 * n2.r);
    s.rough = 0.9;
    s.N = bumpNormal(P, N, furrow * 1.6 + grains * 0.5, 0.012);
    s.ao *= 0.7 + 0.3 * furrow;
    markTextured();
  } else if (mat == 41) {
    // Moss: soft cushions that run into one another, deep green in their hollows and yellower on their crowns, a
    // velvet of tiny shoots over all of it (no hard edges anywhere: moss has none), dry straw-pale patches.
    vec4 m1 = texture(uNoise, P.xz * 0.9), m2 = texture(uNoise, P.xz * 4.7 + 0.3), m3 = texture(uNoise, P.xz * 19.0);
    float cushion = smoothstep(0.25, 0.75, m1.r * 0.55 + m2.g * 0.45);
    float velvet = m3.r * 0.6 + m3.b * 0.4;
    s.albedo = mix(vec3(0.016, 0.042, 0.009), vec3(0.075, 0.125, 0.024), cushion) * (0.7 + 0.6 * velvet);
    s.albedo = mix(s.albedo, vec3(0.13, 0.13, 0.05), smoothstep(0.62, 0.9, n2.g + m2.b * 0.2) * 0.45);
    s.rough = 0.92 + 0.07 * velvet;
    s.translucency = 0.2;
    s.N = bumpNormal(P, N, cushion * 1.2 + velvet * 0.25, 0.02);
    s.ao *= (0.5 + 0.5 * cushion) * (0.8 + 0.2 * velvet);
    markTextured();
  } else if (mat == 43) {
    // Glazed stoneware (a plant pot): a deep iron-brown glaze that breaks to rust where it runs thin over the rim and
    // the throwing rings, pools dark and glassy lower down; crazed; the foot left bare, and green with damp.
    vec4 c1 = texture(uNoise, vec2(uv.x * 3.0, uv.y * 0.9) + P.xz * 0.37), c2 = texture(uNoise, uv * 21.0 + P.xz * 1.3);
    float rings = 0.5 + 0.5 * sin(uv.y * 260.0 + c1.r * 5.0);
    float thin = smoothstep(0.45, 0.85, c1.g + 0.25 * rings + 0.35 * smoothstep(0.6, 1.0, N.y));
    vec3 glaze = mix(vec3(0.028, 0.034, 0.046), vec3(0.19, 0.085, 0.035), thin);
    glaze = mix(glaze, vec3(0.05, 0.11, 0.12), smoothstep(0.62, 0.8, c1.b) * (1.0 - thin) * 0.6);   // a celadon run
    float craze = smoothstep(0.06, 0.02, c2.a) * 0.5;
    float bare = smoothstep(0.035, 0.015, uv.y);
    s.albedo = mix(glaze * (1.0 - 0.5 * craze), mix(vec3(0.17, 0.11, 0.075), vec3(0.06, 0.09, 0.04), c1.r) * (0.8 + 0.4 * c2.g), bare);
    s.rough = mix(0.22 + 0.25 * thin + 0.25 * craze + 0.1 * c2.b, 0.9, bare);
    s.f0 = 0.05;
    s.N = bumpNormal(P, N, rings * 0.15 + c2.r * 0.25 * bare - craze * 0.5, 0.0012);
    s.ao *= 1.0 - 0.3 * craze;
    markTextured();
  } else if (mat == 44) {
    // The sawn end of a log (uv: metres from its pith): growth rings, wide early wood and narrow dark late wood, the
    // heartwood darker than the sapwood round it, checks opening from the pith as it dries, the saw's kerf marks.
    float r = length(uv), a = atan(uv.y, uv.x);
    vec4 w = texture(uNoise, uv * 3.0 + P.xy * 0.7);
    float ring = r * 190.0 + (w.r - 0.5) * 4.0 + 1.5 * sin(a * 3.0 + w.g * 4.0);
    float late = smoothstep(0.55, 0.95, fract(ring));
    vec3 wood = mix(vec3(0.36, 0.25, 0.14), vec3(0.20, 0.115, 0.06), smoothstep(0.045, 0.02, r + (w.b - 0.5) * 0.02));
    wood *= 1.0 - 0.3 * late;
    float check = smoothstep(0.06, 0.0, abs(sin(a * 2.5 + w.g * 2.0))) * smoothstep(0.065, 0.0, r) * step(0.45, w.a + 0.3);
    float kerf = 0.5 + 0.5 * sin(dot(uv, vec2(0.6, 0.8)) * 900.0 + w.b * 3.0);
    float grey = smoothstep(0.4, 0.8, texture(uNoise, P.xy * 0.9 + P.z).g);                   // weathered silver
    s.albedo = mix(wood, vec3(0.24, 0.225, 0.20), grey * 0.6) * (0.9 + 0.1 * kerf) * (1.0 - 0.8 * check);
    s.rough = 0.8 + 0.15 * late;
    s.N = bumpNormal(P, N, kerf * 0.2 - late * 0.4 - check * 2.0, 0.0012);
    s.ao *= 1.0 - 0.6 * check;
    markTextured();
  } else if (mat == 45) {
    // A living bamboo culm (u round it, v along it in metres): deep green, bloomed with wax below every node, a pale
    // ring at the node itself and the scar of the fallen sheath; glossy, as hard as glass; yellowing with age.
    float joint = uv.y / 0.34 + 0.3 * texture(uNoise, vec2(P.x * 0.7 + P.z * 0.9, 0.5)).r;
    float f = fract(joint);
    float node = smoothstep(0.035, 0.0, abs(f - 0.5));
    float bloom = smoothstep(0.5, 0.36, f) * smoothstep(0.2, 0.36, f);
    vec4 c = texture(uNoise, vec2(uv.x * 1.3, uv.y * 0.6) + floor(joint) * 0.37), fine = texture(uNoise, vec2(uv.x * 9.0, uv.y * 1.1));
    vec3 green = mix(vec3(0.035, 0.115, 0.03), vec3(0.11, 0.21, 0.055), c.r);
    green = mix(green, vec3(0.30, 0.27, 0.11), smoothstep(0.62, 0.9, c.g) * 0.55);              // an old cane, going yellow
    s.albedo = mix(green * (0.85 + 0.3 * fine.b), vec3(0.20, 0.27, 0.19), bloom * 0.45);
    s.albedo = mix(s.albedo, vec3(0.29, 0.27, 0.19), node * 0.8);
    s.albedo *= 1.0 - 0.5 * smoothstep(0.02, 0.0, abs(f - 0.46));                              // the scar's shadow line
    s.rough = 0.2 + 0.3 * bloom + 0.45 * node + 0.1 * (fine.g - 0.5);
    s.f0 = 0.05;
    s.translucency = 0.08;
    s.N = bumpNormal(P, N, node * 1.0 + fine.b * 0.06, 0.004);
    s.ao *= 1.0 - 0.3 * node;
    markTextured();
  } else {
    // A paper lantern: red-brown paper over bamboo ribs, the flame showing through, brighter low down.
    float ribs = 0.5 + 0.5 * cos(uv.y * 190.0);
    float fibres = texture(uNoise, uv * vec2(9.0, 40.0)).b;
    s.albedo = mix(vec3(0.30, 0.07, 0.035), vec3(0.42, 0.13, 0.06), fibres) * (0.8 + 0.2 * ribs);
    s.rough = 0.8;
    s.translucency = 0.5;
    s.N = bumpNormal(P, N, ribs * 0.6 + fibres * 0.3, 0.004);
    float night = uPlanetColor.w;
    emission = vec3(1.0, 0.42, 0.14) * (0.25 + 3.2 * night) * (0.75 + 0.25 * ribs) * (0.85 + 0.15 * sin(uEye.w * 7.0 + P.x * 5.0 + P.z * 3.0));
    markTextured();
  }
}
