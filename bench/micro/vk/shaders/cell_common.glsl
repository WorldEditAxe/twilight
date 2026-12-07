// a 3x3 pixel cell of a 341 x 341 grid on a 1024 x 1024 target; 4 vertices as a triangle strip
vec4 cell_position(uint cell, uint vertex) {
  uint cx = cell % 341u, cy = cell / 341u;
  vec2 c = vec2(float(vertex & 1u), float((vertex >> 1) & 1u));
  vec2 px = vec2(float(cx * 3u), float(cy * 3u)) + c * 3.0;
  return vec4(px * 2.0 / 1024.0 - 1.0, 0.0, 1.0);
}
uint cell_hash(uint cell) { return 0xFF000000u | (((cell * 2654435761u) >> 8) & 0xFFFFFFu); }
