#version 450
layout(location=0) in mat4 model;
layout(location=4) in ivec2 cell;
layout(location=0) out flat ivec2 vcell;
layout(location=1) out vec3 vcol;
layout(location=2) out noperspective vec2 vlin;
layout(location=3) out centroid vec2 vcen;
void main() {
  vcell = cell; vcol = vec3(float(gl_InstanceIndex)); vlin = vec2(1.0); vcen = vec2(2.0);
  gl_Position = model * vec4(0.0, 0.0, 0.0, 1.0);
  gl_PointSize = 4.0;
}
