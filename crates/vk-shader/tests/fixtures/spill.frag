#version 450
layout(location = 0) flat in uvec4 id;
layout(location = 1) in vec2 smooth_value;
layout(location = 2) noperspective in float screen_value;
layout(location = 0) out vec4 color;
void main()
{
    color = vec4(float(id.x) + smooth_value.x, smooth_value.y, screen_value, float(id.w));
}
