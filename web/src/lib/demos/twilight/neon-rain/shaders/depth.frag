#version 450
// The depth pre-pass writes no colour: it only lays down how far the nearest surface is at every pixel, so that the
// geometry pass after it runs its (expensive) material shader once per pixel, for the surface that is actually seen.
void main() {}
