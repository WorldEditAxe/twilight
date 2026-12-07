// A fish, as the compute shader keeps it and the vertex shader draws it.
struct Fish {
	vec4 position;   // xyz, w: phase of the tail beat
	vec4 velocity;   // xyz (m/s), w: how far it is banked into a turn (radians)
};
const int SCHOOLS = 8;

/**
 * Which school a fish belongs to. The fish are stored kind by kind, in runs as long as the kind is common on a reef:
 * clouds of chromis and anthias over the coral, a stream of fusiliers, a great shoal of silversides, and only a few
 * each of the big, solitary kinds. SCHOOL_END[k] is where kind k's run ends, as a share of all the fish.
 */
const float SCHOOL_END[8] = float[](0.17, 0.20, 0.41, 0.47, 0.57, 0.59, 0.61, 1.0);

uint schoolStart(uint school, uint count) {
	return school == 0u ? 0u : uint(SCHOOL_END[school - 1u] * float(count));
}

uint schoolOf(uint index, uint count) {
	for (uint k = 0u; k < 7u; k++) if (index < uint(SCHOOL_END[k] * float(count))) return k;
	return 7u;
}

/** A random member of `school`. */
uint mateOf(uint school, uint count, float random) {
	uint first = schoolStart(school, count), size = max(schoolStart(school + 1u, count), first + 1u) - first;
	if (school == 7u) size = count - first;
	return first + min(uint(random * float(size)), size - 1u);
}

// What is drawn this frame: for each kind, the fish close enough to deserve the fine mesh, and the rest that are in
// view (2 lists per kind). fish.comp fills the lists; an indirect draw per list reads its length from the GPU.
const uint FISH_LISTS = 16u;
const float FISH_FINE_WITHIN = 3.0;   // metres

/** Body length (m): chromis, yellow tang, anthias, sergeant major, fusilier, butterflyfish, blue tang, silverside. */
const float FISH_SIZE[8] = float[](0.09, 0.20, 0.11, 0.17, 0.27, 0.15, 0.25, 0.10);
float sizeOf(uint index, uint count) {
	return FISH_SIZE[schoolOf(index, count)] * (0.8 + 0.45 * hash11(float(index) * 5.13));
}

/** Three numbers that make fish `index` an individual: no two are built, painted or swim quite alike. */
vec3 traitsOf(uint index) {
	return hash31(float(index) * 3.91 + 17.0);
}
