#version 450
// Sand, rock, coral and kelp. Every surface is lit the same way (scene.glsl); what differs between materials is the
// skeleton under the light: ripples and shell grit in sand, the labyrinth of a brain coral, the polyps of a staghorn.
#include "common.glsl"
#include "scene.glsl"

layout(location = 0) in vec3 vWorld;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec4 vParams;
layout(location = 3) in vec3 vLocal;
layout(location = 4) in vec3 vBase;
layout(location = 5) in vec3 vTip;
layout(location = 6) flat in vec2 vMaterial;

layout(location = 0) out vec4 outColor;

const int SEABED = 0, ROCK = 1, BRANCHING = 2, BRAIN = 3, TABLE = 4, FAN = 5, ANEMONE = 6, SPONGE = 7, WHIP = 8, VASE = 9, FINGER = 10, KELP = 11, CLAM = 12,
	WOOD = 13, STONE = 14, METAL = 15, JELLY = 16, MANTA = 17, REEF_ROCK = 18;

/**
 * Whether `b` holds for any pixel of this pixel's 2 x 2 block (the same answer for all four): the block's four values are
 * read back from fine derivatives. A branch on it is uniform across the block, so derivatives taken inside it are valid.
 */
bool inAnyOfQuad(bool b) {
	float v = b ? 1.0 : 0.0;
	float dx = dFdxFine(v), dy = dFdyFine(v);
	return v + abs(dx) + abs(dy) + abs(dFdyFine(dx)) > 0.0;
}

/**
 * Reef rock is never bare: grey limestone under pink coralline algae, olive turf, rust and mustard sponges, and
 * crusts of small coral. Returns the colour; tilts the normal by the stone's roughness and darkens its pits.
 */
vec3 rock(vec3 p, inout vec3 n, inout float occlusion, out float gloss) {
	vec4 coarse = triplanar(uDetail, p, n, 0.061);
	vec4 mid = triplanar(uDetail, p, n, 0.27);
	vec4 fine = triplanar(uDetail, p, n, 1.3);
	vec3 stone = mix(vec3(0.22, 0.20, 0.17), vec3(0.52, 0.48, 0.40), fine.r * 0.6 + mid.a * 0.4);
	vec3 coralline = mix(vec3(0.40, 0.27, 0.30), vec3(0.62, 0.48, 0.52), fine.a);
	vec3 turf = mix(vec3(0.10, 0.15, 0.05), vec3(0.27, 0.30, 0.10), fine.g);
	float pink = smoothstep(0.47, 0.60, coarse.a + 0.25 * (mid.r - 0.5));
	float green = smoothstep(0.50, 0.66, coarse.r + 0.3 * (mid.g - 0.5)) * (0.3 + 0.7 * clamp(n.y, 0.0, 1.0));
	vec3 c = mix(stone, coralline, pink * 0.7);
	c = mix(c, turf, green);
	// Crusts: patches a hand or two wide, each in one of a few colours picked by a slower noise.
	float crusted = smoothstep(0.57, 0.64, mid.r + 0.15 * (fine.a - 0.5)) * smoothstep(0.40, 0.55, coarse.g + 0.2 * mid.a);
	vec3 crust = mix(vec3(0.52, 0.42, 0.14), vec3(0.42, 0.30, 0.40), smoothstep(0.42, 0.58, coarse.b + 0.3 * coarse.r));
	crust = mix(crust, vec3(0.60, 0.30, 0.14), smoothstep(0.60, 0.72, mid.a));
	crust = mix(crust, vec3(0.26, 0.38, 0.30), smoothstep(0.68, 0.78, coarse.a));
	// (Crusts keep to what faces up or lies in a hollow: not scattered evenly, like spots.)
	crusted *= smoothstep(0.1, 0.7, n.y) * 0.65 + 0.35 * smoothstep(0.75, 0.45, occlusion);
	c = mix(c, crust * (0.55 + 0.7 * fine.g), crusted * 0.6);
	// Walls, out of the sun and the sediment, belong to the sponges and sea squirts: splashes of orange, yellow,
	// red and lavender.
	// (Only where some of the 2 x 2 block of pixels is wall: elsewhere the splashes are weighted by 0.)
	float wall = smoothstep(0.75, 0.35, n.y);
	if (inAnyOfQuad(wall > 0.0)) {
		vec4 splash = triplanar(uDetail, p, n, 0.43);
		vec3 sponge = mix(vec3(0.80, 0.36, 0.08), vec3(0.82, 0.66, 0.12), smoothstep(0.4, 0.6, coarse.b + 0.3 * mid.r));
		sponge = mix(sponge, vec3(0.62, 0.14, 0.12), smoothstep(0.58, 0.7, coarse.r));
		sponge = mix(sponge, vec3(0.56, 0.46, 0.74), smoothstep(0.62, 0.72, mid.a));
		c = mix(c, sponge * (0.6 + 0.6 * fine.g), wall * smoothstep(0.52, 0.6, splash.r + 0.25 * (fine.a - 0.5)) * 0.85);
	}
	// Pits and pores read as dark; ridges catch the light.
	float pits = mid.b * 0.6 + fine.b * 0.4;
	c *= 0.65 + 0.65 * pits;
	occlusion *= 0.55 + 0.45 * smoothstep(0.05, 0.5, pits);
	n = detailNormal(uNormals, false, p, n, 0.33, 0.9);
	n = detailNormal(uNormals, false, p, n, 1.7, 0.55);
	if (inAnyOfQuad(crusted > 0.0)) n = detailNormal(uNormals, true, p, n, 2.6, 0.5 * crusted);   // (a tilt of 0 elsewhere)
	// Roughness, mapped: limestone and algal turf are chalk; coralline crust is smooth and wet; sponge is in between;
	// the bottoms of pits hold a film of slime.
	gloss = 0.03 + 0.30 * pink * (1.0 - green) + 0.18 * crusted + 0.12 * smoothstep(0.35, 0.1, pits);
	return c;
}

/**
 * The arches, the tunnel and the ledges: reef limestone as the sea keeps it. What grows where follows the shape
 * (rock.ts gives every vertex `open`, 1 on open stone and toward 0 in a crevice, and its occlusion): dusty pink
 * coralline crust over most of the open stone, its growing edge paler; a fuzz of olive turf algae holding sediment on
 * what faces up; sponges and sea squirts, orange, red, yellow and lavender, filling the hollows and the undersides;
 * bare cream-grey stone showing at fresh breaks and on the ridges.
 */
vec3 reefRock(vec3 p, inout vec3 n, inout float occlusion, float open, out float gloss, out float scatter) {
	vec3 g = n;
	vec4 slow = triplanar(uDetail, p, g, 0.045);
	vec4 big = triplanar(uDetail, p, g, 0.13);
	vec4 mid = triplanar(uDetail, p, g, 0.47);
	vec4 fine = triplanar(uDetail, p, g, 1.9);
	vec4 speck = triplanar(uDetail, p, g, 5.3);
	float up = g.y;
	float hollow = 1.0 - smoothstep(0.05, 0.75, open);
	float deep = smoothstep(0.75, 0.4, occlusion);                     // hidden from most of the water
	// Limestone: warm grey-brown, with the faint banding of its beds; browner down in the pits.
	float beds = 0.5 + 0.5 * sin(p.y * 9.0 + big.r * 7.0);
	vec3 stone = mix(vec3(0.13, 0.11, 0.09), vec3(0.34, 0.30, 0.24), clamp(0.45 * fine.r + 0.25 * mid.a + 0.15 * beds + 0.15 * speck.r, 0.0, 1.0));
	stone = mix(stone * vec3(0.78, 0.7, 0.6), stone, smoothstep(0.05, 0.3, fine.b));
	// Who holds which part of the stone, in patches a metre or two across: coralline crust (most of the open stone),
	// brown algal turf (what faces up, and some of the walls), bare dark stone.
	float zone = slow.a * 0.6 + big.r * 0.4;
	float sheet = zone + 0.25 * (mid.r - 0.5) + 0.3 * open - 0.12 * max(up, 0.0) - 0.08;
	float crust = smoothstep(0.47, 0.51, sheet);
	float edge = smoothstep(0.46, 0.485, sheet) * (1.0 - smoothstep(0.495, 0.53, sheet));
	// Dusty pink: warm enough that the blue of the water leaves it pink, not lilac; mottled, knobbly, its edge pale.
	vec3 coralline = mix(vec3(0.44, 0.10, 0.20), vec3(0.74, 0.28, 0.38), clamp(0.35 * fine.a + 0.3 * mid.g + 0.35 * speck.g, 0.0, 1.0));
	coralline = mix(coralline, vec3(0.42, 0.12, 0.36), smoothstep(0.55, 0.72, big.a) * 0.5);   // mauve in places
	coralline = mix(coralline, vec3(0.82, 0.50, 0.54), edge * 0.5);                             // the pale growing edge
	coralline *= 0.75 + 0.4 * speck.b;
	float turf = smoothstep(0.45, 0.8, up + 0.5 * (big.a - 0.5) + 0.3 * (fine.g - 0.5)) * smoothstep(0.3, 0.65, open);
	turf = max(turf, smoothstep(0.62, 0.7, 1.0 - zone + 0.2 * (mid.a - 0.5)) * smoothstep(0.4, 0.7, open) * 0.85);
	vec3 algae = mix(vec3(0.08, 0.075, 0.03), vec3(0.25, 0.21, 0.09), clamp(fine.r * 0.5 + mid.g * 0.2 + speck.r * 0.3, 0.0, 1.0));
	algae = mix(algae, vec3(0.40, 0.34, 0.22), smoothstep(0.6, 0.8, slow.r) * 0.5);             // silted
	// Sponges and sea squirts, in the deep crevices and caves and on the undersides, never in the small pits: one
	// colour per patch (slow noises), broken up at their own size so they are colonies, not stains.
	float hidden = deep * 0.75 + hollow * 0.3 + smoothstep(-0.3, -0.85, up) * 0.25;
	float sponged = smoothstep(0.66, 0.78, hidden + 0.4 * (mid.r - 0.5) + 0.25 * (big.g - 0.5)) * smoothstep(0.3, 0.45, mid.g);
	vec3 sponge = mix(vec3(0.80, 0.30, 0.06), vec3(0.82, 0.58, 0.12), smoothstep(0.42, 0.5, slow.r));
	sponge = mix(sponge, vec3(0.62, 0.10, 0.08), smoothstep(0.56, 0.62, big.a));
	sponge = mix(sponge, vec3(0.46, 0.24, 0.50), smoothstep(0.66, 0.72, slow.a));
	// (Porous: oscules and a velvety surface, not paint.)
	sponge *= (0.55 + 0.6 * speck.g) * (0.8 + 0.3 * fine.r);
	vec3 c = stone;
	c = mix(c, coralline, crust * 0.95);
	c = mix(c, algae, turf * 0.85);
	c = mix(c, sponge, sponged);
	// Pores and pits (small, softened where crust and turf fill them); the crevices dark.
	float pits = mix(fine.b, 0.5, 0.5 * max(crust, turf));
	c *= 0.75 + 0.3 * smoothstep(0.02, 0.35, pits);
	c *= 0.62 + 0.38 * smoothstep(0.2, 0.75, fine.r * 0.6 + speck.a * 0.4) + 0.12 * (mid.a - 0.5);
	c *= 1.0 - 0.6 * hollow * (1.0 - sponged);
	occlusion *= 0.7 + 0.3 * smoothstep(0.05, 0.5, pits);
	// Relief: rough stone at three sizes; the crust smooths it and adds its own knobbly texture; turf softens it.
	n = detailNormal(uNormals, false, p, n, 0.31, 1.8 * (1.0 - 0.4 * turf));
	n = detailNormal(uNormals, false, p, n, 1.1, 1.4 * (1.0 - 0.4 * crust));
	n = detailNormal(uNormals, false, p, n, 3.3, 0.9 * (1.0 - 0.6 * turf));
	if (inAnyOfQuad(crust + sponged > 0.0)) n = detailNormal(uNormals, true, p, n, 2.7, 0.55 * crust + 0.7 * sponged);
	gloss = 0.04 + 0.18 * crust * (1.0 - turf) + 0.15 * sponged;
	scatter = 0.25 * sponged + 0.1 * turf;
	return c;
}

/** The seabed's small-scale height, 0 (the bottom of a pit) to 1: the cell pattern of the rock at two sizes. */
float reliefHeight(vec2 xz, float lod) {
	return textureLod(uDetail, xz * 0.27, lod).b * 0.6 + textureLod(uDetail, xz * 1.3, lod + 2.0).b * 0.4;
}

void main() {
	int material = int(vMaterial.x + 0.5);
	vec3 p = vWorld;
	vec3 n = normalize(vNormal);
	if (!gl_FrontFacing) n = -n;
	float growth = vParams.y;
	float occlusion = vParams.w;
	float scatter = 0.0;
	float gloss = 0.3;
	float sheer = 0.0;         // how much of the open water behind shows through (jellyfish)
	vec3 glow = vec3(0.0);     // light the surface gives off itself: fluorescent pigments, re-emitting blue light as green, pink or orange
	vec3 albedo;

	if (material == SEABED) {
		float stony = vParams.x;
		// Relief (parallax occlusion mapping). The seabed's mesh has a vertex every 30 cm; the pits and knobs of reef rock
		// are centimetres. So the surface is given depth here: the view ray is marched down through a height field
		// (the same pattern that colours the rock: pale ridges are high, dark pits are low) until it goes under; what
		// is shaded is the point it found, which near features slide over and hide. A second, short march toward the sun
		// tells whether a ridge shades it.
		float reliefShade = 1.0;
		vec3 toEye = G.camera.xyz - p;
		float eyeDistance = length(toEye);
		float rocky = smoothstep(0.3, 0.7, stony + smoothstep(0.86, 0.66, n.y));
		// (The height field lies in the horizontal plane: on a wall it would smear, so the relief fades out as the ground
		// steepens.)
		float depth = (0.02 + 0.11 * rocky) * smoothstep(16.0, 9.0, eyeDistance) * smoothstep(0.55, 0.8, n.y);
		if (depth > 0.001 && toEye.y > 0.0) {
			float lod = clamp(log2(eyeDistance) - 0.5, 0.0, 4.0);
			vec3 v = toEye / eyeDistance;
			// Across the whole depth the ray travels this far sideways (limited at grazing angles, where it would smear).
			vec2 reach = -v.xz / max(v.y, 0.3) * depth;
			const int LAYERS = 8;
			float travelled = 0.0, under = 0.0, last = 0.0;
			for (int i = 0; i < LAYERS; i++) {
				float sunk = 1.0 - reliefHeight(p.xz + reach * travelled, lod);
				if (travelled >= sunk) { under = travelled - sunk; break; }
				last = sunk - travelled;
				travelled += 1.0 / float(LAYERS);
			}
			travelled -= (1.0 / float(LAYERS)) * under / max(under + last, 1e-4);     // where between the last two layers
			vec2 found = p.xz + reach * travelled;
			// Toward the sun: does the height field rise above the line?
			float here = reliefHeight(found, lod);
			vec2 sunward = G.sun.xz / max(G.sun.y, 0.3) * depth;
			float blocked = 0.0;
			for (int i = 1; i <= 3; i++) {
				float t = float(i) / 3.0;
				blocked = max(blocked, (reliefHeight(found + sunward * t * (1.0 - here), lod) - (here + t * (1.0 - here))) * 6.0);
			}
			reliefShade = 1.0 - 0.6 * clamp(blocked, 0.0, 1.0);
			p.xz = found;
			p.y -= depth * travelled;
			occlusion *= 0.6 + 0.4 * here;
		}
		vec4 slow = texture(uDetail, p.xz * 0.017);
		vec4 grain = texture(uDetail, p.xz * 1.9);
		// (Sand does not lie on steep ground.)
		float edge = smoothstep(0.38, 0.62, stony + smoothstep(0.86, 0.66, normalize(vNormal).y) + (grain.a - 0.5) * 0.35 + (texture(uDetail, p.xz * 0.21).r - 0.5) * 0.5);
		// Sand and rock are each worked out only where they show: nowhere in a 2 x 2 block of pixels that is all sand, or all
		// rock, is the other needed (it is weighted by 0). Decided per block, so the derivatives inside stay valid.
		vec3 sand = vec3(0.0), sandN = n, stone = vec3(0.0), rockN = n;
		float sandOcclusion = 0.0, rockOcclusion = occlusion, rockGloss = 0.0;
		if (inAnyOfQuad(edge < 1.0)) {
			// Ripples: the swell combs the sand into ridges across its path, a hand apart, wandering and forking; steeper on
			// one side. Slopes too steep to hold sand have none.
			float flatness = smoothstep(0.80, 0.97, n.y);
			vec2 q = p.xz + 3.5 * (slow.ra - 0.5);
			vec2 across = normalize(vec2(0.86, 0.5) + 0.5 * (slow.gb - 0.5));
			float phase = dot(q, across) * 30.0 + 4.0 * slow.g + 2.5 * texture(uDetail, p.xz * 0.11).r;
			// Finer than a few pixels they would shimmer: let them fade into the distance.
			flatness *= smoothstep(1.6, 0.5, fwidth(phase));
			float crest = sin(phase) + 0.28 * sin(2.0 * phase + 1.1);
			float dcrest = cos(phase) + 0.56 * cos(2.0 * phase + 1.1);
			// A second, larger undulation: megaripples a metre apart.
			float phase2 = dot(q, across) * 5.5 + 9.0 * slow.a;
			float height = (0.5 + 0.5 * crest * flatness) * 0.9 + 0.5 * sin(phase2);
			vec2 slope = across * (0.03 * dcrest * flatness + 0.03 * cos(phase2));
			sandN = normalize(n - vec3(slope.x, 0.0, slope.y) * 6.0);
			sandN = detailNormal(uNormals, false, p, sandN, 3.1, 0.35);
			sandN = detailNormal(uNormals, true, p, sandN, 7.0, 0.3);
			// Coral sand: nearly white on the crests, greyer in the troughs where finer, darker matter settles.
			sand = mix(vec3(0.72, 0.66, 0.54), vec3(0.97, 0.93, 0.83), clamp(0.42 + 0.12 * height + 0.4 * grain.r, 0.0, 1.0));
			sand = mix(sand, vec3(0.50, 0.47, 0.40), smoothstep(0.52, 0.75, slow.a) * 0.4);
			// Rubble: bits of dead coral and shell, a few centimetres across, some bleached, some overgrown.
			vec4 bits = texture(uDetail, p.xz * 2.3 + 0.37);
			vec4 which = texture(uDetail, p.xz * 0.31);
			float bit = smoothstep(0.80, 0.86, bits.g) * smoothstep(0.35, 0.6, which.r + 0.4 * slow.r);
			vec3 bitColor = mix(vec3(0.95, 0.93, 0.88), mix(vec3(0.36, 0.24, 0.26), vec3(0.30, 0.33, 0.20), which.g), step(0.55, which.a));
			sand = mix(sand, bitColor, bit * 0.85);
			sandN = normalize(mix(sandN, detailNormal(uNormals, true, p, n, 2.3, 1.2), bit * 0.7));
			sandOcclusion = occlusion * (0.88 + 0.12 * clamp(0.5 + 0.5 * crest * flatness, 0.0, 1.0)) * (1.0 - 0.3 * bit * (1.0 - bits.g));
		}
		// Where the reef breaks through, rock.
		if (inAnyOfQuad(edge > 0.0)) stone = rock(p, rockN, rockOcclusion, rockGloss);
		albedo = mix(sand, stone, edge) * reliefShade;
		n = normalize(mix(sandN, rockN, edge));
		occlusion = mix(sandOcclusion, rockOcclusion, edge);
		// Grains of shell flash as the light plays over them.
		float sparkle = pow(texture(uDetail, p.xz * 9.0).g, 14.0);
		gloss = mix(0.08 + 1.6 * sparkle, rockGloss, edge);
	} else if (material == REEF_ROCK) {
		albedo = reefRock(p, n, occlusion, vParams.x, gloss, scatter);
	} else if (material == ROCK) {
		albedo = rock(p, n, occlusion, gloss) * mix(0.85, 1.15, vBase.r);
	} else if (material == BRAIN) {
		// The labyrinth (grown by reaction-diffusion, noise.ts): broad pale ridges, dark valleys between them.
		const float GROOVES = 1.05;
		vec4 maze = triplanar(uMaze, vLocal, n, GROOVES);
		float ridge = smoothstep(0.22, 0.78, maze.r);
		vec4 mottle = triplanar(uDetail, vLocal, n, 0.5);
		albedo = mix(vBase * 1.1, vTip * 0.9, ridge) * (0.88 + 0.24 * mottle.a);
		// A faint green fluorescence along the very tops of the ridges, as many brain corals have.
		albedo = mix(albedo, albedo * vec3(0.8, 1.2, 0.8), smoothstep(0.75, 0.95, maze.r) * 0.35);
		vec3 w = pow(abs(n), vec3(4.0));
		w /= w.x + w.y + w.z;
		vec2 sx = texture(uMaze, vLocal.zy * GROOVES).gb * 2.0 - 1.0, sy = texture(uMaze, vLocal.xz * GROOVES).gb * 2.0 - 1.0, sz = texture(uMaze, vLocal.xy * GROOVES).gb * 2.0 - 1.0;
		n = normalize(n - 2.2 * (w.x * vec3(0.0, sx.y, sx.x) + w.y * vec3(sy.x, 0.0, sy.y) + w.z * vec3(sz.x, sz.y, 0.0)));
		occlusion *= 0.5 + 0.5 * ridge;
		scatter = 0.15;
		gloss = mix(0.38, 0.10, ridge);                   // the valleys are living tissue, wet; the ridge tops bare skeleton
	} else if (material == FAN || material == WHIP) {
		albedo = mix(vBase, vTip, growth);
		// Polyps along the branches, white and extended to feed.
		float polyps = smoothstep(0.55, 0.75, texture(uDetail, vec2(vParams.x * 2.0, growth * 37.0)).g);
		albedo = mix(albedo, vec3(0.96, 0.93, 0.86), polyps * 0.4);
		scatter = 0.7;
		gloss = mix(0.25, 0.6, polyps);                   // slick polyps on a matte horny stem
	} else if (material == ANEMONE) {
		albedo = mix(vBase, vTip, smoothstep(0.5, 1.0, growth));
		albedo *= 0.85 + 0.3 * sin(vParams.x * 6.2832 * 2.0);
		scatter = 1.0;
		gloss = 0.8;
	} else if (material == SPONGE) {
		vec4 pores = triplanar(uDetail, vLocal, n, 4.1);
		albedo = mix(vBase, vTip, growth * 0.6 + 0.4 * pores.r);
		albedo *= 0.5 + 0.6 * pores.g;
		n = detailNormal(uNormals, true, vLocal, n, 6.0, 0.9);
		n = detailNormal(uNormals, false, vLocal, n, 2.0, 0.4);
		occlusion *= 0.6 + 0.4 * pores.g;
		scatter = 0.35;
		gloss = 0.05 + 0.3 * smoothstep(0.5, 0.2, pores.g);   // dry-looking felt, wet in the pores
	} else if (material == CLAM) {
		if (growth > 0.85) {
			// The mantle of a giant clam: velvet flesh full of algae and of iridophores, cells that scatter the light back
			// in electric blues and greens, in spots and wandering lines. The colour slides with the angle of view.
			vec4 spots = triplanar(uDetail, vLocal, n, 5.5);
			vec4 lines = triplanar(uMaze, vLocal, n, 4.0);
			vec3 view = normalize(G.camera.xyz - p);
			vec3 sheen = 0.5 + 0.5 * cos(6.2832 * (dot(n, view) * 0.6 + vMaterial.y + vec3(0.55, 0.25, 0.0)));
			albedo = mix(vBase, vTip, smoothstep(0.35, 0.65, lines.r));
			albedo = mix(albedo, sheen * vec3(0.3, 0.9, 1.0), smoothstep(0.62, 0.8, spots.g) * 0.75);
			glow = albedo * 0.10;
			scatter = 0.8;
			gloss = 0.7;
		} else {
			// The shell: fluted limestone, overgrown.
			albedo = rock(p, n, occlusion, gloss) * 1.25;
		}
	} else if (material >= WOOD && material <= METAL) {
		// What people made, a long time under water. Under the growth it is still what it was:
		vec3 own;
		if (material == WOOD) {
			// Waterlogged timber. vParams.xy are metres along the plank and across it (structures.ts): the grain runs
			// along, in long wandering streaks; checks (drying splits from before she sank) follow it; shipworm has
			// riddled it with holes; the surface is soft and furred. An end face shows rings instead.
			bool endGrain = vParams.x < -50.0;
			vec2 plank = endGrain ? vLocal.yz * 3.0 : vec2(vParams.x, vParams.y);
			vec4 streak = texture(uDetail, vec2(plank.x * 0.11 + vMaterial.y, plank.y * 2.6));
			vec4 fibre = texture(uDetail, vec2(plank.x * 0.5, plank.y * 9.0));
			float grain = endGrain ? 0.5 + 0.5 * sin(length(plank - 0.3) * 60.0) : streak.r * 0.6 + fibre.r * 0.4;
			own = mix(vBase * 0.75, vTip, grain);
			float split = endGrain ? 0.0 : smoothstep(0.035, 0.0, abs(fract(plank.y * 5.0 + 0.6 * streak.a) - 0.5)) * smoothstep(0.45, 0.6, streak.g);
			vec4 holes = texture(uDetail, plank * vec2(1.7, 4.1) + 0.3);
			float worm = smoothstep(0.86, 0.92, holes.g) * smoothstep(0.4, 0.6, streak.a);
			own *= (1.0 - 0.75 * split) * (1.0 - 0.8 * worm);
			occlusion *= 1.0 - 0.5 * max(split, worm);
			// The grain as relief: ridges along the plank.
			vec3 acrossDir = normalize(cross(n, normalize(dFdx(p) * dFdx(vParams.x) + dFdy(p) * dFdy(vParams.x) + vec3(1e-6))) + vec3(1e-6));
			n = normalize(n + acrossDir * (fibre.r - 0.5) * 0.5 + acrossDir * split * 0.6);
			gloss = 0.1;
		} else if (material == STONE) {
			// Cut stone, laid in courses. Blocks 45 cm high and about twice as long, each course half a block along from
			// the one below; each block its own shade; faces dressed with a chisel (a fine, even tooling, not noise);
			// edges worn round; open joints where the mortar has washed out.
			float course = vLocal.y / 0.45;
			float row = floor(course);
			float run = (abs(n.x) > abs(n.z) ? vLocal.z : vLocal.x) / 0.9 + 0.5 * mod(row, 2.0);
			vec2 inBlock = vec2(fract(run), fract(course));
			float tone = hash12(vec2(floor(run), row) + floor(vMaterial.y * 7.0));
			// Distance to the nearest joint, in metres; a vertical face has both kinds, a level one (a lintel's top) few.
			float steep = smoothstep(0.75, 0.4, abs(n.y));
			float joint = min(min(inBlock.x, 1.0 - inBlock.x) * 0.9, min(inBlock.y, 1.0 - inBlock.y) * 0.45);
			float mortar = smoothstep(0.012, 0.004, joint) * steep;
			float wear = smoothstep(0.05, 0.012, joint) * steep;
			vec4 pit = triplanar(uDetail, vLocal, n, 0.6);
			float tooling = 0.5 + 0.5 * sin((vLocal.x + vLocal.y * 0.6 + vLocal.z) * 120.0 + tone * 30.0);
			own = mix(vBase, vTip, 0.25 + 0.5 * tone + 0.25 * pit.r) * (0.94 + 0.06 * tooling);
			own *= (1.0 - 0.7 * mortar) * (1.0 - 0.25 * smoothstep(0.75, 0.9, pit.g));     // open joints; a few pock marks
			occlusion *= 1.0 - 0.6 * mortar;
			// The worn edge turns the face's normal toward the joint.
			vec2 toward = vec2(inBlock.x < 0.5 ? -1.0 : 1.0, inBlock.y < 0.5 ? -1.0 : 1.0) * vec2(step(min(inBlock.x, 1.0 - inBlock.x) * 0.9, min(inBlock.y, 1.0 - inBlock.y) * 0.45), 0.0);
			toward.y = (1.0 - abs(toward.x)) * (inBlock.y < 0.5 ? -1.0 : 1.0);
			vec3 sideways = normalize(cross(vec3(0.0, 1.0, 0.0), n) + vec3(1e-5, 0.0, 0.0));
			n = normalize(n + (sideways * toward.x + vec3(0.0, toward.y, 0.0)) * wear * 0.55);
			n = detailNormal(uNormals, false, vLocal, n, 0.5, 0.25);
			gloss = 0.08;
		} else {
			// iron: black where it is sound, orange where it rusts, in blisters.
			vec4 scab = triplanar(uDetail, vLocal, n, 2.4);
			float rust = smoothstep(0.35, 0.65, scab.r + 0.3 * (scab.a - 0.5));
			own = mix(vBase, vTip, rust) * (0.7 + 0.5 * scab.g);
			n = detailNormal(uNormals, true, vLocal, n, 3.0, 0.8);
			gloss = mix(0.3, 0.05, rust);
		}
		// And over it the reef: crust takes the upward faces first, and the places a slow noise picks.
		vec4 claim = triplanar(uDetail, p, n, 0.31);
		// (Sediment and spores settle on what faces up: tops are overgrown, walls patchy, undersides nearly clean.)
		float grown = smoothstep(0.42, 0.62, claim.a * 0.55 + claim.r * 0.25 + 0.34 * normalize(vNormal).y + (material == WOOD ? 0.02 : 0.0));
		// (Worked out only for the 2 x 2 blocks of pixels that show some of it: elsewhere it is weighted by 0.)
		vec3 crustN = n, crust = vec3(0.0);
		float crustOcclusion = occlusion, crustGloss = 0.0;
		if (inAnyOfQuad(grown > 0.0)) crust = rock(p, crustN, crustOcclusion, crustGloss) * 1.25;
		albedo = mix(own, crust, grown * 0.85);
		n = normalize(mix(n, crustN, grown));
		occlusion = mix(occlusion, crustOcclusion, grown) * vParams.w;
		gloss = mix(gloss, crustGloss, grown);
	} else if (material == JELLY) {
		// A jellyfish is nearly water: what shows is its rim, its four horseshoe gonads through the bell, and the light
		// it gathers. The rest of it lets the water behind show through (`sheer`, applied at the end).
		vec3 view = normalize(G.camera.xyz - p);
		float rim = pow(1.0 - abs(dot(n, view)), 1.5);
		float rings = smoothstep(0.75, 0.85, growth) * smoothstep(0.98, 0.9, growth) * (0.5 + 0.5 * cos(vParams.x * 6.2832 * 4.0));
		sheer = 1.0 - clamp(0.25 + 0.6 * rim + 0.5 * rings, 0.0, 1.0);
		albedo = mix(vBase, vTip, rings);
		glow = mix(vBase, vTip, 0.5) * (0.12 + 0.3 * rim);
		scatter = 2.0;
		gloss = 0.85;
	} else if (material == MANTA) {
		// drifters.ts: vParams.x runs along the chord (0 leading edge, 1 trailing edge; 1.5 on the horns and the tail),
		// vParams.y is 1 on the back and 0 on the belly, vParams.z is the beat, from which the span (0 body, 1 tip).
		float chord = vParams.x, s = pow(max(vParams.z, 0.0), 1.0 / 1.6);
		bool disc = chord < 1.2;
		float top = smoothstep(0.3, 0.7, growth);
		vec4 mark = texture(uDetail, vLocal.xz * 0.21 + vMaterial.y);
		vec4 speck = texture(uDetail, vLocal.xz * 0.55 + vMaterial.y * 1.7);
		// The back: blue-black, satiny; two white shoulder patches behind the head, their inner edges along the body,
		// their back edges slanting forward to the wing (the dark between them makes a T); paler mottling round them.
		float shoulder = disc ? smoothstep(0.1, 0.14, s) * smoothstep(0.66, 0.58, s) * smoothstep(0.05, 0.09, chord)
			* smoothstep(0.03, -0.02, chord - (0.56 - 0.8 * (s - 0.12)) + 0.05 * (mark.r - 0.5)) : 0.0;
		vec3 back = mix(vBase, vec3(0.86, 0.87, 0.86), shoulder * 0.95);
		back = mix(back, vec3(0.32, 0.34, 0.36), smoothstep(0.6, 0.75, mark.a) * smoothstep(0.75, 0.4, s) * (1.0 - shoulder) * 0.5);
		if (!disc) back = mix(vBase, vec3(0.3, 0.31, 0.33), 0.35 * (1.0 - growth) * 4.0);      // the horns are paler inside
		// The belly: white, lit from below by the sand; grey to charcoal margins along the trailing edge and the tips;
		// five gill slits either side of the body, behind the mouth; the mouth itself, dark inside, straight across the
		// front; and a scatter of irregular dark spots over the middle that is each animal's own.
		float margin = disc ? max(smoothstep(0.5, 0.92, chord + 0.1 * (mark.r - 0.5)) * smoothstep(0.1, 0.35, s), smoothstep(0.42, 0.85, s + 0.08 * (mark.a - 0.5))) : 1.0;
		float k = (chord - 0.11 - 0.025 * pow(clamp((s - 0.075) / 0.085, 0.0, 1.0), 2.0)) / 0.048;
		float slit = disc ? smoothstep(0.22, 0.1, abs(k - round(k))) * step(-0.3, k) * step(k, 4.3) * smoothstep(0.07, 0.085, s) * smoothstep(0.17, 0.155, s) : 0.0;
		float mouth = disc ? smoothstep(0.125, 0.105, s) * smoothstep(0.05, 0.015, chord) : 0.0;
		float spots = disc ? smoothstep(0.74, 0.84, speck.g + 0.35 * (speck.a - 0.5)) * smoothstep(0.35, 0.55, mark.r) * smoothstep(0.36, 0.2, s) * smoothstep(0.3, 0.42, chord) * smoothstep(0.92, 0.75, chord) : 0.0;
		vec3 belly = vec3(0.95, 0.95, 0.96) * (1.0 - 0.3 * smoothstep(0.15, 0.7, s)) * (1.0 - 0.75 * margin * (0.75 + 0.25 * mark.a)) * (1.0 - 0.88 * spots) * (1.0 - 0.8 * slit);
		belly = mix(belly, vec3(0.05, 0.04, 0.05), mouth);
		albedo = mix(belly, back, top);
		// The slits are grooves: tilt the normal across them.
		n = normalize(n + vec3(0.6 * slit * sign(k - round(k)), 0.0, 0.0));
		n = detailNormal(uNormals, false, vLocal, n, 2.0, 0.18);
		occlusion *= 1.0 - 0.6 * mouth - 0.3 * slit;
		// (Seen from under, a manta is pale, not a shadow: its belly gives back the light from the sand.)
		glow = belly * (1.0 - top) * 0.3 * (1.0 - mouth);
		gloss = mix(0.35, 0.55, top);
	} else if (material == KELP) {
		// Kelp: olive-gold to amber, thin enough for the sun to come through. A blade is thicker and darker toward its
		// base and along its midrib, wrinkled along its length (the corrugations that stiffen it), and blotched with age.
		float alongBlade = clamp((vParams.z - vParams.y) * 4.0, 0.0, 1.0);        // 0 on the stipe and at a blade's base
		float across = abs(vParams.x - 0.5) * 2.0;
		float isBlade = step(0.004, vParams.z - vParams.y);
		vec4 blotch = texture(uDetail, vec2(vParams.x * 0.6 + vMaterial.y, alongBlade * 1.3 + vParams.y * 40.0));
		albedo = mix(vBase, vTip, clamp(0.25 + 0.6 * alongBlade + 0.35 * (blotch.r - 0.5), 0.0, 1.0));
		albedo *= 1.0 - 0.4 * smoothstep(0.22, 0.0, across) * isBlade;                // the midrib
		albedo *= 0.75 + 0.4 * blotch.a;
		// Corrugation: ridges running the length of the blade, wandering a little.
		float ridges = sin(vParams.x * 34.0 + 3.0 * blotch.g + alongBlade * 5.0);
		vec3 crosswise = normalize(cross(n, vec3(0.0, 1.0, 0.0)) + vec3(1e-4, 0.0, 0.0));
		n = normalize(n + crosswise * ridges * 0.28 * isBlade);
		occlusion *= 0.82 + 0.18 * ridges * isBlade;
		// The stipe and the floats are solid; the blade lets light through.
		scatter = mix(0.4, 2.0, isBlade);
		gloss = 0.5;
	} else {
		// Stony corals that branch, plate or lobe: old growth dark, growing edges pale, the surface studded with polyps.
		float scale = material == TABLE ? 9.0 : material == VASE ? 7.0 : material == FINGER ? 8.0 : 12.0;
		vec4 polyps = triplanar(uDetail, vLocal, n, scale * 0.6);
		vec4 mottle = triplanar(uDetail, vLocal, n, 0.9);
		float tip = smoothstep(material == BRANCHING ? 0.72 : 0.5, 1.0, growth);
		albedo = mix(vBase, vTip, tip);
		albedo = mix(albedo, vTip, 0.4 * smoothstep(0.55, 0.9, polyps.g));
		albedo *= (0.7 + 0.45 * polyps.r) * (0.85 + 0.3 * mottle.a);
		if (material == TABLE || material == VASE) {
			// Growth rings toward the rim.
			albedo *= 0.9 + 0.13 * sin(length(vLocal.xz) * 46.0 + mottle.r * 9.0);
		}
		n = detailNormal(uNormals, true, vLocal, n, scale, 0.85);
		n = detailNormal(uNormals, false, vLocal, n, 3.0, 0.3);
		occlusion *= 0.7 + 0.3 * polyps.g;
		// Growing tips fluoresce: under the blue of depth they seem to be lit from inside.
		glow = vTip * tip * (0.05 + 0.06 * polyps.g);
		scatter = material == VASE ? 0.6 : 0.25;
		// Living tissue over the growing tips is wet and smooth; old skeleton lower down is chalk under a film of algae.
		gloss = mix(0.08, 0.45, tip) * (0.6 + 0.6 * polyps.g);
	}

	// In shallow sun a living reef is saturated: let the pigments be as strong as they are.
	if (material > ROCK) albedo = clamp(mix(vec3(dot(albedo, vec3(0.3, 0.5, 0.2))), albedo, 1.12), 0.0, 1.0);
	// (Kelp is shaded by the forest, not by the coarse copy of itself in the moving shadow map: see sunShadow.)
	vec3 lit = illuminate(p, n, albedo, occlusion, scatter, gloss, material == KELP ? 0.006 : 0.0);
	// A shader must never hand on a number that is not one: it would spread through every pass that blurs.
	if (any(isnan(lit)) || any(isinf(lit))) lit = vec3(0.0);
	lit += glow * sunAt(p.y) * vec3(0.6, 0.9, 1.0);
	outColor = vec4(throughWater(lit, p), 1.0);
	// (What is behind a jellyfish is nearly always open water: its colour stands in for true transparency.)
	if (sheer > 0.0) outColor.rgb = mix(outColor.rgb, ambientInscatter(G.camera.xyz, normalize(p - G.camera.xyz), 60.0), sheer * 0.8);
	if (G.planes.z == 3.0) outColor = vec4(texture(uCaustics, causticUv(p)).rrr * 0.3, 1.0);
}
