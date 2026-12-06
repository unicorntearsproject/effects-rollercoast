"""Mine Train — the runaway cart, underground, on a closed circuit.

Same closed-loop track, energy-conserving physics and truss structure as the
rest of the pack, enclosed.  Instead of a sky there is rock: timber hoops ride
the track at fixed spacings, drawn as screen-space rings whose radius falls off
with depth, so the bore closes around the rider on the tight sections and opens
out on the straights.  Torches burn along the wall and light the rails as they
pass.

The cart really is running away.  The profile is a staircase of short, sharp
drops with scrambling recoveries rather than one big hill, and because speed
comes from energy conservation the cart bolts on every pitch down and labours
on every recovery without any of that being animated by hand.

**The track is sampled on the CPU, once per frame.** The geometry does not vary
per pixel, but deriving it inside the fragment loop meant about 560
``trackPoint()`` evaluations per pixel per frame — 1.2 billion at 1080p — which
is what pinned this pack at 8 fps. ``_build_march()`` samples the circuit into
a small uniform table and hands the shader the camera basis too, so the
fragment program has no track model in it at all: it projects the table and
rasterizes.

Audio reactivity:
  - bass    -> speed, cart shake, torch flare
  - mid     -> palette drift, rock tint
  - treble  -> rail sparks, dust motes
  - beat    -> spark burst off the rails, flash

Randomised per activation: palette hue, position on the circuit, track seed,
rock variant, and ``self.time``.

Config keys (under ``[effects.MineTrain]``):
    speed, zoom, reactivity, glitter, torch_gain
"""
from __future__ import annotations

import math

import moderngl
import numpy as np

from unicornviz.effects.base import AudioData, BaseEffect

__version__ = '0.5.4'

# One lap, in metres. Shared by the CPU physics and the track sampler.
CIRCUIT = 900.0
# Crest of the ride; the energy model measures every fall from just above it.
H_TOP = 50.0
# ── speed model ─────────────────────────────────────────────────────────────
# A coaster's true energy curve -- v = sqrt(2 g (H_top - h)) -- is physically
# right and visually wrong here. It parks the ride on a chain lift for a third
# of the lap and lets it creep over every summit: measured on the 0.3.0
# profile, 43% of each lap ran under 12 m/s, with a 4.7x spread between the
# crest and the bottom of the drop. That is a long time to spend crawling in
# something whose job is to carry the energy of the music.
#
# The *shape* of the energy curve is what sells a drop, so it is kept -- speed
# still comes from how far the train has fallen -- but it is remapped onto a
# band that never creeps, and the result is passed through a first-order lag so
# no seam between profile branches, and no handover between the chain and
# gravity, can step the speed.
CRUISE = 26.0            # m/s, the pace the ride holds when nothing is happening
_SPEED_LO = 0.78         # multiple of CRUISE at a crest, and on the lift
_SPEED_HI = 1.52         # multiple of CRUISE at the lowest point on the circuit
_LIFT_MULT = 0.88        # multiple of CRUISE while the chain has hold
_SPEED_TAU = 0.30        # s, lag constant; smooths every profile seam
LAP_R = 168.0
TAU = 2.0 * math.pi

# March: how many track sections are sampled ahead of the cart, and how far.
# Shorter than the open-air rides on both counts: underground the bore closes
# around you, so sampling 430 m ahead spends most of the frame on sections that
# are behind solid rock.
STEPS = 30
NEAR = 2.0
FAR = 190.0
# Shader clock period, s.  Every rate the shader applies to its clock turns a
# whole number of cycles in 200*pi s (the tb * 26 lamp flicker is a fresh hash
# each step anyway), so the wrap is seamless; the 300 s wrap it replaces
# jumped the picture 2x a frame step (audit 2026-11-26 P2-9).
TIME_WRAP = 200.0 * math.pi
# iFlow period.  The rock noise is scrolled by iFlow * 0.9 and * 2.7 and its
# hash repeats every 512 cells, so the wrap must carry both offsets through a
# whole multiple of 512: 0.9 * 5120 / 9 = 512.  The old wrap at 100 moved the
# noise 90 cells, a different rock face (audit 2026-11-26 P2-9).
FLOW_WRAP = 5120.0 / 9.0

_VERT = """
#version 330
in vec2 in_vert;
out vec2 v_uv;
void main() {
    v_uv = in_vert * 0.5 + 0.5;
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

_FRAG = """
#version 330
// March steps; _init() rewrites this line from the march_steps parameter, so
// it must come before the table uniforms that are sized from it.
#define STEPS 30
uniform float iTime;
uniform vec2  iResolution;
uniform float iBass;
uniform float iMid;
uniform float iTreble;
uniform float iBeat;
uniform float iPunch;
uniform float iHue;
uniform float iZoom;
uniform float iGlitter;
uniform float iTravel;     // position on the lap, always within [0, CIRCUIT)
uniform float iSky;        // per-activation sky variant
uniform float iGrade;      // current track gradient, tilts the horizon
uniform float iCruise;     // 1 on the flat and climbing, 0 in a plunge
uniform float iRing;       // beat shockwave, 0 at the beat -> 1 spent
// Embers, placed on the CPU: xy = screen position, z = remaining life.
// Deriving them per fragment cost seven hashes and the live registers to
// hold them, and this shader sits right on an occupancy cliff -- with the
// per-pixel version the march loop itself ran twice as slow.
uniform vec4  iEmber[7];
uniform float iTorchGain;  // tweakable: how hot the wall torches burn
uniform float iFlow;       // distance flown down the bore, wrapped at 100
uniform vec4  iSpark[10];  // xy = screen position, z = remaining life
// The march table, sampled on the CPU once per frame. xyz is the world point
// on the centreline; iP.w is s, the distance along the circuit, which the
// structure uses to place ties and bents.
uniform vec4  iP[STEPS + 1];
uniform vec4  iL[STEPS + 1];  // xyz = lateral unit vector at that point
uniform vec4  iN[STEPS + 1];  // xyz = normal ("up" out of the track bed)
uniform vec3  iCamPos;
uniform vec3  iCamRight;
uniform vec3  iCamUp;
uniform vec3  iCamFwd;
in  vec2 v_uv;
out vec4 fragColor;

#define PI  3.14159265
#define TAU 6.28318530

float hash21(vec2 p) {
    p = mod(p, 512.0);
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}
vec3 palette(float t) { return 0.5 + 0.5 * cos(TAU * (t + vec3(0.0, 0.33, 0.67))); }

// Smoothly interpolated value noise. A bare cell hash gives the rock a grain
// of hard 40-pixel squares -- the same "little ASCII dots" shape, just larger.
float vnoise(vec2 x) {
    vec2 i = floor(x), f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i),                 hash21(i + vec2(1.0, 0.0)), f.x),
               mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x), f.y);
}

// World point -> screen. Fragment-independent, so it is called once per node
// per step rather than once per structural member.
bool project(vec3 P, out vec2 sp, out float depth) {
    vec3 q = P - iCamPos;
    float z = dot(q, iCamFwd);
    if (z < 0.35) return false;
    float iz = 1.0 / z;
    sp = vec2(dot(q, iCamRight), dot(q, iCamUp)) * iz;
    depth = z;
    return true;
}
float segDist(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

// One structural member, already projected. The screen-space bounding-box
// reject in front is what makes a 46-step march affordable: for any given
// pixel almost every member is nowhere near it.
void seg2(inout vec3 col, vec2 p, vec2 a, vec2 b, float w, vec3 c, float glow) {
    if (p.x < min(a.x, b.x) - w || p.x > max(a.x, b.x) + w ||
        p.y < min(a.y, b.y) - w || p.y > max(a.y, b.y) + w) return;
    float d = segDist(p, a, b);
    col = mix(col, c, smoothstep(w, w * 0.45, d));
    if (glow > 0.0) col += c * smoothstep(w * 0.55, 0.0, d) * glow;
}

// A member given in world space, for nodes outside the shared per-step set.
void strut(inout vec3 col, vec2 p, vec3 A, vec3 B, float radius, vec3 c, float glow) {
    vec2 a, b; float da, db;
    if (!project(A, a, da)) return;
    if (!project(B, b, db)) return;
    seg2(col, p, a, b, clamp(radius / min(da, db), 0.0007, 0.09), c, glow);
}

vec3 skyColour(vec2 p, float tb) {
    float up = clamp(p.y * 0.9 + 0.35 - iGrade * 0.35, 0.0, 1.0);
    vec3 rock = iSky < 0.34 ? vec3(0.055, 0.040, 0.032)
              : iSky < 0.67 ? vec3(0.040, 0.045, 0.055)
                            : vec3(0.050, 0.036, 0.050);
    rock = mix(rock, palette(iHue + 0.55) * 0.10, 0.35 + iMid * 0.15);
    // The bore's centre rides the track gradient: pitched down you see more
    // floor, pitched up more roof, which is what sells the cart tipping over.
    vec2 bore = p - vec2(0.0, (up - 0.5) * 0.55);
    float br = max(length(bore), 0.015);

    // The rock flies past. In log-polar coordinates a constant scroll along
    // the radial axis is exactly the outward expansion that perspective
    // produces, so the wall rushes by the cart instead of sitting still on the
    // screen while the rails move underneath it -- which is what stopped the
    // tunnel reading as a tunnel at all. iFlow wraps at FLOW_WRAP, where both
    // offsets are whole multiples of the hash's 512-cell period, so the rock
    // lands on itself at the wrap and nothing pops.
    vec2 lp = vec2(atan(bore.y, bore.x) * 2.6, log(br) * 3.4);
    float n1 = vnoise(lp * 3.0 + vec2(0.0, iFlow * 0.9));
    float n2 = vnoise(lp * 9.0 + vec2(0.0, iFlow * 2.7));
    rock *= 0.72 + (n1 * 0.65 + n2 * 0.35) * 0.55;

    // Ore veins running through the rock, picked out of the same two octaves
    // rather than a third: they light up with the mids, and harder still when
    // the cart is on a flat and the geometry has stopped doing the work.
    float vein = smoothstep(0.80, 1.02, n1 * 0.7 + n2 * 0.5);
    rock += palette(iHue + 0.28) * vein
          * (0.03 + iMid * 0.20 + iCruise * 0.16 + iBass * 0.11);

    rock *= mix(1.0, 0.22, smoothstep(0.15, 1.0, br));
    rock += palette(iHue + 0.35) * 0.03 * smoothstep(0.9, 0.25, br);
    return rock;
}

void main() {
    float A = iResolution.x / max(iResolution.y, 1.0);
    // Already wrapped on the CPU at TIME_WRAP (200*pi), so this mod is a
    // no-op -- kept because Mesa compiles Log Flume 1.4 ms slower without it.
    float tb = mod(iTime, 628.3185307);
    float shake = iBass * 0.5 + iPunch * 0.8;
    // A short punch of field of view on the beat: the cheapest thing that
    // makes a first-person ride feel like it is being hit by the music.
    vec2 p = (v_uv - 0.5) * vec2(A, 1.0)
           / max(iZoom * (1.0 - iPunch * 0.055), 0.05);
    p += vec2(sin(tb * 47.0), sin(tb * 39.0 + 1.1)) * shake * 0.006;

    vec3 col = skyColour(p, tb);

    vec3 rd = normalize(iCamFwd + p.x * iCamRight + p.y * iCamUp);
    if (rd.y < -0.0015 && iCamPos.y > 0.2) {
        float td = -iCamPos.y / rd.y;
        if (td > 0.0 && td < 900.0) {
            vec3 g = iCamPos + rd * td;
            vec2 cell = abs(fract(g.xz * 0.06) - 0.5);
            float line = smoothstep(0.045, 0.0, min(cell.x, cell.y));
            vec3 gnd = mix(vec3(0.030, 0.035, 0.055), palette(iHue + 0.55), 0.25);
            gnd += mix(vec3(0.35, 0.85, 1.0), palette(iHue + 0.2), 0.35)
                 * line * (0.35 + iBass * 0.5);
            float lamp = hash21(floor(g.xz * 0.10));
            gnd += mix(vec3(1.0, 0.80, 0.45), palette(iHue + 0.1), 0.3)
                 * step(0.965, lamp)
                 * smoothstep(0.42, 0.0, length(fract(g.xz * 0.10) - 0.5))
                 * (0.8 + iTreble * 1.2);
            col = mix(col, gnd, exp(-td * 0.0045));
        }
    }

    // ── the structure, marched far to near so crests occlude what is beyond ──
    vec3 railCol  = mix(vec3(0.85, 0.90, 1.00), palette(iHue + 0.15), 0.45);
    vec3 spineCol = mix(vec3(0.16, 0.18, 0.24), palette(iHue + 0.45), 0.30);
    vec3 tieCol   = mix(vec3(0.40, 0.26, 0.16), palette(iHue + 0.60), 0.28);
    // Hoop and torch colours do not vary along the march, so they are computed
    // once. Left inside the loop they cost 46 x 2 palette() calls -- 276
    // cosines -- per pixel, which was most of this ride's frame.
    vec3 hoopCol  = mix(vec3(0.30, 0.19, 0.11), palette(iHue + 0.5), 0.25);
    vec3 flameCol = mix(vec3(1.0, 0.55, 0.16), palette(iHue + 0.1), 0.25);
    vec3 legCol0  = mix(vec3(0.20, 0.22, 0.28), palette(iHue + 0.4), 0.30);
    const float GAUGE = 1.6, SPINE = 2.1;

    for (int i = STEPS - 1; i >= 0; i--) {
        vec3 c0 = iP[i].xyz,     c1 = iP[i + 1].xyz;
        vec3 l0 = iL[i].xyz,     l1 = iL[i + 1].xyz;
        vec3 n0 = iN[i].xyz,     n1 = iN[i + 1].xyz;
        float s0 = iP[i].w, s1 = iP[i + 1].w;

        // Ties and bents sit at fixed spacings along the track, and a section
        // carries one when its span crosses that spacing. Testing the section's
        // own s against a square wave instead -- what 0.2.0 did -- ties the
        // structure's density to the sampling: near sections are two metres
        // apart, so three or four in a row would each stack a bent in almost
        // the same place, and far sections would each grow one 30 m long.
        bool hasTie  = floor(s1 / 1.8) > floor(s0 / 1.8);
        bool hasHoop = floor(s1 / 4.0) > floor(s0 / 4.0);
        bool hasTorch = floor(s1 / 18.0) > floor(s0 / 18.0);
        bool hasBent = floor(s1 / 14.0) > floor(s0 / 14.0) && c0.y > 4.0;

        // Reject the whole section if this pixel is nowhere near it. A
        // section's members all live within about 3.6 m of its centreline, so
        // that radius over the near depth bounds them on screen.
        vec2 a, b; float da, db;
        bool va = project(c0, a, da), vb = project(c1, b, db);
        bool inSection = true;
        if (va && vb) {
            float rad = 3.6 / max(min(da, db), 0.5);
            inSection = !(p.x < min(a.x, b.x) - rad || p.x > max(a.x, b.x) + rad ||
                          p.y < min(a.y, b.y) - rad || p.y > max(a.y, b.y) + rad);
        } else if (!va && !vb) {
            inSection = false;
        }
        // Reject the bent against the section's own projected point before
        // projecting its four corners. A long far section always spans a bent
        // spacing, so without this every far section pays four projections per
        // pixel whether or not the bent is anywhere near it -- which was most
        // of the frame. The bent hangs below the track within about 3 m of it.
        if (hasBent && va) {
            float bw = 4.0 / max(da, 0.5);
            hasBent = !(p.x < a.x - bw || p.x > a.x + bw || p.y > a.y + bw);
        }
        // Hoops and torches reach well outside the section's own screen box,
        // so they carry their own tests. Leaving them behind the section cull
        // clipped the bore's rings away entirely and drew the torchlight as
        // hard rectangles -- the cull box itself, made visible.
        float hoopR = 8.0 / max(da, 0.5);
        float hoopW = 0.055 / max(da, 0.5);
        float tHalo = clamp(1.6 / max(da, 0.5), 0.03, 0.32);
        if (hasHoop) hasHoop = va && abs(length(p - a) - hoopR) < hoopW * 3.0;
        if (hasTorch) {
            float tw = tHalo * 3.0 + 0.08 + 7.0 / max(da, 0.5);
            hasTorch = va && !(p.x < a.x - tw || p.x > a.x + tw ||
                               p.y < a.y - tw || p.y > a.y + tw);
        }
        if (!inSection && !hasBent && !hasHoop && !hasTorch) continue;

        float f0 = float(i) / float(STEPS);
        float fade = 1.0 - f0 * 0.75;
        float glow = (0.30 + iTreble * 0.9) * fade;

        // Box spine under the rails: two chords, so the track has depth.
        if (inSection) {
        strut(col, p, c0 - n0 * SPINE - l0 * 0.5,
                      c1 - n1 * SPINE - l1 * 0.5, 0.20, spineCol * fade, 0.0);
        strut(col, p, c0 - n0 * SPINE + l0 * 0.5,
                      c1 - n1 * SPINE + l1 * 0.5, 0.20, spineCol * fade, 0.0);

        // Zig-zag truss lacing tying the spine to the rails. Near steps only --
        // at distance it collapses into noise and costs the same to draw.
        if (f0 < 0.42) {
            float zig = mod(floor(s0 * 0.5), 2.0) < 1.0 ? -1.0 : 1.0;
            strut(col, p, c0 - n0 * SPINE + l0 * (0.5 * zig),
                          c1 + l1 * (GAUGE * zig), 0.11, spineCol * 0.95 * fade, 0.0);
        }

        // Cross ties.
        if (hasTie) {
            strut(col, p, c0 - l0 * GAUGE * 1.25, c0 + l0 * GAUGE * 1.25,
                  0.13, tieCol * (0.4 + fade * 0.7), 0.0);
        }

        // The running rails, drawn last so they sit on top of the structure.
        for (int r = -1; r <= 1; r += 2) {
            strut(col, p, c0 + l0 * (GAUGE * float(r)), c1 + l1 * (GAUGE * float(r)),
                  0.17, railCol * (0.45 + fade * 0.85 + iBass * 0.35), glow);
        }
        }

        // Timber hoops: a screen-space ring around the projected centreline
        // whose radius falls off with depth, which is what closes the bore.
        if (hasHoop) {
            col = mix(col, hoopCol * (0.35 + fade * 0.8),
                      smoothstep(hoopW, 0.0, abs(length(p - a) - hoopR)) * 0.9);
        }
        // Wall torches, alternating sides. A tight core plus a small halo, both
        // falling off with depth -- scaling the radius by depth instead made
        // every distant torch a screen-wide wash.
        if (hasTorch) {
            float side = (mod(floor(s0 / 18.0), 2.0) < 1.0) ? -1.0 : 1.0;
            vec2 tc; float td2;
            if (project(c0 + l0 * (6.0 * side) + n0 * 2.8, tc, td2)) {
                float dd = length(p - tc);
                // The halo's screen radius falls off with depth, so a distant
                // torch is a point rather than a screen-wide wash -- and so it
                // can be bounded and culled at all.
                if (dd < tHalo * 3.0 + 0.08) {
                    float flick = 0.72 + 0.28 * hash21(floor(vec2(tb * 26.0, s0)));
                    col += flameCol
                         * (exp(-dd * dd * 900.0) * 1.5
                            + exp(-dd / tHalo) * 0.16
                              * smoothstep(tHalo * 3.0, tHalo * 1.6, dd))
                         * flick * (0.55 + iBass * 0.75) * iTorchGain * fade;
                }
            }
        }

        // Support bents: paired legs, a cross brace and footers. A bent reaches
        // all the way to grade, far outside its section's screen box, so it
        // carries its own -- four corners projected, then one box test gates
        // the whole assembly. Letting it bypass the cull instead cost 68% of
        // the frame.
        if (hasBent) {
            vec3 baseL = vec3((c0 - l0 * 2.6).x, 0.0, (c0 - l0 * 2.6).z);
            vec3 baseR = vec3((c0 + l0 * 2.6).x, 0.0, (c0 + l0 * 2.6).z);
            vec3 topL = c0 - n0 * SPINE - l0 * 0.9;
            vec3 topR = c0 - n0 * SPINE + l0 * 0.9;
            vec2 bl, br, tl, tr; float z0, z1, z2, z3;
            bool ok = project(baseL, bl, z0) && project(baseR, br, z1)
                   && project(topL, tl, z2) && project(topR, tr, z3);
            bool draw = true;
            if (ok) {
                float bw = 0.3 / max(min(min(z0, z1), min(z2, z3)), 0.5);
                vec2 lo = min(min(bl, br), min(tl, tr)) - bw;
                vec2 hi = max(max(bl, br), max(tl, tr)) + bw;
                draw = !(p.x < lo.x || p.x > hi.x || p.y < lo.y || p.y > hi.y);
            }
            if (draw && ok) {
                // Project the six distinct nodes once and draw in screen space.
                // Seven world-space members would re-project shared nodes 14
                // times over, and projection is the bent's dominant cost.
                vec2 ml, mr; float z4, z5;
                project(mix(topL, baseL, 0.5), ml, z4);
                project(mix(topR, baseR, 0.5), mr, z5);
                vec3 legCol = legCol0 * fade;
                float wL = clamp(0.17 / min(z2, z0), 0.0007, 0.09);
                float wR = clamp(0.17 / min(z3, z1), 0.0007, 0.09);
                float wX = clamp(0.10 / min(min(z2, z3), min(z4, z5)), 0.0007, 0.09);
                float wF = clamp(0.09 / min(min(z4, z5), min(z0, z1)), 0.0007, 0.09);
                seg2(col, p, tl, bl, wL, legCol, 0.0);
                seg2(col, p, tr, br, wR, legCol, 0.0);
                // Cross bracing, and a horizontal tie halfway down.
                seg2(col, p, tl, mr, wX, legCol * 0.9, 0.0);
                seg2(col, p, tr, ml, wX, legCol * 0.9, 0.0);
                seg2(col, p, ml, mr, wX, legCol * 0.9, 0.0);
                seg2(col, p, ml, br, wF, legCol * 0.85, 0.0);
                seg2(col, p, mr, bl, wF, legCol * 0.85, 0.0);
            }
        }
    }

    // Sparks thrown off the rails, plus dust hanging in the torchlight.
    // Sparks come in already placed. Deriving their positions here instead
    // cost ten hashes and ten sin/cos pairs per pixel for ten values that are
    // the same across the whole frame -- over half of Mine Train's frame time.
    // A spark is a pinpoint, so the squared distance also gates the falloff.
    vec3 sparkC = mix(vec3(1.0, 0.78, 0.30), palette(iHue + 0.35), 0.3);
    float sparkGain = (0.4 + iPunch * 2.2 + iTreble * 0.9) * iGlitter;
    for (int i = 0; i < 10; i++) {
        vec2 dv = p - iSpark[i].xy;
        float q = dot(dv, dv);
        if (q < 0.006) col += sparkC * exp(-q * 2600.0) * iSpark[i].z * sparkGain;
    }
    // Dust motes: soft round points inside their cells, not filled cells.
    vec2 dcell = vec2(p.x * 26.0, p.y * 26.0 + iTravel * 0.35);
    vec2 dg = floor(dcell);
    float dh = hash21(dg);
    if (dh > 0.962) {
        vec2 dc = fract(dcell) - vec2(hash21(dg + 3.1), hash21(dg + 7.7));
        col += vec3(0.9, 0.80, 0.62) * exp(-dot(dc, dc) * 46.0)
             * (0.3 + iTreble * 0.8) * iGlitter;
    }

    col += palette(iHue + 0.5) * iBeat * 0.12;
    // ── atmosphere ──────────────────────────────────────────────────────
    // Everything here is scaled by iCruise, so it swells on the lift, over a
    // crest and along the flats -- exactly where the track geometry stops
    // carrying the frame on its own -- and gets out of the way in a plunge,
    // where the speed is doing the work.
    float air = iCruise;

    // Light sweeping across the backdrop, driven by the low end.
    float sweep = sin(p.x * 3.1 - p.y * 1.5 + tb * 1.05)
                * sin(p.y * 2.3 + tb * 0.61);
    col += palette(iHue + 0.35) * smoothstep(0.45, 1.0, sweep)
         * air * (0.09 + iBass * 0.42);

    // A shockwave thrown out of the vanishing point on every beat. iRing is
    // integrated on the CPU, so it expands at a fixed rate rather than being
    // tied to whatever the frame rate happens to be.
    float rr = length(p - vec2(0.0, 0.03));
    float ringR = iRing * 1.35;
    col += palette(iHue + 0.62)
         * smoothstep(0.075, 0.0, abs(rr - ringR)) * (1.0 - iRing)
         * (0.30 + air * 1.05) * (0.5 + iBass * 0.8);

    // Embers riding the airflow, thickest when the ride is not plunging.
    vec3 emberA = palette(iHue + 0.10), emberB = palette(iHue + 0.42);
    float emberG = air * (0.45 + iTreble * 0.9) * iGlitter;
    for (int i = 0; i < 7; i++) {
        vec2 ev = p - iEmber[i].xy;
        float eq = dot(ev, ev);
        if (eq < 0.004) col += mix(emberA, emberB, float(i) * 0.1667)
                             * exp(-eq * 1500.0) * iEmber[i].z * emberG;
    }

    col *= smoothstep(1.5, 0.22, length(v_uv - 0.5));
    col = col / (1.0 + col * 0.55);
    col = pow(clamp(col, 0.0, 1.0), vec3(0.85));
    fragColor = vec4(col, 1.0);
}
"""


def _sstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    """Vectorised GLSL smoothstep."""
    t = np.clip((x - a) / max(b - a, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ride_height(s: np.ndarray) -> np.ndarray:
    """Height above grade at distance ``s`` along the circuit.

    Every branch meets its neighbour and the last value equals the first, so
    there is no step at the lap seam -- the 1.x profile jumped 4 m there and
    spiked the speed integrator once per lap.
    """
    u = (s / CIRCUIT) % 1.0
    d = (u - 0.30) / 0.60
    return np.select(
        [u < 0.06, u < 0.30, u < 0.90],
        [np.full_like(u, 4.0),                              # station
         4.0 + _sstep(0.06, 0.30, u) * 40.0,                # haul up
         # A staircase of short sharp drops rather than one big hill.
         44.0 - d * 34.0 + 5.0 * (0.5 - 0.5 * np.cos(d * TAU * 4.0))],
        10.0 + (4.0 - 10.0) * _sstep(0.90, 1.0, u))         # brake run


# The lowest point on the circuit, which anchors the speed band.
H_LOW = float(ride_height(np.linspace(0.0, CIRCUIT, 512)).min())

def track_point(s: np.ndarray, seed: float) -> np.ndarray:
    """The circuit's centreline: a closed curve, so coordinates stay bounded."""
    th = ((s / CIRCUIT) % 1.0) * TAU
    r = LAP_R * (1.0 + 0.20 * np.sin(th * 2.0 + seed * 6.3)
                     + 0.09 * np.sin(th * 3.0 + 1.9))
    return np.stack([r * np.sin(th), ride_height(s), r * np.cos(th)], axis=-1)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def track_roll(s: np.ndarray, seed: float) -> np.ndarray:
    """Bank angle, taken from the actual plan curvature rather than a sine."""
    a = track_point(s - 9.0, seed)
    b = track_point(s, seed)
    c = track_point(s + 9.0, seed)
    d1 = _unit(b[..., ::2] - a[..., ::2])
    d2 = _unit(c[..., ::2] - b[..., ::2])
    turn = d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]
    return np.clip(turn * 11.0, -1.0, 1.0) * 0.62


def track_frame(s: np.ndarray, seed: float) -> tuple[np.ndarray, np.ndarray]:
    """Lateral and normal unit vectors at ``s``, banked with the track."""
    roll = track_roll(s, seed)
    tan = _unit(track_point(s + 1.5, seed) - track_point(s - 1.5, seed))
    up = np.stack([np.sin(roll), np.cos(roll), np.zeros_like(roll)], axis=-1)
    lat = _unit(np.cross(tan, up))
    return lat, np.cross(lat, tan)


def lift_weight(s: float) -> float:
    """How much of the haul chain has hold of the train, as a smooth 0..1 window.

    A hard boolean here is what produced the one real jerk left in the speed
    trace: crossing into the lift stepped the target from the bottom of the
    band straight to the lift pace -- 16 m/s in a single frame, 54 m/s^2 through
    the lag. Fading the handover in and out costs nothing and removes it.
    """
    u = (s / CIRCUIT) % 1.0
    return float(_sstep(0.04, 0.09, u) * (1.0 - _sstep(0.27, 0.33, u)))


class MineTrain(BaseEffect):
    """First-person runaway mine cart through a torch-lit bore."""

    NAME = 'Mine Train'
    AUTHOR = 'unicorn-viz'
    TAGS = ['rollercoast', 'ride', 'neon', 'intense', 'energetic', 'hard']
    # Motion is CPU-integrated: a speed change leaves self.time alone.
    SPEED_TIME_BIAS = 1.0
    SPEED_TIME_SCALE = 0.0
    PING_PONG_FRIENDS = [
        'First Drop', 'Corkscrew', 'Night Coaster', 'Coaster Cam',
        'Log Flume', 'Audio Spectrum',
    ]


    # Widest the view may go. `zoom` divides the screen coordinate, so it is a
    # field of view control rather than a dolly: at 1.0 the horizontal FOV is
    # about 83 degrees, and every step down widens it. Below about 0.8 the
    # rails -- which are right beside and below a rider -- project out to the
    # frame corners, and the shot stops reading as riding the track and starts
    # reading as standing behind it. Measured across the pack: 0.85 is the last
    # value that still reads correctly, and the beat's field-of-view punch off
    # this floor lands at 0.80, which is also clean.
    _MIN_ZOOM = 0.85

    def _init(self) -> None:
        # The zoom randomizer's floor is this ride's own floor, so the ride
        # supplies it. As a config key it had to equal _MIN_ZOOM by hand on
        # six rides -- a key that can only ever be wrong -- and anything
        # lower let the randomizer roll a zoom the ride then clamped, so the
        # HUD reported a value that was never drawn. A higher configured
        # value is still honored. Replaced, never mutated: self.config may be
        # the loaded config's own table.
        if float(self.config.get('random_zoom_min', 0.0)) < self._MIN_ZOOM:
            self.config = {**self.config, 'random_zoom_min': self._MIN_ZOOM}
        self.parameters = {
            'speed': float(self.config.get('speed', 1.0)),
            'zoom': float(self.config.get('zoom', 1.0)),
            'reactivity': float(self.config.get('reactivity', 1.3)),
            'glitter': float(self.config.get('glitter', 1.0)),
            'torch_gain': float(self.config.get('torch_gain', 1.0)),
        }
        # March budget: the config editor's Effects tab pins 'march_steps';
        # the shader bakes it in, so a change lands at the next activation.
        self._steps = int(max(12, min(96, self.parameters.setdefault(
            'march_steps', float(self.config.get('march_steps', STEPS))))))
        self._prog = self._make_program(
            _VERT, _FRAG.replace(f'#define STEPS {STEPS}', f'#define STEPS {self._steps}'))
        self._vao, self._vbo = self._fullscreen_quad(self._prog)

        self._bass = self._mid = self._treble = 0.0
        self._beat = 0.0
        self._punch = 0.0
        self._hue = float(self.rng.uniform(0.0, 1.0))
        self._seed = float(self.rng.uniform(0.0, 1.0))
        self._sky = float(self.rng.uniform(0.0, 1.0))
        self._travel = float(self.rng.uniform(0.0, CIRCUIT))
        self._grade = 0.0
        self._shake = 0.0
        self._v = CRUISE
        self._cruise = 0.5
        self._ring = 1.0
        self._flow = 0.0
        self._ember_i = np.arange(7, dtype=np.float64)
        self._tbl_ember = np.zeros((7, 4), dtype='f4')

        # March table, filled in place each frame and uploaded as uniforms.
        f = np.arange(self._steps + 1, dtype=np.float64) / self._steps
        self._march_f2 = f * f
        self._spark_i = np.arange(10, dtype=np.float64)
        self._tbl_spark = np.zeros((10, 4), dtype='f4')
        self._tbl_p = np.zeros((self._steps + 1, 4), dtype='f4')
        self._tbl_l = np.zeros((self._steps + 1, 4), dtype='f4')
        self._tbl_n = np.zeros((self._steps + 1, 4), dtype='f4')
        self._probe = np.zeros(3, dtype=np.float64)
        self._march_s = np.zeros(self._steps + 1, dtype=np.float64)
        self._cam_pos = np.zeros(3, dtype='f4')
        self._cam_right = np.zeros(3, dtype='f4')
        self._cam_up = np.zeros(3, dtype='f4')
        self._cam_fwd = np.zeros(3, dtype='f4')
        self._build_march()

    def _build_march(self) -> None:
        """Sample the circuit ahead of the train and place the camera on it.

        Everything the shader needs about the track is produced here, once per
        frame: the fragment program has no track model in it at all. That is
        both the performance fix (the geometry was being re-derived per pixel)
        and the correctness one -- there is a single source of truth for the
        circuit rather than a GLSL copy and a Python copy free to drift.
        """
        s = np.multiply(self._march_f2, FAR, out=self._march_s)
        s += self._travel + NEAR
        pts = track_point(s, self._seed)
        lat, nrm = track_frame(s, self._seed)
        self._tbl_p[:, :3] = pts
        self._tbl_p[:, 3] = s
        self._tbl_l[:, :3] = lat
        self._tbl_n[:, :3] = nrm

        # The camera rides the curve: position from it, orientation from its
        # tangent, roll from its lateral curvature.
        t = np.array([self._travel], dtype=np.float64)
        here = track_point(t, self._seed)[0]
        tangent = _unit(track_point(t + 1.5, self._seed)
                        - track_point(t - 1.5, self._seed))[0]
        ahead = _unit(track_point(t + 22.0, self._seed)[0] - here)
        fwd = _unit(tangent + (ahead - tangent) * 0.5)
        roll = float(track_roll(t, self._seed)[0])
        world_up = np.array([math.sin(roll), math.cos(roll), 0.0])
        right = _unit(np.cross(fwd, world_up))
        up = np.cross(right, fwd)
        shake = self._shake
        pos = here + up * 1.9 + right * shake * 0.25 + up * shake * 0.18

        # Sparks off the rails: a ring of pinpoints thrown forward, respawned
        # on a per-spark cycle keyed to how far the cart has travelled.
        k = self._travel * 0.05 + self._spark_i * 0.161
        ph = k % 1.0
        ang = (np.sin(np.floor(k) * 12.9898 + self._spark_i * 78.233)
               * 43758.5453) % 1.0 * TAU
        reach = 0.05 + ph * 0.55
        self._tbl_spark[:, 0] = np.cos(ang) * reach
        self._tbl_spark[:, 1] = np.sin(ang) * reach - 0.12
        self._tbl_spark[:, 2] = 1.0 - ph
        self._cam_pos[:] = pos
        self._cam_right[:] = right
        self._cam_up[:] = up
        self._cam_fwd[:] = fwd

    def _upload_march(self) -> None:
        """Upload the table and camera ``_build_march()`` filled.

        The render-side half of the march: writes from preallocated
        arrays only, so render() stays free of numpy work.
        """
        p = self._prog
        p['iP'].write(self._tbl_p)
        p['iL'].write(self._tbl_l)
        p['iN'].write(self._tbl_n)
        p['iSpark'].write(self._tbl_spark)
        p['iCamPos'].write(self._cam_pos)
        p['iCamRight'].write(self._cam_right)
        p['iCamUp'].write(self._cam_up)
        p['iCamFwd'].write(self._cam_fwd)

    def update(self, dt: float, audio: AudioData) -> None:
        """Advance the train by conserving energy, and track the audio."""
        super().update(dt, audio)
        react = max(0.05, float(self.parameters['reactivity']))
        self._bass = float(np.clip(audio.bass_n * react, 0.0, 2.0))
        self._mid = float(np.clip(audio.mid_n * react, 0.0, 2.0))
        self._treble = float(np.clip(audio.treble_n * react, 0.0, 2.0))
        if audio.beat > 0.5:
            self._beat = 1.0
            self._punch = 1.0
            self._ring = 0.0
        self._ring = min(1.0, self._ring + dt * 1.45)
        self._beat = max(0.0, self._beat - dt * 5.0)
        self._punch = max(0.0, self._punch - dt * 2.2)
        self._shake = ((self._bass * 0.5 + self._punch * 0.8)
                       )

        ahead = 5.0
        self._probe[:] = (self._travel - ahead, self._travel, self._travel + ahead)
        heights = ride_height(self._probe)
        h = float(heights[1])
        self._grade = float(np.clip((heights[2] - heights[0]) / (2 * ahead), -1.5, 1.5))

        # Where the ride wants to be, then a lag toward it. Reading the target
        # straight off the profile is what made hills and even slight inclines
        # jerk: the branch seams step the gradient, and the chain/gravity
        # handover stepped the speed outright.
        fall = (H_TOP - h) / max(H_TOP - H_LOW, 1e-3)
        rolling = CRUISE * (_SPEED_LO + (_SPEED_HI - _SPEED_LO)
                            * math.sqrt(min(1.0, max(0.0, fall))))
        w = lift_weight(self._travel)
        target = rolling + (CRUISE * _LIFT_MULT - rolling) * w
        self._v += (target - self._v) * (1.0 - math.exp(-dt / _SPEED_TAU))
        v = self._v

        # How much the ride is *not* plunging: 1 on the lift and over a crest,
        # 0 at full speed. The backdrop uses it to pick up exactly where the
        # geometry stops carrying the frame on its own.
        span = CRUISE * (_SPEED_HI - _SPEED_LO)
        self._cruise = float(np.clip(
            1.0 - (v - CRUISE * _SPEED_LO) / span, 0.0, 1.0))

        speed = max(0.05, float(self.parameters['speed']))
        # Travel stays inside one lap forever, so no coordinate ever grows.
        # Distance flown down the bore, for the wall texture. Wrapped at a
        # value the noise lattice divides evenly, so the wrap is invisible.
        self._flow = (self._flow + dt * speed * v * 0.012) % FLOW_WRAP
        self._travel = (self._travel
                        + dt * speed * v * (0.8 + self._bass * 0.5)) % CIRCUIT
        # The march is built here, not in render(): it is numpy work that
        # allocates, and render() is the allocation-free hot path.
        self._build_march()

    def render(self) -> None:
        """Upload ride state and draw the view from the front car."""
        p = self._prog
        p['iTime'].value = float(self.time % TIME_WRAP)
        p['iResolution'].value = (float(self.width), float(self.height))
        p['iBass'].value = self._bass
        p['iMid'].value = self._mid
        p['iTreble'].value = self._treble
        p['iBeat'].value = self._beat
        p['iPunch'].value = self._punch
        p['iHue'].value = self._hue
        p['iZoom'].value = max(self._MIN_ZOOM,
                               float(self.parameters['zoom']))
        p['iGlitter'].value = max(0.0, float(self.parameters['glitter']))
        p['iTravel'].value = float(self._travel)
        p['iSky'].value = self._sky
        p['iGrade'].value = float(self._grade)
        p['iCruise'].value = float(self._cruise)
        p['iRing'].value = float(self._ring)
        p['iFlow'].value = float(self._flow)

        # Ember placement is identical for every pixel, so it happens here.
        # Float64, so the clock needs no wrap (one relocated every ember).
        k = self.time * (0.11 + self._ember_i * 0.017) + self._ember_i * 0.371
        eph = k % 1.0
        ehx = (np.sin(np.floor(k) * 12.9898 + self._ember_i * 78.233)
               * 43758.5453) % 1.0
        self._tbl_ember[:, 0] = (ehx - 0.5) * 1.7
        self._tbl_ember[:, 1] = -0.55 + eph * 1.15
        self._tbl_ember[:, 2] = 1.0 - eph
        p['iEmber'].write(self._tbl_ember.tobytes())
        p['iTorchGain'].value = max(0.0, float(self.parameters['torch_gain']))
        self._upload_march()
        self._vao.render(moderngl.TRIANGLE_STRIP)

    def destroy(self) -> None:
        """Release GL resources."""
        self._vao.release()
        self._vbo.release()
        self._prog.release()
