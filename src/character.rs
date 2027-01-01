//! Fighters: the `.cat` file (which object hangs from which bone, seams, hair and cloth records), the skeleton of the
//! executable and the pose builder (docs/formats.md). The frames, the bind pose and the pose builder are
//! ok_doa2_converter's: Dead or Alive 3 kept Dead or Alive 2's skeleton, motions and limb solver.

use crate::disc::{Xbe, f32le, u16le, u32le};
use crate::xpr::Object;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::HashMap;

pub const NBONES: usize = 17;
pub const BONE_NAMES: [&str; NBONES] = [
    "chest",
    "head",
    "pelvis",
    "foot_L",
    "forearm_L",
    "hand_L",
    "thigh_L",
    "shin_L",
    "upperarm_L",
    "foot_R",
    "forearm_R",
    "hand_R",
    "thigh_R",
    "shin_R",
    "upperarm_R",
    "eye_L",
    "eye_R",
];
/// Parent of each bone in the exported hierarchy (None = root).
pub const PARENT: [Option<usize>; NBONES] = [
    Some(2),
    Some(0),
    None,
    Some(7),
    Some(8),
    Some(4),
    Some(2),
    Some(6),
    Some(0),
    Some(13),
    Some(14),
    Some(10),
    Some(2),
    Some(12),
    Some(0),
    Some(1),
    Some(1),
];
/// The executable's pointers to each character's bone offsets (0x8DB50 reads them).
const SKELETONS: u32 = 0x32de78;

// ---------------------------------------------------------------- small linear algebra
pub type V3 = [f64; 3];
/// Rigid frame: columns x, y, z and origin o. world = x*p.x + y*p.y + z*p.z + o
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub x: V3,
    pub y: V3,
    pub z: V3,
    pub o: V3,
}
pub const I3: Frame = Frame { x: [1.0, 0.0, 0.0], y: [0.0, 1.0, 0.0], z: [0.0, 0.0, 1.0], o: [0.0; 3] };

pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn mul(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn len(a: V3) -> f64 {
    dot(a, a).sqrt()
}
pub fn norm(a: V3) -> V3 {
    let l = len(a);
    if l > 1e-12 { mul(a, 1.0 / l) } else { a }
}
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

impl Frame {
    pub fn at(o: V3) -> Frame {
        Frame { o, ..I3 }
    }
    pub fn apply(&self, p: V3) -> V3 {
        add(add(add(mul(self.x, p[0]), mul(self.y, p[1])), mul(self.z, p[2])), self.o)
    }
    pub fn rot(&self, n: V3) -> V3 {
        add(add(mul(self.x, n[0]), mul(self.y, n[1])), mul(self.z, n[2]))
    }
    /// Inverse of a rigid frame.
    pub fn inv(&self) -> Frame {
        let (x, y, z) = (self.x, self.y, self.z);
        let rx = [x[0], y[0], z[0]];
        let ry = [x[1], y[1], z[1]];
        let rz = [x[2], y[2], z[2]];
        let o = [-dot(x, self.o), -dot(y, self.o), -dot(z, self.o)];
        Frame { x: rx, y: ry, z: rz, o }
    }
    /// self * other (apply other first)
    pub fn then(&self, other: &Frame) -> Frame {
        Frame { x: self.rot(other.x), y: self.rot(other.y), z: self.rot(other.z), o: self.apply(other.o) }
    }
    pub fn mat4_colmajor(&self) -> [f32; 16] {
        let f = |v: f64| v as f32;
        [
            f(self.x[0]),
            f(self.x[1]),
            f(self.x[2]),
            0.0,
            f(self.y[0]),
            f(self.y[1]),
            f(self.y[2]),
            0.0,
            f(self.z[0]),
            f(self.z[1]),
            f(self.z[2]),
            0.0,
            f(self.o[0]),
            f(self.o[1]),
            f(self.o[2]),
            1.0,
        ]
    }
    /// Rotation part as quaternion [x,y,z,w].
    pub fn quat(&self) -> [f64; 4] {
        let (m00, m01, m02) = (self.x[0], self.y[0], self.z[0]);
        let (m10, m11, m12) = (self.x[1], self.y[1], self.z[1]);
        let (m20, m21, m22) = (self.x[2], self.y[2], self.z[2]);
        let tr = m00 + m11 + m22;
        let q = if tr > 0.0 {
            let s = (tr + 1.0).sqrt() * 2.0;
            [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]
        } else if m00 > m11 && m00 > m22 {
            let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
            [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
        } else if m11 > m22 {
            let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
            [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]
        } else {
            let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
            [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]
        };
        let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    }
}

/// World bind frames for the bones (None where the character lacks the bone).
pub fn bind_skeleton(t: &[V3; NBONES]) -> [Option<Frame>; NBONES] {
    let mut f: [Option<Frame>; NBONES] = [None; NBONES];
    f[2] = Some(I3);
    f[0] = Some(Frame::at(add(f[2].unwrap().o, t[0])));
    f[1] = Some(Frame::at(add(f[0].unwrap().o, t[1])));
    f[15] = Some(Frame::at(add(f[1].unwrap().o, t[15])));
    f[16] = Some(Frame::at(add(f[1].unwrap().o, t[16])));
    for (up, lo, en, par, pole) in LIMBS {
        let root = add(f[par].unwrap().o, t[up]);
        let (l1, l2) = (len(t[lo]), len(t[en]));
        let z = mul(t[lo], 1.0 / l1.max(1e-9));
        let y = pole;
        let x = cross(y, z);
        f[up] = Some(Frame { x, y, z, o: root });
        let knee = add(root, mul(z, l1));
        f[lo] = Some(Frame { x: mul(x, -1.0), y, z: mul(z, -1.0), o: knee });
        f[en] = Some(Frame::at(add(knee, mul(z, l2))));
    }
    f
}

/// (upper, lower, end, parent, pole) for left leg, right leg, left arm, right arm.
pub const LIMBS: [(usize, usize, usize, usize, V3); 4] = [
    (6, 7, 3, 2, [-1.0, 0.0, 0.0]),
    (12, 13, 9, 2, [1.0, 0.0, 0.0]),
    (8, 4, 5, 0, [0.0, 1.0, 0.0]),
    (14, 10, 11, 0, [0.0, 1.0, 0.0]),
];

pub struct Pose {
    /// world frames per bone
    pub world: [Option<Frame>; NBONES],
    /// per motion limb (0 R arm, 1 L arm, 2 R leg, 3 L leg): target was out of reach and clamped
    pub clamped: [bool; 4],
}

fn rot_x(a: f64) -> Frame {
    let (s, c) = a.sin_cos();
    Frame { x: [1.0, 0.0, 0.0], y: [0.0, c, s], z: [0.0, -s, c], o: [0.0; 3] }
}
fn rot_y(a: f64) -> Frame {
    let (s, c) = a.sin_cos();
    Frame { x: [c, 0.0, -s], y: [0.0, 1.0, 0.0], z: [s, 0.0, c], o: [0.0; 3] }
}
fn rot_z(a: f64) -> Frame {
    let (s, c) = a.sin_cos();
    Frame { x: [c, s, 0.0], y: [-s, c, 0.0], z: [0.0, 0.0, 1.0], o: [0.0; 3] }
}
/// Motion Euler triple (x, y, z) -> Rz * Ry * Rx.
fn rot_zyx(x: f64, y: f64, z: f64) -> Frame {
    rot_z(z).then(&rot_y(y)).then(&rot_x(x))
}

/// IK limbs in game order: (upper, lower, end, parent, joint offset index, side sign).
/// Motion limb i drives IK limb i [code 0x0029f830]; side -1 negates both IK angles [0x002a2e44].
const IK_LIMBS: [(usize, usize, usize, usize, usize, f64); 4] =
    [(14, 10, 11, 0, 14, -1.0), (8, 4, 5, 0, 8, 1.0), (12, 13, 9, 2, 12, -1.0), (6, 7, 3, 2, 6, 1.0)];
/// Added to |d|^2 before sqrt in the solver [code 0x002a2d04].
const IK_EPS: f64 = 0.00097;

/// Pose builder reconstructed from the game code (ok_doa2_converter docs/formats/motion.md section 12,
/// reference docs/formats/pose_ref.py there). `t` = the skeleton offsets, `s` = 44 motion values.
/// Positions are in motion space: root y is the absolute pelvis height, the floor is y=0.
pub fn pose(t: &[V3; NBONES], s: &[f64; crate::motion::NUM_TRACKS]) -> Pose {
    let mut w: [Option<Frame>; NBONES] = [None; NBONES];
    let body = Frame::at([s[0], s[1], s[2]]);
    // pelvis = T(root) * R(rotA); chest = pelvis * T(t0) * R(rotB); head = chest * T(t1) * R(rotC)
    let pelvis = body.then(&rot_zyx(s[3], s[4], s[5]));
    let chest = pelvis.then(&Frame::at(t[0])).then(&rot_zyx(s[6], s[7], s[8]));
    let head = chest.then(&Frame::at(t[1])).then(&rot_zyx(s[9], s[10], s[11]));
    w[2] = Some(pelvis);
    w[0] = Some(chest);
    w[1] = Some(head);
    // eyes follow the head (the game aims them procedurally)
    w[15] = Some(head.then(&Frame::at(t[15])));
    w[16] = Some(head.then(&Frame::at(t[16])));
    let mut clamped = [false; 4];
    for (li, &(up, lo, en, par, j, side)) in IK_LIMBS.iter().enumerate() {
        // bone lengths: x component for arms, y component for legs
        let k = if li < 2 { 0 } else { 1 };
        let (l1, l2) = (t[lo][k].abs(), t[en][k].abs());
        let reach = l1 + l2;
        let b = 12 + 8 * li;
        let mut target = [s[0] + s[b], s[b + 1], s[2] + s[b + 2]];
        // hinge axis from the two extra angles (character-space spherical direction)
        let (a1, a2) = (s[b + 6], s[b + 7]);
        let hinge = [a1.cos() * a2.sin(), -a1.sin(), a1.cos() * a2.cos()];
        let p0 = w[par].unwrap().apply(t[j]); // shoulder / hip
        let d = sub(target, p0);
        let dsq = dot(d, d) + IK_EPS;
        let dist = dsq.sqrt();
        let (mut ta, mut tb);
        if reach < dist {
            target = add(p0, mul(d, reach / dist));
            ta = 0.0;
            tb = 0.0;
            clamped[li] = true;
        } else if IK_EPS < dist {
            let ca = (dsq + l1 * l1 - l2 * l2) / (2.0 * dist * l1);
            let cb = (dsq + l2 * l2 - l1 * l1) / (2.0 * dist * l2);
            ta = (1.0 - ca * ca).max(0.0).sqrt().atan2(ca);
            tb = (1.0 - cb * cb).max(0.0).sqrt().atan2(cb);
        } else {
            ta = std::f64::consts::FRAC_PI_2;
            tb = ta;
        }
        if side < 0.0 {
            ta = -ta;
            tb = -tb;
        }
        let z = norm(d);
        let y = norm(sub(hinge, mul(z, dot(hinge, z))));
        let x = cross(y, z);
        let upper = Frame { x, y, z, o: p0 }.then(&rot_y(ta));
        let lower = upper.then(&Frame::at([0.0, 0.0, l1])).then(&rot_y(std::f64::consts::PI - ta - tb));
        // hand / foot: absolute character-space orientation at the target
        let end = Frame::at(target).then(&rot_zyx(s[b + 3], s[b + 4], s[b + 5]));
        w[up] = Some(upper);
        w[lo] = Some(lower);
        w[en] = Some(end);
    }
    Pose { world: w, clamped }
}

// ---------------------------------------------------------------- the .cat file
/// A seam: rings of vertices of `object`, drawn by bone `b1`, on a curve from `b1` to `b2` (0x4F5B8).
pub struct Seam {
    pub object: usize,
    pub b1: usize,
    pub b2: usize,
    /// per axis its direction in `b1`'s and in `b2`'s space, then the curve's ends in each and its middle in `b2`'s and `b1`'s
    pub curve: [V3; 10],
    /// (vertex of the object, how far along the curve of 16, its place and normal in the ring's frame)
    pub verts: Vec<(usize, u32, V3, V3)>,
    /// vertices that are another object's: (vertex, that object, its vertex, the normal too)
    pub welds: Vec<(usize, usize, usize, bool)>,
}

/// The frame of a seam's ring in `b1`'s space, `across` being `b2`'s there.
fn ring(curve: &[V3; 10], across: &Frame, along: u32) -> Frame {
    let t = f64::from(along) / 16.0;
    let mix = |a: V3, b: V3, mid: V3| {
        add(add(mul(a, (1.0 - t) * (1.0 - 2.0 * t)), mul(b, t * (2.0 * t - 1.0))), mul(mid, 4.0 * t * (1.0 - t)))
    };
    let [x, y, z] = [0, 2, 4].map(|i| {
        let (a, b) = (curve[i], across.rot(curve[i + 1]));
        mix(a, b, norm(add(a, b)))
    });
    let off = |a: V3, n: V3| sub(a, mul(n, dot(a, n)));
    let z = norm(z);
    let y = norm(off(y, z));
    let mid = mul(add(across.apply(curve[8]), curve[9]), 0.5);
    Frame { x: norm(off(off(x, z), y)), y, z, o: mix(curve[6], across.apply(curve[7]), mid) }
}

/// "Bone" 0xFF: the node the last chain marked (draw word 0xFFFD), or the prop before it.
const MARK: usize = 0xff;

/// The vertices a garment's nodes move: (node, vertex, place in the node's frame).
type Moved = Vec<(usize, usize, V3)>;

/// A chain of segments hanging from a bone (hair, sashes, ribbons).
pub struct Chain {
    pub bone: usize,
    pub nodes: usize,
    pub seg: f64,
    pub attach: V3,
    /// (node, object it carries)
    pub draw: Vec<(usize, usize)>,
    /// the node later chains may hang from
    pub mark: Option<usize>,
    /// or objects the nodes bend: (object, placed at `attach`, vertices)
    pub moved: Vec<(usize, bool, Moved)>,
    /// how it moves (0x42540), for the gallery's solver
    pub physics: Value,
}

/// Nodes hanging from a bone: a grid (coats, skirts, trouser legs) or rings around a limb (wide sleeves and legs).
pub struct Cloth {
    pub bone: usize,
    pub object: usize,
    /// where the nodes are that move no vertex
    pub rest: Vec<V3>,
    /// `place`: from the node to the vertex
    pub moved: Moved,
    /// how it moves (0x403F0), for the gallery's solver
    pub physics: Value,
}

#[derive(Default)]
pub struct Cat {
    /// marker -> objects (0xFE per bone, 0xFD eyes, 0xFB the forearms' wrist halves, 0xF9 low detail, 0xF8 shadow, 0xF7/0xF6 extra)
    pub lists: HashMap<u8, Vec<u8>>,
    pub seams: Vec<Seam>,
    pub chains: Vec<Chain>,
    pub cloths: Vec<Cloth>,
    /// objects fixed to a bone: (bone, object, frame in the bone's)
    pub props: Vec<(usize, usize, Frame)>,
    /// what moves the brows and lids, and the mouth
    pub faces: [Face; 2],
}

/// Shapes of a part of the face: per point the head's vertices there, its place, and how far each shape moves it.
/// Counted in 1/32767 m.
#[derive(Default)]
pub struct Face {
    pub places: Vec<Vec<u16>>,
    pub base: Vec<[i16; 3]>,
    pub shapes: Vec<Vec<[i16; 3]>>,
}

/// How many shapes the tracks tell apart.
pub const SLOTS: usize = 24;

impl Face {
    /// Which shape the tracks mean by each number; there is no list of it that we know of. What the voices say at the
    /// keys tells the vowels, and the shapes lie in the order a, i, u, e, o.
    pub fn mouth(&self) -> [Option<usize>; SLOTS] {
        let of = |s: &[[i16; 3]], up: i32| s.iter().map(|d| i32::from(d[1]) * up).max().unwrap_or(0);
        let (drop, lift) = (|i: usize| of(&self.shapes[i], -1), |i: usize| of(&self.shapes[i], 1));
        // (only a grin draws the corners up further than it opens)
        let (grins, rest): (Vec<_>, Vec<_>) = (0..self.shapes.len()).partition(|&i| lift(i) > drop(i));
        let Some(&a) = rest.first() else { return [None; SLOTS] };
        let scream = rest.iter().skip(5).copied().find(|&i| 5 * drop(i) > 6 * drop(a));
        std::array::from_fn(|slot| match slot {
            0 | 1 => None,
            4..=7 => rest.get([3, 1, 2, 4][slot - 4]).copied().or(Some(a)),
            8 => grins.first().copied().or(scream),
            9 => scream.or(Some(a)),
            // shortcut: 2 is a small "a" and 10 and on are rare and open the mouth, when one of them looks wrong
            _ => Some(a),
        })
    }
    /// 1 shuts the eyes, 8 and 9 are the brows.
    pub fn brows(&self) -> [Option<usize>; SLOTS] {
        std::array::from_fn(|slot| {
            [(1, 0), (8, 1), (9, 2)].iter().find(|s| s.0 == slot).map(|s| s.1).filter(|&i| i < self.shapes.len())
        })
    }
    /// The same face for a head whose vertices lie in another order; `same`: the vertex of the other one that one is.
    pub fn lend(&self, vertices: usize, same: impl Fn(usize) -> Option<usize>) -> Face {
        let of: HashMap<usize, usize> =
            self.places.iter().enumerate().flat_map(|(n, l)| l.iter().map(move |&v| (v.into(), n))).collect();
        let mut places = vec![vec![]; self.places.len()];
        for v in 0..vertices {
            if let Some(n) = same(v).and_then(|v| of.get(&v)) {
                places[*n].push(v as u16);
            }
        }
        Face { places, base: self.base.clone(), shapes: self.shapes.clone() }
    }
}

/// The faces' section: channels (0 brows, 2 mouth, 3 chest, 5 and on the hands), each with how many shapes, where its
/// lists and its places are and where each shape is.
fn faces(d: &[u8]) -> Result<[Face; 2]> {
    let word = |o: usize| d.get(o..o + 4).map(|w| u32le(w, 0) as usize).context("a face ends early");
    let half = |o: usize| d.get(o..o + 2).map(|w| u16le(w, 0)).context("a face ends early");
    let points = |o: usize, n: usize| -> Result<Vec<[i16; 3]>> {
        let all = d.get(o..o + 6 * n).context("a face ends early")?;
        Ok(all.as_chunks::<6>().0.iter().map(|p| [0, 2, 4].map(|i| u16le(p, i) as i16)).collect())
    };
    let channel = |n: usize| -> Result<Face> {
        if n >= word(0)? || word(4 + 4 * n)? >= d.len() {
            return Ok(Face::default());
        }
        let at = word(4 + 4 * n)?;
        let (count, mut list, base) = (word(at)?, at + word(at + 4)?, at + word(at + 8)?);
        if count == 0 {
            return Ok(Face::default());
        }
        let points_of = (at + word(at + 12)?).checked_sub(base).context("a face before its places")? / 6;
        let mut f = Face { base: points(base, points_of)?, ..Face::default() };
        for _ in 0..points_of {
            let here = usize::from(half(list)?);
            f.places.push((1..=here).map(|i| half(list + 2 * i)).collect::<Result<_>>()?);
            list += 2 + 2 * here;
        }
        f.shapes = (0..count).map(|i| points(at + word(at + 12 + 4 * i)?, points_of)).collect::<Result<_>>()?;
        Ok(f)
    };
    Ok([channel(0)?, channel(2)?])
}

/// The four sections of a `.cat`: lists, physics, faces, seams. Their offsets are stored XORed with a key that starts
/// as word 0 >> 5 and shrinks by 5/7 (0x46B40); plain where word 1 is 0x14.
fn sections(d: &[u8]) -> Result<[Option<usize>; 4]> {
    ensure!(d.len() >= 0x20, "a .cat too short");
    let mut key = if u32le(d, 4) == 0x14 { 0 } else { u32le(d, 0) >> 5 };
    let mut out = [None; 4];
    for (i, s) in out.iter_mut().enumerate() {
        let o = (u32le(d, 4 + 4 * i) ^ key) as usize;
        ensure!(o < d.len(), "a .cat section past the end");
        *s = (o != 0).then_some(o);
        key = key * 5 / 7;
    }
    Ok(out)
}

pub fn parse_cat(d: &[u8]) -> Result<Cat> {
    let word = |o: usize| (o + 4 <= d.len()).then(|| u32le(d, o)).context("a .cat ends early");
    let half = |o: usize| (o + 2 <= d.len()).then(|| u16le(d, o)).context("a .cat ends early");
    let byte = |o: usize| d.get(o).copied().context("a .cat ends early");
    let v3 = |o: usize| -> Result<V3> {
        ensure!(o + 12 <= d.len(), "a .cat ends early");
        Ok([0, 4, 8].map(|i| f64::from(f32le(d, o + i))))
    };
    let mut cat = Cat::default();
    let [lists, physics, face, seams] = sections(d)?;
    // (Hitomi's first costume has an empty one)
    if let Some(at) = face.filter(|&f| d[f..].starts_with(b"LNK\0")) {
        cat.faces = faces(d.get(at + 0x20..).context("a face ends early")?)?;
    }
    if let Some(base) = lists {
        let mut o = base + 4;
        loop {
            match word(o)? {
                0 => break,
                1 => {
                    let (mut p, mut marker) = (base + word(o + 4)? as usize, 0xfe);
                    // 0xE0 / 0xE1: the values 0xFF / 0xFE themselves (0x46680)
                    loop {
                        match byte(p)? {
                            0xff => break,
                            0xe0 => cat.lists.entry(marker).or_default().push(0xff),
                            0xe1 => cat.lists.entry(marker).or_default().push(0xfe),
                            m @ (0xf6..=0xf9 | 0xfb | 0xfd | 0xfe) => marker = m,
                            v => cat.lists.entry(marker).or_default().push(v),
                        }
                        p += 1;
                    }
                    o += 8;
                }
                3 | 4 => o += 8,
                _ => o += 4,
            }
        }
    }
    if let Some(base) = seams {
        let mut at = base;
        while let s @ 1.. = word(at)? as usize {
            at += 4;
            let r = base + s;
            let (list, head) = (base + word(r)? as usize, base + word(r + 4)? as usize);
            let rings = head + 0xa0;
            let (object, b1, flags) = (byte(r + 8)?.into(), byte(r + 9)?.into(), byte(r + 11)?);
            // shortcut: a hand's seam goes to "bones" 19 and 20, taken as the forearms; when a wrist looks twisted
            let b2 = match b1 {
                5 => 4,
                11 => 10,
                _ => byte(r + 10)?.into(),
            };
            ensure!(list >= rings, "a seam without vertices");
            let mut curve = [[0.0; 3]; 10];
            for (k, c) in curve.iter_mut().enumerate() {
                *c = v3(head + 16 * k)?;
            }
            let n = (list - rings) / 32;
            let (mut o, mut i, mut verts) = (list, 0, Vec::new());
            // groups: a ring (of 16), per vertex of it the places of the object's vertices it moves (-1 ends), -1
            while i < n {
                let along = word(o)?.min(16);
                o += 4;
                while word(o)? != u32::MAX && i < n {
                    let (place, normal) = (v3(rings + 32 * i)?, v3(rings + 32 * i + 16)?);
                    while word(o)? != u32::MAX {
                        verts.push((word(o)? as usize / 32, along, place, normal));
                        o += 4;
                    }
                    o += 4;
                    i += 1;
                }
                o += 4;
            }
            // an object, then: its vertex (odd: without the normal), the vertices that copy it, -1; -1
            let mut welds = Vec::new();
            for (flag, at) in [(0x10, 12), (0x20, 16)] {
                let list = word(r + at)? as usize;
                if flags & flag == 0 || list == 0 {
                    continue;
                }
                let mut o = base + list;
                let from = word(o)? as usize;
                o += 4;
                while word(o)? != u32::MAX {
                    let v = word(o)?;
                    o += 4;
                    while word(o)? != u32::MAX {
                        welds.push((word(o)? as usize / 32, from, v as usize / 32, v & 1 == 0));
                        o += 4;
                    }
                    o += 4;
                }
            }
            cat.seams.push(Seam { object, b1, b2, curve, verts, welds });
        }
    }
    let Some(base) = physics else { return Ok(cat) };
    let real = |o: usize| -> Result<f64> { Ok(f64::from(f32::from_bits(word(o)?))) };
    let turns = |a: f64| a * std::f64::consts::TAU / 65536.0;
    let turn = |o: usize| -> Result<f64> { Ok(turns(f64::from(half(o)?))) };
    // the vertices of each node: places until x = 999 (a lone 999: none); per place the vertices there (bit 0: one more
    // follows), -1 none
    let vertices = |nodes: usize, mut v: usize, mut p: usize| -> Result<Moved> {
        let mut out = Vec::new();
        for node in 0..nodes {
            while real(v)? != 999.0 {
                let place = v3(v)?;
                loop {
                    let a = word(p)?;
                    p += 4;
                    if a != u32::MAX {
                        out.push((node, (a & !1) as usize / 32, place));
                    }
                    if a & 1 == 0 || a == u32::MAX {
                        break;
                    }
                }
                v += 16;
            }
            v += 16;
        }
        Ok(out)
    };
    // the same with one place per node, on it
    let on_nodes = |nodes: usize, mut p: usize| -> Result<Moved> {
        let mut out = Vec::new();
        for node in 0..nodes {
            loop {
                let a = word(p)?;
                p += 4;
                if a != u32::MAX {
                    out.push((node, (a & !1) as usize / 32, [0.0; 3]));
                }
                if a & 1 == 0 || a == u32::MAX {
                    break;
                }
            }
        }
        Ok(out)
    };
    // a joint, or a point beside one
    let point = |b: u8| match b {
        15 => json!([5, [0.2, 0.0, 0.0]]),
        16 => json!([11, [-0.2, 0.0, 0.0]]),
        17 => json!([3, [0.0, 0.0, 0.2]]),
        18 => json!([9, [0.0, 0.0, 0.2]]),
        b => json!([b, [0.0, 0.0, 0.0]]),
    };
    // collision shapes, 0x1C bytes each until kind 0xFF: bone, kind, 6 numbers from +4
    let shapes = |q: Option<usize>| -> Result<Vec<Value>> {
        let mut out = Vec::new();
        let Some(mut q) = q else { return Ok(out) };
        while byte(q + 1)? != 0xff {
            let p = (0..6).map(|i| real(q + 4 + 4 * i)).collect::<Result<Vec<_>>>()?;
            out.push(json!({"bone": byte(q)?, "kind": byte(q + 1)?, "p": p}));
            q += 0x1c;
        }
        Ok(out)
    };
    let mut at = base;
    loop {
        let kind = byte(at)?;
        if kind == 0xff {
            return Ok(cat);
        }
        let r = base + word(at + 4)? as usize;
        at += 8;
        let ptr = |o: usize| -> Result<Option<usize>> {
            Ok(Some(word(r + o)? as usize).filter(|&p| p != 0).map(|p| base + p))
        };
        match kind {
            // a prop (0x3BB60): bone +1, moved by +0x1C, turned by +0x2C (0x10000 a turn), object +0x32
            0 => {
                let f = Frame::at(v3(r + 0x1c)?).then(&rot_zyx(turn(r + 0x2c)?, turn(r + 0x2e)?, turn(r + 0x30)?));
                cat.props.push((byte(r + 1)?.into(), half(r + 0x32)?.into(), f));
            }
            // a chain (0x3A0F0)
            1 => {
                let nodes: usize = byte(r)?.into();
                let mut chain = Chain {
                    bone: byte(r + 1)?.into(),
                    nodes,
                    seg: real(r + 4)?,
                    attach: v3(r + 0x14)?,
                    draw: vec![],
                    mark: None,
                    moved: vec![],
                    physics: Value::Null,
                };
                // the objects it bends, and a second set of them
                let second = ptr(0x60)?;
                let sets = [Some(r + 0x4c), second].into_iter().flatten();
                for (i, at) in sets.enumerate() {
                    let get = |k: usize| -> Result<Option<usize>> {
                        Ok(Some(word(at + 4 * k)? as usize).filter(|&p| p != 0).map(|p| base + p))
                    };
                    let Some(mut d) = get(0)? else { continue };
                    let first = half(d)?;
                    if first >= 0xfffe {
                        if let (Some(v), Some(p)) = (get(1)?, get(2)?) {
                            chain.moved.push(((half(d + 2)? & 0xfff).into(), first == 0xffff, vertices(nodes, v, p)?));
                        }
                    } else if i == 0 {
                        // per node its object; before it 0xFFFD marks the node, bit 15 one object more
                        for node in 0..nodes {
                            loop {
                                let w = half(d)?;
                                d += 2;
                                if w == 0xfffd {
                                    chain.mark = Some(node);
                                    continue;
                                }
                                if w & 0x7000 == 0 {
                                    chain.draw.push((node, (w & 0xfff).into()));
                                }
                                if w & 0x8000 == 0 {
                                    break;
                                }
                            }
                        }
                    }
                }
                chain.physics = json!({
                    "mode": byte(r + 3)?, "seg": chain.seg, "gravity": real(r + 8)?, "inertia": real(r + 0xc)?,
                    "damping": real(r + 0x10)?, "pull": v3(r + 0x24)?, "decay": real(r + 0x34)?,
                    "stiffness": real(r + 0x38)?, "cap": real(r + 0x40)?, "shapes": shapes(ptr(0x48)?)?,
                });
                cat.chains.push(chain);
            }
            2 => cat.cloths.push({
                // (0x3ADF0)
                let (closed, axis, flags) = (byte(r)? == 0, byte(r + 1)?, byte(r + 8)?);
                let (cols, rows) = (usize::from(byte(r + 5)?), usize::from(byte(r + 6)?));
                ensure!((1..=16).contains(&cols) && (1..=24).contains(&rows), "a cloth of {cols} x {rows}");
                ensure!(flags & 9 == 0, "a cloth with unknown flags {flags:#x}");
                let list = |o: usize, n: usize| -> Result<Vec<f64>> {
                    let all = real(r + 0xc)?;
                    let Some(q) = ptr(o)? else { return Ok(vec![all; n]) };
                    (0..n).map(|i| real(q + 4 * i).map(|x| if x == 99.0 { all } else { x })).collect()
                };
                let (widths, lengths) = (list(0x34, rows)?, list(0x38, cols)?);
                let at = ptr(0x40)?.context("a cloth without anchors")?;
                let anchors = (0..cols).map(|i| v3(at + 16 * i)).collect::<Result<Vec<_>>>()?;
                // each column's direction around the bone, and what pulls it: outward and down
                let (out, fall) = (real(r + 0x1c)?, real(r + 0x20)?);
                let given = ptr(0x3c)?;
                let (mut angles, mut pull) = (Vec::new(), Vec::new());
                for (i, a) in anchors.iter().enumerate() {
                    let (v, u) = match axis { 0 => (a[1], a[2]), 1 => (a[2], a[0]), _ => (a[1], a[0]) };
                    let a = match given {
                        Some(q) => turns(f64::from(word(q + 4 * i)? as i32 + if axis == 0 { 0 } else { 0x4000 })),
                        None => v.atan2(u),
                    };
                    let (s, c) = (a.sin() * out, a.cos() * out);
                    angles.push(a);
                    pull.push(match axis { 0 => [-fall, s, c], 1 => [c, -fall, s], _ => [c, s, -fall] });
                }
                let nodes = cols * rows;
                let refs = ptr(0x44)?;
                let offset = ptr(0x58)?.filter(|_| flags & 0x80 != 0);
                let hem = flags & 0xc0 == 0x40;
                let moved = match (refs, offset) {
                    (Some(p), Some(v)) => vertices(nodes, v, p)?,
                    (Some(p), None) => on_nodes(nodes + if hem { cols } else { 0 }, p)?,
                    _ => vec![],
                };
                // trouser legs and sleeves: fitted around the limb below (0x3CCB0), bent toward it
                let fit = match ptr(0x54)? {
                    Some(q) => json!({"axis": word(q)?, "centre": [real(q + 4)?, real(q + 8)?],
                        "spread": turns(f64::from(word(q + 0xc)?)), "near": real(q + 0x10)?, "far": real(q + 0x14)?,
                        "from": point(byte(q + 0x18)?), "to": point(byte(q + 0x19)?),
                        "start": real(q + 0x20)?, "end": real(q + 0x24)?, "step": real(q + 0x28)?, "spring": real(q + 0x30)?}),
                    None => Value::Null,
                };
                let physics = json!({
                    "cols": cols, "rows": rows, "closed": closed, "flags": flags, "lengths": lengths, "widths": widths,
                    "half": match byte(r + 7)? { 0xff if closed => 0, 0xff => cols as u8 / 2, h => h },
                    "gravity": real(r + 0x10)?, "inertia": real(r + 0x14)?, "damping": real(r + 0x18)?,
                    "decay": real(r + 0x24)?, "stiffness": real(r + 0x28)?, "cap": real(r + 0x30)?,
                    "anchors": anchors, "angles": angles, "pull": pull, "fit": fit, "shapes": shapes(ptr(0x48)?)?,
                });
                let mut down = [0.0; 3];
                down[usize::from(axis.min(2))] = -1.0;
                let mut rest = Vec::new();
                for (a, l) in anchors.iter().zip(&lengths) {
                    rest.extend((1..=rows).map(|row| add(*a, mul(down, row as f64 * l))));
                }
                if hem {
                    rest.extend((0..cols).map(|i| rest[i * rows + rows - 1]).collect::<Vec<_>>());
                }
                Cloth { bone: byte(r + 2)?.into(), object: byte(r + 4)?.into(), rest, moved, physics }
            }),
            // rings around a limb (0x42D20): bone +1, rings +2, nodes of one +3, object +4
            4 => cat.cloths.push({
                let (rings, n) = (usize::from(byte(r + 2)?), usize::from(byte(r + 3)?));
                ensure!((1..=16).contains(&rings) && (3..=32).contains(&n), "a sleeve of {rings} rings of {n}");
                let list = |o: usize, all: usize| -> Result<Vec<f64>> {
                    match ptr(o)? {
                        Some(q) => (0..rings).map(|i| real(q + 4 * i)).collect(),
                        None => Ok(vec![real(r + all)?; rings]),
                    }
                };
                let counts: Vec<usize> = match ptr(0x58)? {
                    Some(q) => (0..rings).map(|i| byte(q + i).map(usize::from)).collect::<Result<_>>()?,
                    None => vec![n; rings],
                };
                ensure!(counts.iter().all(|c| *c > 0 && c % n == 0 && *c <= 64), "a sleeve's rings of {counts:?}");
                let (steps, widths) = (list(0x54, 8)?, list(0x5c, 0xc)?);
                // how each ring is kept around the limb, as (rings, how) pairs: 0 its nodes near their angles, 1 the whole
                let mut kept = vec![1; rings];
                if let Some(q) = ptr(0x60)? {
                    let mut i = 0;
                    for k in 0.. {
                        let run = usize::from(byte(q + 2 * k)?);
                        if i >= rings || run == 0 {
                            break;
                        }
                        let how = byte(q + 2 * k + 1)?;
                        kept[i..rings.min(i + run)].fill(how);
                        i += run;
                    }
                }
                let at = ptr(0x44)?.context("a sleeve without its first ring")?;
                let top = (0..n).map(|i| v3(at + 16 * i)).collect::<Result<Vec<_>>>()?;
                let start = [real(r + 0x28)?, real(r + 0x2c)?, top.iter().map(|p| p[2]).sum::<f64>() / n as f64];
                let mut rest = Vec::new();
                let mut z = start[2];
                for (c, s) in counts.iter().zip(&steps) {
                    z += s;
                    rest.extend((0..*c).map(|i| { let p = top[i * n / c]; [p[0], p[1], z] }));
                }
                let moved = match (ptr(0x48)?, ptr(0x4c)?) {
                    (Some(p), Some(v)) => vertices(rest.len(), v, p)?,
                    (Some(p), None) => on_nodes(rest.len(), p)?,
                    _ => vec![],
                };
                let limb = match ptr(0x38)? {
                    Some(q) => json!({"from": point(byte(q)?), "to": point(byte(q + 1)?),
                        "then": match byte(q + 0x10)? { 0xff => Value::Null, b => point(b) },
                        "bend": [real(q + 4)?, real(q + 0x14)?],
                        "turn": [real(q + 8)?, real(q + 0xc)?, real(q + 0x18)?, real(q + 0x1c)?]}),
                    None => Value::Null,
                };
                let q = ptr(0x40)?.context("a sleeve without a limb")?;
                let physics = json!({
                    "rings": counts, "steps": steps, "widths": widths, "kept": kept, "top": top, "start": start, "limb": limb,
                    "centre": [real(q)?, real(q + 4)?], "spread": turns(f64::from(word(q + 8)?)), "near": real(q + 0xc)?,
                    "far": real(q + 0x10)?, "gravity": real(r + 0x10)?, "inertia": real(r + 0x14)?,
                    "damping": real(r + 0x18)?, "cap": real(r + 0x24)?, "shapes": shapes(ptr(0x3c)?)?,
                });
                Cloth { bone: byte(r + 1)?.into(), object: half(r + 4)?.into(), rest, moved, physics }
            }),
            // an object on a bone (0x3CE40): object +0 (0x1000 and up: not the fighter's own), bone +3, moved by +4,
            // turned by +0x14
            3 => {
                let f = Frame::at(v3(r + 4)?).then(&rot_zyx(turn(r + 0x14)?, turn(r + 0x16)?, turn(r + 0x18)?));
                cat.props.push((byte(r + 3)?.into(), half(r)?.into(), f));
            }
            _ => {}
        }
    }
}

/// A character's bone offsets.
pub fn skeleton(exe: &Xbe, index: usize) -> Result<[V3; NBONES]> {
    let p = u32le(exe.at(SKELETONS)?, index * 4);
    let d = exe.at(p)?;
    Ok(std::array::from_fn(|i| [0, 4, 8].map(|k| f64::from(f32le(d, i * 16 + k)))))
}

/// A vertex's joints: up to two (joint, weight), and with weight 0 the node of its seam's ring: the gallery moves that
/// one as the game does and hangs the vertex from it alone. Other viewers blend the two bones.
pub type Skin = [(usize, f32); 3];

pub fn only(joint: usize) -> Skin {
    [(joint, 1.0), (0, 0.0), (0, 0.0)]
}

/// A vertex with joints of its own (and maybe another place and normal in the bind pose).
#[derive(Clone)]
pub struct Bent {
    pub joints: Skin,
    pub pos: Option<V3>,
    pub nrm: Option<V3>,
}

pub struct Part {
    pub object: usize,
    /// the frame placing the object's vertices in the bind pose, and the joint moving them
    pub frame: Frame,
    pub joint: usize,
    pub skin: HashMap<usize, Bent>,
}

pub struct Model {
    pub frames: [Frame; NBONES],
    /// joints after the bones: the garments' nodes (the joint they hang from, bind frame)
    pub nodes: Vec<(usize, Frame)>,
    /// how the garments and the seams' rings move: {chains, cloths, seams}
    pub physics: Value,
    pub parts: Vec<Part>,
    /// objects no list places
    pub unplaced: Vec<usize>,
}

/// `t`: the skeleton offsets.
pub fn assemble(t: &[V3; NBONES], cat: &Cat, objects: &[Object]) -> Model {
    let bind = bind_skeleton(t).map(|f| f.unwrap_or(I3));
    let mut frames = bind;
    let mut placed: HashMap<usize, (usize, Frame)> = HashMap::new();
    let list = |m: u8| cat.lists.get(&m).map_or(&[][..], Vec::as_slice);
    for (first, marker) in [(0, 0xfe), (15, 0xfd)] {
        for (i, &o) in list(marker).iter().enumerate().take(NBONES - first) {
            placed.entry(o.into()).or_insert((first + i, I3));
        }
    }
    // shortcut: the wrists' halves of the forearms turn with the forearm, the game may twist them toward the hand; when a
    // wrist looks wrong
    for (&b, &o) in [4, 10].iter().zip(list(0xfb)) {
        placed.entry(o.into()).or_insert((b, I3));
    }
    for s in &cat.seams {
        placed.entry(s.object).or_insert((s.b1, I3));
    }
    for &(b, o, f) in cat.props.iter().filter(|p| p.0 < NBONES) {
        placed.entry(o).or_insert((b, f));
    }
    let feet: Vec<usize> = [3, 9].iter().filter_map(|&i| list(0xfe).get(i)).map(|&o| o.into()).collect();
    let lowest = placed
        .iter()
        .filter(|(o, _)| feet.contains(o))
        .flat_map(|(&o, &(b, f))| {
            let f = frames[b].then(&f);
            objects.get(o).into_iter().flat_map(|x| &x.parts[0].pos).map(move |p| f.apply(p.map(f64::from))[1])
        })
        .fold(f64::MAX, f64::min);
    if lowest != f64::MAX {
        frames.iter_mut().for_each(|f| f.o[1] -= lowest);
    }

    let mut skins: HashMap<usize, HashMap<usize, Bent>> = HashMap::new();
    let mut nodes: Vec<(usize, Frame)> = Vec::new();
    let mut joins = Vec::new();
    for s in cat.seams.iter().filter(|s| s.b1 < NBONES && s.b2 < NBONES) {
        let across = frames[s.b1].inv().then(&frames[s.b2]);
        let mut along: Vec<u32> = s.verts.iter().map(|v| v.1).filter(|&w| w < 16).collect();
        along.sort_unstable();
        along.dedup();
        let first = NBONES + nodes.len();
        nodes.extend(along.iter().map(|&w| (s.b1, frames[s.b1].then(&ring(&s.curve, &across, w)))));
        let skin = skins.entry(s.object).or_default();
        for &(v, w, place, normal) in &s.verts {
            let (joints, f) = match along.binary_search(&w) {
                Ok(i) => {
                    let t = w as f32 / 16.0;
                    ([(s.b1, 1.0 - t), (s.b2, t), (first + i, 0.0)], nodes[first - NBONES + i].1)
                }
                Err(_) => (only(s.b2), frames[s.b2]),
            };
            skin.insert(v, Bent { joints, pos: Some(f.apply(place)), nrm: Some(f.rot(normal)) });
        }
        joins.push(json!({"first": first, "from": s.b1, "to": s.b2, "curve": s.curve, "along": along}));
    }
    let mut parts = Vec::new();
    let mut hung: HashMap<usize, (usize, Frame)> = HashMap::new();
    let (mut chains, mut cloths) = (Vec::new(), Vec::new());
    // (a prop is part of its bone: what hangs from it hangs from the bone)
    let mut mark = cat.props.iter().rfind(|p| p.0 < NBONES).map(|p| (p.0, p.2));
    // a record's bone, as a joint and its frame, and the attach points in it
    let hang = |bone: usize, mark: Option<(usize, Frame)>| match bone {
        MARK => mark,
        b => (b < NBONES).then_some((b, I3)),
    };
    let on = |mut physics: Value, first: usize, joint: usize, at: V3| {
        physics["first"] = json!(first);
        physics["joint"] = json!(joint);
        physics["attach"] = json!(at);
        physics
    };
    for c in &cat.chains {
        let Some((joint, f)) = hang(c.bone, mark) else { continue };
        let parent = *frames.get(joint).unwrap_or_else(|| &nodes[joint - NBONES].1);
        let first = NBONES + nodes.len();
        let bends = !c.moved.is_empty();
        // the bind pose: hanging straight down (the solver swings them). A moved object's vertices are at a node's end.
        for n in 0..c.nodes {
            let down = (n + usize::from(bends)) as f64 * c.seg;
            nodes.push((joint, parent.then(&f).then(&Frame::at(sub(c.attach, [0.0, down, 0.0])))));
        }
        let mut physics = on(c.physics.clone(), first, joint, f.apply(c.attach));
        physics["nodes"] = json!(c.nodes);
        physics["ends"] = json!(bends);
        chains.push(physics);
        for (o, anchored, verts) in &c.moved {
            if *anchored {
                hung.entry(*o).or_insert((joint, f.then(&Frame::at(c.attach))));
            } else {
                placed.entry(*o).or_insert((joint, f));
            }
            let skin = skins.entry(*o).or_default();
            for &(node, v, place) in verts {
                let pos = Some(nodes[first - NBONES + node].1.apply(place));
                skin.insert(v, Bent { joints: only(first + node), pos, nrm: None });
            }
        }
        for &(n, o) in c.draw.iter().filter(|d| d.1 < objects.len()) {
            parts.push(Part { object: o, frame: nodes[first - NBONES + n].1, joint: first + n, skin: HashMap::new() });
            placed.remove(&o);
        }
        mark = c.mark.map(|n| (first + n, I3)).or(mark);
    }
    for c in cat.cloths.iter().filter(|c| c.bone < NBONES) {
        let first = NBONES + nodes.len();
        placed.entry(c.object).or_insert((c.bone, I3));
        let Some(o) = objects.get(c.object) else { continue };
        // the bind pose: the shape the object is stored in, each node where its vertices are
        let mut sums = vec![([0.0; 3], 0.0); c.rest.len()];
        for &(n, v, place) in &c.moved {
            if let Some(p) = o.parts[0].pos.get(v) {
                sums[n] = (add(sums[n].0, sub(p.map(f64::from), place)), sums[n].1 + 1.0);
            }
        }
        for (n, &(sum, of)) in sums.iter().enumerate() {
            let at = if of > 0.0 { mul(sum, 1.0 / of) } else { c.rest[n] };
            nodes.push((c.bone, frames[c.bone].then(&Frame::at(at))));
        }
        let skin = skins.entry(c.object).or_default();
        for &(n, v, _) in &c.moved {
            skin.insert(v, Bent { joints: only(first + n), pos: None, nrm: None });
        }
        cloths.push(on(c.physics.clone(), first, c.bone, [0.0; 3]));
    }
    placed.extend(hung);
    // a welded vertex is the other object's: it hangs from the same joints
    for s in &cat.seams {
        for &(v, from, of, normal) in &s.welds {
            let (Some(&(b, f)), Some(o)) = (placed.get(&from), objects.get(from)) else { continue };
            let (Some(pos), Some(nrm)) = (o.parts[0].pos.get(of), o.parts[0].nrm.get(of)) else { continue };
            let f = frames.get(b).unwrap_or_else(|| &nodes[b - NBONES].1).then(&f);
            let was = skins.get(&from).and_then(|k| k.get(&of)).cloned();
            let was = was.unwrap_or(Bent { joints: only(b), pos: None, nrm: None });
            let nrm = normal.then(|| was.nrm.unwrap_or_else(|| f.rot(nrm.map(f64::from))));
            let bent = Bent { pos: Some(was.pos.unwrap_or_else(|| f.apply(pos.map(f64::from)))), nrm, ..was };
            skins.entry(s.object).or_default().insert(v, bent);
        }
    }
    let mut order: Vec<_> = placed.into_iter().filter(|(o, _)| *o < objects.len()).collect();
    order.sort_unstable_by_key(|p| p.0);
    for (o, (b, f)) in order {
        parts.push(Part { object: o, frame: frames[b].then(&f), joint: b, skin: skins.remove(&o).unwrap_or_default() });
    }
    let hidden: Vec<usize> = [0xf9, 0xf8].iter().flat_map(|&m| list(m)).map(|&o| o.into()).collect();
    let unplaced =
        (0..objects.len()).filter(|o| !hidden.contains(o) && !parts.iter().any(|p| p.object == *o)).collect();
    Model { frames, nodes, physics: json!({"chains": chains, "cloths": cloths, "seams": joins}), parts, unplaced }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ring_goes_from_one_bone_to_the_other() {
        // a knee bent by 90 degrees, both bones' curve ends 1 before and after it
        let across = Frame { x: [1.0, 0.0, 0.0], y: [0.0, 0.0, 1.0], z: [0.0, -1.0, 0.0], o: [0.0; 3] };
        let (x, y, z) = (I3.x, I3.y, I3.z);
        let curve = [x, x, y, y, z, z, [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0; 3], [0.0; 3]];
        let near = |a: V3, b: V3| assert!(len(sub(a, b)) < 1e-9, "{a:?} {b:?}");
        let (start, middle, end) = (ring(&curve, &across, 0), ring(&curve, &across, 8), ring(&curve, &across, 16));
        near(start.o, [0.0, 1.0, 0.0]);
        near(start.y, y);
        near(middle.o, [0.0; 3]);
        near(middle.y, norm([0.0, 1.0, 1.0]));
        near(end.o, across.apply([0.0, -1.0, 0.0]));
        near(end.y, across.y);
    }

    #[test]
    fn a_face_is_read_and_its_shapes_are_told_apart() {
        // (one channel: the mouth's; two points at the vertices 3, 9 and 4; two shapes)
        let words = [9, 0xffff_ffff, 0xffff_ffff, 40, 0, 0, 0, 0, 0, 0u32];
        let mut d: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        d.extend([2, 20, 32, 44, 56u32].iter().flat_map(|w| w.to_le_bytes()));
        d.extend([2u16, 3, 9, 1, 4, 0].iter().flat_map(|w| w.to_le_bytes()));
        let points: [i16; 18] = [1, 2, 3, 4, 5, 6, 0, -900, 0, 0, 100, 0, 0, 500, 0, 0, -20, 0];
        d.extend(points.iter().flat_map(|w| w.to_le_bytes()));
        let [brows, mouth] = faces(&d).unwrap();
        assert!(brows.shapes.is_empty() && brows.mouth() == [None; SLOTS]);
        assert_eq!((&mouth.places, &mouth.base), (&vec![vec![3, 9], vec![4]], &vec![[1, 2, 3], [4, 5, 6]]));
        assert_eq!(mouth.shapes, [[[0, -900, 0], [0, 100, 0]], [[0, 500, 0], [0, -20, 0]]]);
        let slots = mouth.mouth();
        assert_eq!((slots[0], slots[3], slots[5], slots[8]), (None, Some(0), Some(0), Some(1)));
        // (the other head's vertex 1 is this one's 9)
        assert_eq!(mouth.lend(2, |v| (v == 1).then_some(9)).places, [vec![1], vec![]]);
        assert!(faces(&d[..d.len() - 2]).is_err());
    }
}
