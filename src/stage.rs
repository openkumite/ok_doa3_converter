//! What moves on a stage: nothing in its files says it, the game's own code places every object each frame. So that code
//! is run (`x86.rs`) on the stage's files, and its draw calls are written down.

use crate::disc::Xbe;
use crate::x86::{Cpu, EAX, EBX, ECX, EDX, ESI, ESP};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

const MEMORY: usize = 0x400_0000;
/// The stage's files in memory, past the executable's own.
const DAT: u32 = 0xd0_0000;
const WORK: u32 = 0xe0_0000;
const THREAD: u32 = 0xe8_0000;
const STACK: u32 = 0xe9_0000;
const HEAP: u32 = 0x1c0_0000;
const EFFECTS: u32 = 0x180_0000;
const FILE: u32 = 0xf0_0000;
/// (file, slot, kind 1: a stage): makes an XPR's resources usable
const LOAD: u32 = 0x80f10;
/// (stage, slot): what a stage does with its files once they are loaded
const LOADED: u32 = 0xde4a0;
/// A frame of the stage: its set-up the first time, then its drawing.
const FRAME: u32 = 0xdfcf0;
/// What ends a frame, with the stage's record in ESI: without it the next frame sets the stage up again.
const END: u32 = 0xdfc20;
const RECORD: u32 = 0x868860;
/// Functions a stage leaves to be called after its drawing, in this order (glass, water, snow), and the one that does nothing.
const LATER: [u32; 5] = [0xb1_f388, 0xb1_f38c, 0xa1_f380, 0x99_f370, 0xa1_f37c];
const NOTHING: u32 = 0x17_ec00;
/// Where the match is: 1 while it is fought. Effects wait for it.
const PHASE: u32 = 0x47e727;
/// The pictures of the stage (0) and of the effects, 16 bytes each.
const PICTURES: [u32; 2] = [0x47_b010, 0x47_9d30];
/// DrawVerticesUP (kind 1: points, count, vertices, their size): sparks
const POINTS: u32 = 0x1b3760;
/// The snow: where its clusters of flakes are (0x34 bytes each), how many flakes there are, and one cluster's.
const SNOW: u32 = 0x90_dfd4;
const SNOW_COUNT: u32 = 0x3a_2580;
const CLUSTER: (u32, u32) = (0x3a_1f80, 96);
const SNOW_STAGE: u32 = 18;

/// The bank of the stage's own sounds: the high byte of its clips' numbers.
const BANK: u32 = 0x40;
#[derive(Clone, Copy, PartialEq)]
enum Sound {
    /// (clip, volume), (clip, ?, volume)
    Play,
    PlayAt,
    Stop,
    /// Whether it is heard now.
    Asked,
}
const SOUNDS: [(u32, Sound); 6] = [
    (0x9_fd00, Sound::Play),
    (0x9_ffa0, Sound::PlayAt),
    (0xd_e3d0, Sound::PlayAt),
    (0xd_e400, Sound::PlayAt),
    (0x9_f500, Sound::Stop),
    (0x9_fad0, Sound::Asked),
];

/// `Drawn::object` of an effect's first object, a spark and a cluster of flakes.
pub const EFFECT: usize = 1000;
pub const SPARK: usize = 2000;
pub const FLAKES: usize = 2001;
/// A white spark.
pub const GLEAM: usize = 2002;
/// The constructors of the executable's own objects: a table of functions.
const CONSTRUCTORS: std::ops::Range<u32> = 0x21_9654..0x21_96f4;
const ATEXIT: u32 = 0x18e9c6;
const NEW: u32 = 0x18e27a;
const DELETE: u32 = 0x18e275;
/// VirtualAlloc, XPhysicalAlloc
const ALLOC: [u32; 2] = [0x162c40, 0x163e5b];
const RAND: u32 = 0x18ee60;
const THREAD_DATA: u32 = 0x1924f0;
const VISIBLE: u32 = 0x155e70;
const LOCK_VERTICES: u32 = 0x1b22e0;
/// The current matrix.
const MATRIX: u32 = 0x90faa0;
/// What a frame's matrices start from, then the camera's view and its inverse.
const CAMERA: [u32; 3] = [0x47_e230, 0x48_0820, 0x48_0920];
/// In FRAME: whether the stage is to leave out its water and scenes.
const SHORT: u32 = 0xdfcfb;
/// Draws an object (ECX) at each of the matrices at EDX: (how many)
const MANY: u32 = 0x156f10;
/// As above: (object, 0x50 bytes with a matrix for each, how many)
const RIPPLES: u32 = 0x112ec1;
/// Draws an object (ECX) wherever a function (EDX) puts the matrix; the graphics library's drawing in there and where it returns to
const EACH: (u32, u32, u32) = (0x157190, 0x1b3940, 0x1573af);
/// Water calls the stage back, by a pointer at EBX, to draw a coarse copy of what its surface mirrors into a picture:
/// where that returns to.
const MIRRORED: u32 = 0xdae45;
/// Draws the object whose address and opacity are at ECX.
const PLAYED: u32 = 0x157400;
/// The opacity of MANY and EACH, 1 unless they are told otherwise.
const ALPHA: u32 = 0x90_fd64;
/// Where it is and what it looks at.
const EYE: [u32; 3] = [0x48_42a4, 0x48_a48c, 0x47_e7c8];
const AIM: [u32; 3] = [0x48_a394, 0x47_9cd8, 0x47_e274];
/// Its turn about y and its tilt, 0x10000 a full circle.
const TURN: u32 = 0x47_e22c;
const TILT: u32 = 0x48_8988;
/// The object drawing functions: (address, bytes of arguments, whether the last one is the opacity)
const DRAWS: [(u32, u32, bool); 6] = [
    (0x157700, 0, false),
    (0x156930, 0, false),
    (0x155fe0, 4, true),
    (0x1562e0, 4, true),
    (0x1562f0, 4, true),
    (0x1579e0, 4, true),
];
/// The graphics library's functions the stages call: (address, bytes of arguments). They do nothing here.
const D3D: [(u32, u32); 94] = [
    (0x1b0e00, 8),
    (0x1b0e60, 28),
    (0x1b0e90, 32),
    (0x1b0ec0, 8),
    (0x1b0fd0, 8),
    (0x1b1000, 4),
    (0x1b1110, 4),
    (0x1b1120, 0),
    (0x1b1130, 0),
    (0x1b1160, 4),
    (0x1b1180, 4),
    (0x1b11a0, 0),
    (0x1b1290, 4),
    (0x1b1350, 8),
    (0x1b15b0, 12),
    (0x1b1850, 4),
    (0x1b1870, 4),
    (0x1b18a0, 4),
    (0x1b1a00, 8),
    (0x1b1be0, 8),
    (0x1b1cc0, 8),
    (0x1b1e20, 8),
    (0x1b1ea0, 8),
    (0x1b2180, 0),
    (0x1b22e0, 20),
    (0x1b2330, 4),
    (0x1b2360, 4),
    (0x1b2390, 0),
    (0x1b23c0, 0),
    (0x1b2440, 4),
    (0x1b2470, 4),
    (0x1b24a0, 4),
    (0x1b24d0, 4),
    (0x1b2520, 4),
    (0x1b2590, 4),
    (0x1b25d0, 4),
    (0x1b2600, 4),
    (0x1b2650, 4),
    (0x1b26b0, 4),
    (0x1b2730, 4),
    (0x1b27b0, 4),
    (0x1b2800, 4),
    (0x1b2840, 4),
    (0x1b2890, 4),
    (0x1b28f0, 4),
    (0x1b2930, 8),
    (0x1b2a10, 12),
    (0x1b2a70, 8),
    (0x1b2ab0, 8),
    (0x1b3040, 4),
    (0x1b30b0, 4),
    (0x1b3130, 4),
    (0x1b31a0, 4),
    (0x1b31d0, 4),
    (0x1b3230, 4),
    (0x1b3290, 4),
    (0x1b32b0, 4),
    (0x1b32d0, 4),
    (0x1b32f0, 4),
    (0x1b3340, 4),
    (0x1b3390, 24),
    (0x1b3760, 16),
    (0x1b38a0, 12),
    (0x1b3940, 12),
    (0x1b40d0, 16),
    (0x1b4210, 4),
    (0x1b4230, 12),
    (0x1b44d0, 4),
    (0x1b45f0, 4),
    (0x1b4612, 4),
    (0x1b46d0, 12),
    (0x1b47c0, 4),
    (0x1b49e0, 4),
    (0x1b4a30, 8),
    (0x1b4ad0, 12),
    (0x1b4ae0, 12),
    (0x1b4b30, 20),
    (0x1b4b60, 36),
    (0x1b4b70, 36),
    (0x1b4c40, 8),
    (0x1b4d80, 8),
    (0x1b4ea0, 8),
    (0x1b4ec0, 24),
    (0x1b5850, 16),
    (0x1b59e0, 4),
    (0x1c35c0, 8),
    (0x1c36ca, 8),
    (0x1c3819, 20),
    (0x1c3901, 12),
    (0x1c66d3, 24),
    (0x1c6716, 36),
    (0x1c6740, 24),
    (0x1c677d, 4),
    (0x1c67f9, 40),
];
const D3D_END: u32 = 0x1c_6aa0;

/// What tells a stage which part of it to draw: the scene being played, and its floor, counted down from the top.
const SCENE: u32 = 0x48_a4e5;
const FLOOR: u32 = 0x47_9cd0;
/// How long the scene has been going on, in frames.
const SCENE_CLOCK: u32 = 0x4a_0d70;

/// The stage of Genra, whose attacks it draws itself; the two fighters' records, 0x68 bytes each, and hands, 0x44 apart.
const GENRA_STAGE: u32 = 23;
const GENRA: u32 = 0x12;
const FIGHTERS: u32 = 0x48_4c48;
const HANDS: u32 = 0x48_02e0;
const HEALTH: u32 = 0x48_a4b0;
/// For each fighter: how long the move has been going on.
const MOVE_CLOCK: u32 = 0x3c_2590;
/// One move of each kind that has an effect: (number, frames). They start once the part of the life that is kept does.
const MOVES: [(u32, u32); 6] = [(0xfc, 80), (0xef, 50), (0xfe, 80), (0xf0, 50), (0x105, 80), (0xee, 80)];
const MOVES_START: u32 = 125;

/// Sets up the height map and the walls of the part `PART` of the stage, and where it puts them.
const SET_FLOOR: u32 = 0xd5700;
const PART: u32 = 0x48e60f;
const FLOOR_MIN: [u32; 2] = [0x8617e0, 0x8617fc];
const FLOOR_STEP: u32 = 0x8617e8;
const FLOOR_BASE: u32 = 0x8617ec;
const FLOOR_SIZE: [u32; 2] = [0x8617f4, 0x861800];
const HEIGHTS: u32 = 0x861810;
const WALL_POINTS: u32 = 0x8617f8;
const WALLS: u32 = 0x861804;
const WALL_COUNT: u32 = 0x86180c;
/// By stage: how many places to start from, and where they are (x, z, angle, distance).
const STARTS: u32 = 0x307058 + 0x32 * 8;

/// How many things stand in the stage; the place of one (number, 13 floats); one is thrown at (number, player); whether
/// one is broken.
const THINGS: u32 = 0xde880;
const THING: u32 = 0xde930;
const SMASH: u32 = 0xdeaa0;
const BROKEN: u32 = 0xdea60;
/// The stages whose walls burst where one falls through (0xF5140, 0x11B250): how many panels, and their places (20 bytes
/// each).
const PANELS: [(u32, u32, u32); 2] = [(2, 9, 0x37_7650), (13, 8, 0x39_3500)];
/// And the one with three great windows (0x11356E goes by which side one falls to).
const WINDOW_STAGE: u32 = 3;
const WINDOWS: [[f32; 2]; 3] = [[-8.5, -15.7], [0., -17.8], [8.5, -15.7]];
/// What a fighter does, in their record: 4, they fall over an edge.
const DOES: u32 = 0x40;
const FALLS: u32 = 4;
/// Whether the fighters came by a fall.
const FELL: u32 = 0x48_e60e;

/// The lights as they are, 0x58 bytes each: type (1 from afar, 2 a lamp), then ambient, diffuse, the way it shines
/// (up, round: 0x10000 a circle), place, how it fades (1 / (a + b d + c d^2)), how far it reaches.
const LIGHTS: u32 = 0x85_c6d8;
/// How each thing is fogged (0: as the stage is, 1: by how dense it is, 3: from where to where), whether the stage is
/// not, the fog's colour (0 to 255), from where to where, how dense.
const FOG: [u32; 5] = [0x91_0070, 0x91_006c, 0x91_0078, 0x91_0084, 0x91_008c];
/// The lower part of the Lost World is a ring of three places: the one drawn as it lies, the one before it and where
/// that is then.
const RING: u32 = 0x87_74d0;
const RING_OLD: u32 = 0x87_75e0;
const RING_PLACES: u32 = 0x38_6f08;
const RING_STAGE: u32 = 14;

/// The light on what is drawn without its own colour: what is there anyhow (bytes, blue first).
const AMBIENT: u32 = 0x91_0090;

/// One light on the scenery.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Lamp {
    pub color: [f32; 3],
    /// Towards it if it is far away, else its place.
    pub at: [f32; 3],
    /// If it is near: 1 / (a + b d + c d^2), and how far it reaches.
    pub fades: Option<([f32; 3], f32)>,
}

/// What lights a thing of the scenery as it is drawn.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Lit {
    pub ambient: [f32; 3],
    pub lamps: Vec<Lamp>,
    /// It is not in the stage's fog.
    pub clear: bool,
}

/// The fog on what is drawn now: its colour, and from where to where it thickens.
pub type Fog = ([f32; 3], [f32; 2]);
fn fog(c: &Cpu) -> Result<Option<Fog>> {
    let how = c.u32(FOG[0])?;
    if how == 0 && c.u32(FOG[1])? != 0 {
        return Ok(None);
    }
    let three = |at: u32| Ok::<_, anyhow::Error>([c.f32(at)?, c.f32(at + 4)?, c.f32(at + 8)?]);
    // (a straight line close to 1 - e^(-density x far) where things are half in it at most)
    let reach = if how == 1 { [0., 1.2 / c.f32(FOG[4])?] } else { [c.f32(FOG[3])?, c.f32(FOG[3] + 4)?] };
    Ok(Some((three(FOG[2])?.map(|x| x / 255.), reach)).filter(|f| f.1[0] < f.1[1] && f.1[1].is_finite()))
}

impl Lit {
    /// The light of all lamps at a place whose surface looks along `n`.
    pub fn at(&self, p: [f32; 3], n: [f32; 3]) -> [f32; 3] {
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let mut sum = [0.; 3];
        for l in &self.lamps {
            let (toward, part) = match l.fades {
                None => (l.at, 1.),
                Some((k, reach)) => {
                    let d: [f32; 3] = std::array::from_fn(|i| l.at[i] - p[i]);
                    let far = dot(d, d).sqrt().max(1e-3);
                    let part = if far > reach { 0. } else { 1. / (k[0] + far * (k[1] + far * k[2])).max(1e-3) };
                    (d.map(|x| x / far), part)
                }
            };
            let part = part * dot(toward, n).max(0.);
            (0..3).for_each(|i| sum[i] += l.color[i] * part);
        }
        sum
    }

    fn read(c: &Cpu) -> Result<Lit> {
        let three = |at: u32| Ok::<_, anyhow::Error>([c.f32(at)?, c.f32(at + 4)?, c.f32(at + 8)?]);
        let mut lamps = vec![];
        for l in (0..8).map(|i| LIGHTS + 0x58 * i) {
            let (at, fades) = match c.u32(l)? & 0xff {
                1 => (toward(c, l)?, None),
                2 => (three(l + 0x2c)?, Some((three(l + 0x38)?, c.f32(l + 0x44)?))),
                _ => continue,
            };
            let color = three(l + 0x18)?;
            if color.iter().chain(&at).all(|x| x.is_finite()) && color.iter().any(|x| *x > 0.) {
                lamps.push(Lamp { color, at, fades });
            }
        }
        let [b, g, r, _] = c.u32(AMBIENT)?.to_le_bytes();
        Ok(Lit { ambient: [r, g, b].map(|x| f32::from(x) / 255.), lamps, clear: fog(c)?.is_none() })
    }
}

/// Towards a light that is far away.
fn toward(c: &Cpu, l: u32) -> Result<[f32; 3]> {
    let turn = |v: u32| (v as i16 as f32 / 65536. * std::f32::consts::TAU).sin_cos();
    let ((up, flat), (x, z)) = (turn(c.u32(l + 0x24)?), turn(c.u32(l + 0x28)?));
    Ok([x * flat, up, z * flat])
}

/// What lights a stage's fighters, near where they start.
pub struct Light {
    pub ambient: [f32; 3],
    /// Towards each light, and its colour there; the strongest first.
    pub lights: Vec<([f32; 3], [f32; 3])>,
    /// Colour (0 to 1), from where to where.
    pub fog: Option<Fog>,
}

/// What to run: a stage by its number (its place in `convert::STAGES` if it is there), and which part of it.
#[derive(Clone, Copy, Default)]
pub struct Play {
    pub number: u32,
    pub scene: u32,
    pub floor: u32,
    /// The fighters fell into it from the stage above.
    pub fell: bool,
}

/// What one stands on in a part of a stage, and the walls round it: the stage's `s???_dat.bin`, as the game's code sets
/// it up.
pub struct Floor {
    /// The corner of the height map with the least x and z, and its step.
    pub min: [f32; 2],
    pub step: f32,
    /// How many heights along z; all of them, z by z for each x: the low 12 bits, in 1/1024 m over `base`.
    pub depth: usize,
    pub heights: Vec<u16>,
    pub base: f32,
    /// From x, z to x, z, and the kind (254: nothing for a fighter to run into).
    pub walls: Vec<([f32; 4], u8)>,
    /// Where a fight starts, and which way player 1 looks (0 = x, a quarter = -z).
    pub start: [f32; 2],
    pub high: f32,
    pub turn: f32,
}

/// What a thing of a stage is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    /// It stands there by itself, solid.
    Post,
    /// A part of a wall that bursts as somebody falls through it.
    Panel,
    /// Not there before: what comes down with those who fall into the stage.
    Debris,
    /// A letter of a neon sign that bursts as somebody falls past it (its height is that of its middle).
    Letter,
    /// The tower's window, out of which they fall there.
    Pane,
}

/// A pillar, a tree, a rock: where it stands (x, z), how thick and how high it is.
#[derive(Clone, Copy, Debug)]
pub struct Thing {
    pub kind: Kind,
    pub at: [f32; 2],
    pub radius: f32,
    pub high: f32,
}

/// How an object follows the camera.
#[derive(Clone, Copy, Default)]
pub struct Facing {
    /// its tilt too, not only its turn
    pub tilt: bool,
    /// it hangs this far in front of the camera
    pub ahead: Option<f32>,
}

#[derive(Clone)]
pub struct Drawn {
    pub object: usize,
    /// row vectors: the axes, then the origin
    pub matrix: [f32; 16],
    pub alpha: f32,
    /// the pictures of its materials' first layers now, as numbers in its file
    pub pictures: Vec<Option<usize>>,
    pub lit: Rc<Lit>,
}

/// One thing over the frames: where it is drawn and how opaque, if it is.
pub struct Track {
    pub object: usize,
    pub keys: Vec<Option<Drawn>>,
}

pub fn moved(o: [f32; 3]) -> [f32; 16] {
    [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, o[0], o[1], o[2], 1.0]
}

/// Whether walls that stop a fighter are all round a place.
fn encloses(walls: &[([f32; 4], u8)], [x, z]: [f32; 2]) -> bool {
    const FAR: f32 = 1000.0;
    (0..16).all(|i| {
        let (dz, dx) = ((i as f32 + 0.03) * std::f32::consts::TAU / 16.0).sin_cos();
        walls.iter().filter(|w| w.1 >= 8 && w.1 != 254).any(|&([a, b, c, d], _)| {
            // where the way out meets the wall: a part of each
            let (u, v, w) = ([dx * FAR, dz * FAR], [c - a, d - b], [a - x, b - z]);
            let n = u[0] * v[1] - u[1] * v[0];
            let [s, t] = [v, u].map(|o| (w[0] * o[1] - w[1] * o[0]) / n);
            (0.0..=1.0).contains(&s) && (-0.001..=1.001).contains(&t)
        })
    })
}

/// Frames until a new thing may go on where an old one of the same object ended.
const APART: usize = 4;

/// The draws of each frame as things that go on from frame to frame: one stays the nearest draw of its object. They are
/// in the order they are drawn in: a neon sign that lights up later is still under the wet road that mirrors it.
pub fn follow(frames: Vec<Vec<Drawn>>) -> Vec<Track> {
    let count = frames.len();
    let mut tracks: Vec<Track> = Vec::new();
    let mut order: Vec<usize> = Vec::new();
    let mut of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (f, draws) in frames.into_iter().enumerate() {
        let mut nth: BTreeMap<usize, usize> = BTreeMap::new();
        let mut next = 0;
        for d in draws {
            let mine = of.entry(d.object).or_default();
            let n = nth.entry(d.object).or_default();
            let far = |t: &Track| match t.keys.last() {
                Some(Some(k)) if t.keys.len() == f => {
                    (12..15).map(|i| (k.matrix[i] - d.matrix[i]).powi(2)).sum::<f32>()
                }
                _ => f32::MAX,
            };
            // (most keep their turn: the search is for objects that come and go)
            let same = mine.get(*n).copied().filter(|&t| far(&tracks[t]) < 1e-2);
            let near = || {
                mine.iter()
                    .copied()
                    .map(|t| (far(&tracks[t]), t))
                    .filter(|x| x.0 < 1.0)
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|x| x.1)
            };
            let ended = || mine.iter().copied().find(|&t| tracks[t].keys.len() + APART <= f);
            let t = same.or_else(near).or_else(ended).unwrap_or_else(|| {
                tracks.push(Track { object: d.object, keys: Vec::new() });
                order.insert(next, tracks.len() - 1);
                tracks.len() - 1
            });
            next = order.iter().position(|&o| o == t).map_or(next, |at| at + 1);
            if !mine.contains(&t) {
                mine.push(t);
            }
            *n += 1;
            tracks[t].keys.resize_with(f, || None);
            tracks[t].keys.push(Some(d));
        }
    }
    tracks.iter_mut().for_each(|t| t.keys.resize_with(count, || None));
    let mut tracks: Vec<_> = tracks.into_iter().map(Some).collect();
    order.into_iter().filter_map(|t| tracks[t].take()).collect()
}

#[derive(Clone)]
pub struct Stage {
    cpu: Cpu,
    objects: BTreeMap<u32, usize>,
    seed: u32,
    heap: u32,
    /// textures by address
    pictures: HashMap<u32, usize>,
    play: Play,
    /// what EACH draws
    each: u32,
    tick: u32,
    heard: Vec<Heard>,
    /// How many frames each of its clips lasts, those without an end `u32::MAX`; when one is over.
    clips: Vec<u32>,
    over: BTreeMap<u32, u32>,
    /// What lit the last thing drawn.
    lit: Rc<Lit>,
    /// The fog on the first thing that is in one.
    fog: Option<Fog>,
}

/// A stage plays a clip of its own bank, or stops it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Heard {
    pub tick: u32,
    pub clip: u32,
    /// Of the sounds' own volume; 0: stop.
    pub volume: f32,
}

impl Stage {
    pub fn load(exe: &Xbe, play: Play, xpr: &[u8], dat: &[u8], effects: &[u8]) -> Result<Stage> {
        let mut cpu = Cpu::new(MEMORY);
        for (va, bytes) in exe.image() {
            cpu.mem
                .get_mut(va as usize..va as usize + bytes.len())
                .context("the executable is too large")?
                .copy_from_slice(bytes);
        }
        for (at, d) in [(DAT, dat), (FILE, xpr), (EFFECTS, effects)] {
            cpu.mem
                .get_mut(at as usize..at as usize + d.len())
                .context("a stage file is too large")?
                .copy_from_slice(d);
        }
        let mut s = Stage {
            cpu,
            objects: BTreeMap::new(),
            pictures: HashMap::new(),
            play,
            each: 0,
            seed: 1,
            heap: HEAP,
            tick: 0,
            heard: vec![],
            clips: vec![],
            over: BTreeMap::new(),
            lit: Rc::default(),
            fog: None,
        };
        for at in CONSTRUCTORS.step_by(4) {
            let f = s.cpu.u32(at)?;
            if f < 0x1b_0de0 {
                s.call(f, &[], &mut Vec::new()).with_context(|| format!("constructor {f:x}"))?;
            }
        }
        let cpu = &mut s.cpu;
        // slot 0: this stage; its data and work space
        cpu.store(0x484d74, 1, 0x32 + play.number)?;
        cpu.store(0x488a38, 4, FILE)?;
        cpu.store(0x488a3c, 4, DAT)?;
        cpu.store(0x488a40, 4, WORK)?;
        cpu.store(0x90fae4, 4, STACK)?;
        if play.fell {
            // (through the first panel, where there are any)
            cpu.store(FELL, 1, 1)?;
            cpu.store(PART, 1, play.floor.max(1))?;
        }
        cpu.fs = THREAD;
        cpu.store(SHORT, 1, 0)?;
        cpu.store(ALPHA, 4, 1f32.to_bits())?;
        // the camera's matrices: none here
        for m in CAMERA {
            for i in 0..4 {
                cpu.store(m + 20 * i, 4, 1f32.to_bits())?;
            }
        }
        s.call(LOAD, &[FILE, 0, 1], &mut Vec::new())?;
        s.call(LOADED, &[0x32 + play.number, 0], &mut Vec::new())?;
        s.call(LOAD, &[EFFECTS, 0, 2], &mut Vec::new())?;
        for i in 0..0x280 {
            let p = s.cpu.u32(0x480d68 + 4 * i)?;
            if p == 0 {
                break;
            }
            s.objects.insert(p, EFFECT + i as usize);
        }
        for i in 0..0x280 {
            let p = s.cpu.u32(0x47eb90 + 4 * i)?;
            if p == 0 {
                break;
            }
            s.objects.insert(p, i as usize);
        }
        for at in PICTURES {
            for i in 0..400 {
                s.pictures.entry(s.cpu.u32(at + 16 * i)?).or_insert(i as usize);
            }
        }
        s.pictures.remove(&0);
        if play.number == RING_STAGE && play.floor > 0 {
            for (i, v) in [play.floor, 0, 0].into_iter().enumerate() {
                s.cpu.store(RING + i as u32, 1, v)?;
            }
            for i in (0..12).step_by(4) {
                let v = s.cpu.u32(RING_PLACES + 16 * play.floor + i)?;
                s.cpu.store(RING_OLD + i, 4, v)?;
            }
        }
        Ok(s)
    }

    /// The places of a cluster's snow flakes.
    pub fn flakes(&self) -> Result<Vec<[f32; 3]>> {
        (0..CLUSTER.1)
            .map(|i| {
                Ok([
                    self.cpu.f32(CLUSTER.0 + 16 * i)?,
                    self.cpu.f32(CLUSTER.0 + 16 * i + 4)?,
                    self.cpu.f32(CLUSTER.0 + 16 * i + 8)?,
                ])
            })
            .collect()
    }

    /// The texture coordinates of an object's vertices as they are now: of its lit (0) or pre-lit (1) ones.
    pub fn uvs(&self, object: usize, part: usize, count: usize) -> Result<Vec<[f32; 2]>> {
        let p = *self.objects.iter().find(|o| *o.1 == object).context("not an object of the stage")?.0;
        let (at, stride, uv) = [(0x14, 0x20, 0x18), (0x34, 0x18, 0x10)][part];
        let data = self.cpu.u32(self.cpu.u32(p + at)? + 4)? & 0x7ff_ffff;
        (0..count as u32)
            .map(|i| Ok([self.cpu.f32(data + i * stride + uv)?, self.cpu.f32(data + i * stride + uv + 4)?]))
            .collect()
    }

    /// Turns the camera, an eighth of a circle.
    fn turn(&mut self, tilt: bool) -> Result<()> {
        self.cpu.store(if tilt { TILT } else { TURN }, 4, 0x2000)?;
        let r = std::f32::consts::FRAC_1_SQRT_2;
        let [a, b] = if tilt { [1, 2] } else { [2, 0] };
        for (m, r2) in [(CAMERA[1], r), (CAMERA[2], -r)] {
            for (row, col, v) in [(a, a, r), (b, b, r), (a, b, r2), (b, a, -r2)] {
                self.cpu.store(m + 16 * row + 4 * col, 4, v.to_bits())?;
            }
        }
        Ok(())
    }

    /// The objects that follow the camera. `stages`: the same one four times.
    pub fn facing(stages: [Stage; 4], count: usize) -> Result<BTreeMap<usize, Facing>> {
        const HIGH: f32 = 5000.0;
        let [mut still, mut turned, mut tilted, mut raised] = stages;
        for (at, v) in [(EYE[1], HIGH), (AIM[1], HIGH), (AIM[2], -1.0)] {
            raised.cpu.store(at, 4, v.to_bits())?;
        }
        turned.turn(false)?;
        tilted.turn(true)?;
        let mut out = BTreeMap::new();
        for _ in 0..count {
            let was = still.frame()?;
            for (now, tilt) in [(turned.frame()?, false), (tilted.frame()?, true)] {
                for (a, b) in was.iter().zip(&now) {
                    let size = a.matrix[..12].iter().map(|x| x.abs()).fold(0.0, f32::max);
                    if a.object == b.object && (0..12).any(|i| (a.matrix[i] - b.matrix[i]).abs() > size * 0.05) {
                        out.entry(a.object).or_insert(Facing::default()).tilt |= tilt;
                    }
                }
            }
            for (a, b) in was.iter().zip(&raised.frame()?) {
                if a.object < SPARK && a.object == b.object && (b.matrix[13] - a.matrix[13] - HIGH).abs() < 1.0 {
                    out.entry(a.object).or_insert(Facing::default()).ahead = Some(-b.matrix[14]);
                }
            }
        }
        Ok(out)
    }

    /// What stands in the stage by itself: solid, and some of it breaks when somebody is thrown at it.
    pub fn things(&mut self) -> Result<Vec<Thing>> {
        self.call(THINGS, &[], &mut Vec::new())?;
        let count = self.cpu.r[EAX];
        ensure!(count < 256, "{count} things in a stage");
        let at = STACK - 0x800;
        (0..count)
            .map(|i| {
                self.call(THING, &[i, at], &mut Vec::new())?;
                let v = |k: u32| self.cpu.f32(at + 4 * k);
                Ok(Thing { kind: Kind::Post, at: [v(0)?, v(2)?], radius: v(4)?, high: v(5)? })
            })
            .collect()
    }

    /// The panels of its walls.
    pub fn panels(&self) -> Result<Vec<Thing>> {
        let thing = |at, radius| Thing { kind: Kind::Panel, at, radius, high: 3. };
        // (its lower parts are other rooms)
        if self.play.floor > 0 {
            return Ok(vec![]);
        }
        if self.play.number == WINDOW_STAGE {
            return Ok(WINDOWS.map(|at| thing(at, 3.)).to_vec());
        }
        let Some(&(_, count, table)) = PANELS.iter().find(|p| p.0 == self.play.number) else {
            return Ok(vec![]);
        };
        let v = |i: u32, k: u32| self.cpu.f32(table + 20 * i + 4 * k);
        (0..count).map(|i| Ok(thing([v(i, 0)?, v(i, 2)?], 0.5))).collect()
    }

    /// Player 1 falls over the edge at `at`.
    pub fn fall(&mut self, at: [f32; 2]) -> Result<()> {
        for (k, v) in [(4, at[0]), (8, 1.), (0xc, at[1])] {
            self.cpu.store(FIGHTERS + k, 4, v.to_bits())?;
        }
        self.cpu.store(FIGHTERS + DOES, 1, FALLS)
    }

    /// Player 1 is thrown at its thing number `i`, from the side of `from`.
    pub fn smash(&mut self, i: usize, at: [f32; 2], from: [f32; 2]) -> Result<()> {
        let way = [from[0] - at[0], from[1] - at[1]];
        let far = way[0].hypot(way[1]).max(0.01);
        for (k, v) in [(4, at[0] + way[0] / far * 0.5), (0xc, at[1] + way[1] / far * 0.5)] {
            self.cpu.store(FIGHTERS + k, 4, v.to_bits())?;
        }
        self.call(SMASH, &[i as u32, 0], &mut Vec::new())
    }

    /// Whether its thing number `i` is broken now.
    pub fn broken(&mut self, i: usize) -> Result<bool> {
        self.call(BROKEN, &[i as u32], &mut Vec::new())?;
        Ok(self.cpu.r[EAX] & 0xff != 0)
    }

    /// What it draws in each of the next `count` frames.
    pub fn frames(&mut self, count: usize) -> Result<Vec<Vec<Drawn>>> {
        (0..count).map(|_| self.frame()).collect()
    }

    /// What was heard since it was asked last.
    pub fn listen(&mut self) -> Vec<Heard> {
        std::mem::take(&mut self.heard)
    }

    /// Runs `count` frames (60 a second) after the first `skip`.
    pub fn play(&mut self, skip: usize, count: usize) -> Result<Vec<Track>> {
        for _ in 0..skip {
            self.frame()?;
        }
        Ok(follow((0..count).map(|_| self.frame()).collect::<Result<_>>()?))
    }

    /// Genra and an opponent face each other in the middle; Genra goes through the moves.
    fn fight(&mut self, clock: u32) -> Result<()> {
        let c = &mut self.cpu;
        for (i, who, x) in [(0, GENRA, -3f32), (1, 1, 3.0)] {
            let f = FIGHTERS + 0x68 * i;
            c.store(f + 1, 1, who)?;
            c.store(f + 4, 4, x.to_bits())?;
            c.store(f + 0x20, 2, 100)?;
            c.store(HEALTH + 2 * i, 2, 100)?;
            for (k, v) in [x * 0.8, 1.3, 0.0].into_iter().enumerate() {
                c.store(HANDS + 0x110 * i + 4 * k as u32, 4, v.to_bits())?;
            }
        }
        let mut t = clock.wrapping_sub(MOVES_START);
        let mut now = 0;
        for (number, frames) in MOVES {
            if t < frames {
                now = number;
                break;
            }
            t = t.wrapping_sub(frames);
        }
        c.store(FIGHTERS + 0x2e, 2, now)?;
        c.store(MOVE_CLOCK, 2, if now == 0 { 0 } else { t })
    }

    /// What is heard in `count` frames from the start.
    pub fn sounds(&mut self, clips: Vec<u32>, count: usize) -> Result<Vec<Heard>> {
        self.clips = clips;
        // (what it draws meanwhile takes hundreds of megabytes: not kept)
        for _ in 0..count {
            self.frame()?;
        }
        Ok(std::mem::take(&mut self.heard))
    }

    pub fn frame(&mut self) -> Result<Vec<Drawn>> {
        let clock = self.cpu.u32(0x47ad30)?;
        self.tick = clock;
        self.cpu.store(0x47ad30, 4, clock + 1)?;
        self.cpu.store(PHASE, 1, u32::from(clock > 1))?;
        self.cpu.store(SCENE, 1, self.play.scene)?;
        self.cpu.store(FLOOR, 1, self.play.floor)?;
        self.cpu.store(SCENE_CLOCK, 4, clock)?;
        if self.play.number == GENRA_STAGE {
            self.fight(clock)?;
        }
        let mut out = Vec::new();
        for at in LATER {
            self.cpu.store(at, 4, NOTHING)?;
        }
        self.call(FRAME, &[], &mut out)?;
        for at in LATER {
            let f = self.cpu.u32(at)?;
            self.call(f, &[], &mut out).with_context(|| format!("drawing left for later, {f:x}"))?;
        }
        self.cpu.r[ESI] = RECORD;
        self.call(END, &[], &mut Vec::new())?;
        if self.play.number == SNOW_STAGE {
            let first = self.cpu.u32(SNOW)?;
            for i in 0..self.cpu.u32(SNOW_COUNT)? / CLUSTER.1 {
                let at = first + 0x34 * i;
                let o = [self.cpu.f32(at)?, self.cpu.f32(at + 4)? + 1.0, self.cpu.f32(at + 8)?];
                out.push(Drawn { object: FLAKES, matrix: moved(o), alpha: 1.0, pictures: vec![], lit: Rc::default() });
            }
        }
        Ok(out)
    }

    /// The lights after some frames, as they are at `at`.
    pub fn light(&mut self, skip: usize, at: [f32; 3]) -> Result<Light> {
        self.play(skip, 0)?;
        let c = &self.cpu;
        let three = |at: u32| Ok::<_, anyhow::Error>([c.f32(at)?, c.f32(at + 4)?, c.f32(at + 8)?]);
        let mut lights = Vec::new();
        for l in (0..8).map(|i| LIGHTS + 0x58 * i) {
            let kind = c.u32(l)? & 0xff;
            let mut color = three(l + 0x18)?;
            let toward = match kind {
                1 => toward(c, l)?,
                2 => {
                    let (p, k) = (three(l + 0x2c)?, three(l + 0x38)?);
                    let d: [f32; 3] = std::array::from_fn(|i| p[i] - at[i]);
                    let far = d.iter().map(|x| x * x).sum::<f32>().sqrt().max(0.1);
                    let part =
                        if far > c.f32(l + 0x44)? { 0. } else { 1. / (k[0] + far * (k[1] + far * k[2])).max(0.5) };
                    color = color.map(|x| x * part);
                    d.map(|x| x / far)
                }
                _ => continue,
            };
            if toward.iter().chain(&color).all(|x| x.is_finite()) && color.iter().any(|x| *x > 0.02) {
                lights.push((toward, color));
            }
        }
        lights.sort_by(|a, b| b.1.iter().sum::<f32>().total_cmp(&a.1.iter().sum()));
        lights.truncate(3);
        Ok(Light { ambient: three(LIGHTS + 8)?, lights, fog: fog(c)?.or(self.fog) })
    }

    pub fn floor(&mut self) -> Result<Floor> {
        self.cpu.store(PART, 1, self.play.floor)?;
        self.call(SET_FLOOR, &[], &mut Vec::new())?;
        let c = &self.cpu;
        let [rows, depth] = [c.u32(FLOOR_SIZE[0])?, c.u32(FLOOR_SIZE[1])?];
        let min = [c.f32(FLOOR_MIN[0])?, c.f32(FLOOR_MIN[1])?];
        let step = c.f32(FLOOR_STEP)?;
        ensure!((1..2000).contains(&rows) && (1..2000).contains(&depth) && step > 0., "a stage without a floor");
        let short = |at: u32| Ok(c.u32(at & !3)?.unbounded_shr(8 * (at & 3)) as u16);
        let at = c.u32(HEIGHTS)?;
        let heights = (0..rows * depth).map(|i| short(at + 2 * i)).collect::<Result<Vec<_>>>()?;
        let (points, at) = (c.u32(WALL_POINTS)?, c.u32(WALLS)?);
        let point = |n: u32| Ok::<_, anyhow::Error>([c.f32(points + 8 * n)?, c.f32(points + 8 * n + 4)?]);
        let mut walls = vec![];
        for at in (0..c.u32(WALL_COUNT)?).map(|i| at + 8 * i) {
            let ends = c.u32(at)?;
            let ([a, b], [x, z]) = (point(ends & 0xffff)?, point(ends >> 16)?);
            walls.push(([a, b, x, z], (c.u32(at + 4)? >> 16) as u8));
        }
        let first = c.u32(STARTS + 8 * self.play.number + 4)?;
        let mut start = [c.f32(first)?, c.f32(first + 4)?];
        let turn = (c.u32(first + 8)? & 0xffff) as f32 / 65536.;
        // (who only falls into a stage has no place to start from there, or that of the floor above: the laboratory's is
        // outside its walls)
        let far = [min[0] + (rows - 1) as f32 * step, min[1] + (depth - 1) as f32 * step];
        if (0..2).any(|k| start[k] < min[k] || start[k] > far[k]) || !encloses(&walls, start) {
            start = [0, 1].map(|k| {
                let all = walls.iter().flat_map(|w| [w.0[k], w.0[k + 2]]);
                let ends = all.fold([f32::MAX, f32::MIN], |e, v| [e[0].min(v), e[1].max(v)]);
                (ends[0] + ends[1]) / 2.
            });
        }
        // (the game stands everything 1 m up)
        let base = c.f32(FLOOR_BASE)? + 1.;
        let [i, k] = [0, 1].map(|k| ((start[k] - min[k]) / step) as usize);
        let high = base + heights.get(i * depth as usize + k).map_or(0., |h| f32::from(h & 0xfff) / 1024.);
        Ok(Floor { min, step, depth: depth as usize, heights, base, walls, start, high, turn })
    }

    fn call(&mut self, f: u32, args: &[u32], out: &mut Vec<Drawn>) -> Result<()> {
        let Stage { cpu, objects, pictures, seed, heap, each, tick, heard, clips, over, lit, fog: seen_fog, .. } = self;
        cpu.fuel = 200_000_000;
        cpu.call(f, args, &mut |c: &mut Cpu| {
            let at = c.eip;
            let mut draw = |c: &Cpu, address: u32, at: u32, alpha: f32| -> Result<()> {
                let mut matrix = [0.0; 16];
                for (i, m) in matrix.iter_mut().enumerate() {
                    *m = c.f32(at + 4 * i as u32)?;
                }
                // (unused things are drawn too: with no size or nowhere)
                let seen = matrix[..12].iter().any(|v| v.abs() > 1e-6) && matrix.iter().all(|v| v.abs() < 1e6);
                // (others: slots the stage's file leaves empty)
                if let Some(&object) = objects.get(&address).filter(|_| seen) {
                    let mut now = Vec::new();
                    // (each material: words to the next, the layers' count and the layers)
                    let mut m = address + 0x60;
                    while c.u32(m)? != 0 {
                        let layers = c.u32(m + 0x68)?;
                        now.push(if layers > 0 { pictures.get(&c.u32(m + 0x6c)?).copied() } else { None });
                        m += 4 * c.u32(m + 4)?;
                    }
                    if seen_fog.is_none() {
                        *seen_fog = fog(c)?;
                    }
                    let now_lit = Lit::read(c)?;
                    if **lit != now_lit {
                        *lit = Rc::new(now_lit);
                    }
                    out.push(Drawn { object, matrix, alpha, pictures: now, lit: lit.clone() });
                }
                Ok(())
            };
            if let Some(&(_, n, faded)) = DRAWS.iter().find(|d| d.0 == at) {
                draw(c, c.r[ECX], MATRIX, if faded { f32::from_bits(c.arg(0)?) } else { 1.0 })?;
                return Ok(Some(n));
            }
            match at {
                MANY => {
                    for i in 0..c.arg(0)? {
                        draw(c, c.r[ECX], c.r[EDX] + 0x40 * i, c.f32(ALPHA)?)?;
                    }
                    return Ok(Some(4));
                }
                RIPPLES => {
                    for i in 0..c.arg(2)? {
                        draw(c, c.arg(0)?, c.arg(1)? + 0x50 * i, 1.0)?;
                    }
                    return Ok(Some(0));
                }
                PLAYED => {
                    draw(c, c.u32(c.r[ECX])?, MATRIX, c.f32(c.r[ECX] + 4)?)?;
                    return Ok(Some(0));
                }
                _ if at == EACH.0 => *each = c.r[ECX],
                _ if at == EACH.1 && c.u32(c.r[ESP])? == EACH.2 => draw(c, *each, MATRIX, c.f32(ALPHA)?)?,
                _ => {}
            }
            if let Some(&(_, how)) = SOUNDS.iter().find(|s| s.0 == at) {
                let id = c.arg(0)? & 0xffff;
                let clip = id & 0xff;
                if id >> 8 != BANK {
                    return Ok(if how == Sound::Asked { None } else { Some(0) });
                }
                let on = over.get(&clip).is_some_and(|t| tick <= &mut t.clone());
                let volume = match how {
                    Sound::Asked => {
                        c.r[EAX] = u32::from(on);
                        return Ok(Some(0));
                    }
                    Sound::Stop => 0.,
                    // (of a hundred, less than all of it)
                    Sound::Play => 1. + c.arg(1)? as i32 as f32 / 100.,
                    Sound::PlayAt => 1. + c.arg(2)? as i32 as f32 / 100.,
                };
                let lasts = clips.get(clip as usize).copied().unwrap_or(0);
                over.insert(clip, if volume > 0. { tick.saturating_add(lasts) } else { 0 });
                heard.push(Heard { tick: *tick, clip, volume });
                return Ok(Some(0));
            }
            match at {
                RAND => {
                    *seed = seed.wrapping_mul(0x343fd).wrapping_add(0x269ec3);
                    c.r[EAX] = *seed >> 16 & 0x7fff;
                    return Ok(Some(0));
                }
                ATEXIT | DELETE => return Ok(Some(0)),
                // (drawn into pictures, not the stage: the beaches' shadows, the octagon's mirror)
                0xe4210 | 0xe8360 | 0x11a9c0 => return Ok(Some(0)),
                // (another such picture: it is no part of the stage either)
                _ if c.u32(c.r[ESP])? == MIRRORED && c.u32(c.r[EBX])? == at => return Ok(Some(0)),
                // (a volume texture of noise for the octagon)
                0x1269c0 => {
                    c.r[EAX] = 0;
                    return Ok(Some(0));
                }
                NEW => {
                    c.r[EAX] = *heap;
                    *heap += c.arg(0)?.next_multiple_of(16);
                    return Ok(Some(0));
                }
                THREAD_DATA => {
                    c.r[EAX] = THREAD + 0x100;
                    return Ok(Some(0));
                }
                VISIBLE => {
                    c.r[EAX] = 1;
                    return Ok(Some(0));
                }
                LOCK_VERTICES => {
                    let v = c.u32(c.arg(0)? + 4)? + c.arg(1)?;
                    c.store(c.arg(3)?, 4, v)?;
                    return Ok(Some(20));
                }
                // Resource_Register, its type, a vertex buffer's header
                0x1b4a30 | 0x1b47c0 | 0x1c6740 => return Ok(None),
                _ => {}
            }
            if let Some(i) = ALLOC.iter().position(|&a| a == at) {
                c.r[EAX] = *heap;
                *heap += c.arg(1 - i as u32)?.next_multiple_of(4096);
                return Ok(Some(16));
            }
            if at == POINTS && c.arg(0)? == 1 && c.arg(3)? == 16 {
                for p in (0..c.arg(1)?).map(|i| Ok(c.arg(2)? + 16 * i)).collect::<Result<Vec<_>>>()? {
                    let alpha = (c.u32(p + 12)? >> 24) as f32 / 255.0;
                    out.push(Drawn {
                        object: SPARK,
                        matrix: moved([c.f32(p)?, c.f32(p + 4)?, c.f32(p + 8)?]),
                        alpha,
                        pictures: vec![],
                        lit: Rc::default(),
                    });
                }
            }
            if (0x1b0de0..D3D_END).contains(&at) {
                let f = D3D
                    .iter()
                    .find(|f| f.0 == at)
                    .with_context(|| format!("0x{at:x}: an unknown graphics function"))?;
                c.r[EAX] = 0;
                return Ok(Some(f.1));
            }
            Ok(None)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fog_of_a_thing_or_of_the_stage() -> Result<()> {
        let mut c = Cpu::new(MEMORY);
        let mut set = |how: u32, off: u32| -> Result<Option<Fog>> {
            let range = [255f32, 0., 51., 7., 65., 0.01].map(f32::to_bits);
            let to = [FOG[2], FOG[2] + 4, FOG[2] + 8, FOG[3], FOG[3] + 4, FOG[4]];
            to.into_iter().zip(range).chain([(FOG[0], how), (FOG[1], off)]).try_for_each(|(a, v)| c.store(a, 4, v))?;
            fog(&c)
        };
        assert_eq!(set(0, 1)?, None);
        assert_eq!(set(0, 0)?, Some(([1., 0., 0.2], [7., 65.])));
        assert_eq!(set(3, 1)?, Some(([1., 0., 0.2], [7., 65.])));
        assert!(set(1, 1)?.is_some_and(|f| f.1[0] == 0. && (f.1[1] - 120.).abs() < 0.1));
        Ok(())
    }

    #[test]
    fn walls_all_round() {
        let ring =
            [([-1., -1., 1., -1.], 10), ([1., -1., 1., 1.], 12), ([1., 1., -1., 1.], 10), ([-1., 1., -1., -1.], 20)];
        assert!(encloses(&ring, [0.2, 0.3]));
        assert!(!encloses(&ring, [0., 5.]));
        assert!(!encloses(&ring.map(|w| (w.0, 254)), [0., 0.]), "nobody is stopped by these");
    }

    #[test]
    fn lamps_light_what_looks_at_them() {
        let far = Lamp { color: [1., 0.5, 0.], at: [0., 1., 0.], fades: None };
        let near = Lamp { color: [0., 0., 1.], at: [0., 2., 0.], fades: Some(([0., 1., 0.], 3.)) };
        let lit = Lit { ambient: [0.; 3], lamps: vec![far, near], clear: false };
        assert_eq!(lit.at([0.; 3], [0., 1., 0.]), [1., 0.5, 0.5]);
        assert_eq!(lit.at([0., -2., 0.], [0., 1., 0.]), [1., 0.5, 0.], "out of the near one's reach");
        assert_eq!(lit.at([0.; 3], [0., -1., 0.]), [0.; 3]);
    }

    #[test]
    fn things_go_on() {
        let at = |object, x: f32| Drawn {
            object,
            matrix: moved([x, 0.0, 0.0]),
            alpha: 1.0,
            pictures: vec![],
            lit: Rc::default(),
        };
        // two birds, the first of them leaves, and a rock
        let t = follow(vec![
            vec![at(1, 0.0), at(1, 9.0), at(2, 5.0)],
            vec![at(1, 0.1), at(1, 9.1), at(2, 5.0)],
            vec![at(1, 9.2), at(2, 5.0)],
        ]);
        let xs = |t: &Track| t.keys.iter().map(|k| k.as_ref().map(|k| k.matrix[12])).collect::<Vec<_>>();
        assert_eq!(t.len(), 3);
        assert_eq!(xs(&t[0]), [Some(0.0), Some(0.1), None]);
        assert_eq!(xs(&t[1]), [Some(9.0), Some(9.1), Some(9.2)]);
        // a sign lights up later, drawn before the road that lies over it
        let t = follow(vec![vec![at(1, 0.0), at(3, 0.0)], vec![at(1, 0.0), at(2, 0.0), at(3, 0.0)]]);
        assert_eq!(t.iter().map(|t| t.object).collect::<Vec<_>>(), [1, 2, 3]);
    }
}
