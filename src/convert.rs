//! The game on the disc: its files, and its models and stages as GLB.

use crate::character::{self as chr, Frame, NBONES};
use crate::disc::{Disc, Entry, Xbe};
use crate::gltf::{Gltf, Prim};
use crate::motion::{self, Motion};
use crate::stage::{EFFECT, FLAKES, Facing, Floor, Heard, Light, Play, SPARK, Stage, Track};
use crate::xpr::{self, Material, Object, Texture, Xpr};
use anyhow::{Context, Result};
use ok_converter_common::io::DiscFile;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// (file prefix, skeleton, the names of its motion files, its code in the sounds and movies: Ein has Hayate's voice). The
/// skeletons are the ones that close each costume's seams.
pub const FIGHTERS: [(&str, usize, &str, &str); 20] = [
    ("zac", 0, "zack", "kl"),
    ("tin", 1, "tina", "tn"),
    ("jan", 2, "janlee", "lu"),
    ("kte", 3, "karate", "ni"),
    ("ryu", 4, "ryu", "km"),
    ("kas", 5, "kasumi", "ks"),
    ("gen", 6, "genfu", "fa"),
    ("hik", 7, "hika", "hi"),
    ("bay", 8, "bayman", "gy"),
    ("bas", 9, "bass", "ba"),
    ("nin", 11, "ninja", "ni"),
    ("lei", 12, "leifan", "le"),
    ("aya", 13, "ayane", "ay"),
    ("kor", 14, "koryu", "ko"),
    ("bni", 18, "bosnin", "bn"),
    ("sui", 19, "suiken", "su"),
    ("gok", 20, "gokei", "go"),
    ("chi", 23, "child", ""),
    ("sam", 24, "sambo", "sa"),
    ("tng", 17, "tengu", ""),
];

/// The stage folders' names, in the order of the executable's own list (0x1F8E88 in the file). It has none for hn3, jc4; see `plays`.
pub const STAGES: [(&str, &str); 25] = [
    ("tst", "Test"),
    ("wal", "Wall Test"),
    ("cas", "Lorelei"),
    ("hon", "DOATEC HK (Upper)"),
    ("hil", "Lost World (Upper)"),
    ("cav", "Ice Cave"),
    ("bea", "Beach (Evening)"),
    ("jcs", "Azuchi (Courtyard)"),
    ("wod", "Forest"),
    ("oil", "Tag: Iron Hell"),
    ("hn2", "DOATEC HK (Lower)"),
    ("dz2", "Tag: Danger Zone"),
    ("pan", "Tag: Pancratium"),
    ("jc2", "Azuchi (Upper)"),
    ("hl2", "Lost World (Lower)"),
    ("oct", "Tag: X Octagon"),
    ("cs2", "Lorelei (Indoor)"),
    ("jc3", "Azuchi (Lower)"),
    ("snw", "Snow"),
    ("ts2", "Test 2"),
    ("chn", "Tao"),
    ("be2", "Beach (Day)"),
    ("sea", "Tag: Aqua Palace"),
    ("bos", "Genra's Raid"),
    ("tgs", "TGS movie"),
];

pub struct Game {
    pub disc: Disc,
    pub exe: Xbe,
    pub files: Vec<Entry>,
}

impl Game {
    pub fn open(image: &dyn DiscFile) -> Result<Game> {
        let disc = Disc::open(image)?;
        let exe = Xbe::parse(disc.file("default.xbe")?)?;
        let files = disc.afs("loadfile.afs", Some(&exe.paths()?))?;
        Ok(Game { disc, exe, files })
    }

    pub fn read(&self, path: &str) -> Result<Vec<u8>> {
        self.disc.entry(self.files.iter().find(|e| e.path == path).with_context(|| format!("no {path}"))?)
    }
}

pub fn stem(path: &str) -> &str {
    let name = path.rsplit('/').next().unwrap_or(path);
    name.rsplit_once('.').map_or(name, |n| n.0)
}

// ---------------------------------------------------------------- models
/// What a primitive's triangles share.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Look {
    texture: Option<usize>,
    blend: bool,
    /// its vertices have alphas of their own: it is not only there or not
    fades: bool,
    cull: bool,
    prelit: bool,
    scroll: [u32; 2],
    /// diffuse colour, bits
    colour: [u32; 4],
    /// the texture is a picture of what is around: it lies where the surface mirrors, not at the vertices' places
    mirrors: bool,
    /// such a picture over the texture, by its own alpha: silk, satin, metal
    sheen: Option<usize>,
    /// a second picture that lies on the first, by its own alpha
    over: Option<usize>,
    /// a picture whose alpha says where the first is seen: pools
    mask: Option<usize>,
    /// how strongly it shines and how narrow that is, bits
    shine: [u32; 2],
}

/// Primitives by look, their materials made at the end.
struct Mesh<'a> {
    textures: &'a [Texture],
    prims: BTreeMap<Look, Prim>,
    triangles: usize,
}

impl<'a> Mesh<'a> {
    fn new(textures: &'a [Texture]) -> Self {
        Mesh { textures, prims: BTreeMap::new(), triangles: 0 }
    }

    /// Adds an object; `place`: its vertex (part, index) -> (position, normal, joints).
    fn add(&mut self, o: &Object, skinned: bool, place: &dyn Fn(usize, usize) -> ([f64; 3], [f64; 3], chr::Skin)) {
        for m in &o.materials {
            let part = usize::from(m.prelit);
            let v = &o.parts[part];
            let mut look = self.look(m);
            let seen = |i: &u16| v.col.get(usize::from(*i)).is_none_or(|c| c[3] > 0.99);
            look.fades =
                m.prelit && look.blend && !m.draws.iter().all(|d| v.idx[d.start..d.start + d.count].iter().all(seen));
            let p = self.prims.entry(look).or_insert_with(|| Prim {
                pos: vec![],
                nrm: vec![],
                uv: vec![],
                idx: vec![],
                material: None,
                col: (m.prelit || look.mask.is_some()).then(Vec::new),
                joints: skinned.then(Vec::new),
                weights: skinned.then(Vec::new),
                extras: None,
            });
            let mut new: HashMap<u16, u32> = HashMap::new();
            for d in &m.draws {
                for mut t in xpr::triangles(&v.idx[d.start..d.start + d.count], d.start - m.draws[0].start) {
                    // strips drawn without culling are wound either way: face them along their normals
                    if m.cull == 0 && part == 0 {
                        let [a, b, c] = t.map(|i| v.pos[usize::from(i)].map(f64::from));
                        let face = chr::cross(chr::sub(b, a), chr::sub(c, a));
                        let n = t.map(|i| v.nrm[usize::from(i)].map(f64::from));
                        if chr::dot(face, chr::add(chr::add(n[0], n[1]), n[2])) < 0.0 {
                            t.swap(1, 2);
                        }
                    } else if m.cull == 0x900 {
                        t.swap(1, 2);
                    }
                    for i in t {
                        let at = *new.entry(i).or_insert_with(|| {
                            let i = usize::from(i);
                            let (pos, nrm, skin) = place(part, i);
                            p.pos.push(pos.map(|x| x as f32));
                            p.uv.push(v.uv[i]);
                            if part == 0 {
                                p.nrm.push(nrm.map(|x| x as f32));
                            }
                            if let Some(c) = &mut p.col {
                                // glTF's vertex colours are linear
                                let [r, g, b, a] = if m.prelit { v.col[i] } else { [1.0; 4] };
                                // (the first picture lies by what it mirrors, so the mask cannot be made one with it)
                                let a = look.mask.map_or(a, |t| a * self.textures[t].alpha_at(v.uv[i]));
                                c.push([r.powf(2.2), g.powf(2.2), b.powf(2.2), a]);
                            }
                            if let (Some(j), Some(w)) = (&mut p.joints, &mut p.weights) {
                                let [a, b, ring] = skin;
                                j.push([a.0 as u16, if b.1 > 0.0 { b.0 as u16 } else { 0 }, ring.0 as u16, 0]);
                                w.push([a.1, b.1, 0.0, 0.0]);
                            }
                            p.pos.len() as u32 - 1
                        });
                        p.idx.push(at);
                    }
                    self.triangles += 1;
                }
            }
        }
    }

    fn look(&self, m: &Material) -> Look {
        let layer = m.layers.first();
        // (Direct3D's camera space reflection vector)
        let mirrors = |l: &&xpr::Layer| l.flags >> 24 == 1;
        let known = |t: &usize| *t < self.textures.len();
        // (4: blended by its alpha; over a texture with holes it would close them, ice and glass have as much of it as
        // there is of them)
        let sheen = m.layers.get(1).filter(mirrors).filter(|l| l.mode == 4).and_then(|l| l.texture).filter(known);
        let over = m.layers.get(1).filter(|l| !mirrors(l) && l.mode == 4).and_then(|l| l.texture).filter(known);
        let mask = m.layers.get(1).filter(|l| !mirrors(l) && l.mode == 11).and_then(|l| l.texture).filter(known);
        let solid = layer.and_then(|l| l.texture).filter(known).is_some_and(|t| !self.textures[t].alpha);
        let soft = m.flags & 1 != 0
            && layer.and_then(|l| l.texture).filter(known).is_some_and(|t| self.textures[t].translucent);
        let strong = m.specular.into_iter().fold(0.0, f32::max);
        Look {
            texture: layer.and_then(|l| l.texture).filter(|&t| t < self.textures.len()),
            blend: m.flags & 1 != 0,
            fades: false,
            cull: m.cull != 0,
            prelit: m.prelit,
            scroll: m.scroll.map(f32::to_bits),
            colour: if m.prelit { [1.0; 4] } else { m.diffuse }.map(f32::to_bits),
            mirrors: !m.prelit && layer.filter(mirrors).is_some(),
            sheen: sheen.filter(|_| (solid || soft) && !m.prelit),
            over: over.filter(|_| solid),
            mask: mask.filter(|_| m.flags & 1 != 0),
            // (a power of 0 is no light at all)
            shine: if m.prelit || m.power < 1.0 { [0.0; 2] } else { [strong, m.power] }.map(f32::to_bits),
        }
    }

    /// `pictures`: the textures the file has already.
    fn finish(self, g: &mut Gltf, name: &str, pictures: &mut HashMap<usize, usize>) -> Result<Option<usize>> {
        let mut list = Vec::new();
        for (look, mut p) in self.prims {
            let texture = match (look.texture, look.over) {
                (Some(t), None) => Some(picture(g, self.textures, t, pictures)?),
                (Some(t), Some(o)) => {
                    // (its number: past the file's own)
                    let both = self.textures.len() * (1 + o) + t;
                    Some(match pictures.get(&both) {
                        Some(&i) => i,
                        None => {
                            let i = g.add_png(&xpr::png(&self.textures[t].under(&self.textures[o]))?);
                            pictures.insert(both, i);
                            i
                        }
                    })
                }
                (None, _) => None,
            };
            let alpha = look.texture.map(|t| &self.textures[t]);
            let colour = look.colour.map(f32::from_bits);
            let mode = match alpha {
                Some(t) if look.blend && t.alpha && !t.translucent && !look.fades && look.mask.is_none() => "MASK",
                _ if look.blend => "BLEND",
                _ => "OPAQUE",
            };
            let m =
                g.add_material_mode(&look.texture.map_or("untextured".into(), |t| format!("tex{t:03}")), texture, mode);
            g.materials[m]["doubleSided"] = json!(!look.cull);
            if colour != [1.0; 4] {
                g.materials[m]["pbrMetallicRoughness"]["baseColorFactor"] = json!(colour.map(|c| c.clamp(0.0, 1.0)));
            }
            if look.prelit {
                g.materials[m]["extensions"] = json!({"KHR_materials_unlit": {}});
            }
            let scroll = look.scroll.map(f32::from_bits);
            if scroll != [0.0; 2] {
                g.materials[m]["extras"]["scroll"] = json!(scroll);
            }
            if look.mirrors {
                g.materials[m]["extras"]["mirrors"] = json!(true);
            }
            if let Some(t) = look.sheen {
                g.materials[m]["extras"]["sheen"] = json!(picture(g, self.textures, t, pictures)?);
                // shortcut: the same all over, not by the picture's own texels: enough for ice and glass
                if let Some(t) = alpha.filter(|t| t.alpha) {
                    g.materials[m]["extras"]["part"] = json!((t.density() * 1000.0).round() / 1000.0);
                }
            }
            let shine = look.shine.map(f32::from_bits);
            if shine[0] > 0.0 {
                g.materials[m]["extras"]["shine"] = json!(shine);
            }
            p.material = Some(m);
            list.push(p);
        }
        Ok(g.add_mesh(name, list))
    }
}

fn local(frames: &[Frame; NBONES], b: usize) -> Frame {
    chr::PARENT[b].map_or(frames[b], |p| frames[p].inv().then(&frames[b]))
}

fn node(name: &str, f: &Frame) -> Value {
    json!({"name": name, "translation": f.o.map(|x| x as f32), "rotation": f.quat().map(|x| x as f32)})
}

/// The bones as nodes 0..17, then `extra` ones below their joints.
fn skeleton_nodes(g: &mut Gltf, frames: &[Frame; NBONES], extra: &[(usize, Frame)]) {
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); NBONES + extra.len()];
    for (b, name) in chr::BONE_NAMES.iter().enumerate() {
        g.add_node(node(name, &local(frames, b)));
        if let Some(p) = chr::PARENT[b] {
            kids[p].push(b);
        }
    }
    for (i, (b, f)) in extra.iter().enumerate() {
        let parent = frames.get(*b).unwrap_or_else(|| &extra[*b - NBONES].1);
        kids[*b].push(g.add_node(node(&format!("chain_{i}"), &parent.inv().then(f))));
    }
    for (b, k) in kids.into_iter().enumerate().filter(|k| !k.1.is_empty()) {
        g.nodes[b]["children"] = json!(k);
    }
}

/// The motions of a `.mot` file as animations (30 fps); how many.
fn animations(g: &mut Gltf, t: &[chr::V3; NBONES], data: &[u8], file: &str) -> Result<usize> {
    let mut used = HashSet::new();
    let mut n = 0;
    for (slot, at) in motion::table(data, file.starts_with("t_")) {
        // (unused slots point at slot 0's motion)
        if !used.insert(at) {
            continue;
        }
        let m = Motion::parse(data, at).with_context(|| format!("{file} motion {slot}"))?;
        if m.frames < 2 {
            continue;
        }
        let frames: Vec<usize> = (0..m.frames).step_by(2).collect();
        let times: Vec<f32> = frames.iter().map(|&f| f as f32 / 60.0).collect();
        let mut turns: Vec<Vec<Vec<f32>>> = vec![Vec::new(); NBONES];
        let mut root = Vec::new();
        for &f in &frames {
            let pose = chr::pose(t, &m.sample(data, f)).world.map(|w| w.unwrap_or(chr::I3));
            root.push(pose[2].o.map(|x| x as f32).to_vec());
            for (b, turns) in turns.iter_mut().enumerate() {
                let mut q = local(&pose, b).quat().map(|x| x as f32).to_vec();
                if turns.last().is_some_and(|l| l.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>() < 0.0) {
                    q.iter_mut().for_each(|x| *x = -*x);
                }
                turns.push(q);
            }
        }
        let mut channels = vec![(2, "translation", root)];
        channels.extend(turns.into_iter().enumerate().map(|(b, r)| (b, "rotation", r)));
        g.add_animation(&format!("{file} {slot:03}"), &times, channels);
        n += 1;
    }
    Ok(n)
}

/// A costume as GLB, and what the gallery says about it; `motions`: with its fighter's motions.
pub fn costume(game: &Game, e: &Entry, motions: bool) -> Result<(Vec<u8>, Value)> {
    let id = stem(&e.path);
    let fighter = |id: &str| FIGHTERS.iter().find(|f| id.starts_with(f.0));
    let &(_, skeleton, file, code) = fighter(id).context("an unknown fighter")?;
    let x = xpr::parse(&game.disc.entry(e)?)?;
    let cat = chr::parse_cat(&game.read(&e.path.replace(".xpr", ".cat"))?)?;
    let t = chr::skeleton(&game.exe, skeleton)?;
    let model = chr::assemble(&t, &cat, &x.objects);
    let mut g = Gltf::default();
    skeleton_nodes(&mut g, &model.frames, &model.nodes);
    let mut mesh = Mesh::new(&x.textures);
    let mut top = 0.0f64;
    for p in &model.parts {
        let o = &x.objects[p.object];
        for v in &o.parts[0].pos {
            top = top.max(p.frame.apply(v.map(f64::from))[1]);
        }
        mesh.add(o, true, &|part, i| {
            let v = &o.parts[part];
            let n = v.nrm.get(i).map_or([0.0; 3], |n| p.frame.rot(n.map(f64::from)));
            let bent = p.skin.get(&i).filter(|_| part == 0);
            let pos = bent.and_then(|b| b.pos).unwrap_or_else(|| p.frame.apply(v.pos[i].map(f64::from)));
            (pos, bent.and_then(|b| b.nrm).unwrap_or(n), bent.map_or(chr::only(p.joint), |b| b.joints))
        });
    }
    let triangles = mesh.triangles;
    let mut pictures = HashMap::new();
    let mesh = mesh.finish(&mut g, id, &mut pictures)?.context("no geometry")?;
    let joints = NBONES + model.nodes.len();
    let inverse: Vec<[f32; 16]> =
        model.frames.iter().chain(model.nodes.iter().map(|n| &n.1)).map(|f| f.inv().mat4_colmajor()).collect();
    let skin = g.add_skin((0..joints).collect(), &inverse, 2);
    let body = g.add_node(json!({"name": id, "mesh": mesh, "skin": skin, "extras": model.physics}));
    g.add_root(2);
    g.add_root(body);
    for &i in &model.unplaced {
        if let (Some(mesh), _) = object(&mut g, &x, i, &mut pictures)? {
            let n = g.add_node(json!({"name": format!("object{i:03}"), "mesh": mesh}));
            g.loose.push(n);
        }
    }
    let mut n = 0;
    if motions {
        let own = |s: &str| {
            // (comon: every fighter's)
            s == file
                || s == "comon"
                || s.strip_prefix(['m', 'c', 'd', 'e'])
                    .is_some_and(|r| r.strip_prefix('_').is_some_and(|r| r.starts_with(file)))
                || (!code.is_empty() && s.starts_with(&format!("t_{code}_")))
        };
        let mut files: Vec<&Entry> =
            game.files.iter().filter(|m| m.path.ends_with(".mot") && own(stem(&m.path))).collect();
        // its fighting moves first, the shared ones last
        files.sort_by_key(|m| match stem(&m.path) {
            s if s == file => 0,
            "comon" => 2,
            _ => 1,
        });
        for m in files {
            n += animations(&mut g, &t, &game.disc.entry(m)?, stem(&m.path))?;
        }
    }
    let meta = json!({"triangles": triangles, "bones": joints, "height": (top * 100.0).round() / 100.0,
        "animations": n, "unplaced": model.unplaced});
    Ok((g.into_glb(), meta))
}

/// The costumes' model files.
pub fn costumes(game: &Game) -> Vec<&Entry> {
    game.files.iter().filter(|e| e.path.starts_with("dat/char/") && e.path.ends_with(".xpr")).collect()
}

/// A texture in the file; `have`: the ones it has already.
fn picture(g: &mut Gltf, textures: &[Texture], t: usize, have: &mut HashMap<usize, usize>) -> Result<usize> {
    if let Some(&i) = have.get(&t) {
        return Ok(i);
    }
    let i = g.add_png(&xpr::png(&textures[t])?);
    have.insert(t, i);
    Ok(i)
}

/// Object `i` as a mesh of its own (none if it is empty), and its triangles.
fn object(g: &mut Gltf, x: &Xpr, i: usize, pictures: &mut HashMap<usize, usize>) -> Result<(Option<usize>, usize)> {
    let mut mesh = Mesh::new(&x.textures);
    let o = &x.objects[i];
    mesh.add(o, false, &|part, i| {
        let v = &o.parts[part];
        let n = v.nrm.get(i).map_or([0.0; 3], |n| n.map(f64::from));
        (v.pos[i].map(f64::from), n, [(0, 0.0); 3])
    });
    let triangles = mesh.triangles;
    Ok((mesh.finish(g, &format!("object{i:03}"), pictures)?, triangles))
}

/// How long of a stage's life is kept, in frames (60 a second); its last `LOOP` turn into the ones before its first, so
/// that it repeats without a jump. What goes before is left out.
const LIFE: usize = 480;
const LOOP: usize = 60;
const SETTLE: usize = 60;

/// What a stage's code does.
struct Life {
    tracks: Vec<Track>,
    flakes: Vec<[f32; 3]>,
    /// objects that face the camera, see `Stage::facing`
    facing: BTreeMap<usize, Facing>,
    /// a cutscene, with sprites on its lens
    scene: bool,
}

/// The snow's picture on its stage.
const FLAKE: usize = 11;

/// What to run of a stage: more than once if its floors are drawn apart. `part`: one of the places below, alone.
fn plays(id: &str, part: u32) -> Result<Vec<Play>> {
    let one = |number| Play { number, ..Play::default() };
    Ok(match id {
        _ if part > 0 => vec![Play { floor: part, ..number(id)? }],
        // (cutscenes: these draw nothing outside a scene)
        "hn3" => vec![Play { scene: 53, ..one(24) }],
        "tgs" => vec![Play { scene: 47, ..one(27) }],
        "jc4" => vec![one(25)],
        // (the laboratory at the bottom of the shaft)
        "hon" => vec![one(3), Play { floor: 1, ..one(3) }],
        _ => vec![number(id)?],
    })
}

fn number(id: &str) -> Result<Play> {
    let n = STAGES.iter().position(|s| s.0 == id).context("an unknown stage")?;
    Ok(Play { number: n as u32, ..Play::default() })
}

/// Runs a stage's code: what it draws, and into the materials how it moves their textures.
fn life(game: &Game, id: &str, part: u32, file: &[u8], effects: &[u8], x: &mut Xpr) -> Result<Life> {
    let dat = game.read(&format!("dat/stage/stage{id}/s{id}_dat.bin"))?;
    let mut life = Life { tracks: vec![], flakes: vec![], facing: BTreeMap::new(), scene: false };
    for play in plays(id, part)? {
        let load = || Stage::load(&game.exe, play, file, &dat, effects);
        for (object, how) in Stage::facing([load()?, load()?, load()?, load()?], SETTLE + LOOP + LIFE)? {
            life.facing.entry(object).or_insert(how);
        }
        life.scene = play.scene > 0;
        let mut stage = load()?;
        stage.play(SETTLE, 0)?;
        let before = uvs(&stage, x)?;
        stage.play(1, 0)?;
        scrolls(x, &before, &uvs(&stage, x)?);
        let had: BTreeSet<usize> = life.tracks.iter().map(|t| t.object).collect();
        life.tracks.extend(stage.play(0, LOOP + LIFE)?.into_iter().filter(|t| !had.contains(&t.object)));
        life.flakes = stage.flakes()?;
    }
    Ok(life)
}

/// Where one fights in a stage, and in what light.
pub fn floor(game: &Game, e: &Entry, part: u32, effects: &[u8]) -> Result<(Floor, Light)> {
    let id = stem(&e.path).trim_start_matches("stg");
    let dat = game.read(&format!("dat/stage/stage{id}/s{id}_dat.bin"))?;
    let mut stage = Stage::load(&game.exe, plays(id, part)?[0], &game.disc.entry(e)?, &dat, effects)?;
    let floor = stage.floor()?;
    let light = stage.light(SETTLE, [floor.start[0], floor.high + 1., floor.start[1]])?;
    Ok((floor, light))
}

/// What is heard in a part of a stage in `count` frames; `clips`: how many each of its own bank lasts.
pub fn sounds(game: &Game, e: &Entry, part: u32, effects: &[u8], clips: Vec<u32>, count: usize) -> Result<Vec<Heard>> {
    let id = stem(&e.path).trim_start_matches("stg");
    let dat = game.read(&format!("dat/stage/stage{id}/s{id}_dat.bin"))?;
    Stage::load(&game.exe, plays(id, part)?[0], &game.disc.entry(e)?, &dat, effects)?.sounds(clips, count)
}

/// The texture coordinates of the objects' vertices, lit and pre-lit.
type Uvs = Vec<[Vec<[f32; 2]>; 2]>;

fn uvs(s: &Stage, x: &Xpr) -> Result<Uvs> {
    x.objects
        .iter()
        .enumerate()
        .map(|(i, o)| Ok([s.uvs(i, 0, o.parts[0].pos.len())?, s.uvs(i, 1, o.parts[1].pos.len())?]))
        .collect()
}

/// Which materials' textures moved in a frame.
fn scrolls(x: &mut Xpr, before: &Uvs, after: &Uvs) {
    for (i, o) in x.objects.iter_mut().enumerate() {
        let Object { parts, materials, .. } = o;
        for m in materials {
            let k = usize::from(m.prelit);
            let moved = |v: &u16| [0, 1].map(|c| after[i][k][usize::from(*v)][c] - before[i][k][usize::from(*v)][c]);
            let mut all = m.draws.iter().flat_map(|d| &parts[k].idx[d.start..d.start + d.count]).map(moved);
            let first = all.next().unwrap_or_default();
            // shortcut: textures that move as one; when waves of a water's surface are missed
            if first != [0.0; 2] && all.all(|d| (d[0] - first[0]).hypot(d[1] - first[1]) < 1e-3) {
                m.scroll = first.map(|x| x * 60.0);
            }
        }
    }
}

/// A drawing's matrix as translation, rotation and scale (without shear); a mirrored one has a negative x scale.
fn placed(m: &[f32; 16]) -> [Vec<f32>; 3] {
    let axis = |i: usize| [0, 1, 2].map(|k| f64::from(m[4 * i + k]));
    let [x, y, z] = [axis(0), axis(1), axis(2)];
    let mut s = [x, y, z].map(|a| chr::dot(a, a).sqrt());
    let unit = |a, l: f64| if l > 1e-9 { chr::mul(a, 1.0 / l) } else { [0.0; 3] };
    if chr::dot(chr::cross(x, y), z) < 0.0 {
        s[0] = -s[0];
    }
    let f = if s.iter().all(|l| l.abs() > 1e-9) {
        let (y, z) = (unit(y, s[1]), unit(z, s[2]));
        Frame { x: if s[0] < 0.0 { unit(x, -s[0]).map(|a| -a) } else { unit(x, s[0]) }, y, z, o: [0.0; 3] }
    } else {
        chr::I3
    };
    [m[12..15].to_vec(), f.quat().map(|a| a as f32).to_vec(), s.map(|a| a as f32).to_vec()]
}

/// The part of `v` that repeats, or all of it.
fn cycle<T: PartialEq>(mut v: Vec<T>) -> Vec<T> {
    let n = v.len();
    if let Some(p) = (1..=n / 2).find(|&p| (p..n).all(|i| v[i] == v[i - p])) {
        v.truncate(p);
    }
    v
}

/// One of a stage's files on its way into the glTF: its meshes by object, and its textures there.
struct Source<'a> {
    x: &'a Xpr,
    meshes: Vec<Option<usize>>,
    pictures: HashMap<usize, usize>,
}

/// The things a stage draws as nodes: still ones, and moving ones with their animation; how many move.
fn things(g: &mut Gltf, sources: &mut [Source; 2], life: &Life) -> Result<usize> {
    let mut points: [Option<usize>; 2] = [None; 2];
    // moving smoothly, or coming and going (kept as steps)
    let mut moves = [Vec::new(), Vec::new()];
    let mut moving = 0;
    const STEP: usize = 2;
    for t in &life.tracks {
        // (lens flares and flashes: where the game's own camera puts them)
        if !life.scene && life.facing.get(&t.object).and_then(|f| f.ahead).is_some_and(|far| far < 1.0) {
            continue;
        }
        let (name, mesh) = if t.object >= SPARK {
            let snow = t.object == FLAKES;
            let mesh = match points[usize::from(snow)] {
                Some(m) => m,
                None if snow => {
                    let Source { x, pictures, .. } = &mut sources[0];
                    let flake = picture(g, &x.textures, FLAKE, pictures)?;
                    g.add_points("flakes", &life.flakes, [1.0; 4], Some(flake))
                }
                None => g.add_points("spark", &[[0.0; 3]], [1.0, 0.53, 0.0, 1.0], None),
            };
            points[usize::from(snow)] = Some(mesh);
            (if snow { "flakes" } else { "spark" }.into(), mesh)
        } else {
            let of = t.object / EFFECT;
            let i = t.object % EFFECT;
            let Some(mesh) = sources[of].meshes.get(i).copied().flatten() else { continue };
            (format!("{}{i:03}", ["object", "effect"][of]), mesh)
        };
        let gone = t.keys[LOOP..].iter().any(Option::is_none);
        let Some(first) = t.keys[LOOP..].iter().flatten().next() else { continue };

        // which pictures its own ones turn into
        let mut extras = json!({});
        if t.object < SPARK {
            let Source { x, pictures, .. } = &mut sources[t.object / EFFECT];
            for (k, m) in x.objects[t.object % EFFECT].materials.iter().enumerate() {
                let Some(own) = m.layers.first().and_then(|l| l.texture).filter(|&t| t < x.textures.len()) else {
                    continue;
                };
                let mut last = own;
                let mut now = Vec::new();
                for d in t.keys[LOOP..].iter().step_by(STEP) {
                    last =
                        d.as_ref().and_then(|d| *d.pictures.get(k)?).filter(|&t| t < x.textures.len()).unwrap_or(last);
                    now.push(last);
                }
                if now.iter().any(|&t| t != own) {
                    let now: Vec<usize> =
                        cycle(now).into_iter().map(|t| picture(g, &x.textures, t, pictures)).collect::<Result<_>>()?;
                    extras["pictures"][picture(g, &x.textures, own, pictures)?.to_string()] = json!(now);
                }
            }
        }
        let alphas: Vec<f32> = t.keys[LOOP..]
            .iter()
            .step_by(STEP)
            .map(|k| k.as_ref().map_or(0.0, |k| (k.alpha * 1000.0).round() / 1000.0))
            .collect();
        if t.keys[LOOP..].iter().flatten().any(|k| k.alpha < 1.0) {
            extras["alpha"] = json!(cycle(alphas));
        }
        if let Some(how) = life.facing.get(&t.object) {
            extras["face"] = json!(if how.tilt || how.ahead.is_some() { "all" } else { "turn" });
            if let Some(far) = how.ahead {
                extras["ahead"] = json!(far);
            }
        }
        if extras != json!({}) {
            extras["rate"] = json!(60 / STEP);
        }

        let still = !gone && t.keys[LOOP..].iter().flatten().all(|k| k.matrix == first.matrix);
        moving += usize::from(!still || extras != json!({}));
        let mut node = json!({"name": name, "mesh": mesh});
        if extras != json!({}) {
            node["extras"] = extras;
        }
        if still {
            for (path, v) in ["translation", "rotation", "scale"].into_iter().zip(placed(&first.matrix)) {
                node[path] = json!(v);
            }
            let n = g.add_node(node);
            g.add_root(n);
            continue;
        }
        let mut last = placed(&first.matrix);
        let mut keys: [Vec<Vec<f32>>; 3] = Default::default();
        for k in t.keys.iter().step_by(STEP) {
            match k {
                Some(k) => last = placed(&k.matrix),
                None => last[2] = vec![0.0; 3],
            }
            for (to, v) in keys.iter_mut().zip(&last) {
                to.push(v.clone());
            }
        }
        let (count, over) = (LIFE / STEP, LOOP / STEP);
        for (path, v) in ["translation", "rotation", "scale"].into_iter().zip(&mut keys) {
            // the shorter way round
            let near = |a: &[f32], b: &mut [f32]| {
                if path == "rotation" && a.iter().zip(&*b).map(|(a, b)| a * b).sum::<f32>() < 0.0 {
                    b.iter_mut().for_each(|b| *b = -*b);
                }
            };
            for i in 1..v.len() {
                let (a, b) = v.split_at_mut(i);
                near(&a[i - 1], &mut b[0]);
            }
            if t.keys.iter().all(Option::is_some) {
                for i in 0..over {
                    let w = (i + 1) as f32 / (over + 1) as f32;
                    let mut to = v[i].clone();
                    let from = &mut v[count + i];
                    near(from, &mut to);
                    from.iter_mut().zip(&to).for_each(|(a, b)| *a += (b - *a) * w);
                    if path == "rotation" {
                        let l = from.iter().map(|x| x * x).sum::<f32>().sqrt();
                        from.iter_mut().for_each(|x| *x /= l);
                    }
                }
            }
            v.drain(..over);
            let mut end = v[0].clone();
            near(&v[count - 1], &mut end);
            v.push(end);
            node[path] = json!(v[0]);
        }
        let n = g.add_node(node);
        g.add_root(n);
        for (path, v) in ["translation", "rotation", "scale"].into_iter().zip(keys) {
            if v.iter().any(|x| *x != v[0]) {
                moves[usize::from(gone)].push((n, path, v));
            }
        }
    }
    let times: Vec<f32> = (0..=LIFE).step_by(STEP).map(|f| f as f32 / 60.0).collect();
    for (channels, (name, how)) in moves.into_iter().zip([("moving", "LINEAR"), ("coming and going", "STEP")]) {
        if channels.is_empty() {
            continue;
        }
        g.add_animation(name, &times, channels);
        if let Some(Value::Array(all)) = g.animations.last_mut().map(|a| &mut a["samplers"]) {
            all.iter_mut().for_each(|s| s["interpolation"] = json!(how));
        }
    }
    Ok(moving)
}

/// A stage (or its place below number `part`) as GLB, and what the gallery says about it; `effects`, `sprites`: the effects' file and its models.
pub fn stage(game: &Game, e: &Entry, part: u32, effects: &[u8], sprites: &Xpr) -> Result<(Vec<u8>, Value)> {
    let id = stem(&e.path).trim_start_matches("stg");
    let file = game.disc.entry(e)?;
    let mut x: Xpr = xpr::parse(&file)?;
    let life = life(game, id, part, &file, effects, &mut x).with_context(|| format!("the code of {id}"))?;
    let mut g = Gltf::default();
    let mut triangles = 0;
    let mut sources = [
        Source { x: &x, meshes: vec![], pictures: HashMap::new() },
        Source { x: sprites, meshes: vec![None; sprites.objects.len()], pictures: HashMap::new() },
    ];
    for i in 0..x.objects.len() {
        let (mesh, n) = object(&mut g, &x, i, &mut sources[0].pictures)?;
        sources[0].meshes.push(mesh);
        triangles += n;
    }
    for t in life.tracks.iter().filter(|t| (EFFECT..SPARK).contains(&t.object)) {
        let i = t.object - EFFECT;
        if sources[1].meshes.get(i) == Some(&None) {
            sources[1].meshes[i] = object(&mut g, sprites, i, &mut sources[1].pictures)?.0;
        }
    }
    let moving = things(&mut g, &mut sources, &life)?;
    for (i, mesh) in sources[0].meshes.iter().enumerate() {
        let Some(mesh) = mesh else { continue };
        if !life.tracks.iter().any(|t| t.object == i) {
            let n = g.add_node(json!({"name": format!("object{i:03}"), "mesh": mesh}));
            g.loose.push(n);
        }
    }
    let props = g.loose.len();
    let title = STAGES.iter().find(|s| s.0 == id).map(|s| s.1);
    let scrolls = g.materials.iter().filter(|m| !m["extras"]["scroll"].is_null()).count();
    let meta = json!({"triangles": triangles, "objects": x.objects.len(), "loose": props, "title": title, "moving": moving, "scrolls": scrolls});
    Ok((g.into_glb(), meta))
}

pub const EFFECTS: &str = "dat/efc/efc0/efc0.xpr";

/// The stages' model files.
pub fn stage_files(game: &Game) -> Vec<&Entry> {
    game.files.iter().filter(|e| e.path.starts_with("dat/stage/") && e.path.ends_with(".xpr")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cycles() {
        assert_eq!(cycle(vec![1, 2, 3, 1, 2, 3, 1]), [1, 2, 3]);
        assert_eq!(cycle(vec![4, 4, 4]), [4]);
        assert_eq!(cycle(vec![1, 2, 3, 1, 9]), [1, 2, 3, 1, 9]);
    }
}
