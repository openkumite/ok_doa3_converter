//! The game on the disc: its files, and its models and stages as GLB.

use crate::character::{self as chr, Frame, NBONES};
use crate::disc::{Disc, Entry, Xbe};
use crate::gltf::{Gltf, Prim};
use crate::motion::{self, Motion};
use crate::stage::{
    Drawn, EFFECT, FLAKES, Facing, Floor, Heard, Kind, Light, Play, SPARK, Stage, Thing, Track, follow,
};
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

/// The colour of a vertex in the light on it, as Direct3D works it out.
fn shade(lit: Option<&Drawn>, m: &Material, pos: [f32; 3], nrm: [f32; 3]) -> [f32; 3] {
    let Some(d) = lit else { return [1.0; 3] };
    if m.bright {
        return [0, 1, 2].map(|i| m.diffuse[i].clamp(0.0, 1.0));
    }
    let turn = |v: [f32; 3], w: f32| {
        [0, 1, 2].map(|k| (0..3).map(|i| v[i] * d.matrix[4 * i + k]).sum::<f32>() + w * d.matrix[12 + k])
    };
    let n = turn(nrm, 0.0);
    let long = n.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    let sum = d.lit.at(turn(pos, 1.0), n.map(|x| x / long));
    let all = |i: usize| m.emissive[i] + m.ambient[i] * d.lit.ambient[i] + m.diffuse[i] * sum[i];
    [0, 1, 2].map(|i| all(i).clamp(0.0, 1.0))
}

/// Primitives by look, their materials made at the end.
struct Mesh<'a> {
    textures: &'a [Texture],
    prims: BTreeMap<Look, Prim>,
    triangles: usize,
    /// where it is drawn and in what light, which goes into its vertices
    lit: Option<&'a Drawn>,
    /// of the head's vertices: which points of the brows and of the mouth they are
    face: HashMap<usize, [Option<usize>; 2]>,
}

impl<'a> Mesh<'a> {
    fn new(textures: &'a [Texture]) -> Self {
        Mesh { textures, prims: BTreeMap::new(), triangles: 0, lit: None, face: HashMap::new() }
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
                col: (m.prelit || look.mask.is_some() || self.lit.is_some()).then(Vec::new),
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
                                let [r, g, b, a] = if m.prelit {
                                    v.col[i]
                                } else {
                                    let [r, g, b] = shade(self.lit, m, pos.map(|x| x as f32), nrm.map(|x| x as f32));
                                    [r, g, b, 1.0]
                                };
                                // (the first picture lies by what it mirrors, so the mask cannot be made one with it)
                                let a = look.mask.map_or(a, |t| a * self.textures[t].alpha_at(v.uv[i]));
                                c.push([r.powf(2.2), g.powf(2.2), b.powf(2.2), a]);
                            }
                            if let (Some(j), Some(w)) = (&mut p.joints, &mut p.weights) {
                                let [a, b, ring] = skin;
                                j.push([a.0 as u16, if b.1 > 0.0 { b.0 as u16 } else { 0 }, ring.0 as u16, 0]);
                                w.push([a.1, b.1, 0.0, 0.0]);
                            }
                            let at = p.pos.len() as u32 - 1;
                            if let Some([brows, mouth]) = self.face.get(&i).filter(|_| part == 0) {
                                let list = p.extras.get_or_insert_with(|| json!({"face": []}));
                                list["face"].as_array_mut().expect("a list").push(json!([at, brows, mouth]));
                            }
                            at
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
            colour: match m.prelit {
                true => [1.0; 4],
                _ if self.lit.is_some() => [1.0, 1.0, 1.0, m.diffuse[3]],
                _ => m.diffuse,
            }
            .map(f32::to_bits),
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

/// The object that is the head, and what moves its face. Hitomi's first costume has nothing for it; the next ones have
/// the same face with its vertices in another order.
fn faces(game: &Game, e: &Entry, x: &xpr::Xpr, own: [chr::Face; 2]) -> Result<(usize, [chr::Face; 2])> {
    let fits = |x: &xpr::Xpr, f: &chr::Face| {
        let at = |v: &xpr::Vertices, i: u16, b: &[i16; 3]| {
            v.pos.get(usize::from(i)).is_some_and(|p| (0..3).all(|k| (p[k] - f32::from(b[k]) / 32767.0).abs() < 3e-4))
        };
        let all = |o: &Object| f.places.iter().zip(&f.base).all(|(l, b)| l.iter().all(|&i| at(&o.parts[0], i, b)));
        x.objects.iter().position(all).filter(|_| !f.base.is_empty())
    };
    if stem(&e.path) != "kor00" {
        return Ok((fits(x, &own[1]).unwrap_or(usize::MAX), own));
    }
    let next = game.files.iter().find(|f| f.path.ends_with("/kor02.xpr")).context("Hitomi's third costume")?;
    let faces = chr::parse_cat(&game.read(&next.path.replace(".xpr", ".cat"))?)?.faces;
    let other = xpr::parse(&game.disc.entry(next)?)?;
    let from = &other.objects[fits(&other, &faces[1]).context("no head")?].parts[0];
    let far = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    let same = |to: &xpr::Vertices, v: usize| {
        let near = (0..from.pos.len()).filter(|&i| far(&from.pos[i], &to.pos[v]) < 3e-4);
        // (the closed lips lie on each other)
        near.min_by(|&a, &b| {
            let off = |i: usize| far(&from.nrm[i], &to.nrm[v]) + far(&from.uv[i], &to.uv[v]);
            off(a).total_cmp(&off(b))
        })
    };
    let lent = x.objects.iter().map(|o| {
        let to = &o.parts[0];
        faces.each_ref().map(|f| f.lend(to.pos.len(), |v| same(to, v)))
    });
    let count = |f: &[chr::Face; 2]| f.iter().flat_map(|f| &f.places).filter(|l| !l.is_empty()).count();
    lent.enumerate().max_by_key(|(_, f)| count(f)).context("no geometry")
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
    let (head, faces) = faces(game, e, &x, cat.faces)?;
    for p in &model.parts {
        let o = &x.objects[p.object];
        mesh.face.clear();
        if p.object == head {
            for (n, f) in faces.iter().enumerate() {
                for (i, v) in f.places.iter().enumerate().flat_map(|(i, l)| l.iter().map(move |&v| (i, v))) {
                    mesh.face.entry(v.into()).or_default()[n] = Some(i);
                }
            }
        }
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
    let mut physics = model.physics;
    let [brows, mouth] = &faces;
    physics["faces"] = json!([
        {"slots": brows.brows(), "shapes": brows.shapes},
        {"slots": mouth.mouth(), "shapes": mouth.shapes},
    ]);
    let body = g.add_node(json!({"name": id, "mesh": mesh, "skin": skin, "extras": physics}));
    g.add_root(2);
    g.add_root(body);
    for &i in &model.unplaced {
        if let Some(mesh) = object(&mut g, &x, i, None, &mut pictures)? {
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

/// Object `i` as a mesh of its own (none if it is empty), as `lit` where it is drawn.
fn object(
    g: &mut Gltf,
    x: &Xpr,
    i: usize,
    lit: Option<&Drawn>,
    pictures: &mut HashMap<usize, usize>,
) -> Result<Option<usize>> {
    let mut mesh = Mesh { lit, ..Mesh::new(&x.textures) };
    let o = &x.objects[i];
    mesh.add(o, false, &|part, i| {
        let v = &o.parts[part];
        let n = v.nrm.get(i).map_or([0.0; 3], |n| n.map(f64::from));
        (v.pos[i].map(f64::from), n, [(0, 0.0); 3])
    });
    mesh.finish(g, &format!("object{i:03}"), pictures)
}

/// How long of a stage's life is kept, in frames (60 a second); its last `LOOP` turn into the ones before its first, so
/// that it repeats without a jump. What goes before is left out.
const LIFE: usize = 480;
const LOOP: usize = 60;
const SETTLE: usize = 60;
/// Azuchi is shelled once as it opens: a fight there has only its fires.
const SHELLED: usize = 900;

/// What a stage's code does.
struct Life {
    tracks: Vec<Track>,
    flakes: Vec<[f32; 3]>,
    /// objects that face the camera, see `Stage::facing`
    facing: BTreeMap<usize, Facing>,
    /// a cutscene, with sprites on its lens
    scene: bool,
    /// how many of the tracks' frames turn into the ones before the others, and how many the others are
    over: usize,
    count: usize,
    /// of tracks that end when a thing breaks, its number
    breaks: BTreeMap<usize, usize>,
    /// a set of pieces: its number
    set: Option<usize>,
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
    let mut life = Life {
        tracks: vec![],
        flakes: vec![],
        facing: BTreeMap::new(),
        scene: false,
        over: LOOP,
        count: LIFE,
        breaks: BTreeMap::new(),
        set: None,
    };
    let settle = if id == "jc4" { SHELLED } else { SETTLE };
    for play in plays(id, part)? {
        let load = || Stage::load(&game.exe, play, file, &dat, effects);
        for (object, how) in Stage::facing([load()?, load()?, load()?, load()?], settle + LOOP + LIFE)? {
            life.facing.entry(object).or_insert(how);
        }
        life.scene = play.scene > 0;
        let mut stage = load()?;
        stage.play(settle, 0)?;
        let before = uvs(&stage, x)?;
        stage.play(1, 0)?;
        scrolls(x, &before, &uvs(&stage, x)?);
        let had: BTreeSet<usize> = life.tracks.iter().map(|t| t.object).collect();
        // (each behind what is drawn before it)
        let mut next = 0;
        for t in stage.play(0, LOOP + LIFE)? {
            if had.contains(&t.object) {
                next = life.tracks.iter().rposition(|o| o.object == t.object).map_or(next, |at| at + 1);
            } else {
                life.tracks.insert(next, t);
                next += 1;
            }
        }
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

/// How long what breaks is followed, in frames.
const PIECES: usize = 300;

/// What becomes of a thing that somebody is thrown at.
pub struct Smash {
    pub thing: Thing,
    /// It is no more after that; others only shed leaves or snow.
    pub breaks: bool,
    /// Which of the sets of pieces it leaves, and how far from their place they are here (x, z).
    pub pieces: Option<(usize, [f32; 2])>,
    /// (`tick`: after the blow)
    pub heard: Vec<Heard>,
}

fn same(a: &Drawn, b: &Drawn) -> bool {
    a.object == b.object && a.matrix.iter().zip(&b.matrix).all(|(a, b)| (a - b).abs() < 1e-3)
}

/// Of the draws `now` those that are not in `plain` too: of objects drawn there as well only as many as are more, the
/// nearest to the thing.
fn surplus(now: Vec<Drawn>, plain: &[Drawn], at: [f32; 2]) -> Vec<Drawn> {
    let mut left: Vec<&Drawn> = plain.iter().collect();
    let mut more: BTreeMap<usize, Vec<Drawn>> = BTreeMap::new();
    for d in now {
        match left.iter().position(|p| same(p, &d)) {
            Some(i) => drop(left.swap_remove(i)),
            None => more.entry(d.object).or_default().push(d),
        }
    }
    let mut out = vec![];
    for (object, mut all) in more {
        let fewer = left.iter().filter(|p| p.object == object).count();
        let far = |d: &Drawn| (d.matrix[12] - at[0]).hypot(d.matrix[14] - at[1]);
        if fewer > 0 {
            all.sort_by(|a, b| far(a).total_cmp(&far(b)));
            all.truncate(all.len().saturating_sub(fewer));
        }
        out.append(&mut all);
    }
    out
}

/// The things of a stage: what becomes of each, the sets of pieces they leave, and the draws that end with them.
type Smashes = (Vec<Smash>, Vec<Vec<Track>>, Vec<(usize, Drawn)>);
fn smashes(game: &Game, id: &str, part: u32, file: &[u8], effects: &[u8]) -> Result<Smashes> {
    /// So many frames tell whether two of those that only shed something are alike.
    const LIKE: usize = 40;
    let dat = game.read(&format!("dat/stage/stage{id}/s{id}_dat.bin"))?;
    let mut stage = Stage::load(&game.exe, plays(id, part)?[0], file, &dat, effects)?;
    let floor = stage.floor()?;
    let start = floor.start;
    stage.frames(SETTLE)?;
    let mut all = stage.things()?;
    all.extend(stage.panels()?);
    let (mut out, mut sets, mut ends) = (vec![], vec![], vec![]);
    for tracks in debris(game, id, part, file, effects, &floor)? {
        let thing = Thing { kind: Kind::Debris, at: start, radius: 0., high: 0. };
        out.push(Smash { thing, breaks: false, pieces: Some((sets.len(), [0.; 2])), heard: vec![] });
        sets.push(tracks);
    }
    if all.is_empty() {
        return Ok((out, sets, ends));
    }
    stage.listen();
    let mut calm = stage.clone();
    let plain = calm.frames(PIECES)?;
    let usual = calm.listen();
    let common: BTreeSet<usize> = plain.iter().flatten().map(|d| d.object).collect();
    // of each set: where it was, and what was drawn in the first frames
    let mut kinds: Vec<([f32; 2], Vec<Vec<usize>>)> = vec![([0.; 2], vec![]); sets.len()];
    // of each that breaks: its thing, its set, and its own pieces at first
    let mut twins: Vec<(Thing, usize, Vec<Drawn>)> = vec![];
    if id == "hn2" {
        let x = xpr::parse(file)?;
        let drawn = |object| plain[0].iter().find(|d| d.object == object).context("no window");
        let (thing, tracks) = window(drawn(WINDOW)?, floor.high);
        ends.push((out.len(), drawn(WINDOW)?.clone()));
        out.push(Smash { thing, breaks: true, pieces: Some((sets.len(), [0.; 2])), heard: vec![] });
        kinds.push((thing.at, vec![]));
        sets.push(tracks);
        for object in LETTERS {
            let whole = plain[0].iter().find(|d| d.object == object).context("no sign")?;
            let (thing, tracks) = burst(&x, whole, (object - LETTERS[0]) / 2, floor.high);
            ends.push((out.len(), whole.clone()));
            // (one crash for all of them, from the first on)
            let crash = Heard { tick: 0, clip: 1, volume: 1. };
            let heard = if object == LETTERS[0] { vec![crash] } else { vec![] };
            out.push(Smash { thing, breaks: true, pieces: Some((sets.len(), [0.; 2])), heard });
            kinds.push((thing.at, vec![]));
            sets.push(tracks);
        }
    }
    let before = out.len();
    for (i, thing) in all.into_iter().enumerate() {
        let mut s = stage.clone();
        let breaks = if thing.kind == Kind::Panel {
            s.fall(thing.at)?;
            true
        } else {
            s.smash(i, thing.at, start)?;
            s.broken(i)?
        };
        let (mut frames, mut own, mut twin) = (Vec::<Vec<Drawn>>::new(), Vec::<Drawn>::new(), None);
        for (n, p) in plain.iter().enumerate() {
            if n == 1 && breaks {
                own = frames[0].iter().filter(|d| d.object < EFFECT && !common.contains(&d.object)).cloned().collect();
                twin = twins.iter().find(|t| !own.is_empty() && alike((&t.0, &t.2), (&thing, &own))).map(|t| t.1);
            }
            // (its twin's pieces will do, once it is known what went with it)
            if n == 2 && twin.is_some() || n == LIKE && !breaks && kinds.iter().any(|k| k.1 == objects(&frames)) {
                break;
            }
            // (it falls out of the picture)
            if thing.kind == Kind::Panel && n >= 75 {
                frames.push(vec![]);
                continue;
            }
            let now = s.frame()?;
            if breaks && n == 1 {
                let lost = |d: &&Drawn| !now.iter().any(|n| same(n, d)) && plain[2].iter().any(|n| same(n, d));
                ends.extend(p.iter().filter(lost).map(|d| (before + i, d.clone())));
            }
            frames.push(surplus(now, p, thing.at));
        }
        let mut heard: Vec<Heard> = vec![];
        for h in s.listen() {
            // (later it is a gull, or the wind)
            let now = h.tick < SETTLE as u32 + 10;
            if now && h.volume > 0. && !usual.contains(&h) && !heard.iter().any(|o| o.clip == h.clip) {
                heard.push(Heard { tick: h.tick.saturating_sub(SETTLE as u32 - 1), ..h });
            }
        }
        let first = objects(&frames[..LIKE.min(frames.len())]);
        let pieces = if frames.iter().all(Vec::is_empty) {
            None
        } else if let Some(k) = twin.or_else(|| kinds.iter().position(|k| !breaks && k.1 == first)) {
            Some((k, [thing.at[0] - kinds[k].0[0], thing.at[1] - kinds[k].0[1]]))
        } else {
            // what the stage has anyhow, only at another time now, is not of it
            let of_it = |t: &Track| {
                let Some((n, d)) = t.keys.iter().enumerate().find_map(|(n, k)| Some((n, k.as_ref()?))) else {
                    return false;
                };
                let near = (d.matrix[12] - thing.at[0]).hypot(d.matrix[14] - thing.at[1]) < thing.radius + 4.;
                !common.contains(&t.object) || (near && (n < 10 || t.object == SPARK))
            };
            sets.push(follow(frames).into_iter().filter(of_it).collect());
            kinds.push((thing.at, first));
            if breaks {
                twins.push((thing, sets.len() - 1, own));
            }
            Some((sets.len() - 1, [0.; 2]))
        };
        out.push(Smash { thing, breaks, pieces, heard });
    }
    Ok((out, sets, ends))
}

/// Where one falls to from another stage, and in which part of it things may come down too.
const LANDINGS: [(&str, u32); 7] = [("cas", 3), ("cas", 4), ("hon", 1), ("hn2", 0), ("hl2", 1), ("hl2", 2), ("jc3", 0)];

/// What is in a stage only for those who fall into it: what stands there, and what comes down with them (moved so that
/// it does where a fight starts, for it is there that they land here).
fn debris(game: &Game, id: &str, part: u32, file: &[u8], effects: &[u8], floor: &Floor) -> Result<Vec<Vec<Track>>> {
    /// So many frames before it is on the floor it is seen first.
    const AHEAD: usize = 45;
    if !LANDINGS.contains(&(id, part)) {
        return Ok(vec![]);
    }
    let dat = game.read(&format!("dat/stage/stage{id}/s{id}_dat.bin"))?;
    let play = plays(id, part)?[0];
    let load = |fell| Stage::load(&game.exe, Play { fell, ..play }, file, &dat, effects);
    let (mut fell, mut calm) = (load(true)?, load(false)?);
    let mut frames = vec![];
    for _ in 0..PIECES {
        frames.push(surplus(fell.frame()?, &calm.frame()?, floor.start));
    }
    let (mut stands, mut falls) = (vec![], vec![]);
    for mut t in follow(frames) {
        let down = t.keys.iter().position(|k| k.as_ref().is_some_and(|k| k.matrix[13] < floor.high));
        let first = t.keys.iter().flatten().next();
        if t.keys.iter().flatten().count() + 10 > PIECES
            && t.keys.iter().flatten().all(|k| first.is_some_and(|f| same(f, k)))
        {
            stands.push(t);
        } else if let Some(n) = down.filter(|&n| n > 0) {
            // (nothing is seen below the floor)
            t.keys[n + 1..].fill(None);
            falls.push((n, t));
        }
    }
    let mut all = vec![];
    if !stands.is_empty() {
        all.push(stands);
    }
    if !falls.is_empty() {
        let count = falls.len() as f32;
        let skip = (falls.iter().map(|f| f.0).sum::<usize>() / falls.len()).saturating_sub(AHEAD);
        let at = |k: usize| falls.iter().filter_map(|(n, t)| Some(t.keys[*n].as_ref()?.matrix[k])).sum::<f32>() / count;
        let by = [floor.start[0] - at(12), floor.start[1] - at(14)];
        let mut tracks: Vec<Track> = falls.into_iter().map(|f| f.1).collect();
        for t in &mut tracks {
            t.keys.drain(..skip);
            t.keys.resize(PIECES, None);
            for k in t.keys.iter_mut().flatten() {
                k.matrix[12] += by[0];
                k.matrix[14] += by[1];
            }
        }
        tracks.retain(|t| t.keys.iter().any(Option::is_some));
        all.push(tracks);
    }
    Ok(all)
}

/// The four letters of the sign on the tower over the street; after each the same one broken.
const LETTERS: [usize; 4] = [84, 86, 88, 90];
/// A frame's fall gathers so much.
const PULL: f32 = 9.8 / 3600.;
/// The tower's window over the street, and the pieces of its glass.
const WINDOW: usize = 17;
const SHARDS: std::ops::Range<usize> = 26..79;
/// The crumbs of it, and of the sign's neon.
const CRUMBS: [usize; 3] = [7, 8, 9];
const NEON: [usize; 8] = [7, 79, 8, 80, 9, 81, 82, 83];
/// What is left of their tubes.
const TUBES: std::ops::Range<usize> = 93..135;

/// Letter `k` of the sign, and what becomes of it: the broken one, and its tubes, which fly off and come to lie on the
/// street. (The disc has the models; how they fly is made here.)
fn burst(x: &Xpr, whole: &Drawn, k: usize, street: f32) -> (Thing, Vec<Track>) {
    let points = || x.objects[whole.object].parts.iter().flat_map(|p| &p.pos);
    let end = |i: usize, f: fn(f32, f32) -> f32| points().map(|p| p[i] + whole.matrix[12 + i]).reduce(f).unwrap_or(0.);
    let [low, high] = [f32::min, f32::max].map(|f| [0, 1, 2].map(|i| end(i, f)));
    let mid = [0, 1, 2].map(|i| (low[i] + high[i]) / 2.);
    let broken = Drawn { object: whole.object + 1, pictures: vec![], ..whole.clone() };
    let mut tracks = vec![Track { object: broken.object, keys: vec![Some(broken); PIECES] }];
    // (every fourth one)
    for (n, object) in TUBES.enumerate().filter(|t| t.0 % 4 == k) {
        let any = |i: usize| any(n * 7 + i);
        let at = [high[0], low[1] + any(0) * (high[1] - low[1]), low[2] + any(1) * (high[2] - low[2])];
        // (the sign hangs on the wall: away from it)
        let by = [0.01 + 0.07 * any(2), 0.06 * any(3) - 0.02, 0.06 * (any(4) - 0.5)];
        tracks.push(thrown(whole, object, 0.5, at, by, [0.1 * any(5), 0.1 * any(6), 0.25 * (any(7) - 0.5)], street));
    }
    let middle = [high[0], mid[1], mid[2]];
    let by = [0.08, 0.04, 0.];
    tracks.extend(crumbs(whole, &NEON, 170, middle, [1., 3.5, 4.], by, [0.3, 0.44, 0.5], street));
    (Thing { kind: Kind::Letter, at: [mid[0], mid[2]], radius: 0., high: mid[1] }, tracks)
}

/// A number from 0 to 1, always the same for `n`.
fn any(n: usize) -> f32 {
    ((n as f64 * 12.9898).sin().abs() * 43758.5453).fract() as f32
}

/// So many crumbs, each one of `objects`, that fly off round `mid`, `by` so much a frame, each from another place as far
/// as `wide` and by as much more or less as `more`.
#[allow(clippy::too_many_arguments)]
fn crumbs<'a>(
    like: &'a Drawn,
    objects: &'a [usize],
    count: usize,
    mid: [f32; 3],
    wide: [f32; 3],
    by: [f32; 3],
    more: [f32; 3],
    street: f32,
) -> impl Iterator<Item = Track> + 'a {
    (0..count).map(move |n| {
        let any = |i: usize| any(n * 11 + i);
        let from: [f32; 3] = std::array::from_fn(|i| mid[i] + wide[i] * (any(i) - 0.5));
        let by: [f32; 3] = std::array::from_fn(|i| by[i] + more[i] * (any(3 + i) - 0.5));
        let turn = [6, 7, 8].map(|i| 0.5 * (any(i) - 0.5));
        let mut t = thrown(like, objects[n % objects.len()], 1.8 + any(9), from, by, turn, street);
        // (they do not stay on the street)
        let lies = |d: &Option<Drawn>| d.as_ref().is_some_and(|d| d.matrix[13] < street + 0.04);
        if let Some(k) = t.keys.iter().position(lies) {
            t.keys.iter_mut().skip(k + 12).for_each(|d| *d = None);
        }
        t
    })
}

/// What flies off at `at`, `by` so much a frame and turning by `turn` (round x, y and z), and lies on the street then.
fn thrown(
    like: &Drawn,
    object: usize,
    size: f32,
    mut at: [f32; 3],
    mut by: [f32; 3],
    mut turn: [f32; 3],
    street: f32,
) -> Track {
    let mut angle = [0f32; 3];
    let mut keys = Vec::with_capacity(PIECES);
    for _ in 0..PIECES {
        let [(a, b), (s, c), (t, d)] = angle.map(f32::sin_cos);
        // round z, then x, then y
        let turned = |[x, y, z]: [f32; 3]| {
            let (x, y) = (x * d - y * t, x * t + y * d);
            let (y, z) = (y * b - z * a, y * a + z * b);
            [x * c + z * s, y, z * c - x * s].map(|v| v * size)
        };
        let [i, j, k] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(turned);
        let matrix = [i[0], i[1], i[2], 0., j[0], j[1], j[2], 0., k[0], k[1], k[2], 0., at[0], at[1], at[2], 1.];
        keys.push(Some(Drawn { object, matrix, pictures: vec![], ..like.clone() }));
        by[1] -= PULL;
        (0..3).for_each(|i| at[i] += by[i]);
        (0..3).for_each(|i| angle[i] += turn[i]);
        if at[1] < street + 0.03 {
            (at[1], by, turn) = (street + 0.03, [0.; 3], [0.; 3]);
            // (flat)
            let flat = std::f32::consts::FRAC_PI_2;
            angle = match object {
                o if SHARDS.contains(&o) => [flat, angle[1], 0.],
                79..84 | 108.. => [0., angle[1], flat],
                _ => [0., angle[1], 0.],
            };
        }
    }
    Track { object, keys }
}

/// The tower's window as somebody falls out of it: its glass and bars come down round them, all the way to the street.
fn window(whole: &Drawn, street: f32) -> (Thing, Vec<Track>) {
    let (wide, low, high, out) = (4., 1.3, 7., -18.);
    // (the shards twice, the bars, small ones, and crumbs)
    let shards = SHARDS.chain(SHARDS).map(|o| (o, 1.));
    let small = (0..160).map(|n| (SHARDS.start + n % SHARDS.len(), 0.15 + 0.3 * any(n)));
    let all = shards.chain(TUBES.map(|o| (o, 1.))).chain(small);
    let tracks = all.enumerate().map(|(n, (object, size))| {
        let any = |i: usize| any(n * 9 + i);
        let at = [wide * (2. * any(0) - 1.), low + (high - low) * any(1), out - any(2)];
        let by = [0.16 * (any(3) - 0.5), 0.05 - 0.45 * any(4), -0.02 - 0.3 * any(5) * any(5)];
        let turn = [6, 7, 8].map(|i| 0.24 * (any(i) - 0.5));
        thrown(whole, object, size, at, by, turn, street)
    });
    let middle = [0., (low + high) / 2., out - 0.5];
    let wide = [2. * wide, high - low, 3.];
    let crumbs = crumbs(whole, &CRUMBS, 420, middle, wide, [0., -0.14, -0.12], [0.24, 0.44, 0.3], street);
    (Thing { kind: Kind::Pane, at: [0., out], radius: 0., high: 4. }, tracks.chain(crumbs).collect())
}

/// Whether two things are the same in two places, by their first pieces.
fn alike(a: (&Thing, &[Drawn]), b: (&Thing, &[Drawn])) -> bool {
    let by = [b.0.at[0] - a.0.at[0], b.0.at[1] - a.0.at[1]];
    let there = |d: &Drawn| {
        let mut d = d.clone();
        d.matrix[12] += by[0];
        d.matrix[14] += by[1];
        d
    };
    let close = |a: &Drawn, b: &Drawn| {
        a.object == b.object && a.matrix.iter().zip(&b.matrix).all(|(a, b)| (a - b).abs() < 0.03)
    };
    a.1.len() == b.1.len() && a.1.iter().map(there).all(|a| b.1.iter().any(|b| close(&a, b)))
}

/// The objects drawn in each frame, in order.
fn objects(frames: &[Vec<Drawn>]) -> Vec<Vec<usize>> {
    let one = |f: &Vec<Drawn>| {
        let mut all: Vec<usize> = f.iter().map(|d| d.object).collect();
        all.sort_unstable();
        all
    };
    frames.iter().map(one).collect()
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
    /// by object, and by its light and how it is turned in that if that matters
    meshes: HashMap<String, Option<usize>>,
    pictures: HashMap<usize, usize>,
}

impl<'a> Source<'a> {
    fn new(x: &'a Xpr) -> Self {
        Source { x, meshes: HashMap::new(), pictures: HashMap::new() }
    }

    /// An object as a mesh, as it is lit where it is drawn first.
    fn mesh(&mut self, g: &mut Gltf, i: usize, first: &Drawn) -> Result<Option<usize>> {
        let Some(o) = self.x.objects.get(i) else { return Ok(None) };
        let lit = o.materials.iter().any(|m| !m.prelit).then_some(first);
        let near = first.lit.lamps.iter().any(|l| l.fades.is_some());
        let pose = first.matrix.map(|x| (x * 1000.0).round() as i32);
        let key = lit.map_or(i.to_string(), |d| format!("{i} {:?} {:?}", d.lit, &pose[..if near { 16 } else { 12 }]));
        if let Some(&m) = self.meshes.get(&key) {
            return Ok(m);
        }
        let m = object(g, self.x, i, lit, &mut self.pictures)?;
        self.meshes.insert(key, m);
        Ok(m)
    }
}

fn animate(g: &mut Gltf, name: &str, times: &[f32], channels: Vec<(usize, &str, Vec<Vec<f32>>)>, hows: Vec<&str>) {
    if channels.is_empty() {
        return;
    }
    g.add_animation(name, times, channels);
    if let Some(Value::Array(all)) = g.animations.last_mut().map(|a| &mut a["samplers"]) {
        let before = all.len() - hows.len();
        all[before..].iter_mut().zip(hows).for_each(|(s, how)| s["interpolation"] = json!(how));
    }
}

/// The things a stage draws as nodes: still ones, and moving ones with their animation; how many move.
fn things(g: &mut Gltf, sources: &mut [Source; 2], life: &Life) -> Result<usize> {
    let mut points: [Option<usize>; 2] = [None; 2];
    let foggy = life.tracks.iter().filter(|t| t.object < SPARK).any(|t| t.keys.iter().flatten().any(|d| !d.lit.clear));
    // moving smoothly, or coming and going (kept as steps)
    let mut moves = [Vec::new(), Vec::new()];
    let mut moving = 0;
    const STEP: usize = 2;
    for (number, t) in life.tracks.iter().enumerate() {
        // (lens flares and flashes: where the game's own camera puts them)
        if !life.scene && life.facing.get(&t.object).and_then(|f| f.ahead).is_some_and(|far| far < 1.0) {
            continue;
        }
        // (what is there only between two of the steps is left out)
        let Some(first) = t.keys[life.over..].iter().step_by(STEP).flatten().next() else { continue };
        let (name, mesh) = if t.object >= SPARK {
            let snow = t.object == FLAKES;
            let mesh = match points[t.object - SPARK] {
                Some(m) => m,
                None if snow => {
                    let Source { x, pictures, .. } = &mut sources[0];
                    let flake = picture(g, &x.textures, FLAKE, pictures)?;
                    g.add_points("flakes", &life.flakes, [1.0; 4], Some(flake))
                }
                None => g.add_points("spark", &[[0.0; 3]], [1.0, 0.53, 0.0, 1.0], None),
            };
            points[t.object - SPARK] = Some(mesh);
            (if snow { "flakes" } else { "spark" }.into(), mesh)
        } else {
            let of = t.object / EFFECT;
            let i = t.object % EFFECT;
            let Some(mesh) = sources[of].mesh(g, i, first)? else { continue };
            (format!("{}{i:03}", ["object", "effect"][of]), mesh)
        };
        let gone = t.keys[life.over..].iter().any(Option::is_none);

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
                for d in t.keys[life.over..].iter().step_by(STEP) {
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
        let alphas: Vec<f32> = t.keys[life.over..]
            .iter()
            .step_by(STEP)
            .map(|k| k.as_ref().map_or(0.0, |k| (k.alpha * 1000.0).round() / 1000.0))
            .collect();
        if t.keys[life.over..].iter().flatten().any(|k| k.alpha < 1.0) {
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

        if let Some(thing) = life.breaks.get(&number) {
            extras["breaks"] = json!(thing);
        }
        if let Some(set) = life.set {
            extras["set"] = json!(set);
        }
        let still = !gone && t.keys[life.over..].iter().flatten().all(|k| k.matrix == first.matrix);
        moving += usize::from(!still || extras != json!({}));
        let mut node = json!({"name": name, "mesh": mesh});
        // (where only some are in the fog)
        if first.lit.clear && foggy {
            extras["clear"] = json!(1);
        }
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
        let (count, over) = (life.count / STEP, life.over / STEP);
        let seen = placed(&first.matrix);
        for (k, (path, v)) in ["translation", "rotation", "scale"].into_iter().zip(&mut keys).enumerate() {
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
            // (what repeats ends as it begins)
            let mut end = v[if life.set.is_some() { count - 1 } else { 0 }].clone();
            near(&v[count - 1], &mut end);
            v.push(end);
            // (what is not there at first stands in its file as it is first seen: at no size its shape would be lost)
            node[path] = json!(if gone || life.set.is_some() { &seen[k] } else { &v[0] });
        }
        let n = g.add_node(node);
        g.add_root(n);
        for (path, v) in ["translation", "rotation", "scale"].into_iter().zip(keys) {
            if v.iter().any(|x| *x != v[0]) {
                moves[usize::from(gone)].push((n, path, v));
            }
        }
    }
    let times: Vec<f32> = (0..=life.count).step_by(STEP).map(|f| f as f32 / 60.0).collect();
    if let Some(set) = life.set {
        type Channel<'a> = (usize, &'a str, Vec<Vec<f32>>);
        let mut nodes: BTreeMap<usize, Vec<Channel>> = BTreeMap::new();
        for c in moves.into_iter().flatten() {
            nodes.entry(c.0).or_default().push(c);
        }
        for mut channels in nodes.into_values() {
            // only while something happens: from the last key before that to the first after it
            let end = times.len() - 1;
            let same = |a: usize, b: usize| channels.iter().all(|c| c.2[a] == c.2[b]);
            let from = (0..end).find(|&k| !same(0, k + 1)).unwrap_or(0);
            let to = (from..=end).rev().find(|&k| k == 0 || !same(end, k - 1)).unwrap_or(end);
            channels.iter_mut().for_each(|c| c.2 = c.2[from..=to].to_vec());
            // (they fly smoothly until they are gone: only their size goes in steps)
            let hows = channels.iter().map(|c| if c.1 == "scale" { "STEP" } else { "LINEAR" }).collect();
            animate(g, &set.to_string(), &times[from..=to], channels, hows);
        }
        return Ok(moving);
    }
    for (channels, (name, how)) in moves.into_iter().zip([("moving", "LINEAR"), ("coming and going", "STEP")]) {
        let hows = vec![how; channels.len()];
        animate(g, name, &times, channels, hows);
    }
    Ok(moving)
}

/// A stage (or its place below number `part`) as GLB with what the gallery says about it, then its things and the GLB of
/// their pieces; `effects`, `sprites`: the effects' file and its models.
pub struct Staged {
    pub glb: Vec<u8>,
    pub meta: Value,
    pub things: Vec<Smash>,
    pub pieces: Option<Vec<u8>>,
}
pub fn stage(game: &Game, e: &Entry, part: u32, effects: &[u8], sprites: &Xpr) -> Result<Staged> {
    let id = stem(&e.path).trim_start_matches("stg");
    let file = game.disc.entry(e)?;
    let mut x: Xpr = xpr::parse(&file)?;
    let mut life = life(game, id, part, &file, effects, &mut x).with_context(|| format!("the code of {id}"))?;
    let (all, sets, ends) = smashes(game, id, part, &file, effects).with_context(|| format!("the things of {id}"))?;
    for (n, t) in life.tracks.iter().enumerate() {
        let first = t.keys.iter().flatten().next();
        if let Some((i, _)) = ends.iter().find(|e| first.is_some_and(|f| same(f, &e.1))) {
            life.breaks.insert(n, *i);
        }
    }
    let mut g = Gltf::default();
    let mut sources = [&x, sprites].map(Source::new);
    let moving = things(&mut g, &mut sources, &life)?;
    // the sun's glow sticks out of the sky there, which the disc's renderer draws under everything
    for n in g.nodes.iter_mut().filter(|n| id == "be2" && n["name"] == "object141") {
        n["scale"] = json!([2, 2, 2]);
    }
    for i in (0..x.objects.len()).filter(|i| !life.tracks.iter().any(|t| t.object == *i)) {
        if let Some(mesh) = object(&mut g, &x, i, None, &mut sources[0].pictures)? {
            let n = g.add_node(json!({"name": format!("object{i:03}"), "mesh": mesh}));
            g.loose.push(n);
        }
    }
    let props = g.loose.len();
    let title = STAGES.iter().find(|s| s.0 == id).map(|s| s.1);
    let scrolls = g.materials.iter().filter(|m| !m["extras"]["scroll"].is_null()).count();
    let meta =
        json!({"objects": x.objects.len(), "loose": props, "title": title, "moving": moving, "scrolls": scrolls});
    let mut pieces = None;
    if !sets.is_empty() {
        let mut g = Gltf::default();
        let mut sources = [&x, sprites].map(Source::new);
        for (n, tracks) in sets.into_iter().enumerate() {
            let (flakes, facing) = (life.flakes.clone(), life.facing.clone());
            let set = Some(n);
            let life =
                Life { tracks, flakes, facing, scene: false, over: 0, count: PIECES, breaks: BTreeMap::new(), set };
            things(&mut g, &mut sources, &life)?;
        }
        pieces = Some(g.into_glb());
    }
    Ok(Staged { glb: g.into_glb(), meta, things: all, pieces })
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
