//! The pack for OpenKumite, files under `assets/`:
//!
//! ```text
//! manifest.json             {"pack": "doa3", "format": FORMAT, "source", "skipped",
//!                           "common": {"motions", "reactions", "moves"},
//!                           "fighters": [{"id", "name", "voice", "motions", "skeleton", "costumes", "stance",
//!                             "profile": [ten texts, or none], and the fight data of fight.rs}..],
//!                           "arenas": [{"id", "name", "file", "sounds": [{"file", "loop" (s it goes back to from its
//!                           end, or null), "at": [[tick, volume (0: it stops)]]}], after `HEARD` ticks again from
//!                           `AGAIN` on, "floor": {"file", "min": [x, z], "step",
//!                             "depth", "base", "walls": [x, z, x, z, kind].., "start": [x, z], "high", "turn", "blind": {..}},
//!                             "light": {"ambient", "lights": [[toward, colour]..],
//!                               "fog": [colour, [from, to]] or null},
//!                             "falls": {"to": [id].., "damage"} or null}..],
//!                           "pictures": [{"name", "file"}],
//!                           "music": [{"name", "file", "loop" ([from, to] in seconds, or null)}],
//!                           "movies": [{"id" (whose ending, `PROFILED`; "opening", "staff"), "file", "seconds"}]}
//! assets/doa3/fighters/ID.glb   a costume, without motions
//! assets/doa3/motions/NAME.mot  as on the disc; t_A_B.mot: for A's empty numbers, with partner B (`motion::table`)
//! assets/doa3/arenas/ID.glb, ID.floor (heights, u16: see `stage::Floor`), ID.blind (bits: see `sight::Blind`)
//! assets/doa3/pictures/NAME.png
//! assets/doa3/sounds/BANK_NNN.flac, line_NNN.flac (the announcer, what the fighters say)
//! assets/doa3/music/NNN.flac    up to where its loop goes back
//! assets/doa3/movies/ID_NN.m1v  MPEG-1 video as on the disc (`mpeg::Decoder`, `mpeg::PIECE`); ID.pictures: per picture u32 bytes * 4
//!                               + its kind (`mpeg::Kind`); ID.flac its sound
//! ```

use crate::convert::{self, FIGHTERS, Game, STAGES, stem};
use crate::disc::{Entry, Xbe, u16le, u32le};
use crate::{character, fight, motion, mpeg, sight, xpr};
use anyhow::{Context, Result, anyhow, ensure};
use ok_converter_common::io::{Ctx, DiscFile, Sub, Vfs};
use ok_converter_common::psx::{Pcm, flac};
use serde_json::json;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub const FORMAT: u32 = 4;
pub const KIND: &str = "doa3";
/// What a conversion can leave out (`skip`).
pub const OPTIONAL: [&str; 2] = ["music", "movies"];
const PREFIX: &str = "assets/doa3";

/// The game's own order on its select screen's pictures: file prefix, name.
const NAMES: [(&str, &str); 18] = [
    ("kas", "Kasumi"),
    ("kor", "Hitomi"),
    ("gen", "Gen Fu"),
    ("tin", "Tina"),
    ("bay", "Leon"),
    ("jan", "Jann Lee"),
    ("gok", "Christie"),
    ("nin", "Hayate"),
    ("kte", "Ein"),
    ("ryu", "Ryu Hayabusa"),
    ("zac", "Zack"),
    ("sui", "Brad Wong"),
    ("bas", "Bass"),
    ("sam", "Bayman"),
    ("lei", "Leifang"),
    ("hik", "Helena"),
    ("aya", "Ayane"),
    ("bni", "Genra"),
];
/// The menus' and the fight's pictures: what `pictures` names them (and a number behind it), under `dat/sprite`.
const PICTURES: [(&str, &str); 9] = [
    ("base", "base"),
    ("demo", "demo"),
    ("cmn", "select/cmn"),
    ("mod", "select/cmn/mod_sel"),
    ("chr", "select/cmn/chr_sel"),
    ("stg", "select/cmn/stg_sel"),
    ("game", "game"),
    ("the", "select/cmn/theater"),
    ("team", "result/team"),
];
/// Each fighter's own, `NAMES` order: their name as the fight shows it is the first one there.
const PLATES: [&str; 18] = [
    "kasumi", "koryu", "genfu", "tina", "leon", "jannlee", "gokei", "ninja", "ein", "hayabusa", "zack", "suiken",
    "bass", "sambo", "leifang", "helena", "ayane", "bosnin",
];
/// Ten texts for each of these: nationality, sex, birthday, blood type, height and weight, sizes, style, occupation,
/// food, hobby. (Genra has none)
const PROFILES: u32 = 0x368da0;
const PROFILED: [&str; 17] = [
    "kas", "ryu", "kor", "zac", "gen", "sui", "tin", "bas", "bay", "sam", "jan", "lei", "gok", "hik", "nin", "aya",
    "kte",
];

/// Places below others, drawn from the same files: id, name, stage, its part.
const LOWER: [(&str, &str, &str, u32); 8] = [
    ("cas1", "Lorelei (Roof)", "cas", 1),
    ("cas2", "Lorelei (Terrace)", "cas", 2),
    ("cas3", "Lorelei (Courtyard)", "cas", 3),
    ("cas4", "Lorelei (Hall)", "cas", 4),
    ("hon1", "DOATEC HK (Laboratory)", "hon", 1),
    ("hl21", "Lost World (Lower)", "hl2", 1),
    ("hl22", "Lost World (Falls)", "hl2", 2),
    ("jc32", "Azuchi (Statues)", "jc3", 2),
];
/// Who goes over an edge falls from .. to one of .. and loses so much (0x2036A8, 0xA59F0). Lorelei's landings: 0x203720
/// on the roof, 0x203750 in the courtyard; the terrace lies below the roof's other edge.
const FALLS: [(&str, &[&str], u32); 9] = [
    ("cas", &["cas1"], 30),
    ("cas1", &["cas3", "cas2"], 40),
    ("cas2", &["cas3"], 40),
    ("cas3", &["cas4"], 40),
    ("hon", &["hon1", "hn2"], 50),
    ("hil", &["hl21", "hl22"], 40),
    ("jc2", &["jc3"], 30),
    // (from roof to roof: 0xD3BCD)
    ("jc3", &["jc32"], 30),
    ("jc32", &["jc3"], 30),
];

fn profile(exe: &Xbe, id: &str) -> Result<Vec<String>> {
    let Some(i) = PROFILED.iter().position(|p| *p == id) else { return Ok(vec![]) };
    let list = exe.at(PROFILES + 40 * i as u32)?;
    (0..10)
        .map(|k| {
            let text = exe.at(u32le(list, 4 * k))?;
            let text = &text[..text.iter().take(80).position(|&c| c == 0).context("a text without an end")?];
            // (their own letters: this is the one that is not ASCII)
            Ok(String::from_utf8_lossy(text).replace('[', "é"))
        })
        .collect()
}

/// A movie of the disc, and what the manifest says of it.
fn movie(game: &Game, id: &str, name: &str, out: &dyn Vfs) -> Result<serde_json::Value> {
    let &(at, size) = game.disc.files.get(name).context("the disc does not have it")?;
    let mut parts = mpeg::Demux::default();
    let (mut list, mut piece, mut files) = (vec![], vec![], 0);
    let mut write = |piece: &mut Vec<u8>| {
        files += 1;
        out.write(&format!("movies/{id}_{:02}.m1v", files - 1), &std::mem::take(piece))
    };
    // (some have hundreds of megabytes: never all of it at once)
    let step = mpeg::PIECE as u64;
    for from in (0..size).step_by(mpeg::PIECE) {
        parts.feed(&game.disc.read(at + from, step.min(size - from))?)?;
        let (pictures, video) = parts.take(from + step >= size)?;
        let mut at = 0;
        for (n, kind) in pictures {
            let one = &video[at..at + n as usize];
            if !piece.is_empty() && piece.len() + one.len() > mpeg::PIECE {
                write(&mut piece)?;
            }
            piece.extend_from_slice(one);
            at += one.len();
            list.extend((n << 2 | kind as u32).to_le_bytes());
        }
    }
    ensure!(!piece.is_empty(), "no video");
    write(&mut piece)?;
    out.write(&format!("movies/{id}.pictures"), &list)?;
    let pcm = adx(&parts.sound)?.0;
    // (its head names twice as many pictures a second as there are: what the sound lasts is right)
    let seconds = pcm.samples.len() as f64 / f64::from(pcm.channels) / f64::from(pcm.rate);
    out.write(&format!("movies/{id}.flac"), &flac(&pcm)?)?;
    Ok(json!({"id": id, "file": format!("{KIND}/movies/{id}"), "seconds": seconds}))
}

/// The effects' pictures on one sheet, 512 x 832: a row of 4 of dust (each 2 x 2), a row of 8 small ones (dust, 6
/// bursts, a drop), 5 rows of 4 of a splash.
fn sheet(x: &xpr::Xpr) -> Result<xpr::Texture> {
    let (width, height) = (512, 832);
    let mut rgba = vec![0; 4 * width * height];
    let rows = [(0, 128, vec![41, 42, 43, 44]), (128, 64, vec![115, 109, 110, 111, 112, 113, 114, 50])];
    let rows =
        rows.into_iter().chain((0..5).map(|r| (192 + 128 * r, 128, (18 + 4 * r..(22 + 4 * r).min(35)).collect())));
    for (top, size, all) in rows {
        for (k, i) in all.into_iter().enumerate() {
            let t = x.textures.get(i).filter(|t| (t.width, t.height) == (size, size)).context("an effect's picture")?;
            for (y, line) in t.rgba.chunks_exact(4 * size).enumerate() {
                let at = 4 * ((top + y) * width + k * size);
                rgba[at..at + line.len()].copy_from_slice(line);
            }
        }
    }
    Ok(xpr::Texture { width, height, rgba, translucent: true, alpha: true })
}

/// `f` of each item, on `jobs` threads (1: this one), in order; the first error ends it. The readers index the
/// disc's data directly, so a panic in them is an error too.
fn each<T: Sync, R: Send>(jobs: usize, items: &[T], f: impl Fn(&T) -> Result<R> + Sync) -> Result<Vec<R>> {
    let next = AtomicUsize::new(0);
    let work = || -> Result<Vec<(usize, R)>> {
        let mut done = Vec::new();
        loop {
            let n = next.fetch_add(1, Relaxed);
            let Some(item) = items.get(n) else { return Ok(done) };
            let r = catch_unwind(AssertUnwindSafe(|| f(item))).unwrap_or_else(|_| Err(anyhow!("unexpected data")));
            if r.is_err() {
                next.store(items.len(), Relaxed);
            }
            done.push((n, r?));
        }
    };
    let mut all = if jobs <= 1 {
        work()?
    } else {
        std::thread::scope(|s| {
            let threads: Vec<_> = (0..jobs).map(|_| s.spawn(work)).collect();
            let each = threads.into_iter().map(|t| t.join().unwrap_or_else(|_| Err(anyhow!("a thread stopped"))));
            each.collect::<Result<Vec<_>>>()
        })?
        .into_iter()
        .flatten()
        .collect()
    };
    all.sort_by_key(|r| r.0);
    Ok(all.into_iter().map(|r| r.1).collect())
}

/// CRI ADX, and the samples its loop goes from and to.
fn adx(d: &[u8]) -> Result<(Pcm, Option<[usize; 2]>)> {
    ensure!(d.len() > 0x34 && d[0] == 0x80 && d[4..7] == [3, 18, 4], "not ADX");
    let be16 = |o: usize| usize::from(u16::from_be_bytes([d[o], d[o + 1]]));
    let be32 = |o: usize| be16(o) << 16 | be16(o + 2);
    let (from, n, rate, count, cut) = (be16(2) + 4, usize::from(d[7]), be32(8), be32(12), be16(16));
    ensure!(
        (1..=2).contains(&n) && matches!(d[18], 3 | 4) && d[19] & 8 == 0 && rate > 0,
        "ADX of a kind not known here"
    );
    let root = std::f64::consts::SQRT_2;
    let (a, b) = (root - (std::f64::consts::TAU * cut as f64 / rate as f64).cos(), root - 1.0);
    let c = (a - ((a + b) * (a - b)).max(0.0).sqrt()) / b;
    let (k1, k2) = ((c * 8192.0) as i32, (c * c * -4096.0) as i32);
    let mut samples = vec![0i16; count.div_ceil(32) * 32 * n];
    let mut last = [[0i32; 2]; 2];
    let mut have = 0;
    for (i, f) in
        d.get(from..).context("ADX without data")?.as_chunks::<18>().0.iter().enumerate().take(samples.len() / 32)
    {
        let (ch, block) = (i % n, i / n);
        let scale = i32::from(u16::from_be_bytes([f[0], f[1]]));
        if scale & 0x8000 != 0 {
            break; // the end mark
        }
        for (k, v) in f[2..].iter().flat_map(|b| [*b as i8 >> 4, (*b << 4) as i8 >> 4]).enumerate() {
            let [h1, h2] = last[ch];
            let s = (i32::from(v) * (scale + 1) + ((k1 * h1 + k2 * h2) >> 12)).clamp(-32768, 32767);
            last[ch] = [s, h1];
            samples[(block * 32 + k) * n + ch] = s as i16;
        }
        have = block * 32 + 32;
    }
    let have = have.min(count);
    samples.truncate(have * n);
    let l = if d[18] == 3 { 0x18 } else { 0x24 };
    let turn = (from >= l + 26 && be32(l) == 1).then(|| [be32(l + 4), be32(l + 12)]);
    Ok((Pcm { rate: rate as u32, channels: n as u16, samples }, turn.filter(|r| r[0] < r[1] && r[1] <= have)))
}

/// A clip of a `.wva` bank: u32 size, a WAVEFORMATEX, its data at +0x20. Xbox ADPCM: per channel 4 bytes (a sample, the
/// step's index), then 64 samples of 4 bits, 8 of a channel at a time.
///
/// At +0x18 where it turns back from and to, in samples: none, 0.
fn clip(d: &[u8], at: usize) -> Result<Pcm> {
    const STEP: [i32; 89] = {
        // (the IMA table)
        [
            7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88,
            97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658,
            724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660,
            4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818,
            18500, 20350, 22385, 24623, 27086, 29794, 32767,
        ]
    };
    const TURN: [i32; 8] = [-1, -1, -1, -1, 2, 4, 6, 8];
    let head = d.get(at..at + 0x20).context("a clip past the end")?;
    let data = d.get(at + 0x20..at + 0x20 + u32le(head, 0) as usize).context("a clip past the end")?;
    let (kind, n, rate) = (u16le(head, 4), usize::from(u16le(head, 6)), u32le(head, 8));
    ensure!((1..=2).contains(&n) && matches!(kind, 1 | 0x69), "sound format 0x{kind:x}");
    if kind == 1 {
        return Ok(Pcm {
            rate,
            channels: n as u16,
            samples: data.as_chunks::<2>().0.iter().map(|b| u16le(b, 0) as i16).collect(),
        });
    }
    let mut samples = Vec::with_capacity(data.len() * 2);
    for block in data.chunks_exact(36 * n) {
        let start = samples.len();
        samples.resize(start + 64 * n, 0i16);
        for c in 0..n {
            let (mut v, mut i) = (i32::from(u16le(block, 4 * c) as i16), i32::from(block[4 * c + 2]).min(88));
            for k in 0..64 {
                let b = block[4 * n + (k / 8 * n + c) * 4 + k % 8 / 2];
                let x = i32::from(if k % 2 == 0 { b & 15 } else { b >> 4 });
                let step = STEP[i as usize];
                let by = (step >> 3) + (x & 1) * (step >> 2) + (x >> 1 & 1) * (step >> 1) + (x >> 2 & 1) * step;
                v = (if x & 8 != 0 { v - by } else { v + by }).clamp(-32768, 32767);
                i = (i + TURN[(x & 7) as usize]).clamp(0, 88);
                samples[start + k * n + c] = v as i16;
            }
        }
    }
    Ok(Pcm { rate, channels: n as u16, samples })
}

/// The clips of a bank; how many.
fn bank(game: &Game, e: &Entry, out: &dyn Vfs) -> Result<usize> {
    let d = game.disc.entry(e)?;
    let count = u32le(&d, 0) as usize;
    ensure!(4 + 4 * count <= d.len(), "a bad clip count");
    let mut n = 0;
    for i in 0..count {
        let at = u32le(&d, 4 + 4 * i) as usize;
        if at != 0 {
            out.write(&format!("sounds/{}_{i:03}.flac", stem(&e.path)), &flac(&clip(&d, at)?)?)?;
            n += 1;
        }
    }
    Ok(n)
}

/// So many ticks of an arena's sounds are written down, and which of them come again then.
pub const HEARD: u32 = 2400;
pub const AGAIN: u32 = 600;

/// The bank of an arena; one without is heard with that of the place it belongs to.
fn own_bank(game: &Game, id: &str) -> Result<Vec<u8>> {
    let read = |id: &str| game.read(&format!("sound/env_se/env_{id}.wva"));
    read(id).or_else(|e| PLACES.iter().find(|p| id.starts_with(p.0)).map_or(Err(e), |p| read(p.1)))
}
const PLACES: [(&str, &str); 5] = [("hn", "hon"), ("hon", "hon"), ("jc", "jcs"), ("hl", "hil"), ("be", "bea")];

/// An arena's own sounds: what goes on by itself, not what the fighters break or fall into.
fn ambience(game: &Game, e: &Entry, part: u32, effects: &[u8], out: &dyn Vfs) -> Result<Vec<serde_json::Value>> {
    let id = stem(&e.path).trim_start_matches("stg");
    // (the disc has none for some)
    let Ok(d) = own_bank(game, id) else { return Ok(vec![]) };
    let count = u32le(&d, 0) as usize;
    ensure!(4 + 4 * count <= d.len(), "a bad clip count");
    let mut clips = Vec::new();
    for i in 0..count {
        let at = u32le(&d, 4 + 4 * i) as usize;
        clips.push(if at == 0 { None } else { Some((clip(&d, at)?, u32le(&d, at + 0x18), u32le(&d, at + 0x1c))) });
    }
    let frames = |c: &Option<(Pcm, u32, u32)>| match c {
        Some((_, _, 1..)) => u32::MAX,
        Some((p, ..)) => (p.samples.len() / usize::from(p.channels)) as u32 * 60 / p.rate,
        None => 0,
    };
    let heard = convert::sounds(game, e, part, effects, clips.iter().map(frames).collect(), HEARD as usize)?;
    let mut all = Vec::new();
    for (i, c) in clips.into_iter().enumerate() {
        let Some((mut pcm, from, to)) = c else { continue };
        let mut at: Vec<(u32, f32)> = Vec::new();
        // (Genra's stage: what goes with the moves is not heard without them)
        for h in heard.iter().filter(|h| h.clip as usize == i && (id != "bos" || to > 0)) {
            let v = h.volume.clamp(0., 1.);
            match at.last_mut() {
                // (from several places at once, or stopped to begin anew)
                Some(a) if a.0 == h.tick => a.1 = v,
                // (on already)
                Some(a) if to > 0 && a.1 == v => {}
                _ => at.push((h.tick, v)),
            }
        }
        if at.iter().all(|a| a.1 == 0.) {
            continue;
        }
        if to > 0 {
            pcm.samples.truncate(to as usize * usize::from(pcm.channels));
        }
        let back = (to > 0).then(|| f64::from(from) / f64::from(pcm.rate));
        let file = format!("sounds/env_{id}_{i:03}.flac");
        out.write(&file, &flac(&pcm)?)?;
        all.push(json!({"file": format!("{KIND}/{file}"), "loop": back, "at": at}));
    }
    Ok(all)
}

/// What stands in an arena by itself, and what becomes of it when somebody is thrown at it.
fn things(game: &Game, id: &str, all: &[convert::Smash], out: &dyn Vfs) -> Result<Vec<serde_json::Value>> {
    let own = own_bank(game, id);
    let one = |s: &convert::Smash| {
        let mut heard = vec![];
        for h in &s.heard {
            let Ok(d) = &own else { break };
            let i = h.clip as usize;
            if i >= u32le(d, 0) as usize || u32le(d, 4 + 4 * i) == 0 {
                continue;
            }
            let file = format!("sounds/thing_{id}_{i:03}.flac");
            out.write(&file, &flac(&clip(d, u32le(d, 4 + 4 * i) as usize)?)?)?;
            heard.push(json!([format!("{KIND}/{file}"), h.volume.clamp(0., 1.), h.tick]));
        }
        let t = s.thing;
        Ok(
            json!({"kind": t.kind as u8, "at": t.at, "radius": t.radius, "high": t.high, "breaks": s.breaks, "pieces": s.pieces, "sounds": heard}),
        )
    };
    all.iter().map(one).collect()
}

/// Whether a fighter's model is one of the costumes to fight in.
fn wears(file: &str) -> bool {
    // (kas10 is no costume: an undressed figure of a scene of the story)
    file != "kas10" && NAMES.iter().any(|n| file.starts_with(n.0))
}

/// Writes the pack of the disc `src`, in place of an earlier one, without the parts `skip` names.
pub fn convert(ctx: &Ctx, src: &dyn DiscFile, skip: &[&str]) -> Result<()> {
    if let Some(s) = skip.iter().find(|s| !OPTIONAL.contains(s)) {
        return Err(anyhow!("cannot leave out {s:?}; the parts that can be are {OPTIONAL:?}"));
    }
    let game = &Game::open(src)?;
    ctx.out.remove_all("manifest.json")?;
    ctx.out.remove_all(PREFIX)?;
    let out = &Sub { inner: ctx.out, prefix: PREFIX.into() };

    // (the test stages and the movie's are no arenas)
    // (cs2 is a scene of the story)
    let stages: Vec<&Entry> = convert::stage_files(game)
        .into_iter()
        .filter(|e| !["tst", "ts2", "wal", "tgs", "cs2", "hl2"].contains(&stem(&e.path).trim_start_matches("stg")))
        .collect();
    let lower = LOWER.iter().map(|&(id, name, from, part)| {
        let e = convert::stage_files(game).into_iter().find(|e| stem(&e.path).trim_start_matches("stg") == from);
        Ok((e.with_context(|| format!("no {from}"))?, id, name, part))
    });
    let stages = stages.into_iter().map(|e| {
        let id = stem(&e.path).trim_start_matches("stg");
        let name = match id {
            "hn3" => "DOATEC HK",
            "jc4" => "Azuchi",
            _ => STAGES.iter().find(|s| s.0 == id).map_or(id, |s| s.1),
        };
        Ok((e, id, name.trim_start_matches("Tag: "), 0))
    });
    let stages = stages.chain(lower).collect::<Result<Vec<_>>>()?;
    let effects = game.read(convert::EFFECTS)?;
    let sprites = xpr::parse(&effects)?;
    // (each takes up to 400 MB)
    let arenas = each(ctx.jobs.min(4), &stages, |&(e, id, name, part)| {
        let staged = convert::stage(game, e, part, &effects, &sprites).with_context(|| id.to_string())?;
        let (glb, meta) = (staged.glb, staged.meta);
        let file = format!("arenas/{id}.glb");
        out.write(&file, &glb)?;
        let (mut f, light) = convert::floor(game, e, part, &effects).with_context(|| id.to_string())?;
        if id == "snw" {
            sight::snow(&glb, &mut f)?;
        }
        let blind = sight::blind(&glb, &f)?;
        let seen = format!("arenas/{id}.blind");
        out.write(&seen, &blind.bits)?;
        let heights = format!("arenas/{id}.floor");
        out.write(&heights, &f.heights.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>())?;
        let walls: Vec<_> = f.walls.iter().map(|(w, kind)| json!([w[0], w[1], w[2], w[3], kind])).collect();
        let falls = FALLS.iter().find(|f| f.0 == id).map(|f| json!({"to": f.1, "damage": f.2}));
        ctx.log(&format!("arena {id}: {}", meta["triangles"]));
        let pieces = format!("arenas/{id}.pieces.glb");
        if let Some(glb) = &staged.pieces {
            out.write(&pieces, glb)?;
        }
        let pieces = staged.pieces.is_some().then(|| format!("{KIND}/{pieces}"));
        let things = things(game, id, &staged.things, out).with_context(|| format!("{id}'s things"))?;
        let sounds = ambience(game, e, part, &effects, out).with_context(|| format!("{id}'s sounds"))?;
        Ok(json!({"id": id, "name": name, "falls": falls, "sounds": sounds, "things": things, "pieces": pieces,
            "light": {"ambient": light.ambient, "lights": light.lights, "fog": light.fog}, "file": format!("{KIND}/{file}"), "floor": {
            "file": format!("{KIND}/{heights}"), "min": f.min, "step": f.step, "depth": f.depth, "base": f.base,
            "walls": walls, "start": f.start, "high": f.high, "turn": f.turn,
            "blind": {"file": format!("{KIND}/{seen}"), "min": blind.min, "step": sight::CELL, "side": blind.side}}}))
    })?;

    let costumes: Vec<&Entry> = convert::costumes(game).into_iter().filter(|e| wears(stem(&e.path))).collect();
    each(ctx.jobs, &costumes, |e| {
        let (glb, _) = convert::costume(game, e, false).with_context(|| e.path.clone())?;
        out.write(&format!("fighters/{}.glb", stem(&e.path)), &glb)
    })?;
    let motions = |name: &str| -> Result<String> {
        let file = format!("motions/{name}.mot");
        out.write(&file, &game.read(&format!("bin/{name}.mot"))?)?;
        Ok(format!("{KIND}/{file}"))
    };
    let fighters = each(ctx.jobs, &NAMES, |&(id, name)| {
        let &(_, skeleton, file, voice) = FIGHTERS.iter().find(|f| f.0 == id).context("an unknown fighter")?;
        // (one is spelled in full there)
        let bin = if file == "leifan" { "leifang" } else { file };
        let mut v = fight::fighter(&game.read(&format!("bin/{bin}.bin"))?).with_context(|| name.to_string())?;
        v["id"] = json!(id);
        v["name"] = json!(name);
        v["voice"] = json!(format!("voice_{voice}"));
        v["motions"] = json!(motions(file)?);
        (v["weight"], v["song"], v["cries"]) = {
            let (weight, song, cries) = fight::person(&game.exe, skeleton)?;
            (json!(weight), json!(song), json!(cries))
        };
        v["walled"] = json!(fight::walled(&game.exe, skeleton)?);
        let mut paired = Vec::new();
        for p in fight::paired(&game.exe, skeleton)? {
            let with = p.with.and_then(|w| FIGHTERS.iter().find(|f| f.1 == w)).map(|f| f.0);
            let file = p.file.as_deref().map(motions).transpose()?;
            paired.push(json!({"from": p.from, "with": with, "act": p.act, "mate": p.mate, "apart": p.apart,
                "motions": file, "then": p.then}));
        }
        v["paired"] = json!(paired);
        let own = game.read(&format!("bin/{file}.mot"))?;
        let own = motion::table(&own, false);
        // (an empty slot points at the first motion)
        let heads = v["heads"].clone();
        let there = |n: u64| {
            let n = heads[n.to_string()][0][1].as_u64().unwrap_or(n);
            own.get(n as usize).is_some_and(|m| n == 0 || m.1 != own[0].1)
        };
        v["aid"] = json!(fight::aid(&game.exe, skeleton, &v, there)?);
        let acts = v["actions"].clone();
        let shows = fight::shows(&game.exe, skeleton, |n| {
            acts[usize::from(n)][0].as_u64().is_some_and(|m| m != 0 && there(m))
        })?;
        for (name, list) in ["intros", "wins"].into_iter().zip(shows) {
            let known = |w: usize| FIGHTERS.iter().find(|f| f.1 == w && NAMES.iter().any(|n| n.0 == f.0)).map(|f| f.0);
            let one = |s: fight::Show| {
                // (somebody who is not in the game is nobody's foe)
                let foe = s.foe.map(known);
                (foe != Some(None))
                    .then(|| json!({"act": s.act, "foe": foe.flatten(), "text": s.text, "shots": s.shots}))
            };
            v[name] = list.into_iter().filter_map(one).collect();
        }
        v["head"] = json!(fight::head(&game.exe, skeleton)?);
        v["profile"] = json!(profile(&game.exe, id)?);
        v["skeleton"] = json!(character::skeleton(&game.exe, skeleton)?);
        let own = costumes.iter().map(|e| stem(&e.path)).filter(|c| c.starts_with(id));
        v["costumes"] = own.map(|c| format!("{KIND}/fighters/{c}.glb")).collect();
        Ok(v)
    })?;
    ctx.log(&format!("fighters: {} in {} costumes", fighters.len(), costumes.len()));
    let mut common = fight::common(&game.exe, &game.read("bin/anime_cm.bin")?)?;
    common["motions"] = json!(motions("comon")?);

    let voices = |s: &str| s == "fight_se" || fighters.iter().any(|f| f["voice"] == s);
    let banks: Vec<&Entry> = game.files.iter().filter(|e| e.path.ends_with(".wva") && voices(stem(&e.path))).collect();
    let sounds = each(ctx.jobs, &banks, |e| bank(game, e, out).with_context(|| e.path.clone()))?;
    ctx.log(&format!("sounds: {}", sounds.iter().sum::<usize>()));

    // (up to 32 the announcer's, then what the fighters say: a script names 0x8000 + its number)
    each(ctx.jobs, &game.disc.afs("voice.afs", None)?, |e| {
        let d = game.disc.entry(e)?;
        if d.first() != Some(&0x80) {
            return Ok(()); // (numbers without a line)
        }
        out.write(&format!("sounds/line_{}.flac", e.path), &flac(&adx(&d)?.0)?)
    })?;

    let sprite = |folder: &str| -> Result<xpr::Xpr> {
        let path = format!("dat/sprite/{folder}/sprite.xpr");
        let e = game.files.iter().find(|e| e.path == path).with_context(|| format!("no {path}"))?;
        xpr::parse(&game.disc.entry(e)?)
    };
    let mut pictures = vec![];
    let mut picture = |name: String, t: &xpr::Texture| -> Result<()> {
        let file = format!("pictures/{name}.png");
        out.write(&file, &xpr::png(t)?)?;
        pictures.push(json!({"name": name, "file": format!("{KIND}/{file}")}));
        Ok(())
    };
    for (name, folder) in PICTURES {
        for (i, t) in sprite(folder)?.textures.iter().enumerate() {
            picture(format!("{name}{i}"), t)?;
        }
    }
    for (i, folder) in PLATES.iter().enumerate() {
        let x = sprite(&format!("game/char/{folder}"))?;
        picture(format!("plate{i}"), x.textures.first().context("no name")?)?;
    }

    out.write("pictures/effects.png", &xpr::png(&sheet(&sprites)?)?)?;
    pictures.push(json!({"name": "effects", "file": format!("{KIND}/pictures/effects.png")}));

    let mut music = Vec::new();
    if !skip.contains(&"music") {
        music = each(ctx.jobs, &game.disc.afs("bgm.afs", None)?, |e| {
            let (mut pcm, turn) = adx(&game.disc.entry(e)?).with_context(|| format!("song {}", e.path))?;
            // (a player goes back at the file's end; some have a little after their loop)
            if let Some([_, end]) = turn {
                pcm.samples.truncate(end * usize::from(pcm.channels));
            }
            let file = format!("music/{}.flac", e.path);
            out.write(&file, &flac(&pcm)?)?;
            let turn = turn.map(|t| t.map(|s| s as f64 / f64::from(pcm.rate)));
            Ok(json!({"name": e.path, "file": format!("{KIND}/{file}"), "loop": turn}))
        })?;
        ctx.log(&format!("music: {}", music.len()));
    }
    let mut movies = Vec::new();
    if !skip.contains(&"movies") {
        let of = |id: &str| FIGHTERS.iter().find(|f| f.0 == id).map(|f| format!("mv_{}.sfd", f.3));
        let endings = PROFILED.iter().filter(|id| **id != "kte").filter_map(|id| Some((*id, of(id)?)));
        let all = endings.chain([("opening", "ninja.sfd".into()), ("staff", "mv_st.sfd".into())]);
        // (one after the other: each is some hundred megabytes)
        for (id, name) in all {
            movies.push(movie(game, id, &name, out).with_context(|| format!("movie {name}"))?);
        }
        ctx.log(&format!("movies: {}", movies.len()));
    }
    // last: a pack with a manifest is a whole one
    let manifest = json!({
        "pack": KIND, "format": FORMAT, "source": {"image": src.name(), "release": "USA"}, "common": common,
        "fighters": fighters, "arenas": arenas, "pictures": pictures, "music": music, "movies": movies,
        "skipped": skip,
    });
    ctx.out.write("manifest.json", &serde_json::to_vec(&manifest)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_keep_order_and_report_what_fails() {
        let items: Vec<usize> = (0..50).collect();
        for jobs in [1, 4] {
            assert_eq!(each(jobs, &items, |n| Ok(n * 2)).unwrap(), (0..50).map(|n| n * 2).collect::<Vec<_>>());
            assert!(each(jobs, &items, |n| if *n == 7 { Err(anyhow!("bad")) } else { Ok(*n) }).is_err());
            assert!(each(jobs, &items, |n| Ok([1, 2][*n])).is_err());
        }
    }

    #[test]
    fn adpcm_steps_up_and_down() {
        let mut d = vec![0u8; 0x20 + 36];
        d[0] = 36;
        (d[4], d[6]) = (0x69, 1);
        d[8..12].copy_from_slice(&22050u32.to_le_bytes());
        (d[0x20], d[0x24]) = (100, 0xf7); // from 100: the largest step up, then down
        let p = clip(&d, 0).unwrap();
        // 7 -> up by 0+1+3+7 = 11, the index 8: step 16, down by 2+4+8+16 = 30
        assert_eq!((p.rate, p.samples.len(), &p.samples[..2]), (22050, 64, &[111i16, 81][..]));
        assert!(clip(&d, 4).is_err());
    }

    #[test]
    fn adx_blocks() {
        let mut d = vec![0x80, 0, 0, 0x34, 3, 18, 4, 1];
        d.extend(48000u32.to_be_bytes());
        d.extend(3u32.to_be_bytes());
        d.extend([0x01, 0xf4, 3, 0]);
        d.resize(0x38, 0);
        d.extend([0, 9, 0x1f, 0x10]); // scale 10: 1, -1, 1
        d.resize(0x38 + 18, 0);
        assert_eq!(adx(&d).unwrap().0.samples, [10, 8, 16]);
    }
}
