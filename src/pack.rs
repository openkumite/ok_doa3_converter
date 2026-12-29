//! The pack for OpenKumite, files under `assets/`:
//!
//! ```text
//! manifest.json             {"pack": "doa3", "format": FORMAT, "source", "skipped",
//!                           "common": {"motions", "reactions", "moves"},
//!                           "fighters": [{"id", "name", "voice", "motions", "skeleton", "costumes", "stance",
//!                             and the fight data of fight.rs}..],
//!                           "arenas": [{"id", "name", "file", "floor": {"file", "min": [x, z], "step",
//!                             "depth", "base", "walls": [x, z, x, z, kind].., "start": [x, z], "high", "turn"}}..], "pictures": [{"name", "file"}],
//!                           "music": [{"name", "file", "loop" ([from, to] in seconds, or null)}]}
//! assets/doa3/fighters/ID.glb   a costume, without motions
//! assets/doa3/motions/NAME.mot  as on the disc
//! assets/doa3/arenas/ID.glb, ID.floor (heights, u16: see `stage::Floor`)
//! assets/doa3/pictures/NAME.png
//! assets/doa3/sounds/BANK_NNN.flac, assets/doa3/music/NNN.flac
//! ```

use crate::convert::{self, FIGHTERS, Game, STAGES, stem};
use crate::disc::{Entry, u16le, u32le};
use crate::{character, fight, xpr};
use anyhow::{Context, Result, anyhow, ensure};
use ok_converter_common::io::{Ctx, DiscFile, Sub, Vfs};
use ok_converter_common::psx::{Pcm, flac};
use serde_json::json;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub const FORMAT: u32 = 1;
pub const KIND: &str = "doa3";
/// What a conversion can leave out (`skip`).
pub const OPTIONAL: [&str; 1] = ["music"];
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
/// Pictures: name, file, which of its textures.
const PICTURES: [(&str, &str, usize); 3] = [
    ("faces0", "dat/sprite/select/cmn/chr_sel", 0),
    ("faces1", "dat/sprite/select/cmn/chr_sel", 1),
    ("faces2", "dat/sprite/select/cmn/chr_sel", 2),
];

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
    // shortcut: cs2 and hl2 are only fallen into, and the game moves its world there (0x1033e0): without that they show
    // the stage above. Add them with falls from stage to stage.
    let stages: Vec<&Entry> = convert::stage_files(game)
        .into_iter()
        .filter(|e| !["tst", "ts2", "wal", "tgs", "cs2", "hl2"].contains(&stem(&e.path).trim_start_matches("stg")))
        .collect();
    let effects = game.read(convert::EFFECTS)?;
    let sprites = xpr::parse(&effects)?;
    // (each runs the game's own code in a memory of 64 MB)
    let arenas = each(ctx.jobs.min(6), &stages, |e| {
        let id = stem(&e.path).trim_start_matches("stg");
        let (glb, meta) = convert::stage(game, e, &effects, &sprites).with_context(|| id.to_string())?;
        let file = format!("arenas/{id}.glb");
        out.write(&file, &glb)?;
        let f = convert::floor(game, e, &effects).with_context(|| id.to_string())?;
        let heights = format!("arenas/{id}.floor");
        out.write(&heights, &f.heights.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>())?;
        let walls: Vec<_> = f.walls.iter().map(|(w, kind)| json!([w[0], w[1], w[2], w[3], kind])).collect();
        let name = match id {
            "hn3" => "DOATEC HK",
            "jc4" => "Azuchi",
            _ => STAGES.iter().find(|s| s.0 == id).map_or(id, |s| s.1),
        };
        ctx.log(&format!("arena {id}: {}", meta["triangles"]));
        Ok(json!({"id": id, "name": name.trim_start_matches("Tag: "), "file": format!("{KIND}/{file}"), "floor": {
            "file": format!("{KIND}/{heights}"), "min": f.min, "step": f.step, "depth": f.depth, "base": f.base,
            "walls": walls, "start": f.start, "high": f.high, "turn": f.turn}}))
    })?;

    let costumes: Vec<&Entry> =
        convert::costumes(game).into_iter().filter(|e| NAMES.iter().any(|n| stem(&e.path).starts_with(n.0))).collect();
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

    let pictures = each(1, &PICTURES, |&(name, folder, i)| {
        let e = game.files.iter().find(|e| e.path.starts_with(folder) && e.path.ends_with(".xpr")).context(folder)?;
        let x = xpr::parse(&game.disc.entry(e)?)?;
        let file = format!("pictures/{name}.png");
        out.write(&file, &xpr::png(x.textures.get(i).context("a missing picture")?)?)?;
        Ok(json!({"name": name, "file": format!("{KIND}/{file}")}))
    })?;

    let mut music = Vec::new();
    if !skip.contains(&"music") {
        music = each(ctx.jobs, &game.disc.afs("bgm.afs", None)?, |e| {
            let (pcm, turn) = adx(&game.disc.entry(e)?).with_context(|| format!("song {}", e.path))?;
            let file = format!("music/{}.flac", e.path);
            out.write(&file, &flac(&pcm)?)?;
            let turn = turn.map(|t| t.map(|s| s as f64 / f64::from(pcm.rate)));
            Ok(json!({"name": e.path, "file": format!("{KIND}/{file}"), "loop": turn}))
        })?;
        ctx.log(&format!("music: {}", music.len()));
    }
    // last: a pack with a manifest is a whole one
    let manifest = json!({
        "pack": KIND, "format": FORMAT, "source": {"image": src.name(), "release": "USA"}, "common": common,
        "fighters": fighters, "arenas": arenas, "pictures": pictures, "music": music, "skipped": skip,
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
