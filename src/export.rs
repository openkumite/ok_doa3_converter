//! The disc's files into modern formats and the gallery's `manifest.json`, on all cores and with ffmpeg (feature `cli`).

use crate::convert::{EFFECTS, Game, costume, costumes, stage, stage_files, stem};
use crate::disc::{Entry, u16le, u32le};
use crate::xpr;
use anyhow::{Context, Result, bail, ensure};
use ok_converter_common::io::{StdFs, Vfs};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;

pub struct Out {
    dir: StdFs,
    assets: Mutex<Vec<Value>>,
    pub errors: Mutex<Vec<String>>,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Out {
    fn write(&self, rel: &str, data: &[u8]) -> Result<()> {
        self.dir.write(rel, data)
    }

    /// Where ffmpeg writes a file.
    fn path(&self, rel: &str) -> Result<PathBuf> {
        let p = self.dir.path(rel);
        std::fs::create_dir_all(p.parent().context("no folder")?)?;
        Ok(p)
    }

    fn add(&self, phase: &str, group: &str, name: &str, file: &str, meta: Value) {
        lock(&self.assets).push(json!({"kind": phase, "group": group, "name": name, "files": [file], "meta": meta}));
    }

    /// `r`'s error noted: one bad file does not stop the rest.
    fn note(&self, what: &str, r: Result<()>) {
        if let Err(e) = r {
            eprintln!("{what}: {e:#}");
            lock(&self.errors).push(format!("{what}: {e:#}"));
        }
    }
}

pub const PHASES: [&str; 5] = ["image", "model", "stage", "audio", "video"];

/// Converts `phases` into `dir`; the manifest keeps the other phases' assets of earlier runs.
pub fn run(game: &Game, dir: &Path, phases: &[String]) -> Result<()> {
    if let Some(p) = phases.iter().find(|p| !PHASES.contains(&p.as_str())) {
        bail!("no phase {p:?} (there are {})", PHASES.join(", "));
    }
    std::fs::create_dir_all(dir)?;
    let out = Out { dir: StdFs(dir.to_owned()), assets: Mutex::default(), errors: Mutex::default() };
    let manifest = dir.join("manifest.json");
    if let Ok(old) = std::fs::read(&manifest) {
        let old: Value = serde_json::from_slice(&old).context("the output's manifest.json is damaged")?;
        let keep = old["assets"].as_array().into_iter().flatten();
        lock(&out.assets).extend(
            keep.filter(|a| !phases.iter().any(|p| a["kind"] == p.as_str() || (p == "audio" && a["kind"] == "music")))
                .cloned(),
        );
    }
    for p in phases {
        eprintln!("[{p}]");
        let r = match p.as_str() {
            "image" => images(game, &out),
            "model" => models(game, &out),
            "stage" => stages(game, &out),
            "audio" => audio(game, &out),
            _ => video(game, &out),
        };
        out.note(p, r);
    }
    let mut assets = std::mem::take(&mut *lock(&out.assets));
    let key = |a: &Value| ["kind", "group", "name"].map(|k| a[k].as_str().unwrap_or_default().to_owned());
    assets.sort_by_key(key);
    std::fs::write(&manifest, serde_json::to_vec(&json!({"assets": assets}))?)?;
    std::fs::write(dir.join("index.html"), include_str!("../gallery/index.html"))?;
    let errors = lock(&out.errors);
    eprintln!("{} assets, {} errors", assets.len(), errors.len());
    ensure!(errors.is_empty(), "{} files could not be converted (listed above)", errors.len());
    Ok(())
}

fn images(game: &Game, out: &Out) -> Result<()> {
    let files: Vec<&Entry> = game.files.iter().filter(|e| e.path.ends_with(".xpr")).collect();
    files.par_iter().for_each(|e| {
        out.note(
            &e.path,
            (|| {
                let x = xpr::parse(&game.disc.entry(e)?)?;
                let folder = e.path.trim_start_matches("dat/").rsplit_once('/').map_or("", |p| p.0);
                for (i, t) in x.textures.iter().enumerate() {
                    let rel = format!("images/{folder}/{i:03}.png");
                    out.write(&rel, &xpr::png(t)?)?;
                    out.add("image", folder, &format!("{i:03}"), &rel, json!({"w": t.width, "h": t.height}));
                }
                Ok(())
            })(),
        );
    });
    Ok(())
}

fn models(game: &Game, out: &Out) -> Result<()> {
    let costumes = costumes(game);
    let mut seen = HashSet::new();
    let first: HashSet<&str> = costumes.iter().map(|e| stem(&e.path)).filter(|id| seen.insert(&id[..3])).collect();
    costumes.par_iter().for_each(|e| {
        let id = stem(&e.path);
        out.note(
            id,
            (|| {
                let (glb, meta) = costume(game, e, first.contains(id))?;
                let rel = format!("models/char/{id}.glb");
                out.write(&rel, &glb)?;
                out.add("model", &format!("Characters/{}", &id[..3]), id, &rel, meta);
                Ok(())
            })(),
        );
    });
    Ok(())
}

fn stages(game: &Game, out: &Out) -> Result<()> {
    let effects = game.read(EFFECTS)?;
    let sprites = xpr::parse(&effects)?;
    stage_files(game).par_iter().for_each(|e| {
        let id = stem(&e.path).trim_start_matches("stg");
        out.note(
            id,
            (|| {
                let crate::convert::Staged { glb, meta, .. } = stage(game, e, 0, &effects, &sprites)?;
                let rel = format!("models/stage/{id}.glb");
                out.write(&rel, &glb)?;
                out.add("stage", "stage", id, &rel, meta);
                Ok(())
            })(),
        );
    });
    Ok(())
}

/// ffmpeg with `input` on its standard input.
fn ffmpeg(input: &[u8], format: &str, args: &[&str], to: &Path) -> Result<()> {
    let mut c = Command::new("ffmpeg");
    c.args(["-v", "error", "-y", "-f", format, "-i", "pipe:0"]).args(args).arg(to);
    let mut child =
        c.stdin(Stdio::piped()).stderr(Stdio::piped()).spawn().context("cannot run ffmpeg (is it installed?)")?;
    let mut stdin = child.stdin.take().context("no pipe")?;
    // (ffmpeg may stop reading early: its exit code tells whether that is an error)
    let sent = stdin.write_all(input);
    drop(stdin);
    let end = child.wait_with_output()?;
    ensure!(end.status.success(), "ffmpeg: {}", String::from_utf8_lossy(&end.stderr).trim());
    drop(sent);
    Ok(())
}

const OPUS: [&str; 6] = ["-vn", "-c:a", "libopus", "-b:a", "128k", "-ar"];

/// A clip of a `.wva` bank as a RIFF file: u32 size, a WAVEFORMATEX (Xbox ADPCM), its data at +0x20.
fn clip(d: &[u8], at: usize) -> Result<(Vec<u8>, f64)> {
    ensure!(at + 0x20 <= d.len(), "a clip past the end");
    let size = u32le(d, at) as usize;
    let fmt = &d[at + 4..at + 0x18];
    let data = d.get(at + 0x20..at + 0x20 + size).context("a clip past the end")?;
    ensure!(u16le(fmt, 0) == 0x69 || u16le(fmt, 0) == 1, "sound format 0x{:x}", u16le(fmt, 0));
    let mut w = b"RIFF".to_vec();
    w.extend((size as u32 + 40).to_le_bytes());
    w.extend(b"WAVEfmt \x14\0\0\0");
    w.extend(fmt);
    w.extend(b"data");
    w.extend((size as u32).to_le_bytes());
    w.extend(data);
    // Xbox ADPCM: 64 samples in 36 bytes a channel
    let frame = f64::from(u16le(fmt, 12));
    let samples = size as f64 / frame.max(1.0) * if u16le(fmt, 0) == 0x69 { 64.0 } else { 1.0 };
    Ok((w, samples / f64::from(u32le(fmt, 4)).max(1.0)))
}

/// An ADX's length in seconds.
fn adx_seconds(d: &[u8]) -> f64 {
    let be = |o: usize| f64::from(u32::from_be_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]));
    be(12) / be(8).max(1.0)
}

fn audio(game: &Game, out: &Out) -> Result<()> {
    let seconds = |s: f64| json!({"seconds": (s * 100.0).round() / 100.0});
    for (afs, kind, group, folder) in
        [("bgm.afs", "music", "Music", "music"), ("voice.afs", "audio", "Voice stream", "voice")]
    {
        game.disc.afs(afs, None)?.par_iter().for_each(|e| {
            out.note(
                &format!("{afs} {}", e.path),
                (|| {
                    let d = game.disc.entry(e)?;
                    ensure!(d.len() > 16 && d[0] == 0x80, "not ADX");
                    let rel = format!("audio/{folder}/{}.ogg", e.path);
                    ffmpeg(&d, "adx", &[&OPUS[..], &["48000"]].concat(), &out.path(&rel)?)?;
                    out.add(kind, group, &e.path, &rel, seconds(adx_seconds(&d)));
                    Ok(())
                })(),
            );
        });
    }
    let banks: Vec<&Entry> = game.files.iter().filter(|e| e.path.ends_with(".wva")).collect();
    banks.par_iter().for_each(|e| {
        let bank = stem(&e.path);
        let Ok(d) = game.disc.entry(e) else { return out.note(bank, Err(anyhow::anyhow!("cannot read it"))) };
        let n = u32le(&d, 0) as usize;
        if 4 + 4 * n > d.len() {
            return out.note(bank, Err(anyhow::anyhow!("a bad clip count")));
        }
        (0..n).into_par_iter().filter(|i| u32le(&d, 4 + 4 * i) != 0).for_each(|i| {
            out.note(
                &format!("{bank} {i}"),
                (|| {
                    let (wav, length) = clip(&d, u32le(&d, 4 + 4 * i) as usize)?;
                    let rel = format!("audio/bank/{bank}/{i:03}.ogg");
                    ffmpeg(&wav, "wav", &[&OPUS[..], &["48000"]].concat(), &out.path(&rel)?)?;
                    out.add("audio", &format!("Bank/{bank}"), &format!("{i:03}"), &rel, seconds(length));
                    Ok(())
                })(),
            );
        });
    });
    Ok(())
}

fn video(game: &Game, out: &Out) -> Result<()> {
    let movies: Vec<&String> = game.disc.files.keys().filter(|n| n.ends_with(".sfd")).collect();
    // (x264 uses every core itself: two at a time keep them busy)
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    pool.install(|| {
        movies.par_iter().for_each(|name| {
            out.note(
                name,
                (|| {
                    let id = stem(name);
                    let (rel, poster) = (format!("video/{id}.mp4"), format!("video/{id}.jpg"));
                    // 720x480 for a 4:3 screen
                    let args = [
                        "-map",
                        "0:v:0",
                        "-map",
                        "0:a:0",
                        "-vf",
                        "setsar=8/9",
                        "-c:v",
                        "libx264",
                        "-crf",
                        "20",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        "-movflags",
                        "+faststart",
                    ];
                    ffmpeg(&game.disc.file(name)?, "mpeg", &args, &out.path(&rel)?)?;
                    let shot = Command::new("ffmpeg")
                        .args(["-v", "error", "-y", "-i"])
                        .arg(out.path(&rel)?)
                        .args(["-vf", "thumbnail=300,scale=640:480", "-frames:v", "1"])
                        .arg(out.path(&poster)?)
                        .status()?;
                    ensure!(shot.success(), "no poster picture");
                    out.add("video", "Movies", id, &rel, json!({"thumb": poster}));
                    Ok(())
                })(),
            );
        });
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clips_become_riff() {
        let mut d = 36u32.to_le_bytes().to_vec();
        for (v, n) in [(0x69, 2), (1, 2), (22050, 4), (12403, 4), (36, 2), (4, 2), (2, 2), (64, 2)] {
            d.extend(&u32::to_le_bytes(v)[..n]);
        }
        d.resize(0x20 + 36, 0);
        let (wav, seconds) = clip(&d, 0).unwrap();
        assert_eq!((wav.len(), u32le(&wav, 4) as usize), (40 + 8 + 36, 40 + 36));
        assert!((seconds - 64.0 / 22050.0).abs() < 1e-9);
        assert!(clip(&d, 4).is_err());
    }
}
