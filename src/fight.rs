//! The fight data of `bin/<fighter>.bin`: 34 (Brad Wong, Christie: 33) u32 section offsets, then
//! - [0] actions, 8 bytes: u16 move, u8 stance, u8 state, u8 attack. A move is a motion and a script: the fighter's own,
//!   from 0x2000 on (& 0x3FF) the common ones (`comon.mot`, `anime_cm.bin`).
//! - [1] command sets: pointers to lists of pointers to bytecode, read backwards from the pointer to its op 0x22, which
//!   gives the action (the matcher: 0x1E490, its ops' jump table: 0x1E9B0).
//! - [2] attacks, 0x24 bytes: 10 reactions (standing: hit, from behind, guarded, counter hit, the same from behind; then
//!   the same for the crouching), 2 for one in the air, i16 how it is held (0 high P, 1 high K, 2 mid P, 3 mid K, 4 low P,
//!   5 low K, below 0 not), u8 level (its low 2 bits: 1 high, 2 mid, 3 low), u16 +0x1c the action that follows a hit,
//!   i8 +0x1f and +0x20 how many ticks before the attacker the other is free (guarded, hit), u8 +0x21 which list of
//!   turns a launch gets (0x32F9D0), damage in the last byte.
//! - [3] per hold and way to stand 6 actions, one for each kind of attack; [32] per grab 19 numbers, the actions first.
//! - [4] attacks on one who is down, 0x20 bytes: +4 the damages up to 0xFF, +0x18 the victim's 2 actions.
//! - [6] throws, [7] holds, 0x18 bytes: f32 how far apart the two stand, u8 +4 and +5, +8 the damages up to 0xFF.
//! - [8] reactions 0..0x1E and from 0x2AB on, 16 bytes: u16 move, u8 +3 its state (7 guard, 8 hit, 9 fall), u8 +4
//!   ticks (0xFF: as long as the motion), u8 +0xc launch (0x32F068, 0xFF: none); the executable has those between.
//! - [13] hit spheres, [19] parts that hit: (bone, 1, sphere) up to 0xFF.
//! - [20] per action 6 u16: ticks before the hit, of the hit, after it, .., .., the last of turning to the other
//! - [21] per move its script: 5 words, then ops (`LENGTH`): 1 waits for a frame, 3 is a sound, 4 / 0x21 starts the hit
//!   with a list of [19], 5 ends it, `KEPT`: others the fight needs.

use crate::disc::{Xbe, f32le, u16le, u32le};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

/// The reactions the executable has, from 0x1E up to `OWN`.
const REACTIONS: u32 = 0x33_a058;
const FIRST: usize = 0x1e;
const OWN: usize = 0x2ab;
const ACT: u8 = 0x22;
/// How a reaction throws: 170 of i32 angle (a turn: 0x10000), f32 metres a tick, u8 which gravity.
const LAUNCHES: u32 = 0x32_f068;
/// 5 of f32: down in a tick rising, falling, what is left of the speed ahead, what is taken from it.
const GRAVITIES: u32 = 0x32_f860;
/// Per fighter f32: how far they are thrown.
const WEIGHTS: u32 = 0x32_fa40;
/// Per fighter 3 of u32: what they cry (op 0x3F), and 3 more of 6 (op 0x58; the other 3 are English).
const CRIES: [(u32, usize); 2] = [(0x32_e358, 3), (0x32_e488, 6)];
/// Per fighter: a pointer to the limits of the head (3 records: the usual ones first), one to the eyes', 0, f32
/// (0x8EAE0, 0x8F5A0).
const HEADS: u32 = 0x32_edf8;
/// Per fighter u8: their song.
const SONGS: u32 = 0x30_6ae0;
/// 0xE a part of a throw's damage (in the victim's), 0x13 the camera shakes, 0x15 the motion stops for so long,
/// 0x1A .. 0x1B a hold can catch it, 0x20 the stunned cannot hold, 0x22 / 0x2D how the next hit / counter hit
/// sounds, 0x23 (in the victim's) there it does, 0x3F / 0x58 one of `CRIES`, 0x51 / 0x52 a step / a body on the floor,
/// 9 / 0x39 .. 0x3A the next of a string can start.
const KEPT: [u16; 16] = [9, 0xe, 0x13, 0x15, 0x1a, 0x1b, 0x20, 0x22, 0x23, 0x2d, 0x39, 0x3a, 0x3f, 0x51, 0x52, 0x58];

/// How many bytes follow a command's op.
fn args(op: u8) -> Result<usize> {
    Ok(match op {
        0..=6 | 9..=0xc | 0xf..=0x11 | 0x27 | 0x28 | 0x32..=0x38 => 1,
        7 | 8 | 0xd | 0xe | 0x12..=0x17 | 0x1e | 0x22 | 0x26 => 2,
        0x18 => 2,
        0x30 | 0x31 => 3,
        0x19..=0x2f => 0,
        _ => anyhow::bail!("command op 0x{op:x}"),
    })
}

/// A script op's length in words.
fn length(op: u16) -> Option<usize> {
    Some(match op {
        0x4c => 4,
        0 | 0x2e | 0x41 | 0x45 | 0x4d | 0x53 => 3,
        1..=3
        | 8
        | 0xa
        | 0xc
        | 0xd
        | 0x11
        | 0x12
        | 0x14
        | 0x15
        | 0x1f..=0x22
        | 0x24..=0x2a
        | 0x2d
        | 0x31
        | 0x32
        | 0x34..=0x38
        | 0x3b..=0x3f
        | 0x42
        | 0x46
        | 0x47
        | 0x49..=0x4b
        | 0x51
        | 0x52
        | 0x55..=0x5b
        | 0x5e => 2,
        4..=0x5d => 1,
        _ => return None,
    })
}

struct Bin<'a> {
    d: &'a [u8],
    heads: Vec<usize>,
}

impl<'a> Bin<'a> {
    fn new(d: &'a [u8]) -> Result<Self> {
        ensure!(d.len() > 0x88, "a short fight file");
        let n = (u32le(d, 0) / 4) as usize;
        ensure!((33..=34).contains(&n), "a fight file with {n} sections");
        Ok(Bin { d, heads: (0..n).map(|i| u32le(d, 4 * i) as usize).collect() })
    }
    fn get(&self, at: usize, n: usize) -> Result<&'a [u8]> {
        self.d.get(at..at + n).with_context(|| format!("nothing at 0x{at:x}"))
    }
    fn word(&self, at: usize) -> Result<usize> {
        Ok(u32le(self.get(at, 4)?, 0) as usize)
    }
    /// The records of section `i`; it ends where the next one by offset starts.
    fn records(&self, i: usize, size: usize) -> Result<Vec<&'a [u8]>> {
        let from = self.heads[i];
        let end = self.heads.iter().copied().filter(|&o| o > from).min().unwrap_or(self.d.len());
        Ok(self.get(from, end - from)?.chunks_exact(size).collect())
    }
    /// The bytes at `at` up to a 0xFF.
    fn list(&self, at: usize) -> Vec<u8> {
        self.d.get(at..).into_iter().flatten().copied().take_while(|&b| b != 0xff).take(32).collect()
    }
    fn command(&self, mut at: usize) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        while out.len() < 128 {
            let op = self.get(at, 1)?[0];
            let n = args(op)?;
            ensure!(at > n, "a command outside the file");
            out.extend((0..=n).map(|i| self.d[at - i]));
            if op == ACT {
                return Ok(out);
            }
            at -= n + 1;
        }
        anyhow::bail!("a command without an end")
    }
}

fn u16s(d: &[u8]) -> Vec<u16> {
    d.as_chunks::<2>().0.iter().map(|w| u16le(w, 0)).collect()
}

/// A move's hits [[from, before, part]..], sounds [[frame, id]..] and `KEPT` ops [[frame, op, number]..].
fn script(d: &[u8], mut at: usize) -> Value {
    let (mut hits, mut more) = (Vec::<[u16; 3]>::new(), Vec::<[u16; 3]>::new());
    let mut sounds = Vec::<[u16; 2]>::new();
    let mut frame = 0;
    let mut on = None;
    at += 10;
    while let Some(w) = d.get(at..at + 4) {
        let (op, a) = (u16le(w, 0), u16le(w, 2));
        // (7 and 0xF stop; what the end mark, a new move's head or an unknown op is ends it too)
        let Some(n) = length(op).filter(|_| op != 7 && op != 0xf) else { break };
        match op {
            1 => frame = a,
            3 => sounds.push([frame, a]),
            4 => on = Some((frame, 1)),
            0x21 => on = Some((frame, a)),
            5 => hits.extend(on.take().map(|(from, part)| [from, frame, part])),
            _ if KEPT.contains(&op) => more.push([frame, op, if n > 1 { a } else { 0 }]),
            _ => {}
        }
        at += 2 * n;
    }
    json!([hits, sounds, more])
}

/// Per move that has one its script.
fn scripts(d: &[u8], table: usize) -> Result<Value> {
    ensure!(table + 4096 <= d.len(), "a short list of scripts");
    let all = (0..1024).map(|i| u32le(d, table + 4 * i) as usize).enumerate().filter(|p| p.1 != 0);
    Ok(all
        .map(|(i, p)| (i.to_string(), script(d, p)))
        .filter(|v| v.1 != json!([[], [], []]))
        .collect::<serde_json::Map<_, _>>()
        .into())
}

fn reactions(r: &[&[u8]]) -> Vec<Value> {
    r.iter().map(|r| json!([u16le(r, 0), r[3], r[4], r[0xc]])).collect()
}

/// The reactions every fighter shares, from 0x1E on, and the common moves' scripts (`anime_cm.bin`: its offset 0).
pub fn common(exe: &Xbe, anime: &[u8]) -> Result<Value> {
    let d = exe.at(REACTIONS)?.get(..16 * (OWN - FIRST)).context("the reactions end early")?;
    let table = u32le(anime.get(..4).context("no common scripts")?, 0) as usize;
    let some = |at: u32, n: usize| exe.at(at)?.get(..n).context("the launches end early");
    let launch = |r: &[u8; 12]| json!([u32le(r, 0) as i32, f32le(r, 4), r[8]]);
    let gravity = |r: &[u8; 16]| [0, 4, 8, 12].map(|o| f32le(r, o));
    Ok(json!({
        "reactions": reactions(&d.as_chunks::<16>().0.iter().map(|r| &r[..]).collect::<Vec<_>>()),
        "moves": scripts(anime, table)?,
        "launches": some(LAUNCHES, 170 * 12)?.as_chunks().0.iter().map(launch).collect::<Vec<_>>(),
        "gravities": some(GRAVITIES, 5 * 16)?.as_chunks().0.iter().map(gravity).collect::<Vec<_>>(),
    }))
}

/// How the head of the fighter with this number may turn: 8 of i16 (pitch from .. to, yaw to .. from, what is added to
/// each, how much of the yaw makes it lean and roll, in 256ths), how high over the neck it looks from, and round what
/// the left eye may turn: 9 of pitch, yaw, the last the first again.
pub fn head(exe: &Xbe, id: usize) -> Result<([i16; 8], f32, [[i16; 2]; 9])> {
    let d = exe.at(HEADS)?.get(16 * id..16 * id + 16).context("no head")?;
    let limits = exe.at(u32le(d, 0))?.get(..16).context("no limits of a head")?;
    let eyes = exe.at(u32le(d, 4))?.get(..36).context("no limits of the eyes")?;
    let angle = |d: &[u8], i: usize| u16le(d, 2 * i) as i16;
    let round = std::array::from_fn(|i| [angle(eyes, 2 * i), angle(eyes, 2 * i + 1)]);
    Ok((std::array::from_fn(|i| angle(limits, i)), f32le(d, 12), round))
}

/// What the executable has of the fighter with this number: how far they are thrown, their song, their cries.
pub fn person(exe: &Xbe, id: usize) -> Result<(f32, u8, Vec<u16>)> {
    let weight = exe.at(WEIGHTS)?.get(4 * id..4 * id + 4).context("no weight")?;
    let mut cries = Vec::new();
    for (at, n) in CRIES {
        let list = exe.at(at)?.get(4 * n * id..4 * n * id + 12).context("no cries")?;
        cries.extend(list.as_chunks::<4>().0.iter().map(|c| u16le(c, 0)));
    }
    Ok((f32le(weight, 0), *exe.at(SONGS)?.get(id).context("no song")?, cries))
}

/// A fighter's file as JSON: the numbers above as they are, the commands' bytes in reading order.
pub fn fighter(d: &[u8]) -> Result<Value> {
    let b = Bin::new(d)?;
    let actions: Vec<Value> = b.records(0, 8)?.iter().map(|r| json!([u16le(r, 0), r[2], r[3], r[4]])).collect();
    let mut sets = Vec::new();
    for p in b.records(1, 4)? {
        let (mut at, mut set) = (u32le(p, 0) as usize, Vec::new());
        while at != 0 && b.word(at)? != 0 {
            set.push(b.command(b.word(at)?)?);
            at += 4;
        }
        sets.push(set);
    }
    let attacks: Vec<Value> = b
        .records(2, 0x24)?
        .iter()
        .map(|r| {
            json!({"reactions": u16s(&r[..24]), "hold": u16le(r, 0x18) as i16, "level": r[0x1a] & 3, "damage": r[0x23],
            "next": u16le(r, 0x1c), "less": [r[0x1f] as i8, r[0x20] as i8], "turns": r[0x21]})
        })
        .collect();
    let pairs = |i: usize| -> Result<Vec<Value>> {
        let one =
            |r: &&[u8]| json!({"apart": f32le(r, 0), "turn": [r[4], r[5]], "damage": b.list(u32le(r, 8) as usize)});
        Ok(b.records(i, 0x18)?.iter().map(one).collect())
    };
    let stomp = |r: &&[u8]| json!({"damage": b.list(u32le(r, 4) as usize), "victim": u16s(&r[0x18..0x1c])});
    let stomps: Vec<Value> = b.records(4, 0x20)?.iter().map(stomp).collect();
    let mut spheres = Vec::new();
    for p in b.records(13, 4)?.iter().map(|r| u32le(r, 0) as usize).take_while(|&p| p != 0) {
        let s = b.get(p, 16)?;
        spheres.push([0, 4, 8, 12].map(|o| f32le(s, o)));
    }
    let mut parts = Vec::new();
    for p in b.records(19, 4)? {
        let list = b.list(u32le(p, 0) as usize);
        parts.push(list.as_chunks::<3>().0.iter().map(|t| [t[0], t[2]]).collect::<Vec<_>>());
    }
    Ok(json!({
        "actions": actions, "sets": sets, "attacks": attacks, "throws": pairs(6)?, "holds": pairs(7)?, "stomps": stomps,
        "held": b.records(3, 12)?.into_iter().map(u16s).collect::<Vec<_>>(),
        "grabs": b.records(32, 38)?.into_iter().map(u16s).collect::<Vec<_>>(),
        "reactions": reactions(&b.records(8, 16)?),
        "spheres": spheres, "parts": parts,
        "frames": b.records(20, 12)?.iter().map(|r| u16s(r)).collect::<Vec<_>>(),
        "moves": scripts(d, b.heads[21])?,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_are_read_backwards() {
        // press K, within 6 frames, ACT 0x011D
        let mut d = vec![0u8; 0x100];
        d[0x90..0x97].copy_from_slice(&[0x1d, 0x01, 0x22, 6, 0, 4, 2]);
        let b = Bin { d: &d, heads: vec![] };
        assert_eq!(b.command(0x96).unwrap(), [2, 4, 0, 6, 0x22, 1, 0x1d]);
        assert!(b.command(3).is_err());
    }

    #[test]
    fn scripts_give_hits_and_sounds() {
        let words =
            [0u16, 0x33, 1, 2, 10, 0x22, 0, 1, 9, 0x21, 3, 3, 0x14, 1, 11, 5, 0x39, 0x13, 0x45, 0, 10, 0xffff, 0];
        let d: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(script(&d, 0), json!([[[9, 11, 3]], [[9, 0x14]], [[0, 0x22, 0], [11, 0x39, 0], [11, 0x13, 0]]]));
    }
}
