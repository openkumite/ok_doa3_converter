//! The fight data of `bin/<fighter>.bin`: 34 (Brad Wong, Christie: 33) u32 section offsets, then
//! - [0] actions, 8 bytes: u16 move, u8 stance, u8 state, u8 attack. A move is a motion and a script: the fighter's own,
//!   from 0x2000 on (& 0x3FF) the common ones (`comon.mot`, `anime_cm.bin`).
//! - [1] command sets: pointers to lists of pointers to bytecode, read backwards from the pointer to its op 0x22, which
//!   gives the action (the matcher: 0x1E490, its ops' jump table: 0x1E9B0).
//! - [2] attacks, 0x24 bytes: 10 reactions (standing: hit, from behind, guarded, counter hit, the same from behind; then
//!   the same for the crouching), 2 for one in the air, i16 how it is held (0 high P, 1 high K, 2 mid P, 3 mid K, 4 low P,
//!   5 low K, below 0 not), u8 level (its low 2 bits: 1 high, 2 mid, 3 low; the rest the side it comes from: 0 neither,
//!   1 and 2 the two), u16 +0x1c the action that follows a hit,
//!   i8 +0x1f and +0x20 how many ticks before the attacker the other is free (guarded, hit), u8 +0x21 which list of
//!   turns a launch gets (0x32F9D0), damage in the last byte.
//! - [3] per hold and way to stand 6 actions, one for each kind of attack; [32] per grab 19 numbers, the actions first.
//! - [4] attacks on one who is down, 0x20 bytes: +4 the damages up to 0xFF, +0x18 the victim's 2 actions.
//! - [6] throws, [7] holds, 0x18 bytes: f32 how far apart the two stand, u8 +4 and +5, +8 the damages up to 0xFF.
//! - [8] reactions 0..0x1E and from 0x2AB on, 16 bytes: u16 move, u8 +3 its state (7 guard, 8 hit, 9 fall), u8 +4
//!   ticks (0xFF: as long as the motion), u32 +8 whether the side of the blow mirrors it, u8 +0xc launch (0x32F068, 0xFF: none); the executable has those between.
//! - [13] hit spheres, [19] parts that hit: (bone, 1, sphere) up to 0xFF.
//! - [20] per action 6 u16: ticks before the hit, of the hit, after it, .., .., the last of turning to the other
//! - [21] per move its script: which motion it plays and from which frame (`begins`: many moves borrow another's), then
//!   ops (`length`): 1 waits for a frame, 3 is a sound, 4 / 0x21 starts the hit
//!   with a list of [19], 5 ends it, `KEPT`: others the fight needs.
//! - [24] what the face does, by the numbers from 8 on that scripts give: keys for the brows and for the mouth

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
/// 0x14 the face plays a track, 0x1A .. 0x1B a hold can catch it, 0x20 the stunned cannot hold, 0x22 / 0x2D how the
/// next hit / counter hit sounds, 0x23 (in the victim's) there it does, 0x3F / 0x58 one of `CRIES`, 0x51 / 0x52 a step /
/// a body on the floor, 9 / 0x39 .. 0x3A the next of a string can start, 0xA the other foot is ahead in the next motion,
/// 0x33 left and right change places in this one.
const KEPT: [u16; 19] =
    [9, 0xa, 0xe, 0x13, 0x14, 0x15, 0x1a, 0x1b, 0x20, 0x22, 0x23, 0x2d, 0x33, 0x39, 0x3a, 0x3f, 0x51, 0x52, 0x58];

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
        0 | 0x2e | 0x41 | 0x45 | 0x4d | 0x53 | 0x65 | 0x6a | 0x7782 => 3,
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
        | 0x5e
        | 0x62..=0x64
        | 0x67
        | 0x68
        | 0x6800
        | 0x6801
        | 0x6900
        | 0x6901
        | 0x7781 => 2,
        0x1e => return None,
        4..=0x69 | 0x6666 | 0x6802 | 0x6803 | 0x6902 | 0x6903 => 1,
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

/// How a script can start besides 0: its motion stays turned as the one before was; after 0x69 that is how they stand
/// from then on.
const STAYS: [u16; 2] = [0x1e, 0x69];

/// The head of the script at `at`: the motion it plays, the frame it starts from (1: the first), where its ops are, and
/// which of `STAYS` it has.
fn begins(d: &[u8], mut at: usize) -> Option<(u16, u16, usize, Option<u16>)> {
    let word = |at: usize| d.get(at..at + 2).map(|w| u16le(w, 0));
    while matches!(word(at)?, 0x6666 | 0x7777) {
        at += 2;
    }
    let stays = word(at).filter(|w| STAYS.contains(w));
    if stays.is_some() {
        at += 2;
    } else if word(at)? != 0 {
        return None;
    }
    Some((word(at + 2)?, word(at + 4)?, at + 6, stays))
}

/// The faces everybody makes, 8 tracks: at rest, hit, .., a blink. The fighters' own (section [24]) are numbered on.
const FACES: u32 = 0x2e_f528;
/// One key of a track: which shape, in how many ticks, how strong it is then.
type Key = (i16, i16, f32);
/// A track's keys from the start of `d`; the one that takes no time is the last.
fn keys(d: &[u8]) -> Result<Vec<Key>> {
    let all = d.as_chunks::<8>().0.iter().map(|k| (u16le(k, 0) as i16, u16le(k, 2) as i16, f32le(k, 4)));
    let last = all.clone().position(|k| k.1 == 0).context("a face without an end")?;
    Ok(all.take(last + 1).collect())
}

/// What a script says: hits [[from, before, part]..], sounds [[frame, id]..] and `KEPT` ops [[frame, op, number]..] (0:
/// it goes on from that frame, 1 the first, again and again; `STAYS` where it starts), and the
/// motions it plays, [[from frame, motion, what is added to the frame]..]. A script that goes on with another motion
/// counts its frames anew; here they go on.
#[derive(Default)]
struct Script {
    hits: Vec<[u16; 3]>,
    sounds: Vec<[u16; 2]>,
    more: Vec<[u16; 3]>,
    plays: Vec<(u16, u16, i32)>,
}
fn script(d: &[u8], at: usize) -> Script {
    let mut s = Script::default();
    let Some((motion, from, mut at, stays)) = begins(d, at) else { return s };
    s.plays.push((from, motion, 0));
    s.more.extend(stays.map(|w| [0, w, 0]));
    let mut again = false;
    // (what is said has a part for the Japanese voices and one for the English)
    let mut quiet = false;
    let (mut frame, mut gone) = (0, 0);
    let mut on = None;
    while let Some(w) = d.get(at..at + 4) {
        let (op, a) = (u16le(w, 0), u16le(w, 2));
        // (7 and 0xF stop; what the end mark, a new move's head or an unknown op is ends it too)
        let Some(n) = length(op).filter(|_| op != 7 && op != 0xf) else { break };
        match op {
            0 => {
                let Some(next) = d.get(at + 4..at + 6).map(|w| i32::from(u16le(w, 0))) else { break };
                let last = s.plays.last().map_or((0, motion, 0), |&p| p);
                let now = i32::from(frame) + 1;
                // (one that goes back to where it was is a loop)
                if a == last.1 && next <= now + last.2 {
                    if !again {
                        s.more.push([frame, 0, (next + gone).clamp(0, 0xffff) as u16]);
                    }
                    again = true;
                } else {
                    s.plays.push((frame + 1, a, next - now));
                    gone = now - next;
                }
            }
            1 => frame = (i32::from(a) + gone).clamp(0, 0xffff) as u16,
            3 | 0x14 | 0x3f | 0x58 if quiet => {}
            3 => s.sounds.push([frame, a]),
            0x6900 | 0x6901 => quiet = (op == 0x6900) != (a == 0),
            0x6902 => quiet = false,
            0x6903 => quiet = !quiet,
            4 => on = Some((frame, 1)),
            0x21 => on = Some((frame, a)),
            5 => s.hits.extend(on.take().map(|(from, part)| [from, frame, part])),
            // (the loop's are those of its first time round)
            0xa if again => {}
            _ if KEPT.contains(&op) => s.more.push([frame, op, if n > 1 { a } else { 0 }]),
            _ => {}
        }
        at += 2 * n;
    }
    s
}

/// Per move that has one its script: "moves", what happens when; "heads", what is played, where that is not just the
/// motion of the same number. `own`: added to the numbers of the file's own motions.
fn scripts(d: &[u8], table: usize, own: u16) -> Result<[Value; 2]> {
    ensure!(table + 4096 <= d.len(), "a short list of scripts");
    let all = (0..1024u16).map(|i| (i, u32le(d, table + 4 * usize::from(i)) as usize)).filter(|p| p.1 != 0);
    let (mut moves, mut heads) = (serde_json::Map::new(), serde_json::Map::new());
    for (i, p) in all {
        let mut s = script(d, p);
        if !(s.hits.is_empty() && s.sounds.is_empty() && s.more.is_empty()) {
            moves.insert(i.to_string(), json!([s.hits, s.sounds, s.more]));
        }
        // (the loops that begin with their second frame are left alone)
        if s.plays.len() > 1 || s.plays.first().is_some_and(|p| p.1 != i || p.0 > 2) {
            s.plays.iter_mut().filter(|p| p.1 < 0x400).for_each(|p| p.1 |= own);
            heads.insert(i.to_string(), json!(s.plays));
        }
    }
    Ok([moves.into(), heads.into()])
}

fn reactions(r: &[&[u8]]) -> Vec<Value> {
    r.iter().map(|r| json!([u16le(r, 0), r[3], r[4], r[0xc], u32le(r, 8) != 0])).collect()
}

/// The reactions every fighter shares, from 0x1E on, and the common moves' scripts (`anime_cm.bin`: its offset 0).
pub fn common(exe: &Xbe, anime: &[u8]) -> Result<Value> {
    let d = exe.at(REACTIONS)?.get(..16 * (OWN - FIRST)).context("the reactions end early")?;
    let table = u32le(anime.get(..4).context("no common scripts")?, 0) as usize;
    let [moves, heads] = scripts(anime, table, 0x2000)?;
    let some = |at: u32, n: usize| exe.at(at)?.get(..n).context("the launches end early");
    let launch = |r: &[u8; 12]| json!([u32le(r, 0) as i32, f32le(r, 4), r[8]]);
    let gravity = |r: &[u8; 16]| [0, 4, 8, 12].map(|o| f32le(r, o));
    let faces = some(FACES, 4 * 8)?.as_chunks::<4>().0.iter().map(|p| {
        let track = exe.at(u32le(p, 0))?.get(..8).context("a face ends early")?;
        let keys = |at: u32| if at == 0 { Ok(vec![]) } else { keys(exe.at(at)?) };
        Ok([keys(u32le(track, 0))?, keys(u32le(track, 4))?])
    });
    let faces: Vec<[Vec<Key>; 2]> = faces.collect::<Result<_>>()?;
    Ok(json!({
        "faces": faces,
        "reactions": reactions(&d.as_chunks::<16>().0.iter().map(|r| &r[..]).collect::<Vec<_>>()),
        "moves": moves, "heads": heads,
        "launches": some(LAUNCHES, 170 * 12)?.as_chunks().0.iter().map(launch).collect::<Vec<_>>(),
        "gravities": some(GRAVITIES, 5 * 16)?.as_chunks().0.iter().map(gravity).collect::<Vec<_>>(),
    }))
}

/// The throws of the exe's list (0x14 bytes each) that end at a wall.
const WALLED: u32 = 0x20_3c90;
const WALLED_END: u32 = 0x20_46f4;

/// Which throws of `who` become another at a wall: the action, the one it becomes, how far the wall may be at most (0:
/// as far as the throw reaches), how far from it the victim is put (0: they stay), whether any wall will do and not
/// only one of stone, and whether both turn square to it.
#[allow(clippy::type_complexity)]
pub fn walled(exe: &Xbe, who: usize) -> Result<Vec<(u16, u16, f32, f32, bool, bool)>> {
    let mut all = Vec::new();
    for at in (WALLED..WALLED_END).step_by(0x14) {
        let r = exe.at(at)?.get(..0x14).context("no throws at walls")?;
        if usize::from(r[0]) == who {
            all.push((u16le(r, 2), u16le(r, 4), f32le(r, 8), f32le(r, 12), r[17] != 0, u16le(r, 18) == 0));
        }
    }
    Ok(all)
}

/// Which throws become the partner's in a tag battle: whose (255: anybody's), with whom, which throw, which list.
const SWAPS: u32 = 0x20_4808;
const SWAPS_END: u32 = 0x20_4a72;
/// By list, then by fighter: the partner (255: any), the thrower's action, the partner's (`ALONE`: from `AIDS`), and how
/// far behind the thrown one the partner comes from.
const LISTS: u32 = 0x33_6f8c;
/// By the partner: their run up to them, the throw they do then, and how much further off they start.
const AIDS: u32 = 0x33_6fa0;
const ALONE: u16 = 0xfff0;
/// The numbers of the fighters in the names of the partners' motion files.
const PAIRED: [(usize, &str); 17] = [
    (0, "kl"),
    (1, "tn"),
    (2, "lu"),
    (3, "kt"),
    (4, "km"),
    (5, "ks"),
    (6, "fa"),
    (7, "hi"),
    (8, "gy"),
    (9, "ba"),
    (11, "ni"),
    (12, "le"),
    (13, "ay"),
    (14, "ko"),
    (19, "su"),
    (20, "go"),
    (24, "sa"),
];

/// A throw with the partner's help.
pub struct Paired {
    /// The throw it stands for.
    pub from: u16,
    /// The partner's number; none: anybody.
    pub with: Option<usize>,
    /// The action of who throws; the one thrown has the next.
    pub act: u16,
    /// The partner's, among the same fighter's; none: their own run and throw.
    pub mate: Option<u16>,
    pub apart: f32,
    /// The motions' file.
    pub file: Option<String>,
    /// The partner goes on with this throw of theirs.
    pub then: Option<u16>,
}
/// The one throw a partner goes on from with another of their own (0xAB96F): whose it is, whose the other, those two.
const THEN: (usize, usize, u16, u16) = (6, 1, 416, 493);
/// The throws the fighter with this number has with partners.
pub fn paired(exe: &Xbe, who: usize) -> Result<Vec<Paired>> {
    let word = |at: u32| -> Result<u32> { Ok(u32le(exe.at(at)?.get(..4).context("no partners' throws")?, 0)) };
    let code = |n: usize| PAIRED.iter().find(|p| p.0 == n).map(|p| p.1).context("a partner without a name");
    let mut all = Vec::new();
    for at in (SWAPS..SWAPS_END).step_by(6) {
        let r = exe.at(at)?.get(..6).context("no partners' throws")?;
        if r[0] != 255 && usize::from(r[0]) != who {
            continue;
        }
        let list = u32::from(0xfffe_u16.wrapping_sub(u16le(r, 4)));
        ensure!(list < 4, "a partner's throw of no list");
        let mut at = word(word(LISTS + 4 * list)? + 4 * who as u32)?;
        let found = loop {
            let e = exe.at(at)?.get(..12).context("no partners' throws")?;
            if u16le(e, 2) == 0xffff {
                break None;
            }
            if e[0] == 255 || e[0] == r[1] {
                break Some(e);
            }
            at += 12;
        };
        let Some(e) = found else { continue };
        let with = (r[1] != 255).then_some(usize::from(r[1]));
        let mate = Some(u16le(e, 4)).filter(|&n| n != ALONE);
        let file =
            with.filter(|_| mate.is_some()).map(|w| Ok::<_, anyhow::Error>(format!("t_{}_{}", code(who)?, code(w)?)));
        let file = file.transpose()?;
        let act = u16le(e, 2);
        let then = ((who, with, act) == (THEN.0, Some(THEN.1), THEN.2)).then_some(THEN.3);
        all.push(Paired { from: u16le(r, 2), with, act, mate, apart: f32le(e, 8), file, then });
    }
    if who == THEN.1 {
        let file = Some(format!("t_{}_{}", code(who)?, code(THEN.0)?));
        // (no throw becomes this one)
        all.push(Paired { from: 0xffff, with: Some(THEN.0), act: THEN.3, mate: None, apart: 0., file, then: None });
    }
    Ok(all)
}
/// What the fighter with this number does as a partner in the throws that are not a pair's own: how much further off they
/// start, and the throw. `v`: their numbers from `fighter`; `there`: whether the disc has a motion.
pub fn aid(exe: &Xbe, who: usize, v: &Value, there: impl Fn(u64) -> bool) -> Result<Option<(f32, usize, u64)>> {
    let r = exe.at(AIDS)?.get(8 * who..8 * who + 8).context("no partners' throws")?;
    let throw = usize::from(u16le(r, 2));
    if throw == 0xffff {
        return Ok(None);
    }
    let action = |n: usize, k: usize| v["actions"][n][k].as_u64().unwrap_or(0);
    let script = |n: usize| &v["moves"][action(n, 0).to_string()];
    // (where the disc has its numbers, but not its motions, it is the same as one of the fighter's other throws)
    let count = v["actions"].as_array().map_or(0, Vec::len);
    let same = |&n: &usize| {
        n != throw
            && action(n, 2) == THROW
            && there(action(n, 0))
            && there(action(n + 1, 0))
            && !script(n + 1).is_null()
            && script(n + 1) == script(throw + 1)
    };
    let own = Some(throw).filter(|&n| there(action(n, 0)) && there(action(n + 1, 0)));
    let looks = own.or_else(|| (0..count.saturating_sub(1)).find(same)).unwrap_or(PLAIN_THROW);
    Ok(Some((f32le(r, 4), looks, action(throw, 3))))
}
/// The state of an action that throws, and the throw everybody has.
const THROW: u64 = 4;
const PLAIN_THROW: usize = 132;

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

/// By fighter: what is written under their intros and under their winning poses, 7 words a line (the Japanese, five
/// languages' and the action it goes with), and the cameras of the latter.
const INTRO_TEXTS: u32 = 0x30_4550;
const WIN_TEXTS: u32 = 0x30_2df0;
const WIN_CAMERAS: u32 = 0x2e_14c8;
/// By fighter: [against whom, action].. of the winning poses and the intros, and the intros for anybody, by turns.
const WINS_BY: u32 = 0x33_8078;
const INTROS_BY: u32 = 0x33_8850;
const INTROS: u32 = 0x33_8550;
/// The first intro, and the winning poses for anybody; the others' come from 0xE1 on.
const INTRO: u16 = 0xac;
const WINS: std::ops::RangeInclusive<u16> = 0xad..=0xb1;
/// Whoever comes last, and how a list says so.
const LAST: (usize, u16) = (18, 0xe7);

/// One of the camera's looks at a winner: [down, round them (angles of 65536), degrees, metres away, aside, up, ahead].
pub type Look = [f32; 7];
/// What a fighter shows before or after a fight.
pub struct Show {
    pub act: u16,
    /// Only to this one.
    pub foe: Option<usize>,
    pub text: Option<String>,
    /// From one look to the other in so many ticks, one after the other.
    pub shots: Vec<(Look, Look, u32)>,
}

/// English text without its marks of how near the next letter is ("@-3", "@+3").
fn plain(d: &[u8]) -> String {
    let d: Vec<u8> = d.iter().copied().take_while(|&c| c != 0).collect();
    let text = String::from_utf8_lossy(&d).into_owned();
    let mut parts = text.split('@');
    let first = parts.next().unwrap_or_default().to_string();
    parts.fold(first, |all, p| all + p.get(2..).unwrap_or_default())
}
fn texts(exe: &Xbe, list: u32, who: usize) -> Result<std::collections::HashMap<u16, String>> {
    let mut all = std::collections::HashMap::new();
    let d = exe.at(u32le(exe.at(list + 4 * who as u32)?, 0))?;
    for r in d.as_chunks::<28>().0 {
        let text = plain(exe.at(u32le(r, 4))?);
        if text == "END" {
            break;
        }
        all.insert(u16le(r, 24), text);
    }
    Ok(all)
}
/// The pairs of one of the lists above.
fn by(exe: &Xbe, list: u32, who: usize) -> Result<Vec<(u16, u16)>> {
    let d = exe.at(u32le(exe.at(list + 4 * who as u32)?, 0))?;
    Ok(d.as_chunks::<4>().0.iter().map(|r| (u16le(r, 0), u16le(r, 2))).take_while(|p| p.1 != 0xffff).collect())
}
fn shots(exe: &Xbe, who: usize, k: usize) -> Result<Vec<(Look, Look, u32)>> {
    let list = exe.at(u32le(exe.at(WIN_CAMERAS + 4 * who as u32)?, 0))?;
    if k >= u32le(list, 4) as usize {
        return Ok(vec![]);
    }
    let d = exe.at(u32le(exe.at(u32le(list, 0) + 4 * k as u32)?, 0))?;
    let look = |d: &[u8]| {
        let angle = |o: usize| u32le(d, o) as i32 as f32;
        [angle(0), angle(4), f32le(d, 12), f32le(d, 16), f32le(d, 20), f32le(d, 24), f32le(d, 28)]
    };
    let shot = |i: u32| {
        let d = exe.at(u32le(exe.at(u32le(d, 0) + 4 * i)?, 0))?.get(..76).context("a short camera")?;
        Ok((look(d), look(&d[36..]), u32le(d, 72)))
    };
    (0..u32le(d, 4)).map(shot).collect()
}
/// Their intros and their winning poses; `there`: they have a motion for this action.
pub fn shows(exe: &Xbe, who: usize, there: impl Fn(u16) -> bool) -> Result<[Vec<Show>; 2]> {
    let mut all = [vec![], vec![]];
    let for_whom = |p: &(u16, u16)| {
        if p.0 == LAST.1 { Some((Some(LAST.0), p.1)) } else { (p.0 < 32).then_some((Some(p.0.into()), p.1)) }
    };
    let mut intros: Vec<_> = by(exe, INTROS, who)?.iter().map(|p| (None, p.1)).collect();
    intros.push((None, INTRO));
    intros.extend(by(exe, INTROS_BY, who)?.iter().filter_map(for_whom));
    let wins = by(exe, WINS_BY, who)?;
    let wins: Vec<_> = WINS.map(|n| (None, n)).chain(wins.iter().filter_map(for_whom)).collect();
    for (out, acts, list) in [(0, intros, INTRO_TEXTS), (1, wins, WIN_TEXTS)] {
        let texts = texts(exe, list, who)?;
        for (foe, act) in acts {
            // (one of them never says a word)
            let silent = !texts.is_empty() && !texts.contains_key(&act);
            if silent || !there(act) || all[out].iter().any(|s: &Show| (s.act, s.foe) == (act, foe)) {
                continue;
            }
            let k = if act < 0xe1 { act.wrapping_sub(*WINS.start()) } else { act - 0xe1 + 5 };
            let shots = if out == 1 { shots(exe, who, k.into())? } else { vec![] };
            all[out].push(Show { act, foe, text: texts.get(&act).cloned(), shots });
        }
    }
    Ok(all)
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
            json!({"reactions": u16s(&r[..24]), "hold": u16le(r, 0x18) as i16, "level": r[0x1a] & 3, "side": r[0x1a] >> 2, "damage": r[0x23],
            "next": u16le(r, 0x1c), "less": [r[0x1f] as i8, r[0x20] as i8], "turns": r[0x21]})
        })
        .collect();
    let pairs = |i: usize| -> Result<Vec<Value>> {
        let one =
            // (`wall`: how far off one is found, and in which direction, a turn: 0x10000)
            |r: &&[u8]| json!({"apart": f32le(r, 0), "turn": [r[4], r[5]], "damage": b.list(u32le(r, 8) as usize),
            "wall": (r[13] != 0).then(|| (f32le(r, 16), u32le(r, 20) as i32))});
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
    let [moves, heads] = scripts(d, b.heads[21], 0)?;
    let said = b.heads[24];
    let faces = (0..b.word(said)?).map(|i| {
        let track = b.word(b.word(said + 4)? + 4 * i)?;
        let keys = |at: usize| match b.word(track + at)? {
            0 => Ok(vec![]),
            at => keys(d.get(at..).unwrap_or_default()),
        };
        if track == 0 { Ok([vec![], vec![]]) } else { Ok([keys(0)?, keys(4)?]) }
    });
    let faces: Vec<_> = faces.collect::<Result<_>>()?;
    Ok(json!({
        "actions": actions, "sets": sets, "attacks": attacks, "throws": pairs(6)?, "holds": pairs(7)?, "stomps": stomps,
        "held": b.records(3, 12)?.into_iter().map(u16s).collect::<Vec<_>>(),
        "grabs": b.records(32, 38)?.into_iter().map(u16s).collect::<Vec<_>>(),
        "reactions": reactions(&b.records(8, 16)?),
        "spheres": spheres, "parts": parts,
        "frames": b.records(20, 12)?.iter().map(|r| u16s(r)).collect::<Vec<_>>(),
        "moves": moves, "heads": heads, "faces": faces,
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
    fn texts_lose_their_marks() {
        assert_eq!(plain(b"F@-3arewell! How@+3.@+3.@+3.\0x"), "Farewell! How...");
    }

    #[test]
    fn scripts_give_hits_and_sounds() {
        let words =
            [0u16, 0x33, 1, 2, 10, 0x22, 0, 1, 9, 0x21, 3, 3, 0x14, 1, 11, 5, 0x39, 0x13, 0x45, 0, 10, 0xffff, 0];
        let s = script(&bytes(&words), 0);
        assert_eq!((s.hits, s.sounds), (vec![[9, 11, 3]], vec![[9, 0x14]]));
        assert_eq!(s.more, [[0, 0x22, 0], [11, 0x39, 0], [11, 0x13, 0]]);
        assert_eq!(s.plays, [(1, 0x33, 0)]);
    }

    #[test]
    fn a_script_names_its_motions_and_only_one_voice_speaks() {
        let words = [
            0x7777, 0x1e, 0, 0x1c8, 81, 2, 10, 0x6900, 0, 3, 0x1513, 0x14, 12, 0x6903, 3, 0x1504, 0x6902, 0x5f, 1, 90,
            0x51, 2, 0, 0x55, 1, 1, 4, 0x51, 3, 0, 0x55, 1, 1, 6, 0x51, 4, 0xffff, 0,
        ];
        let s = script(&bytes(&words), 0);
        // (the second motion's fourth frame, and its loop is not followed: it is said where it goes back to)
        let more = [[0, 0x1e, 0], [0, 0x14, 12], [90, 0x51, 2], [94, 0x51, 3], [94, 0, 91], [96, 0x51, 4]];
        assert_eq!((s.sounds, s.more), (vec![[0, 0x1513]], more.to_vec()));
        assert_eq!(s.plays, [(81, 0x1c8, 0), (91, 0x55, -90)]);
    }

    fn bytes(words: &[u16]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn a_face_ends_with_what_takes_no_time() {
        let words = [3u16, 8, 0, 0x3f80, 0, 0, 0, 0, 5, 5, 0, 0];
        assert_eq!(keys(&bytes(&words)).unwrap(), [(3, 8, 1.0), (0, 0, 0.0)]);
        assert!(keys(&bytes(&words[..4])).is_err());
    }
}
