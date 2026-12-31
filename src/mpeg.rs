//! The movies (`*.sfd`): an MPEG-1 system stream of one ADX sound and one MPEG-1 video (ISO 11172-2), 720 x 480 at 60
//! pictures a second. The pack keeps the video as it is on the disc, and the game decodes it with this.

use anyhow::{Context, Result, bail, ensure};
use std::sync::OnceLock;

/// The pack's files of a movie have so many bytes at most: whole pictures, as many as fit.
pub const PIECE: usize = 8 << 20;

/// Takes a system stream apart, piece by piece.
#[derive(Default)]
pub struct Demux {
    /// The start of a packet whose end has not come.
    rest: Vec<u8>,
    video: Vec<u8>,
    /// (an ADX)
    pub sound: Vec<u8>,
    over: bool,
}
impl Demux {
    pub fn feed(&mut self, piece: &[u8]) -> Result<()> {
        self.rest.extend_from_slice(piece);
        let d = &self.rest;
        let mut at = 0;
        while let Some(head) = d.get(at..at + 4).filter(|_| !self.over) {
            match *head {
                [0, 0, 1, 0xb9] => self.over = true,
                [0, 0, 1, 0xba] if d.len() < at + 12 => break,
                [0, 0, 1, 0xba] => at += 12,
                [0, 0, 1, id @ 0xbb..=0xff] => {
                    let Some(n) = d.get(at + 4..at + 6) else { break };
                    let end = at + 6 + usize::from(u16::from_be_bytes([n[0], n[1]]));
                    let Some(mut p) = d.get(at + 6..end) else { break };
                    if matches!(id, 0xc0 | 0xe0) {
                        while let [0xff, rest @ ..] = p {
                            p = rest;
                        }
                        if p.first().is_some_and(|b| b >> 6 == 1) {
                            p = p.get(2..).context("a packet's head")?;
                        }
                        let skip = match p.first().map(|b| b >> 4) {
                            Some(2) => 5,
                            Some(3) => 10,
                            _ => 1,
                        };
                        let to = if id == 0xe0 { &mut self.video } else { &mut self.sound };
                        to.extend_from_slice(p.get(skip..).context("a packet's head")?);
                    }
                    at = end;
                }
                // (a sector's rest is empty)
                [0, b, c, _] if [b, c] != [0, 1] => at += 1,
                _ => bail!("no packet where one should be"),
            }
        }
        self.rest.drain(..at.min(self.rest.len()));
        Ok(())
    }
    /// The whole pictures so far, one after the other; `last`: no more comes.
    pub fn take(&mut self, last: bool) -> Result<(Pictures, Vec<u8>)> {
        let mut list = pictures(&self.video)?;
        if !last {
            // (its end is not known)
            list.pop();
        }
        let n = list.iter().map(|p| p.0 as usize).sum();
        let rest = self.video.split_off(n);
        Ok((list, std::mem::replace(&mut self.video, rest)))
    }
}

/// How many bytes each picture has, and its kind.
pub type Pictures = Vec<(u32, Kind)>;

/// The next start code from `at` on: where, and which.
fn code(d: &[u8], mut at: usize) -> Option<(usize, u8)> {
    loop {
        match d.get(at..at + 4)? {
            [0, 0, 1, c] => return Some((at, *c)),
            [_, _, 2..=255, _] => at += 3,
            _ => at += 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Whole = 1,
    /// From the last one, and from those around it: nothing is made from these.
    Ahead = 2,
    Between = 3,
}
impl Kind {
    pub fn of(n: u8) -> Option<Self> {
        [Self::Whole, Self::Ahead, Self::Between].into_iter().find(|&k| k as u8 == n)
    }
}

/// The pictures of a video in the order they are decoded: how many bytes each has with what is before it, and its kind.
pub fn pictures(d: &[u8]) -> Result<Pictures> {
    let (mut all, mut from, mut kind, mut at) = (vec![], 0, None, 0);
    while let Some((o, c)) = code(d, at) {
        at = o + 4;
        if matches!(c, 0 | 0xb3 | 0xb7 | 0xb8)
            && let Some(k) = kind.take()
        {
            all.push(((o - from) as u32, k));
            from = o;
        }
        if c == 0 {
            kind = Some(d.get(o + 5).and_then(|b| Kind::of(b >> 3 & 7)).context("a picture of an unknown kind")?);
        }
    }
    all.extend(kind.map(|k| ((d.len() - from) as u32, k)));
    Ok(all)
}

struct Bits<'a> {
    d: &'a [u8],
    at: usize,
}
impl Bits<'_> {
    /// The next `n` bits (1 to 32); after the end there are zeros.
    #[inline]
    fn peek(&self, n: u32) -> u32 {
        let i = self.at >> 3;
        let word = match self.d.get(i..).and_then(|d| d.first_chunk::<8>()) {
            Some(b) => u64::from_be_bytes(*b),
            None => (0..8).fold(0, |v, k| v << 8 | u64::from(self.d.get(i + k).copied().unwrap_or(0))),
        };
        (word << (self.at & 7) >> (64 - n)) as u32
    }
    #[inline]
    fn read(&mut self, n: u32) -> u32 {
        let v = self.peek(n);
        self.at += n as usize;
        v
    }
    /// A code of a table for the next `N` bits: its length (0: there is no such code) and what it means.
    #[inline]
    fn code(&mut self, table: &[(u8, i16)], n: u32) -> Result<i16> {
        let (long, v) = table[self.peek(n) as usize];
        ensure!(long > 0 && self.at < self.d.len() * 8, "a code that is none");
        self.at += usize::from(long);
        Ok(v)
    }
}

/// For every `n` bits the code they begin with.
fn table(n: usize, codes: impl IntoIterator<Item = (&'static str, i16)>) -> Vec<(u8, i16)> {
    let mut t = vec![(0, 0); 1 << n];
    for (code, v) in codes {
        let bits = code.bytes().filter(|b| *b != b' ');
        let (long, value) = bits.fold((0, 0), |(l, a), b| (l + 1, a << 1 | usize::from(b == b'1')));
        let from = value << (n - long);
        t[from..from + (1 << (n - long))].fill((long as u8, v));
    }
    t
}

const INTRA: i16 = 1;
const CODED: i16 = 2;
const BACK: i16 = 4;
const FORTH: i16 = 8;
const SCALE: i16 = 16;
const STUFF: i16 = 34;
const JUMP: i16 = 35;
/// Of a coefficient's code: how many zeros before it and its size; or one of these.
const fn rl(run: i16, level: i16) -> i16 {
    run | level << 6
}
const END: i16 = -1;
const ESCAPE: i16 = -2;

struct Tables {
    steps: Vec<(u8, i16)>,
    kinds: [Vec<(u8, i16)>; 3],
    coded: Vec<(u8, i16)>,
    motion: Vec<(u8, i16)>,
    dc: [Vec<(u8, i16)>; 2],
    /// Coefficients by 8 bits, and those that begin with six zeros by 16.
    short: Vec<(u8, i16)>,
    long: Vec<(u8, i16)>,
}
fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let number = |all: &'static [&'static str], from: i16| {
            all.iter().enumerate().map(move |(i, c)| (*c, from + i as i16)).collect::<Vec<_>>()
        };
        let mut steps = number(&STEPS, 1);
        steps.extend([("0000 0001 111", STUFF), ("0000 0001 000", JUMP)]);
        let long = COEFFICIENTS.iter().filter(|c| c.0.starts_with("0000 00")).copied();
        let mut below = table(16, long);
        below.truncate(1024);
        Tables {
            steps: table(11, steps),
            kinds: [table(6, WHOLE), table(6, AHEAD), table(6, BETWEEN)],
            coded: table(9, PARTS.map(|(v, c)| (c, v))),
            motion: table(10, number(&MOTION, 0)),
            dc: [table(9, number(&LUMA, 0)), table(9, number(&CHROMA, 0))],
            short: table(
                8,
                COEFFICIENTS.iter().filter(|c| !c.0.starts_with("0000 00")).copied().chain([("0000 01", ESCAPE)]),
            ),
            long: below,
        }
    })
}

/// A picture: brightness, and two of colour with half the lines and columns.
#[derive(Clone, Default)]
pub struct Planes(pub [Vec<u8>; 3]);

/// Which way a picture's vectors go: their unit (whole pixels, or halves), how large they get, the last one.
#[derive(Clone, Copy, Default)]
struct Way {
    whole: bool,
    size: u32,
    last: [i32; 2],
}
impl Way {
    fn read(&mut self, b: &mut Bits, t: &Tables) -> Result<()> {
        let f = 1 << self.size;
        for v in &mut self.last {
            let m = i32::from(b.code(&t.motion, 10)?);
            if m == 0 {
                continue;
            }
            let back = b.read(1) == 1;
            let rest = if self.size > 0 { b.read(self.size) as i32 } else { 0 };
            let by = (m - 1) * f + rest + 1;
            *v = (*v + if back { -by } else { by } + 16 * f).rem_euclid(32 * f) - 16 * f;
        }
        Ok(())
    }
    /// In halves of a pixel.
    fn vector(&self) -> [i32; 2] {
        self.last.map(|v| if self.whole { v * 2 } else { v })
    }
}

/// Decodes a video's pictures one after the other.
pub struct Decoder {
    /// In macroblocks, of 16 x 16.
    wide: usize,
    high: usize,
    pub size: [usize; 2],
    /// The steps of the coefficients of blocks on their own, and of differences.
    quant: [[i32; 64]; 2],
    /// The older and the newer picture that others are made from, and the one between.
    kept: [Planes; 2],
    now: Planes,
    between: bool,
    /// How many of `kept` there are.
    have: usize,
}
impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}
impl Decoder {
    pub fn new() -> Self {
        let quant = [PLAIN, [16; 64]];
        Self {
            wide: 0,
            high: 0,
            size: [0; 2],
            quant,
            kept: Default::default(),
            now: Planes::default(),
            between: false,
            have: 0,
        }
    }
    /// The next picture of `pictures`. What there is to show then: the pictures others are made from come early.
    pub fn decode(&mut self, d: &[u8]) -> Result<Option<&Planes>> {
        let mut kind = None;
        let mut ways = [Way::default(); 2];
        let mut at = 0;
        while let Some((o, c)) = code(d, at) {
            at = o + 4;
            let mut b = Bits { d: &d[at..], at: 0 };
            match c {
                0xb3 => self.sequence(&mut b)?,
                0 => {
                    b.read(10);
                    let k = Kind::of(b.read(3) as u8).context("a picture of an unknown kind")?;
                    b.read(16);
                    for w in ways.iter_mut().take(k as usize - 1) {
                        w.whole = b.read(1) == 1;
                        w.size = b.read(3).checked_sub(1).context("a vector's size")?;
                    }
                    ensure!(self.wide > 0, "a picture before its size");
                    ensure!(self.have + 1 >= k as usize, "a picture before those it is made from");
                    self.between = k == Kind::Between;
                    kind = Some(k);
                }
                1..=0xaf => {
                    let k = kind.context("a slice before its picture")?;
                    let end = code(d, at).map_or(d.len(), |n| n.0);
                    self.slice(&d[at..end], usize::from(c) - 1, k, ways)?;
                }
                _ => {}
            }
        }
        match kind.context("no picture")? {
            Kind::Between => Ok(Some(&self.now)),
            _ => {
                self.kept.swap(0, 1);
                std::mem::swap(&mut self.kept[1], &mut self.now);
                self.have = (self.have + 1).min(2);
                Ok((self.have == 2).then_some(&self.kept[0]))
            }
        }
    }
    /// What is to be shown after the last picture.
    pub fn last(&self) -> &Planes {
        &self.kept[1]
    }
    fn sequence(&mut self, b: &mut Bits) -> Result<()> {
        let size = [b.read(12) as usize, b.read(12) as usize];
        ensure!(size.iter().all(|n| (16..=1024).contains(n)), "a video of {size:?}");
        // (its pixels' shape, how many pictures a second; how large it gets)
        b.read(8);
        b.read(18 + 1 + 10 + 1);
        let mut list = |usual: [i32; 64]| {
            let mut all = usual;
            if b.read(1) == 1 {
                ZIGZAG.iter().for_each(|&i| all[i] = b.read(8) as i32);
            }
            all
        };
        self.quant = [list(PLAIN), list([16; 64])];
        if size != self.size {
            (self.wide, self.high) = (size[0].div_ceil(16), size[1].div_ceil(16));
            let n = self.wide * self.high * 64;
            let empty = Planes([vec![16; 4 * n], vec![128; n], vec![128; n]]);
            (self.size, self.have) = (size, 0);
            (self.kept, self.now) = ([empty.clone(), empty.clone()], empty);
        }
        Ok(())
    }

    fn slice(&mut self, d: &[u8], row: usize, kind: Kind, mut ways: [Way; 2]) -> Result<()> {
        let t = tables();
        let b = &mut Bits { d, at: 0 };
        let mut scale = b.read(5) as i32;
        while b.read(1) == 1 {
            b.read(8);
            ensure!(b.at < d.len() * 8, "a slice without an end");
        }
        const GREY: [i32; 3] = [1024; 3];
        let mut dc = GREY;
        // (where the last one was, and from which pictures it came)
        let (mut place, mut from, mut first) = (row * self.wide, 0, true);
        let end = self.wide * self.high;
        // (up to 23 zeros are the end)
        while b.peek(23) != 0 || first {
            let mut step = 0;
            loop {
                match b.code(&t.steps, 11)? {
                    STUFF => {}
                    JUMP => step += 33,
                    n => break step += n as usize,
                }
            }
            if first {
                place += step - 1;
            } else if step > 1 {
                // those left out: as the last picture, or with the last one's vectors
                dc = GREY;
                if kind != Kind::Between {
                    (ways[0].last, from) = ([0; 2], FORTH);
                }
                for p in place + 1..(place + step).min(end) {
                    self.predict(p, from, &ways);
                }
                place += step;
            } else {
                place += 1;
            }
            first = false;
            ensure!(place < end, "a block outside the picture");

            let what = b.code(&t.kinds[kind as usize - 1], 6)?;
            if what & SCALE != 0 {
                scale = b.read(5) as i32;
            }
            let mut parts = 0x3f;
            if what & INTRA != 0 {
                ways.iter_mut().for_each(|w| w.last = [0; 2]);
            } else {
                dc = GREY;
                for (w, flag) in ways.iter_mut().zip([FORTH, BACK]) {
                    if what & flag != 0 {
                        w.read(b, t)?;
                    }
                }
                from = what & (FORTH | BACK);
                if from == 0 {
                    (ways[0].last, from) = ([0; 2], FORTH);
                }
                parts = if what & CODED != 0 { b.code(&t.coded, 9)? } else { 0 };
                self.predict(place, from, &ways);
            }
            for i in (0..6).filter(|i| parts & 32 >> i != 0) {
                self.block(b, t, place, i, scale, (what & INTRA != 0).then_some(&mut dc))?;
            }
        }
        Ok(())
    }

    /// One of the 6 blocks of the macroblock at `place`; `dc`: it stands on its own, else it is a difference.
    #[inline]
    fn block(
        &mut self,
        b: &mut Bits,
        t: &Tables,
        place: usize,
        i: usize,
        scale: i32,
        dc: Option<&mut [i32; 3]>,
    ) -> Result<()> {
        let plane = i.saturating_sub(3);
        let own = dc.is_some();
        let quant = &self.quant[usize::from(!own)];
        let mut c = [0i32; 64];
        let mut n = 0;
        // (the first code of a difference has a shorter one)
        let mut short = !own;
        if let Some(dc) = dc {
            let size = b.code(&t.dc[usize::from(plane > 0)], 9)? as u32;
            if size > 0 {
                let v = b.read(size) as i32;
                dc[plane] += 8 * if v < 1 << (size - 1) { v - (1 << size) + 1 } else { v };
            }
            c[0] = dc[plane];
            n = 1;
        }
        let mut most = 0;
        loop {
            let next = b.peek(32);
            let (long, v) = if short && next >> 31 == 1 {
                (1, rl(0, 1))
            } else if next >> 26 != 0 {
                t.short[(next >> 24) as usize]
            } else {
                t.long[(next >> 16) as usize]
            };
            short = false;
            ensure!(long > 0 && b.at < b.d.len() * 8, "a coefficient that is none");
            b.at += usize::from(long);
            let (run, level) = match v {
                END => break,
                ESCAPE => {
                    let run = b.read(6) as usize;
                    let level = match b.read(8) as u8 {
                        0 => b.read(8) as i32,
                        128 => b.read(8) as i32 - 256,
                        l => i32::from(l as i8),
                    };
                    (run, level)
                }
                v => {
                    b.at += 1;
                    let level = i32::from(v >> 6);
                    ((v & 63) as usize, if next << long >> 31 == 1 { -level } else { level })
                }
            };
            n += run;
            let at = *ZIGZAG.get(n).context("a block of more than 64")?;
            n += 1;
            most = most.max(at);
            let level = 2 * level + if own { 0 } else { level.signum() };
            let v = level * scale * quant[at] / 16;
            // (never an even one)
            let v = if v & 1 == 0 { v - v.signum() } else { v };
            c[at] = v.clamp(-2048, 2047);
        }

        let half = usize::from(plane > 0);
        let (x, y) = (place % self.wide, place / self.wide);
        let stride = self.wide * (16 >> half);
        let (x, y) = if half == 1 { (8 * x, 8 * y) } else { (16 * x + i % 2 * 8, 16 * y + i / 2 * 8) };
        let out = &mut self.now.0[plane][y * stride + x..];
        let lines = out.chunks_mut(stride).take(8).filter_map(|l| l.first_chunk_mut::<8>());
        if most == 0 {
            // (all the same)
            let v = (16383 * (8 * c[0] + 32)) >> 20;
            for line in lines {
                *line =
                    if own { [v.clamp(0, 255) as u8; 8] } else { line.map(|p| (i32::from(p) + v).clamp(0, 255) as u8) };
            }
            return Ok(());
        }
        let c = waves(&c);
        for (line, c) in lines.zip(&c) {
            for (p, v) in line.iter_mut().zip(c) {
                *p = (v + if own { 0 } else { i32::from(*p) }).clamp(0, 255) as u8;
            }
        }
        Ok(())
    }

    /// The macroblock at `place` from the pictures before and after it.
    fn predict(&mut self, place: usize, from: i16, ways: &[Way; 2]) {
        let (x, y) = (place % self.wide, place / self.wide);
        let (wide, high) = (self.wide * 16, self.high * 16);
        // (one between two is made from the older on, one ahead from the newer)
        let [older, newer] = &self.kept;
        let forth = (if self.between { older } else { newer }, ways[0].vector());
        let back = (newer, ways[1].vector());
        let (first, v) = if from & FORTH != 0 { forth } else { back };
        let second = (from & (FORTH | BACK) == FORTH | BACK).then_some(back);
        let half = |v: [i32; 2]| v.map(|n| n / 2);
        put::<16>(
            &mut self.now.0[0],
            &first.0[0],
            [wide, high],
            [16 * x, 16 * y],
            v,
            second.map(|s| (&s.0.0[0][..], s.1)),
        );
        for k in 1..3 {
            let second = second.map(|s| (&s.0.0[k][..], half(s.1)));
            put::<8>(&mut self.now.0[k], &first.0[k], [wide / 2, high / 2], [8 * x, 8 * y], half(v), second);
        }
    }
    /// A picture's visible part as RGBA (BT.601).
    pub fn rgba(&self, p: &Planes, out: &mut Vec<u8>) {
        let [w, h] = self.size;
        out.resize(4 * w * h, 255);
        let stride = self.wide * 16;
        for (y, line) in out.chunks_exact_mut(4 * w).enumerate() {
            let row = |k: usize, y: usize, s: usize| &p.0[k][y * s..(y + 1) * s];
            let (l, u, v) = (row(0, y, stride), row(1, y / 2, stride / 2), row(2, y / 2, stride / 2));
            // (sixteen at a time, for a processor that can)
            let parts = line.chunks_mut(64).zip(l.chunks(16)).zip(u.chunks(8).zip(v.chunks(8)));
            for ((out, l), (u, v)) in parts {
                let (mut ll, mut uu, mut vv) = ([0i32; 16], [0i32; 16], [0i32; 16]);
                for i in 0..16 {
                    ll[i] = 298 * (i32::from(l[i]) - 16) + 128;
                    uu[i] = i32::from(u[i / 2]) - 128;
                    vv[i] = i32::from(v[i / 2]) - 128;
                }
                let mut rgb = [[0i32; 16]; 3];
                for i in 0..16 {
                    rgb[0][i] = ((ll[i] + 409 * vv[i]) >> 8).clamp(0, 255);
                    rgb[1][i] = ((ll[i] - 100 * uu[i] - 208 * vv[i]) >> 8).clamp(0, 255);
                    rgb[2][i] = ((ll[i] + 516 * uu[i]) >> 8).clamp(0, 255);
                }
                for (i, o) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    *o = [rgb[0][i] as u8, rgb[1][i] as u8, rgb[2][i] as u8, 255];
                }
            }
        }
    }
}

/// N x N pixels at `at` from `from`, moved by `v` halves of a pixel; with a second picture the middle of both.
fn put<const N: usize>(
    to: &mut [u8],
    from: &[u8],
    size: [usize; 2],
    at: [usize; 2],
    v: [i32; 2],
    second: Option<(&[u8], [i32; 2])>,
) {
    let mut a = moved::<N>(from, size, at, v);
    if let Some((from, v)) = second {
        let b = moved::<N>(from, size, at, v);
        for (a, b) in a.iter_mut().zip(&b) {
            for (a, b) in a.iter_mut().zip(b) {
                *a = mean(*a, *b);
            }
        }
    }
    for (line, a) in to[at[1] * size[0] + at[0]..].chunks_mut(size[0]).zip(&a) {
        line[..N].copy_from_slice(a);
    }
}
#[inline]
fn mean(a: u8, b: u8) -> u8 {
    ((u16::from(a) + u16::from(b) + 1) >> 1) as u8
}
#[inline]
fn moved<const N: usize>(d: &[u8], [w, h]: [usize; 2], at: [usize; 2], v: [i32; 2]) -> [[u8; N]; N] {
    let mut out = [[0; N]; N];
    let half = [v[0] & 1, v[1] & 1];
    // (a good video never leaves the picture)
    let place = |k: usize, size: usize| (at[k] as i32 + (v[k] >> 1)).clamp(0, (size - N) as i32 - half[k]) as usize;
    let (x, y) = (place(0, w), place(1, h));
    let row = |i: usize, dx: usize| {
        let o = (y + i) * w + x + dx;
        d[o..o + N].first_chunk::<N>().copied().unwrap_or([0; N])
    };
    for (i, out) in out.iter_mut().enumerate() {
        let a = row(i, 0);
        *out = match half {
            [0, 0] => a,
            [1, 0] => {
                let b = row(i, 1);
                std::array::from_fn(|k| mean(a[k], b[k]))
            }
            [0, _] => {
                let b = row(i + 1, 0);
                std::array::from_fn(|k| mean(a[k], b[k]))
            }
            _ => {
                let (b, c, d) = (row(i, 1), row(i + 1, 0), row(i + 1, 1));
                let sum = |k: usize| u16::from(a[k]) + u16::from(b[k]) + u16::from(c[k]) + u16::from(d[k]) + 2;
                std::array::from_fn(|k| (sum(k) >> 2) as u8)
            }
        };
    }
    out
}

type Eight = [i32; 8];
/// Coefficients to pixels: the inverse cosine transform, of whole numbers, eight columns at once.
fn waves(c: &[i32; 64]) -> [Eight; 8] {
    let rows: [Eight; 8] = std::array::from_fn(|x| std::array::from_fn(|y| c[8 * y + x]));
    let rows = turned(&wave(&rows, 1 << 10, 11));
    // (its rounding: half of 1 << 20, in steps of the constant)
    wave(&rows, 16383 * 32, 20)
}
fn turned(a: &[Eight; 8]) -> [Eight; 8] {
    std::array::from_fn(|y| std::array::from_fn(|x| a[x][y]))
}
#[inline]
fn wave(r: &[Eight; 8], round: i32, shift: u32) -> [Eight; 8] {
    const W: [i32; 8] = [0, 22725, 21407, 19266, 16383, 12873, 8867, 4520];
    let mut out = [[0; 8]; 8];
    for k in 0..8 {
        let v = |i: usize| r[i][k];
        let (even, odd) = (W[4] * v(0) + round, W[4] * v(4));
        let (p, q) = (W[2] * v(2) + W[6] * v(6), W[6] * v(2) - W[2] * v(6));
        let a = [even + odd + p, even - odd + q, even - odd - q, even + odd - p];
        let b = [
            W[1] * v(1) + W[3] * v(3) + W[5] * v(5) + W[7] * v(7),
            W[3] * v(1) - W[7] * v(3) - W[1] * v(5) - W[5] * v(7),
            W[5] * v(1) - W[1] * v(3) + W[7] * v(5) + W[3] * v(7),
            W[7] * v(1) - W[5] * v(3) + W[3] * v(5) - W[1] * v(7),
        ];
        for i in 0..4 {
            out[i][k] = (a[i] + b[i]) >> shift;
            out[7 - i][k] = (a[i] - b[i]) >> shift;
        }
    }
    out
}

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
    28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54,
    47, 55, 62, 63,
];
/// The usual steps of blocks on their own.
const PLAIN: [i32; 64] = [
    8, 16, 19, 22, 26, 27, 29, 34, 16, 16, 22, 24, 27, 29, 34, 37, 19, 22, 26, 27, 29, 34, 34, 38, 22, 22, 26, 27, 29,
    34, 37, 40, 22, 26, 27, 29, 32, 35, 40, 48, 26, 27, 29, 32, 35, 40, 48, 58, 26, 27, 29, 34, 38, 46, 56, 69, 27, 29,
    35, 38, 46, 56, 69, 83,
];
/// To the next macroblock: 1, 2, ..
#[rustfmt::skip]
const STEPS: [&str; 33] = [
    "1", "011", "010", "0011", "0010", "00011", "00010", "0000111", "0000110", "00001011", "00001010", "00001001",
    "00001000", "00000111", "00000110", "0000010111", "0000010110", "0000010101", "0000010100", "0000010011",
    "0000010010", "00000100011", "00000100010", "00000100001", "00000100000", "00000011111", "00000011110",
    "00000011101", "00000011100", "00000011011", "00000011010", "00000011001", "00000011000",
];
/// What a macroblock has, by the picture's kind.
const WHOLE: [(&str, i16); 2] = [("1", INTRA), ("01", INTRA | SCALE)];
const AHEAD: [(&str, i16); 7] = [
    ("1", FORTH | CODED),
    ("01", CODED),
    ("001", FORTH),
    ("00011", INTRA),
    ("00010", FORTH | CODED | SCALE),
    ("00001", CODED | SCALE),
    ("000001", INTRA | SCALE),
];
const BETWEEN: [(&str, i16); 11] = [
    ("10", FORTH | BACK),
    ("11", FORTH | BACK | CODED),
    ("010", BACK),
    ("011", BACK | CODED),
    ("0010", FORTH),
    ("0011", FORTH | CODED),
    ("00011", INTRA),
    ("00010", FORTH | BACK | CODED | SCALE),
    ("000011", FORTH | CODED | SCALE),
    ("000010", BACK | CODED | SCALE),
    ("000001", INTRA | SCALE),
];
/// Which of the six blocks there are.
#[rustfmt::skip]
const PARTS: [(i16, &str); 63] = [
    (60, "111"), (4, "1101"), (8, "1100"), (16, "1011"), (32, "1010"), (12, "10011"), (48, "10010"), (20, "10001"),
    (40, "10000"), (28, "01111"), (44, "01110"), (52, "01101"), (56, "01100"), (1, "01011"), (61, "01010"),
    (2, "01001"), (62, "01000"), (24, "001111"), (36, "001110"), (3, "001101"), (63, "001100"), (5, "0010111"),
    (9, "0010110"), (17, "0010101"), (33, "0010100"), (6, "0010011"), (10, "0010010"), (18, "0010001"),
    (34, "0010000"), (7, "00011111"), (11, "00011110"), (19, "00011101"), (35, "00011100"), (13, "00011011"),
    (49, "00011010"), (21, "00011001"), (41, "00011000"), (14, "00010111"), (50, "00010110"), (22, "00010101"),
    (42, "00010100"), (15, "00010011"), (51, "00010010"), (23, "00010001"), (43, "00010000"), (25, "00001111"),
    (37, "00001110"), (26, "00001101"), (38, "00001100"), (29, "00001011"), (45, "00001010"), (53, "00001001"),
    (57, "00001000"), (30, "00000111"), (46, "00000110"), (54, "00000101"), (58, "00000100"), (31, "000000111"),
    (47, "000000110"), (55, "000000101"), (59, "000000100"), (27, "000000011"), (39, "000000010"),
];
/// How far a vector changes: 0, 1, .. (but for 0 a sign follows)
#[rustfmt::skip]
const MOTION: [&str; 17] = [
    "1", "01", "001", "0001", "000011", "0000101", "0000100", "0000011", "000001011", "000001010", "000001001",
    "0000010001", "0000010000", "0000001111", "0000001110", "0000001101", "0000001100",
];
/// How many bits a mean's difference has.
const LUMA: [&str; 9] = ["100", "00", "01", "101", "110", "1110", "11110", "111110", "1111110"];
const CHROMA: [&str; 9] = ["00", "01", "10", "110", "1110", "11110", "111110", "1111110", "11111110"];
/// (but for the sign)
#[rustfmt::skip]
const COEFFICIENTS: [(&str, i16); 112] = [
    ("10", END), ("11", rl(0, 1)), ("011", rl(1, 1)), ("0100", rl(0, 2)), ("0101", rl(2, 1)), ("0010 1", rl(0, 3)),
    ("0011 1", rl(3, 1)), ("0011 0", rl(4, 1)), ("0001 10", rl(1, 2)), ("0001 11", rl(5, 1)), ("0001 01", rl(6, 1)),
    ("0001 00", rl(7, 1)), ("0000 110", rl(0, 4)), ("0000 100", rl(2, 2)), ("0000 111", rl(8, 1)),
    ("0000 101", rl(9, 1)), ("0010 0110", rl(0, 5)), ("0010 0001", rl(0, 6)), ("0010 0101", rl(1, 3)),
    ("0010 0100", rl(3, 2)), ("0010 0111", rl(10, 1)), ("0010 0011", rl(11, 1)), ("0010 0010", rl(12, 1)),
    ("0010 0000", rl(13, 1)), ("0000 0010 10", rl(0, 7)), ("0000 0011 00", rl(1, 4)), ("0000 0010 11", rl(2, 3)),
    ("0000 0011 11", rl(4, 2)), ("0000 0010 01", rl(5, 2)), ("0000 0011 10", rl(14, 1)), ("0000 0011 01", rl(15, 1)),
    ("0000 0010 00", rl(16, 1)), ("0000 0001 1101", rl(0, 8)), ("0000 0001 1000", rl(0, 9)),
    ("0000 0001 0011", rl(0, 10)), ("0000 0001 0000", rl(0, 11)), ("0000 0001 1011", rl(1, 5)),
    ("0000 0001 0100", rl(2, 4)), ("0000 0001 1100", rl(3, 3)), ("0000 0001 0010", rl(4, 3)),
    ("0000 0001 1110", rl(6, 2)), ("0000 0001 0101", rl(7, 2)), ("0000 0001 0001", rl(8, 2)),
    ("0000 0001 1111", rl(17, 1)), ("0000 0001 1010", rl(18, 1)), ("0000 0001 1001", rl(19, 1)),
    ("0000 0001 0111", rl(20, 1)), ("0000 0001 0110", rl(21, 1)), ("0000 0000 1101 0", rl(0, 12)),
    ("0000 0000 1100 1", rl(0, 13)), ("0000 0000 1100 0", rl(0, 14)), ("0000 0000 1011 1", rl(0, 15)),
    ("0000 0000 1011 0", rl(1, 6)), ("0000 0000 1010 1", rl(1, 7)), ("0000 0000 1010 0", rl(2, 5)),
    ("0000 0000 1001 1", rl(3, 4)), ("0000 0000 1001 0", rl(5, 3)), ("0000 0000 1000 1", rl(9, 2)),
    ("0000 0000 1000 0", rl(10, 2)), ("0000 0000 1111 1", rl(22, 1)), ("0000 0000 1111 0", rl(23, 1)),
    ("0000 0000 1110 1", rl(24, 1)), ("0000 0000 1110 0", rl(25, 1)), ("0000 0000 1101 1", rl(26, 1)),
    ("0000 0000 0111 11", rl(0, 16)), ("0000 0000 0111 10", rl(0, 17)), ("0000 0000 0111 01", rl(0, 18)),
    ("0000 0000 0111 00", rl(0, 19)), ("0000 0000 0110 11", rl(0, 20)), ("0000 0000 0110 10", rl(0, 21)),
    ("0000 0000 0110 01", rl(0, 22)), ("0000 0000 0110 00", rl(0, 23)), ("0000 0000 0101 11", rl(0, 24)),
    ("0000 0000 0101 10", rl(0, 25)), ("0000 0000 0101 01", rl(0, 26)), ("0000 0000 0101 00", rl(0, 27)),
    ("0000 0000 0100 11", rl(0, 28)), ("0000 0000 0100 10", rl(0, 29)), ("0000 0000 0100 01", rl(0, 30)),
    ("0000 0000 0100 00", rl(0, 31)), ("0000 0000 0011 000", rl(0, 32)), ("0000 0000 0010 111", rl(0, 33)),
    ("0000 0000 0010 110", rl(0, 34)), ("0000 0000 0010 101", rl(0, 35)), ("0000 0000 0010 100", rl(0, 36)),
    ("0000 0000 0010 011", rl(0, 37)), ("0000 0000 0010 010", rl(0, 38)), ("0000 0000 0010 001", rl(0, 39)),
    ("0000 0000 0010 000", rl(0, 40)), ("0000 0000 0011 111", rl(1, 8)), ("0000 0000 0011 110", rl(1, 9)),
    ("0000 0000 0011 101", rl(1, 10)), ("0000 0000 0011 100", rl(1, 11)), ("0000 0000 0011 011", rl(1, 12)),
    ("0000 0000 0011 010", rl(1, 13)), ("0000 0000 0011 001", rl(1, 14)), ("0000 0000 0001 0011", rl(1, 15)),
    ("0000 0000 0001 0010", rl(1, 16)), ("0000 0000 0001 0001", rl(1, 17)), ("0000 0000 0001 0000", rl(1, 18)),
    ("0000 0000 0001 0100", rl(6, 3)), ("0000 0000 0001 1010", rl(11, 2)), ("0000 0000 0001 1001", rl(12, 2)),
    ("0000 0000 0001 1000", rl(13, 2)), ("0000 0000 0001 0111", rl(14, 2)), ("0000 0000 0001 0110", rl(15, 2)),
    ("0000 0000 0001 0101", rl(16, 2)), ("0000 0000 0001 1111", rl(27, 1)), ("0000 0000 0001 1110", rl(28, 1)),
    ("0000 0000 0001 1101", rl(29, 1)), ("0000 0000 0001 1100", rl(30, 1)), ("0000 0000 0001 1011", rl(31, 1)),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// No code begins with another, and what is left free is what the standard leaves.
    #[test]
    fn codes_are_whole() {
        let t = tables();
        let free = |t: &[(u8, i16)]| t.iter().filter(|c| c.0 == 0).count();
        let used = |codes: &[&str], n: u32| -> usize {
            codes.iter().map(|c| 1 << (n - c.bytes().filter(|b| *b != b' ').count() as u32)).sum()
        };
        assert_eq!(used(&STEPS, 11) + 2 + free(&t.steps), 2048);
        assert_eq!(used(&PARTS.map(|p| p.1), 9) + free(&t.coded), 512);
        assert_eq!(used(&MOTION, 10) + free(&t.motion), 1024);
        assert_eq!(used(&BETWEEN.map(|p| p.0), 6) + free(&t.kinds[2]), 64);
        assert_eq!((free(&t.dc[0]), free(&t.dc[1])), (4, 2));
        let all: Vec<_> = COEFFICIENTS.iter().map(|c| c.0).chain(["0000 01"]).collect();
        // (but for sixteen that begin with 12 zeros)
        assert_eq!(used(&all, 16), 65536 - 16);
        assert_eq!((free(&t.short), free(&t.long)), (4, 16));
    }

    #[test]
    fn a_wave_is_the_transform() {
        let mut c = [0; 64];
        (c[0], c[1], c[8], c[27], c[63]) = (800, -300, 77, 121, -45);
        let got = waves(&c);
        let k = |u: usize, x: usize| {
            let s = if u == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1. };
            s * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.).cos() / 2.
        };
        for (n, got) in got.as_flattened().iter().enumerate() {
            let want: f64 = (0..64).map(|i| f64::from(c[i]) * k(i % 8, n % 8) * k(i / 8, n / 8)).sum();
            assert!((want - f64::from(*got)).abs() < 1.01, "{n}: {want} {got}");
        }
    }

    #[test]
    fn packets_are_sorted() {
        let mut d = vec![0, 0, 1, 0xba, 0x21, 0, 1, 0, 1, 0x80, 0, 1];
        d.extend([0, 0, 1, 0xbe, 0, 2, 0xff, 0xff]);
        d.extend([0, 0, 1, 0xe0, 0, 8, 0xff, 0x40, 0, 0x0f, 1, 2, 3, 4]);
        d.extend([0, 0, 0, 0, 1, 0xc0, 0, 7, 0x21, 0, 1, 0, 1, 9, 8]);
        d.extend([0, 0, 1, 0xb9]);
        for piece in [1, 7, d.len()] {
            let mut parts = Demux::default();
            d.chunks(piece).for_each(|p| parts.feed(p).unwrap());
            assert_eq!((parts.video, parts.sound), (vec![1, 2, 3, 4], vec![9, 8]), "by {piece}");
        }
        assert!(Demux::default().feed(&d[1..]).is_err(), "no head");
    }

    #[test]
    fn pictures_come_when_they_are_whole() {
        // a sequence's head, a group's, two pictures (whole, ahead)
        let one = |kind: u8| vec![0, 0, 1, 0, 0, kind << 3, 7, 7];
        let video = [vec![0, 0, 1, 0xb3, 9, 0, 0, 1, 0xb8, 9], one(1), one(2)].concat();
        let mut parts = Demux { video: video[..20].to_vec(), ..Default::default() };
        assert_eq!(parts.take(false).unwrap(), (vec![], vec![]));
        parts.video.extend(&video[20..]);
        assert_eq!(parts.take(false).unwrap(), (vec![(18, Kind::Whole)], video[..18].to_vec()));
        assert_eq!(parts.take(true).unwrap(), (vec![(8, Kind::Ahead)], video[18..].to_vec()));
    }

    /// Whatever is in it, a damaged video is an error or a wrong picture.
    #[test]
    fn damage_is_no_panic() {
        // 32 x 32, then a whole picture and one ahead, of noise
        let head = [0, 0, 1, 0xb3, 2, 0, 0x20, 0x18, 0xff, 0xff, 0xe0, 0];
        let mut seed = 1u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as u8
        };
        for round in 0..4000 {
            let mut v = Decoder::new();
            for kind in [1u8, 2, 3, 2, 3] {
                let mut d = head.to_vec();
                d.extend([0, 0, 1, 0, 0, kind << 3 | 7, 0xff, 0xfc | noise() & 3, noise(), noise()]);
                for row in 1..3 {
                    d.extend([0, 0, 1, row, noise() & 0xfb]);
                    d.extend((0..round % 60).map(|_| noise()));
                }
                let _ = v.decode(&d);
                let _ = pictures(&d);
            }
        }
    }
}
