//! A small x86 interpreter: enough of a Pentium III to run the game's own stage code (`stage.rs`), whose motion exists
//! nowhere else. Flat memory, no paging, no exceptions; an instruction it does not know is an error.

use anyhow::{Result, bail, ensure};

pub const EAX: usize = 0;
pub const ECX: usize = 1;
pub const EDX: usize = 2;
pub const EBX: usize = 3;
pub const ESP: usize = 4;
pub const ESI: usize = 6;
/// The return address that ends `Cpu::call`.
const STOP: u32 = 0xffff_fff0;

#[derive(Clone)]
pub struct Cpu {
    pub r: [u32; 8],
    pub eip: u32,
    pub mem: Vec<u8>,
    cf: bool,
    zf: bool,
    sf: bool,
    of: bool,
    pf: bool,
    df: bool,
    st: [f64; 8],
    top: usize,
    cw: u16,
    /// the compare bits C0, C2, C3 of the status word
    cc: u16,
    xmm: [[u32; 4]; 8],
    /// what an fs: address adds
    pub fs: u32,
    seg: u32,
    /// steps left
    pub fuel: u64,
}

#[derive(Clone, Copy)]
enum At {
    Reg(usize),
    Mem(u32),
}

type Hook<'a> = &'a mut dyn FnMut(&mut Cpu) -> Result<Option<u32>>;

impl Cpu {
    pub fn new(size: usize) -> Cpu {
        let mut c = Cpu {
            r: [0; 8],
            eip: 0,
            mem: vec![0; size],
            cf: false,
            zf: false,
            sf: false,
            of: false,
            pf: false,
            df: false,
            st: [0.0; 8],
            top: 0,
            cw: 0x27f,
            cc: 0,
            xmm: [[0; 4]; 8],
            fs: 0,
            seg: 0,
            fuel: 0,
        };
        c.r[ESP] = size as u32 - 0x100;
        c
    }

    fn slice(&self, a: u32, n: usize) -> Result<usize> {
        // (the Xbox maps its memory again at 0x80000000)
        let a = (a & 0x7fff_ffff) as usize;
        ensure!(a + n <= self.mem.len(), "0x{:x}: memory 0x{a:x}", self.eip);
        Ok(a)
    }
    pub fn load(&self, a: u32, n: usize) -> Result<u32> {
        let a = self.slice(a, n)?;
        if let (4, Some(b)) = (n, self.mem[a..].first_chunk()) {
            return Ok(u32::from_le_bytes(*b));
        }
        Ok(self.mem[a..a + n].iter().rev().fold(0, |v, &b| v << 8 | u32::from(b)))
    }
    pub fn store(&mut self, a: u32, n: usize, v: u32) -> Result<()> {
        let a = self.slice(a, n)?;
        self.mem[a..a + n].copy_from_slice(&v.to_le_bytes()[..n]);
        Ok(())
    }
    pub fn u32(&self, a: u32) -> Result<u32> {
        self.load(a, 4)
    }
    pub fn f32(&self, a: u32) -> Result<f32> {
        Ok(f32::from_bits(self.load(a, 4)?))
    }
    fn u64(&self, a: u32) -> Result<u64> {
        Ok(u64::from(self.u32(a)?) | u64::from(self.u32(a.wrapping_add(4))?) << 32)
    }
    fn store64(&mut self, a: u32, v: u64) -> Result<()> {
        self.store(a, 4, v as u32)?;
        self.store(a.wrapping_add(4), 4, (v >> 32) as u32)
    }
    pub fn push(&mut self, v: u32) -> Result<()> {
        self.r[ESP] = self.r[ESP].wrapping_sub(4);
        self.store(self.r[ESP], 4, v)
    }
    fn pop(&mut self) -> Result<u32> {
        let v = self.u32(self.r[ESP])?;
        self.r[ESP] = self.r[ESP].wrapping_add(4);
        Ok(v)
    }
    /// Argument `i` on the stack, seen from a hook (before the prologue).
    pub fn arg(&self, i: u32) -> Result<u32> {
        self.u32(self.r[ESP] + 4 + 4 * i)
    }
    pub fn fpush(&mut self, v: f64) {
        self.top = (self.top + 7) % 8;
        self.st[self.top] = v;
    }
    fn fpop(&mut self) -> f64 {
        let v = self.st[self.top];
        self.top = (self.top + 1) % 8;
        v
    }

    /// Calls a function with `args`. `hook` sees every call's target first: `Some(n)` stands for the function, which
    /// takes `n` bytes off the stack.
    pub fn call(&mut self, f: u32, args: &[u32], hook: Hook) -> Result<()> {
        let sp = self.r[ESP];
        for &a in args.iter().rev() {
            self.push(a)?;
        }
        self.push(STOP)?;
        self.eip = f;
        while self.eip != STOP {
            ensure!(self.fuel > 0, "0x{:x}: it does not end", self.eip);
            self.fuel -= 1;
            if self.step()?
                && self.eip != STOP
                && let Some(n) = hook(self)?
            {
                self.eip = self.pop()?;
                self.r[ESP] += n;
            }
        }
        self.r[ESP] = sp;
        Ok(())
    }

    fn fetch(&mut self, n: usize) -> Result<u32> {
        let v = self.load(self.eip, n)?;
        self.eip += n as u32;
        Ok(v)
    }
    /// A sign-extended immediate byte.
    fn imm8(&mut self) -> Result<u32> {
        Ok(self.fetch(1)? as i8 as u32)
    }

    fn modrm(&mut self) -> Result<(usize, At)> {
        let b = self.fetch(1)? as usize;
        let (md, reg, rm) = (b >> 6, b >> 3 & 7, b & 7);
        if md == 3 {
            return Ok((reg, At::Reg(rm)));
        }
        let mut a = self.seg;
        let mut base = rm;
        if rm == 4 {
            let s = self.fetch(1)? as usize;
            base = s & 7;
            if s >> 3 & 7 != 4 {
                a = self.r[s >> 3 & 7] << (s >> 6);
            }
        }
        if base == 5 && md == 0 {
            a = a.wrapping_add(self.fetch(4)?);
        } else {
            a = a.wrapping_add(self.r[base]);
        }
        a = a.wrapping_add(match md {
            1 => self.imm8()?,
            2 => self.fetch(4)?,
            _ => 0,
        });
        Ok((reg, At::Mem(a)))
    }

    fn reg(&self, i: usize, n: usize) -> u32 {
        match n {
            1 if i >= 4 => self.r[i - 4] >> 8 & 0xff,
            1 => self.r[i] & 0xff,
            2 => self.r[i] & 0xffff,
            _ => self.r[i],
        }
    }
    fn set_reg(&mut self, i: usize, n: usize, v: u32) {
        match n {
            1 if i >= 4 => self.r[i - 4] = self.r[i - 4] & !0xff00 | (v & 0xff) << 8,
            1 => self.r[i] = self.r[i] & !0xff | v & 0xff,
            2 => self.r[i] = self.r[i] & !0xffff | v & 0xffff,
            _ => self.r[i] = v,
        }
    }
    fn get(&self, at: At, n: usize) -> Result<u32> {
        match at {
            At::Reg(i) => Ok(self.reg(i, n)),
            At::Mem(a) => self.load(a, n),
        }
    }
    fn set(&mut self, at: At, n: usize, v: u32) -> Result<()> {
        match at {
            At::Reg(i) => self.set_reg(i, n, v),
            At::Mem(a) => self.store(a, n, v)?,
        }
        Ok(())
    }

    fn szp(&mut self, v: u32, n: usize) -> u32 {
        let v = v & mask(n);
        self.zf = v == 0;
        self.sf = v >> (8 * n - 1) & 1 != 0;
        self.pf = (v as u8).count_ones().is_multiple_of(2);
        v
    }
    /// add, or, adc, sbb, and, sub, xor, cmp
    fn alu(&mut self, op: usize, a: u32, b: u32, n: usize) -> u32 {
        let (a, b, top) = (a & mask(n), b & mask(n), 8 * n - 1);
        match op {
            0 | 2 => {
                let s = u64::from(a) + u64::from(b) + u64::from(op == 2 && self.cf);
                self.cf = s >> (8 * n) != 0;
                self.of = (a ^ s as u32) & (b ^ s as u32) & 1 << top != 0;
                self.szp(s as u32, n)
            }
            3 | 5 | 7 => {
                let c = u64::from(op == 3 && self.cf);
                let s = u64::from(a).wrapping_sub(u64::from(b)).wrapping_sub(c);
                self.cf = u64::from(a) < u64::from(b) + c;
                self.of = (a ^ b) & (a ^ s as u32) & 1 << top != 0;
                self.szp(s as u32, n)
            }
            _ => {
                (self.cf, self.of) = (false, false);
                let v = match op {
                    1 => a | b,
                    4 => a & b,
                    _ => a ^ b,
                };
                self.szp(v, n)
            }
        }
    }
    fn shift(&mut self, op: usize, a: u32, by: u32, n: usize) -> Result<u32> {
        let (bits, by, a) = (8 * n as u32, by & 31, a & mask(n));
        if by == 0 {
            return Ok(a);
        }
        let top = |v: u32| v >> (bits - 1) & 1 != 0;
        Ok(match op {
            0 | 1 => {
                let k = by % bits;
                let v = if op == 0 {
                    a << k | a.checked_shr(bits - k).unwrap_or(0)
                } else {
                    a >> k | a.checked_shl(bits - k).unwrap_or(0)
                };
                self.cf = if op == 0 { v & 1 != 0 } else { top(v) };
                v & mask(n)
            }
            4 | 6 => {
                let v = u64::from(a) << by;
                self.cf = v >> bits & 1 != 0;
                self.of = top(v as u32) != self.cf;
                self.szp(v as u32, n)
            }
            5 => {
                self.cf = u64::from(a) >> (by - 1) & 1 != 0;
                self.of = top(a);
                self.szp((u64::from(a) >> by) as u32, n)
            }
            7 => {
                let s = i64::from((a << (32 - bits)) as i32 >> (32 - bits));
                self.cf = s >> (by - 1) & 1 != 0;
                self.of = false;
                self.szp((s >> by) as u32, n)
            }
            _ => bail!("0x{:x}: a rotate through carry", self.eip),
        })
    }
    fn cond(&self, c: u32) -> bool {
        let v = match c >> 1 {
            0 => self.of,
            1 => self.cf,
            2 => self.zf,
            3 => self.cf || self.zf,
            4 => self.sf,
            5 => self.pf,
            6 => self.sf != self.of,
            _ => self.zf || self.sf != self.of,
        };
        v != (c & 1 != 0)
    }

    /// Runs an instruction; true after a jump or call to elsewhere (where a hook may stand).
    fn step(&mut self) -> Result<bool> {
        let start = self.eip;
        let (mut n, mut rep) = (4, 0);
        self.seg = 0;
        let op = loop {
            match self.fetch(1)? {
                0x66 => n = 2,
                p @ (0xf2 | 0xf3) => rep = p,
                0x64 => self.seg = self.fs,
                0x26 | 0x2e | 0x36 | 0x3e => {}
                op => break op,
            }
        };
        // the operand size of the instructions that come as a byte and a word form
        let w = if op & 1 == 0 { 1 } else { n };
        let lo = (op & 7) as usize;
        match op {
            0x00..=0x3f if op & 7 < 6 => {
                let k = (op >> 3) as usize;
                let (dst, a, b) = if op & 7 < 4 {
                    let (reg, rm) = self.modrm()?;
                    let (x, y) = if op & 2 == 0 { (rm, At::Reg(reg)) } else { (At::Reg(reg), rm) };
                    (x, self.get(x, w)?, self.get(y, w)?)
                } else {
                    (At::Reg(EAX), self.reg(EAX, w), self.fetch(w)?)
                };
                let v = self.alu(k, a, b, w);
                if k != 7 {
                    self.set(dst, w, v)?;
                }
            }
            0x40..=0x4f => {
                let c = self.cf;
                let v = self.alu(if op < 0x48 { 0 } else { 5 }, self.reg(lo, n), 1, n);
                self.cf = c;
                self.set_reg(lo, n, v);
            }
            0x50..=0x57 => self.push(self.r[lo])?,
            0x58..=0x5f => {
                let v = self.pop()?;
                self.r[lo] = v;
            }
            0x68 => {
                let v = self.fetch(4)?;
                self.push(v)?;
            }
            0x6a => {
                let v = self.imm8()?;
                self.push(v)?;
            }
            0x69 | 0x6b => {
                let (reg, rm) = self.modrm()?;
                let a = self.get(rm, n)?;
                let b = if op == 0x6b { self.imm8()? } else { self.fetch(n)? };
                self.set_reg(reg, n, a.wrapping_mul(b));
            }
            0x70..=0x7f => {
                let d = self.imm8()?;
                if self.cond(op & 15) {
                    self.eip = self.eip.wrapping_add(d);
                }
            }
            0x80 | 0x81 | 0x83 => {
                let (k, rm) = self.modrm()?;
                let a = self.get(rm, w)?;
                let b = if op == 0x81 { self.fetch(n)? } else { self.imm8()? };
                let v = self.alu(k, a, b, w);
                if k != 7 {
                    self.set(rm, w, v)?;
                }
            }
            0x84 | 0x85 => {
                let (reg, rm) = self.modrm()?;
                self.alu(4, self.get(rm, w)?, self.reg(reg, w), w);
            }
            0x86 | 0x87 => {
                let (reg, rm) = self.modrm()?;
                let (a, b) = (self.get(rm, w)?, self.reg(reg, w));
                self.set(rm, w, b)?;
                self.set_reg(reg, w, a);
            }
            0x88 | 0x89 => {
                let (reg, rm) = self.modrm()?;
                self.set(rm, w, self.reg(reg, w))?;
            }
            0x8a | 0x8b => {
                let (reg, rm) = self.modrm()?;
                let v = self.get(rm, w)?;
                self.set_reg(reg, w, v);
            }
            0x8d => match self.modrm()? {
                (reg, At::Mem(a)) => self.r[reg] = a,
                _ => bail!("0x{start:x}: lea of a register"),
            },
            0x90 => {}
            0x91..=0x97 => self.r.swap(EAX, lo),
            0x98 => {
                self.r[EAX] = if n == 2 {
                    self.r[EAX] & !0xffff | (self.r[EAX] as i8 as u32) & 0xffff
                } else {
                    self.r[EAX] as i16 as u32
                }
            }
            0x99 => {
                let s = self.reg(EAX, n) >> (8 * n - 1) & 1;
                self.set_reg(EDX, n, 0u32.wrapping_sub(s));
            }
            0x9b => {}
            0x9e => {
                let f = self.r[EAX] >> 8;
                (self.sf, self.zf, self.pf, self.cf) = (f & 0x80 != 0, f & 0x40 != 0, f & 4 != 0, f & 1 != 0);
            }
            0xa0..=0xa3 => {
                let a = self.fetch(4)?.wrapping_add(self.seg);
                if op < 0xa2 {
                    let v = self.load(a, w)?;
                    self.set_reg(EAX, w, v);
                } else {
                    self.store(a, w, self.reg(EAX, w))?;
                }
            }
            0xa8 | 0xa9 => {
                let b = self.fetch(w)?;
                self.alu(4, self.reg(EAX, w), b, w);
            }
            0xa4..=0xa7 | 0xaa..=0xaf => self.string(op, w, rep)?,
            0xb0..=0xb7 => {
                let v = self.fetch(1)?;
                self.set_reg(lo, 1, v);
            }
            0xb8..=0xbf => {
                let v = self.fetch(n)?;
                self.set_reg(lo, n, v);
            }
            0xc0 | 0xc1 | 0xd0..=0xd3 => {
                let (k, rm) = self.modrm()?;
                let a = self.get(rm, w)?;
                let by = match op {
                    0xc0 | 0xc1 => self.fetch(1)?,
                    0xd0 | 0xd1 => 1,
                    _ => self.r[ECX] & 0xff,
                };
                let v = self.shift(k, a, by, w)?;
                self.set(rm, w, v)?;
            }
            0xc2 | 0xc3 => {
                let k = if op == 0xc2 { self.fetch(2)? } else { 0 };
                self.eip = self.pop()?;
                self.r[ESP] = self.r[ESP].wrapping_add(k);
            }
            0xc6 | 0xc7 => {
                let (_, rm) = self.modrm()?;
                let v = self.fetch(w)?;
                self.set(rm, w, v)?;
            }
            0xc9 => {
                self.r[ESP] = self.r[5];
                self.r[5] = self.pop()?;
            }
            0xd8..=0xdf => self.fpu(op)?,
            0xe3 => {
                let d = self.imm8()?;
                if self.r[ECX] == 0 {
                    self.eip = self.eip.wrapping_add(d);
                }
            }
            0xe8 | 0xe9 => {
                let d = self.fetch(4)?;
                if op == 0xe8 {
                    self.push(self.eip)?;
                }
                self.eip = self.eip.wrapping_add(d);
                return Ok(true);
            }
            0xeb => {
                let d = self.imm8()?;
                self.eip = self.eip.wrapping_add(d);
            }
            0xf6 | 0xf7 => self.group3(w)?,
            0xfe | 0xff => {
                let (k, rm) = self.modrm()?;
                let a = self.get(rm, w)?;
                match k {
                    0 | 1 => {
                        let c = self.cf;
                        let v = self.alu(5 * k, a, 1, w);
                        self.cf = c;
                        self.set(rm, w, v)?;
                    }
                    2 | 4 if op == 0xff => {
                        if k == 2 {
                            self.push(self.eip)?;
                        }
                        self.eip = a;
                        return Ok(true);
                    }
                    6 if op == 0xff => self.push(a)?,
                    _ => bail!("0x{start:x}: ff /{k}"),
                }
            }
            0x0f => self.two_byte(start, n, rep)?,
            _ => bail!("0x{start:x}: instruction 0x{op:x}"),
        }
        Ok(false)
    }

    fn string(&mut self, op: u32, w: usize, rep: u32) -> Result<()> {
        let d = if self.df { 0u32.wrapping_sub(w as u32) } else { w as u32 };
        while rep == 0 || self.r[ECX] > 0 {
            let (si, di) = (self.r[6], self.r[7]);
            let compare = match op & !1 {
                0xa4 => {
                    let v = self.load(si, w)?;
                    self.store(di, w, v)?;
                    false
                }
                0xaa => {
                    self.store(di, w, self.r[EAX])?;
                    false
                }
                0xac => {
                    let v = self.load(si, w)?;
                    self.set_reg(EAX, w, v);
                    false
                }
                0xa6 => {
                    self.alu(7, self.load(si, w)?, self.load(di, w)?, w);
                    true
                }
                _ => {
                    self.alu(7, self.reg(EAX, w), self.load(di, w)?, w);
                    true
                }
            };
            if matches!(op & !1, 0xa4 | 0xa6 | 0xac) {
                self.r[6] = si.wrapping_add(d);
            }
            if op & !1 != 0xac {
                self.r[7] = di.wrapping_add(d);
            }
            if rep == 0 {
                break;
            }
            self.r[ECX] -= 1;
            if compare && self.zf != (rep == 0xf3) {
                break;
            }
        }
        Ok(())
    }

    fn group3(&mut self, w: usize) -> Result<()> {
        let (k, rm) = self.modrm()?;
        let a = self.get(rm, w)?;
        match k {
            0 | 1 => {
                let b = self.fetch(w)?;
                self.alu(4, a, b, w);
            }
            2 => self.set(rm, w, !a)?,
            3 => {
                let v = self.alu(5, 0, a, w);
                self.set(rm, w, v)?;
            }
            _ if w == 4 => {
                let wide = u64::from(self.r[EDX]) << 32 | u64::from(self.r[EAX]);
                ensure!(k < 6 || a != 0, "0x{:x}: division by zero", self.eip);
                let (lo, hi) = match k {
                    4 => {
                        let v = u64::from(self.r[EAX]) * u64::from(a);
                        (v as u32, (v >> 32) as u32)
                    }
                    5 => {
                        let v = i64::from(self.r[EAX] as i32) * i64::from(a as i32);
                        (v as u32, (v >> 32) as u32)
                    }
                    6 => ((wide / u64::from(a)) as u32, (wide % u64::from(a)) as u32),
                    _ => {
                        let (x, y) = (wide as i64, i64::from(a as i32));
                        (x.wrapping_div(y) as u32, x.wrapping_rem(y) as u32)
                    }
                };
                if k < 6 {
                    self.cf = if k == 4 { hi != 0 } else { hi != ((lo as i32) >> 31) as u32 };
                    self.of = self.cf;
                }
                (self.r[EAX], self.r[EDX]) = (lo, hi);
            }
            4 | 5 if w == 1 => {
                let al = self.r[EAX];
                let v = if k == 4 {
                    (al & 0xff) * (a & 0xff)
                } else {
                    (i32::from(al as i8) * i32::from(a as i8)) as u32 & 0xffff
                };
                self.r[EAX] = al & !0xffff | v;
                self.cf = if k == 4 { v > 0xff } else { v as u8 as i8 as i16 != v as i16 };
                self.of = self.cf;
            }
            _ => bail!("0x{:x}: a narrow multiplication", self.eip),
        }
        Ok(())
    }

    fn two_byte(&mut self, start: u32, n: usize, rep: u32) -> Result<()> {
        let op = self.fetch(1)?;
        match op {
            0x09 => {}
            0x18 | 0x0d => {
                self.modrm()?;
            }
            0x31 => (self.r[EAX], self.r[EDX]) = (self.fuel as u32, 0),
            0x40..=0x4f => {
                let (reg, rm) = self.modrm()?;
                let v = self.get(rm, n)?;
                if self.cond(op & 15) {
                    self.set_reg(reg, n, v);
                }
            }
            0x80..=0x8f => {
                let d = self.fetch(4)?;
                if self.cond(op & 15) {
                    self.eip = self.eip.wrapping_add(d);
                }
            }
            0x90..=0x9f => {
                let (_, rm) = self.modrm()?;
                self.set(rm, 1, u32::from(self.cond(op & 15)))?;
            }
            0xaf => {
                let (reg, rm) = self.modrm()?;
                let v = self.reg(reg, n).wrapping_mul(self.get(rm, n)?);
                self.set_reg(reg, n, v);
            }
            0xb6 | 0xb7 | 0xbe | 0xbf => {
                let (reg, rm) = self.modrm()?;
                let v = self.get(rm, 1 + (op & 1) as usize)?;
                self.set_reg(
                    reg,
                    n,
                    match op {
                        0xbe => v as i8 as u32,
                        0xbf => v as i16 as u32,
                        _ => v,
                    },
                );
            }
            0xa4 | 0xa5 | 0xac | 0xad if n == 4 => {
                let (reg, rm) = self.modrm()?;
                let by = if op & 1 == 0 { self.fetch(1)? } else { self.r[ECX] } & 31;
                let (a, b) = (self.get(rm, 4)?, self.r[reg]);
                if by > 0 {
                    let v = if op < 0xa8 { a << by | b >> (32 - by) } else { a >> by | b << (32 - by) };
                    let v = self.szp(v, 4);
                    self.set(rm, 4, v)?;
                }
            }
            _ => return self.sse(start, op, rep),
        }
        Ok(())
    }

    fn sse(&mut self, start: u32, op: u32, rep: u32) -> Result<()> {
        let (reg, rm) = self.modrm()?;
        let one = rep == 0xf3;
        ensure!(rep != 0xf2, "0x{start:x}: SSE2");
        let whole = |c: &Cpu| -> Result<[u32; 4]> {
            Ok(match rm {
                At::Reg(i) => c.xmm[i],
                At::Mem(a) if one => [c.u32(a)?, 0, 0, 0],
                At::Mem(a) => [c.u32(a)?, c.u32(a + 4)?, c.u32(a + 8)?, c.u32(a + 12)?],
            })
        };
        let pair = |c: &Cpu, high: usize| -> Result<[u32; 2]> {
            Ok(match rm {
                At::Reg(i) => [c.xmm[i][high], c.xmm[i][high + 1]],
                At::Mem(a) => [c.u32(a)?, c.u32(a + 4)?],
            })
        };
        match op {
            0x10 | 0x28 => {
                let v = whole(self)?;
                if one && matches!(rm, At::Reg(_)) { self.xmm[reg][0] = v[0] } else { self.xmm[reg] = v }
            }
            0x11 | 0x29 | 0x2b => {
                let v = self.xmm[reg];
                match rm {
                    At::Reg(i) if one => self.xmm[i][0] = v[0],
                    At::Reg(i) => self.xmm[i] = v,
                    At::Mem(a) => {
                        for (k, &x) in v.iter().enumerate().take(if one { 1 } else { 4 }) {
                            self.store(a + 4 * k as u32, 4, x)?;
                        }
                    }
                }
            }
            // (from a register: its other half)
            0x12 => {
                let v = pair(self, 2)?;
                self.xmm[reg][..2].copy_from_slice(&v)
            }
            0x16 => {
                let v = pair(self, 0)?;
                self.xmm[reg][2..].copy_from_slice(&v)
            }
            0x13 | 0x17 => {
                let At::Mem(a) = rm else { bail!("0x{start:x}: 0f {op:x}") };
                let h = if op == 0x13 { 0 } else { 2 };
                self.store(a, 4, self.xmm[reg][h])?;
                self.store(a + 4, 4, self.xmm[reg][h + 1])?;
            }
            0x14 | 0x15 => {
                let (a, b, h) = (self.xmm[reg], whole(self)?, if op == 0x14 { 0 } else { 2 });
                self.xmm[reg] = [a[h], b[h], a[h + 1], b[h + 1]];
            }
            0x2c | 0x2d => {
                let v = f32::from_bits(whole(self)?[0]);
                self.r[reg] = if op == 0x2c { v as i32 } else { v.round_ties_even() as i32 } as u32;
            }
            0x2a if one => {
                let v = self.get(rm, 4)? as i32 as f32;
                self.xmm[reg][0] = v.to_bits();
            }
            0x2e | 0x2f => {
                let (a, b) = (f32::from_bits(self.xmm[reg][0]), f32::from_bits(whole(self)?[0]));
                let un = a.is_nan() || b.is_nan();
                (self.zf, self.pf, self.cf, self.of, self.sf) = (a == b || un, un, a < b || un, false, false);
            }
            0x50 => self.r[reg] = whole(self)?.iter().enumerate().map(|(i, x)| x >> 31 << i).sum(),
            0x51..=0x5f => {
                let b = whole(self)?;
                for (k, &y) in b.iter().enumerate().take(if one { 1 } else { 4 }) {
                    let x = self.xmm[reg][k];
                    let (p, q) = (f32::from_bits(x), f32::from_bits(y));
                    self.xmm[reg][k] = match op {
                        0x51 => q.sqrt().to_bits(),
                        0x52 => (1.0 / q.sqrt()).to_bits(),
                        0x53 => (1.0 / q).to_bits(),
                        0x54 => x & y,
                        0x55 => !x & y,
                        0x56 => x | y,
                        0x57 => x ^ y,
                        0x58 => (p + q).to_bits(),
                        0x59 => (p * q).to_bits(),
                        0x5c => (p - q).to_bits(),
                        0x5d => {
                            if p < q {
                                x
                            } else {
                                y
                            }
                        }
                        0x5e => (p / q).to_bits(),
                        0x5f => {
                            if p > q {
                                x
                            } else {
                                y
                            }
                        }
                        _ => bail!("0x{start:x}: 0f {op:x}"),
                    };
                }
            }
            0xc2 | 0xc6 => {
                let (a, b) = (self.xmm[reg], whole(self)?);
                let i = self.fetch(1)? as usize;
                if op == 0xc6 {
                    self.xmm[reg] = [a[i & 3], a[i >> 2 & 3], b[i >> 4 & 3], b[i >> 6 & 3]];
                    return Ok(());
                }
                for k in 0..if one { 1 } else { 4 } {
                    let (p, q) = (f32::from_bits(a[k]), f32::from_bits(b[k]));
                    let v = match i & 3 {
                        0 => p == q,
                        1 => p < q,
                        2 => p <= q,
                        _ => p.is_nan() || q.is_nan(),
                    } != (i & 4 != 0);
                    self.xmm[reg][k] = 0u32.wrapping_sub(u32::from(v));
                }
            }
            _ => bail!("0x{start:x}: instruction 0x0f {op:x}"),
        }
        Ok(())
    }

    fn compare(&mut self, b: f64) {
        let a = self.st[self.top];
        self.cc = if a.is_nan() || b.is_nan() { 0x4500 } else { u16::from(a < b) << 8 | u16::from(a == b) << 14 };
    }
    fn round(&self, v: f64) -> f64 {
        match self.cw >> 10 & 3 {
            0 => v.round_ties_even(),
            1 => v.floor(),
            2 => v.ceil(),
            _ => v.trunc(),
        }
    }
    /// add, mul, com, comp, sub, subr, div, divr of st0 with `b`
    fn farith(&mut self, k: usize, b: f64) -> Option<f64> {
        let a = self.st[self.top];
        Some(match k {
            0 => a + b,
            1 => a * b,
            2 | 3 => {
                self.compare(b);
                return None;
            }
            4 => a - b,
            5 => b - a,
            6 => a / b,
            _ => b / a,
        })
    }

    fn fpu(&mut self, op: u32) -> Result<()> {
        let start = self.eip;
        let (k, rm) = self.modrm()?;
        let t = self.top;
        match rm {
            At::Mem(a) => {
                // a load, store or operation in one of four forms
                let form = op >> 1 & 3;
                let whole = |v: f64| if v.abs() < 9.3e18 { v as i64 } else { i64::MIN };
                if op & 1 == 0 || matches!((op, k), (0xd9 | 0xdb | 0xdd | 0xdf, 0)) {
                    let v = match form {
                        0 => f64::from(self.f32(a)?),
                        1 => f64::from(self.u32(a)? as i32),
                        2 => f64::from_bits(self.u64(a)?),
                        _ => f64::from(self.load(a, 2)? as i16),
                    };
                    if op & 1 != 0 {
                        self.fpush(v);
                        return Ok(());
                    }
                    match self.farith(k, v) {
                        Some(v) => self.st[t] = v,
                        None if k == 3 => {
                            self.fpop();
                        }
                        None => {}
                    }
                    return Ok(());
                }
                let v = self.st[t];
                match (op, k) {
                    (0xd9, 2 | 3) => self.store(a, 4, (v as f32).to_bits())?,
                    (0xdd, 2 | 3) => self.store64(a, v.to_bits())?,
                    (0xdb, 2 | 3) => {
                        let v = whole(self.round(v));
                        self.store(a, 4, i32::try_from(v).unwrap_or(i32::MIN) as u32)?;
                    }
                    (0xdf, 2 | 3) => {
                        let v = whole(self.round(v));
                        self.store(a, 2, u32::from(i16::try_from(v).unwrap_or(i16::MIN) as u16))?;
                    }
                    (0xdf, 5) => {
                        let v = self.u64(a)? as i64;
                        self.fpush(v as f64);
                    }
                    (0xdf, 7) => {
                        let v = whole(self.round(v));
                        self.store64(a, v as u64)?;
                        self.fpop();
                    }
                    // (an 80-bit number, kept as 64 bits: only the game itself reads it again)
                    (0xdb, 5) => {
                        let v = f64::from_bits(self.u64(a)?);
                        self.fpush(v);
                    }
                    (0xdb, 7) => {
                        self.store64(a, v.to_bits())?;
                        self.fpop();
                    }
                    (0xd9, 5) => self.cw = self.load(a, 2)? as u16,
                    (0xd9, 7) => self.store(a, 2, u32::from(self.cw))?,
                    (0xdd, 7) => {
                        let s = self.status();
                        self.store(a, 2, s)?;
                    }
                    _ => bail!("0x{start:x}: x87 {op:x} /{k}"),
                }
                if k == 3 {
                    self.fpop();
                }
            }
            At::Reg(i) => {
                let at = (t + i) % 8;
                let (a, b) = (self.st[t], self.st[at]);
                match (op, k, i) {
                    (0xd8, ..) | (0xdc | 0xde, 0 | 1 | 4..=7, _) => match self.farith(k, b) {
                        Some(v) => {
                            self.st[if op == 0xd8 { t } else { at }] = v;
                            if op == 0xde {
                                self.fpop();
                            }
                        }
                        None if k == 3 => {
                            self.fpop();
                        }
                        None => {}
                    },
                    (0xde, 3, 1) | (0xda, 5, 1) => {
                        self.compare(b);
                        self.fpop();
                        self.fpop();
                    }
                    (0xdd, 4 | 5, _) => {
                        self.compare(b);
                        if k == 5 {
                            self.fpop();
                        }
                    }
                    (0xd9, 0, _) => self.fpush(b),
                    (0xd9, 1, _) => self.st.swap(t, at),
                    (0xd9, 2, _) | (0xdd, 0, _) | (0xdb, 4, _) => {}
                    (0xdd, 2 | 3, _) => {
                        self.st[at] = a;
                        if k == 3 {
                            self.fpop();
                        }
                    }
                    (0xdf, 4, 0) => {
                        let s = self.status();
                        self.set_reg(EAX, 2, s);
                    }
                    (0xd9, 4, 0) => self.st[t] = -a,
                    (0xd9, 4, 1) => self.st[t] = a.abs(),
                    (0xd9, 4, 4) => self.compare(0.0),
                    (0xd9, 4, 5) => {
                        let c = if a.is_nan() {
                            0x100
                        } else if a.is_infinite() {
                            0x500
                        } else if a == 0.0 {
                            0x4000
                        } else {
                            0x400
                        };
                        self.cc = c | u16::from(a.is_sign_negative()) << 9;
                    }
                    (0xd9, 5, 0..=6) => {
                        use std::f64::consts::*;
                        self.fpush([1.0, LOG2_10, LOG2_E, PI, LOG10_2, LN_2, 0.0][i]);
                    }
                    (0xd9, 6, 0) => self.st[t] = a.exp2() - 1.0,
                    (0xd9, 6, 1) => {
                        self.fpop();
                        self.st[self.top] *= a.log2();
                    }
                    (0xd9, 6, 2) => {
                        self.st[t] = a.tan();
                        self.fpush(1.0);
                    }
                    (0xd9, 6, 3) => {
                        self.fpop();
                        self.st[self.top] = self.st[self.top].atan2(a);
                    }
                    (0xd9, 7, 0) => {
                        self.st[t] = a % self.st[(t + 1) % 8];
                        self.cc = 0;
                    }
                    (0xd9, 7, 2) => self.st[t] = a.sqrt(),
                    (0xd9, 7, 3) => {
                        self.st[t] = a.sin();
                        self.fpush(a.cos());
                    }
                    (0xd9, 7, 4) => self.st[t] = self.round(a),
                    (0xd9, 7, 5) => self.st[t] = a * self.st[(t + 1) % 8].trunc().exp2(),
                    (0xd9, 7, 6) => (self.st[t], self.cc) = (a.sin(), 0),
                    (0xd9, 7, 7) => (self.st[t], self.cc) = (a.cos(), 0),
                    _ => bail!("0x{start:x}: x87 {op:x} /{k} {i}"),
                }
            }
        }
        Ok(())
    }
    fn status(&self) -> u32 {
        u32::from(self.cc) | (self.top as u32) << 11
    }
}

fn mask(n: usize) -> u32 {
    u32::MAX >> (32 - 8 * n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(code: &[u8], args: &[u32]) -> Cpu {
        let mut c = Cpu::new(0x10000);
        c.mem[0x1000..0x1000 + code.len()].copy_from_slice(code);
        c.fuel = 1000;
        c.call(0x1000, args, &mut |_| Ok(None)).unwrap();
        c
    }

    #[test]
    fn integers() {
        // mov eax,[esp+4]; imul eax,eax,7; sub eax,10; sar eax,1; cdq; ret
        let c = run(&[0x8b, 0x44, 0x24, 4, 0x6b, 0xc0, 7, 0x83, 0xe8, 10, 0xd1, 0xf8, 0x99, 0xc3], &[u32::MAX]);
        assert_eq!((c.r[EAX] as i32, c.r[EDX]), (-9, u32::MAX));
        // mov ecx,5; xor eax,eax; add eax,ecx; dec ecx; jnz -5; ret
        assert_eq!(run(&[0xb9, 5, 0, 0, 0, 0x33, 0xc0, 0x03, 0xc1, 0x49, 0x75, 0xfb, 0xc3], &[]).r[EAX], 15);
    }

    #[test]
    fn floats() {
        // fld [esp+4]; fsub [esp+8]; fild [esp+12]; fdivrp; fstp [esp+4]; mov eax,[esp+4]; ret
        let code = [
            0xd9, 0x44, 0x24, 4, 0xd8, 0x64, 0x24, 8, 0xdb, 0x44, 0x24, 12, 0xde, 0xf1, 0xd9, 0x5c, 0x24, 4, 0x8b,
            0x44, 0x24, 4, 0xc3,
        ];
        let v = run(&code, &[1.5f32.to_bits(), 1.0f32.to_bits(), 4]).r[EAX];
        // st1 = 0.5, st0 = 4: DE F1 is st1 = st0 / st1
        assert_eq!(f32::from_bits(v), 8.0);
        // fld [esp+4]; fcomp [esp+8]; fnstsw ax; test ah,1; setne al; ret: whether a < b
        let code = [0xd9, 0x44, 0x24, 4, 0xd8, 0x5c, 0x24, 8, 0xdf, 0xe0, 0xf6, 0xc4, 1, 0x0f, 0x95, 0xc0, 0xc3];
        let less = |a: f32, b: f32| run(&code, &[a.to_bits(), b.to_bits()]).r[EAX] & 0xff;
        assert_eq!((less(1.0, 2.0), less(2.0, 1.0), less(1.0, 1.0)), (1, 0, 0));
    }
}
