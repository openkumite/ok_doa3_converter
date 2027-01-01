//! XPR0 resource files: textures, and the `MDL` model container of fighters and stages (docs/formats.md).

use crate::disc::{f32le, u16le, u32le};
use anyhow::{Context, Result, bail, ensure};

pub struct Texture {
    pub width: usize,
    pub height: usize,
    /// RGBA
    pub rgba: Vec<u8>,
    /// some texel is neither opaque nor fully clear
    pub translucent: bool,
    /// some texel is not opaque
    pub alpha: bool,
}

impl Texture {
    /// The texel at `u`, `v` (0 to 1 across), between its neighbours; it repeats.
    fn at(&self, u: f32, v: f32) -> [f32; 4] {
        let split = |x: f32, n: usize| {
            let x = (x * n as f32 - 0.5).rem_euclid(n as f32);
            let i = (x as usize).min(n - 1);
            (i, (i + 1) % n, x - i as f32)
        };
        let ((x0, x1, fx), (y0, y1, fy)) = (split(u, self.width), split(v, self.height));
        std::array::from_fn(|c| {
            let texel = |x: usize, y: usize| f32::from(self.rgba[4 * (y * self.width + x) + c]);
            let row = |y| texel(x0, y) * (1.0 - fx) + texel(x1, y) * fx;
            row(y0) * (1.0 - fy) + row(y1) * fy
        })
    }
    /// How much is seen at a vertex's place, 0 to 1.
    pub fn alpha_at(&self, [u, v]: [f32; 2]) -> f32 {
        self.at(u, v)[3] / 255.0
    }
    /// How much of what lies behind it hides, all over, 0 to 1.
    pub fn density(&self) -> f32 {
        let sum: u64 = self.rgba.as_chunks::<4>().0.iter().map(|t| u64::from(t[3])).sum();
        sum as f32 / 255.0 / (self.rgba.len() / 4).max(1) as f32
    }
    /// This one with `over` on it by its alpha, as large as the larger one.
    pub fn under(&self, over: &Texture) -> Texture {
        let (width, height) = (self.width.max(over.width), self.height.max(over.height));
        let mut rgba = Vec::with_capacity(4 * width * height);
        for y in 0..height {
            for x in 0..width {
                let (u, v) = ((x as f32 + 0.5) / width as f32, (y as f32 + 0.5) / height as f32);
                let (a, b) = (self.at(u, v), over.at(u, v));
                let part = b[3] / 255.0;
                rgba.extend([0, 1, 2].map(|c| (a[c] + (b[c] - a[c]) * part).round() as u8));
                rgba.push(a[3].round() as u8);
            }
        }
        Texture { width, height, rgba, translucent: self.translucent, alpha: self.alpha }
    }
}

pub struct Layer {
    pub texture: Option<usize>,
    /// the alpha is used (a blended material's)
    pub alpha: u32,
    /// how it is combined
    pub mode: u32,
    pub flags: u32,
}

pub struct Draw {
    pub start: usize,
    pub count: usize,
}

pub struct Material {
    pub flags: u32,
    /// no light falls on it: clouds, painted shadows, flames
    pub bright: bool,
    pub diffuse: [f32; 4],
    pub ambient: [f32; 3],
    pub specular: [f32; 3],
    pub emissive: [f32; 3],
    pub power: f32,
    pub layers: Vec<Layer>,
    /// triangle strips of the index buffer
    pub draws: Vec<Draw>,
    /// the faces left out, D3DCULL of the Xbox: 0 none, 0x900 clockwise, 0x901 counterclockwise
    pub cull: u32,
    /// how far the texture moves in a second; the stage's code does it, see `stage.rs`
    pub scroll: [f32; 2],
    /// the draws use the pre-lit vertices (`Object::lit`)
    pub prelit: bool,
}

#[derive(Default)]
pub struct Vertices {
    pub pos: Vec<[f32; 3]>,
    pub nrm: Vec<[f32; 3]>,
    pub col: Vec<[f32; 4]>,
    pub uv: Vec<[f32; 2]>,
    pub idx: Vec<u16>,
}

pub struct Object {
    /// [normals, pre-lit colours]
    pub parts: [Vertices; 2],
    pub materials: Vec<Material>,
}

pub struct Xpr {
    pub textures: Vec<Texture>,
    pub objects: Vec<Object>,
}

struct D<'a>(&'a [u8]);
impl D<'_> {
    fn u32(&self, o: usize) -> Result<u32> {
        ensure!(o + 4 <= self.0.len(), "read past the end (0x{o:x})");
        Ok(u32le(self.0, o))
    }
    fn us(&self, o: usize) -> Result<usize> {
        Ok(self.u32(o)? as usize)
    }
    fn f<const N: usize>(&self, o: usize) -> Result<[f32; N]> {
        ensure!(o + 4 * N <= self.0.len(), "read past the end (0x{o:x})");
        Ok(std::array::from_fn(|i| f32le(self.0, o + 4 * i)))
    }
}

pub fn parse(data: &[u8]) -> Result<Xpr> {
    let d = D(data);
    ensure!(data.starts_with(b"XPR0"), "not an XPR0 file");
    let body = d.us(8)?;
    let mut at = 12;
    let (mut textures, mut objects) = (Vec::new(), Vec::new());
    let mut palette: Option<&[u8]> = None;
    let mut raw = Vec::new();
    while at < body {
        let common = d.u32(at)?;
        if common == u32::MAX {
            break;
        }
        if common == 0x8000_0000 {
            objects = model(&d)?;
            at += 8 + d.us(at + 4)?;
            continue;
        }
        let place = body + d.us(at + 4)?;
        match common >> 16 & 7 {
            0 => at += 12,
            3 => {
                palette = data.get(place..place + 1024);
                at += 12;
                // a palette belongs to the texture before it
                if let Some(t) = raw.last_mut() {
                    let t: &mut (usize, u32, u32, Option<&[u8]>) = t;
                    t.3 = palette;
                }
            }
            4 => {
                raw.push((place, d.u32(at + 12)?, d.u32(at + 16)?, palette));
                at += 20;
            }
            t => bail!("resource type {t} at 0x{at:x}"),
        }
    }
    for (i, (place, format, size, pal)) in raw.into_iter().enumerate() {
        textures.push(texture(data, place, format, size, pal).with_context(|| format!("texture {i}"))?);
    }
    Ok(Xpr { textures, objects })
}

fn model(d: &D) -> Result<Vec<Object>> {
    ensure!(d.0.get(0x14..0x18) == Some(b"MDL\0"), "no MDL");
    let n = d.us(0x18)?;
    (0..n).map(|i| d.us(0x28 + 4 * i).and_then(|o| object(d, o)).with_context(|| format!("object {i}"))).collect()
}

fn object(d: &D, o: usize) -> Result<Object> {
    ensure!(d.0.get(o..o + 4) == Some(b"OBJ\0"), "no OBJ at 0x{o:x}");
    let mut parts = [Vertices::default(), Vertices::default()];
    for (k, part) in parts.iter_mut().enumerate() {
        let h = o + 0x10 + 0x20 * k;
        let (nv, vb, ni, ib) = (d.us(h)?, d.us(h + 4)?, d.us(h + 8)?, d.us(h + 12)?);
        let stride = [32, 24][k];
        ensure!(vb + nv * stride <= d.0.len() && ib + ni * 2 <= d.0.len(), "vertices past the end");
        for v in (0..nv).map(|i| vb + i * stride) {
            part.pos.push(d.f(v)?);
            if k == 0 {
                part.nrm.push(d.f(v + 12)?);
            } else {
                let c = d.u32(v + 12)?.to_le_bytes();
                part.col.push([c[2], c[1], c[0], c[3]].map(|x| f32::from(x) / 255.0));
            }
            part.uv.push(d.f(v + stride - 8)?);
        }
        part.idx = (0..ni).map(|i| u16le(d.0, ib + 2 * i)).collect();
        ensure!(part.idx.iter().all(|&i| usize::from(i) < nv), "an index past the vertices");
    }
    let mut materials = Vec::new();
    let mut m = o + 0x60;
    // (a terminator 0x12345678 stands where the size would)
    while d.u32(m + 4)? != 0x1234_5678 {
        ensure!(d.u32(m)? & 0x8000_0000 != 0, "no material at 0x{m:x}");
        let layers = (0..d.us(m + 0x68)?.min(8))
            .map(|k| m + 0x6c + 16 * k)
            .map(|l| {
                let t = d.u32(l)?;
                Ok(Layer {
                    texture: (t != u32::MAX).then_some(t as usize),
                    alpha: d.u32(l + 4)?,
                    mode: d.u32(l + 8)?,
                    flags: d.u32(l + 12)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let h = m + 0x6c + 16 * layers.len();
        let n = d.us(h)?;
        let size = d.us(m + 4)? * 4;
        ensure!(size == h + 4 + 16 * n + 4 - m, "a material's size at 0x{m:x}");
        let (mut draws, mut prelit) = (Vec::new(), false);
        for e in (0..n).map(|k| h + 4 + 16 * k) {
            let (start, count) = (d.us(e + 8)?, d.us(e + 12)? + 2);
            prelit = d.us(e + 4)? == 24 * count;
            ensure!(start + count <= parts[usize::from(prelit)].idx.len(), "a strip past the indices");
            draws.push(Draw { start, count });
        }
        let s: [f32; 4] = d.f(m + 0x44)?;
        materials.push(Material {
            flags: d.u32(m + 8)?,
            bright: d.u32(m + 0x20)? & 2 != 0,
            diffuse: d.f(m + 0x24)?,
            ambient: d.f(m + 0x34)?,
            specular: [s[0], s[1], s[2]],
            emissive: d.f(m + 0x54)?,
            power: d.f::<1>(m + 0x64)?[0],
            layers,
            draws,
            // after the first draw; the game takes it for all of them (0x157700)
            cull: if n > 0 { d.u32(h + 20)? } else { 0 },
            scroll: [0.0; 2],
            prelit,
        });
        m += size;
    }
    for (k, part) in parts.iter().enumerate() {
        let run =
            materials.iter_mut().filter(|m: &&mut Material| usize::from(m.prelit) == k).flat_map(|m| &mut m.draws);
        close_strips(&mut run.collect::<Vec<_>>(), part.idx.len())?;
    }
    Ok(Object { parts, materials })
}

/// The strips of an object lie in its indices one after another, stitched with 2 or 3 repeated ones. A draw's count leaves
/// the stitch before its strip out, but its start is the stitch's: it reaches to the next draw.
fn close_strips(draws: &mut [&mut Draw], end: usize) -> Result<()> {
    for i in 0..draws.len() {
        let next = draws.get(i + 1).map_or(end, |d| d.start);
        let d = &mut draws[i];
        ensure!((0..=3).contains(&(next as i64 - (d.start + d.count) as i64)), "a gap between strips");
        d.count = next - d.start;
    }
    Ok(())
}

/// The triangles of a strip that starts `at` indices into its run, wound counterclockwise (glTF); degenerate ones left
/// out.
pub fn triangles(idx: &[u16], at: usize) -> Vec<[u16; 3]> {
    idx.windows(3)
        .enumerate()
        .filter(|(_, t)| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
        .map(|(i, t)| if (i + at).is_multiple_of(2) { [t[0], t[2], t[1]] } else { [t[0], t[1], t[2]] })
        .collect()
}

/// The texel index of (x, y) in the NV2A's swizzled (Morton) order; the longer side's extra bits stay on top.
fn swizzle(x: usize, y: usize, w: usize, h: usize) -> usize {
    let (mut out, mut bit, mut m) = (0, 0, 1);
    while m < w || m < h {
        if m < w {
            out |= usize::from(x & m != 0) << bit;
            bit += 1;
        }
        if m < h {
            out |= usize::from(y & m != 0) << bit;
            bit += 1;
        }
        m <<= 1;
    }
    out
}

fn texture(data: &[u8], at: usize, format: u32, size: u32, palette: Option<&[u8]>) -> Result<Texture> {
    let code = format >> 8 & 0xff;
    let (w, h, pitch) = if size != 0 {
        ((size & 0xfff) as usize + 1, (size >> 12 & 0xfff) as usize + 1, ((size >> 24) as usize + 1) * 64)
    } else {
        (1 << (format >> 20 & 15), 1 << (format >> 24 & 15), 0)
    };
    let block = match code {
        0x0c => 8,
        0x0e | 0x0f => 16,
        _ => 0,
    };
    let mut rgba = vec![0u8; w * h * 4];
    if block > 0 {
        let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
        let src = data.get(at..at + bw * bh * block).context("past the end")?;
        for (i, b) in src.chunks_exact(block).enumerate() {
            let px = dxt(b, code);
            for (k, c) in px.iter().enumerate() {
                let (x, y) = (i % bw * 4 + k % 4, i / bw * 4 + k / 4);
                if x < w && y < h {
                    rgba[(y * w + x) * 4..][..4].copy_from_slice(c);
                }
            }
        }
    } else {
        // (code, bytes per texel, linear)
        let (bytes, linear) = match code {
            0x00 | 0x0b | 0x19 => (1, false),
            0x02..=0x05 => (2, false),
            0x06 | 0x07 => (4, false),
            0x12 | 0x1e => (4, true),
            0x11 => (2, true),
            c => bail!("texture format 0x{c:x}"),
        };
        let total = if linear { pitch * h } else { w * h * bytes };
        let src = data.get(at..at + total).context("past the end")?;
        for y in 0..h {
            for x in 0..w {
                let o = if linear { y * pitch + x * bytes } else { swizzle(x, y, w, h) * bytes };
                let v = |n: u32, s: u32, bits: u32| ((n >> s & ((1 << bits) - 1)) * 255 / ((1 << bits) - 1)) as u8;
                let bgra = |b: &[u8]| [b[2], b[1], b[0], b[3]];
                let c = match code {
                    0x00 => [src[o], src[o], src[o], 255],
                    0x19 => [255, 255, 255, src[o]],
                    0x0b => {
                        let p = palette.context("no palette")?;
                        bgra(&p[usize::from(src[o]) * 4..][..4])
                    }
                    0x06 | 0x12 => bgra(&src[o..o + 4]),
                    0x07 | 0x1e => [src[o + 2], src[o + 1], src[o], 255],
                    _ => {
                        let n = u32::from(u16le(src, o));
                        match code {
                            0x02 => [v(n, 10, 5), v(n, 5, 5), v(n, 0, 5), v(n, 15, 1)],
                            0x03 => [v(n, 10, 5), v(n, 5, 5), v(n, 0, 5), 255],
                            0x04 => [v(n, 8, 4), v(n, 4, 4), v(n, 0, 4), v(n, 12, 4)],
                            _ => [v(n, 11, 5), v(n, 5, 6), v(n, 0, 5), 255],
                        }
                    }
                };
                rgba[(y * w + x) * 4..][..4].copy_from_slice(&c);
            }
        }
    }
    let a = || rgba.iter().skip(3).step_by(4);
    let (alpha, translucent) = (a().any(|&x| x < 250), a().any(|&x| (16..240).contains(&x)));
    Ok(Texture { width: w, height: h, rgba, translucent, alpha })
}

/// The 16 texels of a DXT1 (0x0c), DXT2/3 (0x0e) or DXT4/5 (0x0f) block.
fn dxt(b: &[u8], code: u32) -> [[u8; 4]; 16] {
    let colour = &b[b.len() - 8..];
    let (c0, c1) = (u16le(colour, 0), u16le(colour, 2));
    let rgb = |c: u16| {
        let c = u32::from(c);
        [(c >> 11) * 255 / 31, (c >> 5 & 63) * 255 / 63, (c & 31) * 255 / 31]
    };
    let (p, q) = (rgb(c0), rgb(c1));
    let mix = |a: u32, b: u32| std::array::from_fn::<u32, 3, _>(|i| (p[i] * a + q[i] * b) / (a + b));
    let (three, clear) = (code == 0x0c && c0 <= c1, 0);
    let pal = if three { [p, q, mix(1, 1), [0; 3]] } else { [p, q, mix(2, 1), mix(1, 2)] };
    let bits = u32le(colour, 4);
    let alpha: [u8; 16] = match code {
        0x0e => std::array::from_fn(|i| (b[i / 2] >> (i % 2 * 4) & 15) * 17),
        0x0f => {
            let (a0, a1) = (u32::from(b[0]), u32::from(b[1]));
            let bits = b[2..8].iter().rev().fold(0u64, |v, &x| v << 8 | u64::from(x));
            std::array::from_fn(|i| {
                let v = match (bits >> (3 * i) & 7) as u32 {
                    0 => a0,
                    1 => a1,
                    k if a0 > a1 => ((8 - k) * a0 + (k - 1) * a1) / 7,
                    6 => 0,
                    7 => 255,
                    k => ((6 - k) * a0 + (k - 1) * a1) / 5,
                };
                v as u8
            })
        }
        _ => [255; 16],
    };
    std::array::from_fn(|i| {
        let k = (bits >> (2 * i) & 3) as usize;
        let c = pal[k];
        [c[0] as u8, c[1] as u8, c[2] as u8, if three && k == 3 { clear } else { alpha[i] }]
    })
}

pub fn png(t: &Texture) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut e = png::Encoder::new(&mut out, t.width as u32, t.height as u32);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    let mut w = e.write_header()?;
    w.write_image_data(&t.rgba)?;
    w.finish()?;
    Ok(out)
}

/// An RGBA picture twice as wide and high (the game makes its fighters' small ones so): a smooth curve through the texels, then its edges drawn narrower, but never
/// brighter or darker than what is next to them.
pub fn finer(rgba: &[u8], [w, h]: [usize; 2]) -> Vec<u8> {
    type Texel = [i32; 4];
    // Catmull-Rom at a quarter of the way from `b` to `c`, in 128ths; the texels are in 16ths of a step
    let between = |a: &Texel, b: &Texel, c: &Texel, d: &Texel| -> Texel {
        std::array::from_fn(|k| {
            let sum = (111 * b[k] + 29 * c[k] - 9 * a[k] - 3 * d[k]) >> 7;
            sum.clamp(b[k].min(c[k]), b[k].max(c[k]))
        })
    };
    // the places of the four texels around each new one, along a side
    let around = |n: usize| {
        let at = move |i: isize| i.clamp(0, n as isize - 1) as usize;
        (0..2 * n as isize).map(move |x| {
            let ahead = if x % 2 == 0 { -1 } else { 1 };
            [-1, 0, 1, 2].map(|k| at(x / 2 + k * ahead))
        })
    };
    let from: Vec<Texel> = rgba.as_chunks::<4>().0.iter().map(|p| p.map(|x| i32::from(x) << 4)).collect();
    let across: Vec<[usize; 4]> = around(w).collect();
    let mut wide = Vec::with_capacity(2 * w * h);
    for row in from.chunks_exact(w) {
        wide.extend(across.iter().map(|&[a, b, c, d]| between(&row[a], &row[b], &row[c], &row[d])));
    }
    let (w, line) = (2 * w, |y: usize| &wide[2 * w * y..][..2 * w]);
    let mut big = Vec::with_capacity(2 * w * h);
    for at in around(h) {
        let [a, b, c, d] = at.map(line);
        big.extend(a.iter().zip(b).zip(c).zip(d).map(|(((a, b), c), d)| between(a, b, c, d)));
    }
    let (h, line) = (2 * h, |y: usize| &big[w * y..][..w]);
    let mut fine = Vec::with_capacity(4 * w * h);
    for y in 0..h {
        let (up, row, down) = (line(y.saturating_sub(2)), line(y), line((y + 2).min(h - 1)));
        for (x, ((mid, u), d)) in row.iter().zip(up).zip(down).enumerate() {
            let (l, r) = (&row[x.saturating_sub(2)], &row[(x + 2).min(w - 1)]);
            let texel: [u8; 4] = std::array::from_fn(|c| {
                let low = mid[c].min(u[c]).min(d[c]).min(l[c]).min(r[c]);
                let high = mid[c].max(u[c]).max(d[c]).max(l[c]).max(r[c]);
                let sharp = mid[c] + ((5 * (4 * mid[c] - u[c] - d[c] - l[c] - r[c])) >> 5);
                ((sharp.clamp(low, high) + 8) >> 4) as u8
            });
            fine.extend(texel);
        }
    }
    fine
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_lies_on_another() {
        let one = |width, height, texels: &[[u8; 4]]| Texture {
            width,
            height,
            rgba: texels.concat(),
            translucent: false,
            alpha: false,
        };
        let base = one(1, 1, &[[100, 0, 200, 255]]);
        let both = base.under(&one(2, 1, &[[0, 200, 0, 0], [0, 200, 0, 255]]));
        assert_eq!((both.width, both.height), (2, 1));
        assert_eq!(both.rgba, [[100, 0, 200, 255], [0, 200, 0, 255]].concat());
        let half = one(2, 1, &[[0; 4], [255; 4]]);
        assert_eq!([0.25, 0.5, 0.75].map(|u| half.alpha_at([u, 0.5])), [0.0, 0.5, 1.0]);
        assert_eq!(half.density(), 0.5);
    }

    #[test]
    fn finer_keeps_colours_and_places() {
        let rgba: Vec<u8> =
            (0..16 * 8).flat_map(|i| if i % 16 < 8 { [10, 20, 30, 255] } else { [200, 100, 50, 255] }).collect();
        let fine = finer(&rgba, [16, 8]);
        assert_eq!(fine.len(), 4 * 32 * 16);
        for (i, p) in fine.chunks(4).enumerate() {
            // (the edge is where it was, and no wider than two texels)
            match i % 32 {
                0..15 => assert_eq!(p, [10, 20, 30, 255], "{i}"),
                17.. => assert_eq!(p, [200, 100, 50, 255], "{i}"),
                _ => assert!((10..=200).contains(&p[0])),
            }
        }
    }

    #[test]
    fn swizzle_covers_every_texel_once() {
        for (w, h) in [(8, 8), (16, 4), (2, 32)] {
            let mut seen: Vec<usize> = (0..w * h).map(|i| swizzle(i % w, i / w, w, h)).collect();
            seen.sort_unstable();
            assert!(seen.into_iter().eq(0..w * h));
        }
        assert_eq!(swizzle(1, 1, 8, 8), 3);
        assert_eq!(swizzle(2, 0, 8, 8), 4);
    }

    #[test]
    fn dxt_blocks() {
        // c0 = white > c1 = black: indexes 0..3
        let b = [0xff, 0xff, 0, 0, 0b11_10_01_00, 0, 0, 0];
        let t = dxt(&b, 0x0c);
        assert_eq!([t[0], t[1], t[2], t[3]], [[255; 4], [0, 0, 0, 255], [170, 170, 170, 255], [85, 85, 85, 255]]);
        // c0 <= c1: index 3 is clear
        assert_eq!(dxt(&[0, 0, 0xff, 0xff, 3, 0, 0, 0], 0x0c)[0], [0; 4]);
        // DXT5 alpha ends
        let mut b5 = [0u8; 16];
        (b5[0], b5[1], b5[2]) = (200, 100, 0b1000);
        assert_eq!((dxt(&b5, 0x0f)[0][3], dxt(&b5, 0x0f)[1][3]), (200, 100));
    }

    #[test]
    fn strips() {
        assert_eq!(triangles(&[0, 1, 2, 3], 0), [[0, 2, 1], [1, 2, 3]]);
        assert!(triangles(&[0, 1, 1, 2], 0).is_empty());
        // two quads: the second draw starts at its stitch and counts without it
        let mut draws = [(0, 4), (4, 4)].map(|(start, count)| Draw { start, count });
        close_strips(&mut draws.iter_mut().collect::<Vec<_>>(), 10).unwrap();
        let idx = [0, 1, 2, 3, 3, 4, 4, 5, 6, 7];
        let of = |d: &Draw| triangles(&idx[d.start..d.start + d.count], d.start);
        assert_eq!(of(&draws[1]), [[4, 6, 5], [5, 6, 7]]);
    }
}
