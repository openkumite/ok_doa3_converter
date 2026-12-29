//! The disc: XDVDFS (the Xbox file system) and the AFS archives in it. `loadfile.afs` has no names of its own: the
//! executable holds a table of the original paths, one per entry, in order.

use anyhow::{Context, Result, bail, ensure};
use ok_converter_common::disc::sector::{RAW, SYNC};
use ok_converter_common::io::{DiscFile, ReadSeek};
use std::collections::BTreeMap;
use std::io::SeekFrom;
use std::sync::Mutex;

const SECTOR: u64 = 2048;
const MAGIC: &[u8] = b"MICROSOFT*XBOX*MEDIA";
/// Where the game partition starts: a full (redump) image, then one with the partition alone.
const PARTITIONS: [u64; 2] = [0x1830_0000, 0];
/// The common disc reader gives whole CD sectors of any image, their 2048 bytes of data after 16 (mode 1) or 24 bytes
/// (mode 2; the mode is byte 15).
const WHOLE: u64 = RAW as u64;
/// What an entry without data holds.
const DUMMY: &[u8] = b"wwww";

pub fn u16le(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}
pub fn u32le(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
pub fn f32le(d: &[u8], o: usize) -> f32 {
    f32::from_bits(u32le(d, o))
}

pub struct Disc {
    file: Mutex<Box<dyn ReadSeek>>,
    /// The image is given in whole CD sectors.
    whole: bool,
    /// name (lower case) -> (byte offset, size)
    pub files: BTreeMap<String, (u64, u64)>,
}

/// An archive entry: its index, original path (`dat/char/kas01/kas01.xpr`) and place on the disc.
#[derive(Clone)]
pub struct Entry {
    pub path: String,
    pub offset: u64,
    pub size: u64,
}

/// `n` bytes of data at `at`.
fn fetch(f: &mut dyn ReadSeek, whole: bool, at: u64, n: u64) -> Result<Vec<u8>> {
    let (from, count) = if whole { (at / SECTOR * WHOLE, (at % SECTOR + n).div_ceil(SECTOR) * WHOLE) } else { (at, n) };
    let mut b = vec![0; count as usize];
    f.seek(SeekFrom::Start(from))?;
    f.read_exact(&mut b)?;
    if whole {
        let data = b.as_chunks::<RAW>().0.iter().flat_map(|s| {
            let head = if s[15] == 2 { 24 } else { 16 };
            &s[head..head + SECTOR as usize]
        });
        b = data.skip((at % SECTOR) as usize).take(n as usize).copied().collect();
    }
    Ok(b)
}

impl Disc {
    pub fn open(image: &dyn DiscFile) -> Result<Disc> {
        let mut f = image.open()?;
        let len = f.seek(SeekFrom::End(0))?;
        let mut sync = [0; 12];
        f.seek(SeekFrom::Start(0))?;
        f.read_exact(&mut sync)?;
        let whole = sync == SYNC;
        let len = if whole { len / WHOLE * SECTOR } else { len };
        let mut read = |at: u64, n: u64| -> Result<Vec<u8>> {
            ensure!(at + n <= len, "the disc image ends early (0x{at:x})");
            fetch(&mut *f, whole, at, n)
        };
        let base = PARTITIONS
            .into_iter()
            .find(|b| read(b + 0x10000, 20).is_ok_and(|m| m == MAGIC))
            .context("not an Xbox disc image")?;
        let head = read(base + 0x10014, 8)?;
        let mut files = BTreeMap::new();
        // (this disc has one folder)
        let dir = read(base + u64::from(u32le(&head, 0)) * SECTOR, u64::from(u32le(&head, 4)))?;
        let (mut todo, mut seen) = (vec![0usize], std::collections::BTreeSet::new());
        while let Some(o) = todo.pop() {
            if o + 14 > dir.len() || !seen.insert(o) {
                continue;
            }
            for child in [u16le(&dir, o), u16le(&dir, o + 2)] {
                if child != 0 && child != 0xffff {
                    todo.push(usize::from(child) * 4);
                }
            }
            let n = usize::from(dir[o + 13]);
            let name = dir.get(o + 14..o + 14 + n).context("damaged disc directory")?;
            let (at, size) = (base + u64::from(u32le(&dir, o + 4)) * SECTOR, u64::from(u32le(&dir, o + 8)));
            ensure!(at + size <= len, "the disc image ends early");
            files.insert(String::from_utf8_lossy(name).to_ascii_lowercase(), (at, size));
        }
        Ok(Disc { file: Mutex::new(f), whole, files })
    }

    pub fn read(&self, at: u64, size: u64) -> Result<Vec<u8>> {
        let mut f = self.file.lock().map_err(|_| anyhow::anyhow!("disc reader poisoned"))?;
        fetch(&mut **f, self.whole, at, size)
    }

    pub fn file(&self, name: &str) -> Result<Vec<u8>> {
        let &(at, size) = self.files.get(name).with_context(|| format!("the disc has no {name}"))?;
        self.read(at, size)
    }

    /// The entries of an AFS archive that hold data (`names`: a path per entry; else `NNN`).
    pub fn afs(&self, name: &str, names: Option<&[String]>) -> Result<Vec<Entry>> {
        let &(at, size) = self.files.get(name).with_context(|| format!("the disc has no {name}"))?;
        let head = self.read(at, 8)?;
        ensure!(&head[..4] == b"AFS\0", "{name} is not an AFS archive");
        let n = u32le(&head, 4) as usize;
        ensure!(n as u64 * 8 + 8 <= size, "{name}: bad entry count");
        if let Some(names) = names {
            ensure!(names.len() == n, "{name} has {n} entries, the executable names {}", names.len());
        }
        let table = self.read(at + 8, n as u64 * 8)?;
        let mut out = Vec::new();
        for i in 0..n {
            let (o, s) = (u64::from(u32le(&table, i * 8)), u64::from(u32le(&table, i * 8 + 4)));
            ensure!(o + s <= size, "{name}: entry {i} is past its end");
            if s >= 4 && self.read(at + o, 4)? != DUMMY {
                let path = names.map_or_else(|| format!("{i:03}"), |v| v[i].clone());
                out.push(Entry { path, offset: at + o, size: s });
            }
        }
        Ok(out)
    }

    pub fn entry(&self, e: &Entry) -> Result<Vec<u8>> {
        self.read(e.offset, e.size)
    }
}

/// The executable (XBE), read by virtual address.
pub struct Xbe {
    data: Vec<u8>,
    /// (virtual address, file offset, size)
    sections: Vec<(u32, u32, u32)>,
}

impl Xbe {
    pub fn parse(data: Vec<u8>) -> Result<Xbe> {
        ensure!(data.len() > 0x178 && &data[..4] == b"XBEH", "default.xbe is not an Xbox executable");
        let base = u32le(&data, 0x104);
        let (n, at) = (u32le(&data, 0x11c) as usize, u32le(&data, 0x120).wrapping_sub(base) as usize);
        ensure!(n < 256 && at + n * 56 <= data.len(), "default.xbe: bad section table");
        let sections = (0..n)
            .map(|i| at + i * 56)
            .map(|o| (u32le(&data, o + 4), u32le(&data, o + 12), u32le(&data, o + 16)))
            .collect();
        Ok(Xbe { data, sections })
    }

    /// The bytes from a virtual address to its section's end.
    pub fn at(&self, va: u32) -> Result<&[u8]> {
        self.sections
            .iter()
            .find(|s| va >= s.0 && va - s.0 < s.2)
            .and_then(|s| self.data.get((s.1 + (va - s.0)) as usize..(s.1 + s.2) as usize))
            .with_context(|| format!("default.xbe has nothing at 0x{va:x}"))
    }

    /// Each section's address and bytes.
    pub fn image(&self) -> impl Iterator<Item = (u32, &[u8])> {
        self.sections.iter().filter_map(|s| Some((s.0, self.data.get(s.1 as usize..(s.1 + s.2) as usize)?)))
    }

    /// The paths of `loadfile.afs`: the longest run of pointers to `D:\...` strings.
    pub fn paths(&self) -> Result<Vec<String>> {
        let path = |va: u32| -> Option<String> {
            let s = self.at(va).ok()?;
            let s = &s[..s.iter().take(100).position(|&c| c == 0)?];
            (s.len() > 3 && s[..3].eq_ignore_ascii_case(b"d:\\") && s.is_ascii())
                .then(|| String::from_utf8_lossy(&s[3..]).replace('\\', "/").to_ascii_lowercase())
        };
        let mut best: Vec<String> = Vec::new();
        for &(va, _, size) in &self.sections {
            let Ok(d) = self.at(va) else { continue };
            let mut run = Vec::new();
            for o in (0..(size as usize).min(d.len()) & !3).step_by(4) {
                match path(u32le(d, o)) {
                    Some(p) => run.push(p),
                    None => {
                        if run.len() > best.len() {
                            best = std::mem::take(&mut run);
                        }
                        run.clear();
                    }
                }
            }
        }
        if best.len() < 1000 {
            bail!("default.xbe holds no file table: not Dead or Alive 3 (USA)");
        }
        if best.iter().any(|p| p.split('/').any(|c| c.is_empty() || c == "." || c == ".." || c.contains(':'))) {
            bail!("default.xbe names a path that is not a plain relative one");
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_sectors_give_their_data() {
        let image: Vec<u8> = (0..3u8).flat_map(|n| [vec![2; 24], vec![n; 2048], vec![9; 280]].concat()).collect();
        let d = fetch(&mut std::io::Cursor::new(image), true, 2047, 2050).unwrap();
        assert_eq!((d.len(), d[0], d[1], d[2048], d[2049]), (2050, 0, 1, 1, 2));
    }
}
