//! What an arena's meshes say about its floor: what one cannot see through, and how high the snow lies.
use crate::disc::u32le;
use crate::stage::Floor;
use anyhow::{Context, Result};
use serde_json::Value;

/// The map's cells, and how far round the middle of the floor it goes.
pub const CELL: f32 = 0.15;
const REACH: f32 = 20.0;
/// The heights over the floor between which something hides a fighter.
const LEVELS: [f32; 6] = [0.75, 0.9, 1.05, 1.2, 1.35, 1.5];
/// Slimmer things hide nobody for long: the game lets them fade.
const SLIM: f32 = 2.4;
/// Snow higher than this over the floor is a bank and not to be walked on; so deep do feet go in.
const BANK: f32 = 0.5;
const DEEP: f32 = 0.06;

type Triangle = [[f32; 3]; 3];

/// The triangles of each node that stays where it is and is not seen through.
fn solid(glb: &[u8]) -> Result<Vec<Vec<Triangle>>> {
    let len = u32le(glb.get(12..).context("a short GLB")?, 0) as usize;
    let g: Value = serde_json::from_slice(glb.get(20..20 + len).context("a short GLB")?)?;
    let data = glb.get(28 + len..).unwrap_or_default();
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let int = |v: &Value| v.as_u64().unwrap_or(0) as usize;
    // (all of the converter's own accessors are packed: floats, or indices of 16 or 32 bits)
    let bytes = |i: usize| -> Option<(&[u8], usize)> {
        let a = &g["accessors"][i];
        let v = &g["bufferViews"][int(&a["bufferView"])];
        Some((data.get(int(&v["byteOffset"]) + int(&a["byteOffset"])..)?, int(&a["count"])))
    };
    let moves: Vec<usize> = list(&g["animations"])
        .iter()
        .flat_map(|a| list(&a["channels"]))
        .filter_map(|c| c["target"]["node"].as_u64())
        .map(|n| n as usize)
        .collect();
    let hidden: Vec<usize> = list(&g["scenes"][1]["nodes"]).iter().map(int).collect();
    let mut all = vec![];
    for (i, n) in list(&g["nodes"]).iter().enumerate() {
        if n["mesh"].is_null() || moves.contains(&i) || hidden.contains(&i) || !n["extras"]["face"].is_null() {
            continue;
        }
        let three = |k: &str, or: f32| [0, 1, 2].map(|c| n[k][c].as_f64().map_or(or, |x| x as f32));
        let (t, s) = (three("translation", 0.0), three("scale", 1.0));
        let (q, w) = (three("rotation", 0.0), n["rotation"][3].as_f64().unwrap_or(1.0) as f32);
        let cross = |a: [f32; 3], b: [f32; 3]| {
            [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        };
        let place = |v: [f32; 3]| {
            let v = [0, 1, 2].map(|c| v[c] * s[c]);
            let u = cross(q, v);
            let u = cross(q, [0, 1, 2].map(|c| u[c] + w * v[c]));
            [0, 1, 2].map(|c| v[c] + 2.0 * u[c] + t[c])
        };
        let mut mine = vec![];
        for p in list(&g["meshes"][int(&n["mesh"])]["primitives"]) {
            let mode = &g["materials"][int(&p["material"])]["alphaMode"];
            if !(mode.is_null() || mode == "OPAQUE") || p["mode"].as_u64().is_some_and(|m| m != 4) {
                continue;
            }
            let (at, count) = bytes(int(&p["attributes"]["POSITION"])).context("a mesh without places")?;
            let place = |i: usize| {
                let v = at.get(12 * i..12 * i + 12)?;
                Some(place([0, 4, 8].map(|k| f32::from_bits(u32le(v, k)))))
            };
            let ix: Vec<usize> = if p["indices"].is_null() {
                (0..count).collect()
            } else {
                let k = int(&p["indices"]);
                let (b, count) = bytes(k).context("a mesh without triangles")?;
                if g["accessors"][k]["componentType"] == 5125 {
                    b.as_chunks::<4>().0.iter().take(count).map(|c| u32::from_le_bytes(*c) as usize).collect()
                } else {
                    b.as_chunks::<2>().0.iter().take(count).map(|c| u16::from_le_bytes(*c).into()).collect()
                }
            };
            for t in ix.as_chunks::<3>().0 {
                let [Some(a), Some(b), Some(c)] = t.map(place) else { continue };
                mine.push([a, b, c]);
            }
        }
        all.push(mine);
    }
    Ok(all)
}

/// The height at x, z, on the nearest cell there is.
fn height(f: &Floor, x: f32, z: f32) -> f32 {
    let rows = f.heights.len() / f.depth.max(1);
    let cell = |v: f32, k: usize, n: usize| (((v - f.min[k]) / f.step).max(0.0) as usize).min(n.saturating_sub(1));
    let n = cell(x, 0, rows) * f.depth + cell(z, 1, f.depth);
    f.base + f.heights.get(n).map_or(0.0, |h| f32::from(h & 0xfff) / 1024.0)
}

/// Where a triangle has the height `y`: the two ends.
fn slice(t: &Triangle, y: f32) -> Option<[[f32; 2]; 2]> {
    let mut ends = [0, 1, 2].into_iter().filter_map(|k| {
        let (a, b) = (t[k], t[(k + 1) % 3]);
        ((a[1] < y) != (b[1] < y)).then(|| {
            let part = (y - a[1]) / (b[1] - a[1]);
            [a[0] + (b[0] - a[0]) * part, a[2] + (b[2] - a[2]) * part]
        })
    });
    Some([ends.next()?, ends.next()?])
}

/// The cells one cannot see over the floor through.
pub struct Blind {
    /// The corner with the least x and z, and the cells to each side.
    pub min: [f32; 2],
    pub side: usize,
    /// A bit for each, z by z for each x.
    pub bits: Vec<u8>,
}

pub fn blind(glb: &[u8], f: &Floor) -> Result<Blind> {
    let side = (2.0 * REACH / CELL) as usize;
    let min = f.start.map(|x| x - REACH);
    let mut bits = vec![0; (side * side).div_ceil(8)];
    for mine in solid(glb)? {
        let mut ends = vec![];
        for t in &mine {
            let [x, z] = [0, 2].map(|c| (t[0][c] + t[1][c] + t[2][c]) / 3.0);
            let floor = height(f, x, z);
            ends.extend(LEVELS.iter().filter_map(|l| slice(t, floor + l)));
        }
        let (mut low, mut high) = ([f32::MAX; 2], [f32::MIN; 2]);
        for p in ends.iter().flatten() {
            for c in 0..2 {
                (low[c], high[c]) = (low[c].min(p[c]), high[c].max(p[c]));
            }
        }
        if ends.is_empty() || (0..2).all(|c| high[c] - low[c] < SLIM) {
            continue;
        }
        for [a, b] in ends {
            let far = (b[0] - a[0]).hypot(b[1] - a[1]);
            let steps = (far / (CELL * 0.5)).ceil().min(4096.0);
            for i in 0..=steps as usize {
                let part = i as f32 / steps.max(1.0);
                let [x, z] = [0, 1].map(|c| ((a[c] + (b[c] - a[c]) * part - min[c]) / CELL).floor());
                if x >= 0.0 && z >= 0.0 && x < side as f32 && z < side as f32 {
                    let n = x as usize * side + z as usize;
                    bits[n / 8] |= 1 << (n % 8);
                }
            }
        }
    }
    Ok(Blind { min, side, bits })
}

/// The game lets the snow give way under who is in it. As here it does not, one walks on it, a little below its top:
/// who lies would not be seen.
pub fn snow(glb: &[u8], f: &mut Floor) -> Result<()> {
    let rows = f.heights.len() / f.depth.max(1);
    let mut top = f.heights.iter().map(|h| f.base + f32::from(h & 0xfff) / 1024.0).collect::<Vec<_>>();
    let old = top.clone();
    for t in solid(glb)?.iter().flatten() {
        let at = t.map(|p| [(p[0] - f.min[0]) / f.step, (p[2] - f.min[1]) / f.step]);
        let edge = |c: usize| at.iter().map(|p| p[c]).fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(x), b.max(x)));
        let ((x0, x1), (z0, z1)) = (edge(0), edge(1));
        let n = (at[1][0] - at[0][0]) * (at[2][1] - at[0][1]) - (at[1][1] - at[0][1]) * (at[2][0] - at[0][0]);
        if n.abs() < 1e-6 || x1 < 0.0 || z1 < 0.0 {
            continue;
        }
        for x in x0.max(0.0).ceil() as usize..=(x1 as usize).min(rows.saturating_sub(1)) {
            for z in z0.max(0.0).ceil() as usize..=(z1 as usize).min(f.depth.saturating_sub(1)) {
                let (p, q) = (x as f32 - at[0][0], z as f32 - at[0][1]);
                let u = (p * (at[2][1] - at[0][1]) - q * (at[2][0] - at[0][0])) / n;
                let v = ((at[1][0] - at[0][0]) * q - (at[1][1] - at[0][1]) * p) / n;
                if u < 0.0 || v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let y = t[0][1] + u * (t[1][1] - t[0][1]) + v * (t[2][1] - t[0][1]);
                let k = x * f.depth + z;
                if y - old[k] < BANK {
                    top[k] = top[k].max(y - DEEP);
                }
            }
        }
    }
    for (h, y) in f.heights.iter_mut().zip(top) {
        *h = *h & 0xf000 | ((y - f.base) * 1024.0).round().clamp(0.0, 4095.0) as u16;
    }
    f.high = height(f, f.start[0], f.start[1]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gltf::{Gltf, Prim};
    use serde_json::json;

    fn floor() -> Floor {
        Floor {
            min: [-2.0; 2],
            step: 1.0,
            depth: 5,
            heights: vec![0x6000; 25],
            base: 1.0,
            walls: vec![],
            start: [0.0; 2],
            high: 1.0,
            turn: 0.0,
        }
    }
    fn glb(pos: Vec<[f32; 3]>) -> Vec<u8> {
        let mut g = Gltf::default();
        let idx = (0..pos.len() as u32).collect();
        let nrm = vec![[0.0, 1.0, 0.0]; pos.len()];
        let uv = vec![[0.0; 2]; pos.len()];
        let m = g.add_material_mode("one", None, "OPAQUE");
        let p = Prim { pos, nrm, uv, idx, material: Some(m), col: None, joints: None, weights: None, extras: None };
        let mesh = g.add_mesh("one", vec![p]);
        let n = g.add_node(json!({"name": "one", "mesh": mesh}));
        g.add_root(n);
        g.into_glb()
    }

    #[test]
    fn a_wall_hides_and_a_post_does_not() {
        let wall = |half: f32| glb(vec![[-half, 0.0, 1.0], [half, 0.0, 1.0], [half, 9.0, 1.0]]);
        let count = |b: Blind| b.bits.iter().map(|b| b.count_ones()).sum::<u32>();
        assert!(count(blind(&wall(3.0), &floor()).unwrap()) > 30);
        assert_eq!(count(blind(&wall(0.5), &floor()).unwrap()), 0);
    }

    #[test]
    fn snow_carries() {
        let mut f = floor();
        snow(&glb(vec![[-9.0, 1.3, -9.0], [9.0, 1.3, -9.0], [0.0, 1.3, 9.0]]), &mut f).unwrap();
        assert!((f.high - 1.24).abs() < 2e-3, "{}", f.high);
        assert_eq!(f.heights[12] >> 12, 6, "the kind of floor is lost");
        // (a bank stays one)
        let mut f = floor();
        snow(&glb(vec![[-9.0, 2.3, -9.0], [9.0, 2.3, -9.0], [0.0, 2.3, 9.0]]), &mut f).unwrap();
        assert_eq!(f.high, 1.0);
    }
}
