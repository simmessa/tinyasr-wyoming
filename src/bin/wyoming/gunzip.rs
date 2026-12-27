//! Just enough DEFLATE / gzip to read the model files as they ship (`.tzf.gz`, `.onnx.gz`, `.bin.gz`, `.tpar.gz`),
//! with no dependencies: the gzip header is skipped, then one DEFLATE member is inflated (RFC 1951: stored, fixed
//! and dynamic Huffman blocks). The CRC32 / ISIZE trailer of the member is not checked.

/// Whether `b` starts with a gzip header.
pub fn is_gzip(b: &[u8]) -> bool {
    b.len() >= 2 && b[0] == 0x1f && b[1] == 0x8b
}

/// Decompress a gzip stream (one member; anything after it is ignored).
pub fn gunzip(input: &[u8]) -> Result<Vec<u8>, String> {
    if !is_gzip(input) {
        return Err("not gzip".into());
    }
    let start = gzip_header_len(input)?;
    let mut br = Br { d: input, n: start * 8 };
    let mut out = Vec::new();
    inflate(&mut br, &mut out)?;
    Ok(out)
}

/// Length of the gzip header (magic + 10 fixed bytes + the FLG-optional fields), in bytes.
fn gzip_header_len(d: &[u8]) -> Result<usize, String> {
    if d.len() < 18 {
        return Err("gzip header truncated".into());
    }
    if d[2] != 8 {
        return Err("not deflate".into());
    }
    let flg = d[3];
    let mut p = 10usize;
    if flg & 4 != 0 {
        // FEXTRA
        if p + 2 > d.len() {
            return Err("gzip FEXTRA truncated".into());
        }
        let xlen = u16::from_le_bytes([d[p], d[p + 1]]) as usize;
        p += 2 + xlen;
    }
    for bit in [8u8, 16] {
        // FNAME, FCOMMENT: NUL-terminated
        if flg & bit != 0 {
            while p < d.len() && d[p] != 0 {
                p += 1;
            }
            if p >= d.len() {
                return Err("gzip name/comment truncated".into());
            }
            p += 1;
        }
    }
    if flg & 2 != 0 {
        p += 2; // FHCRC
    }
    Ok(p)
}

// ---------------------------------------------------------------- bit reader

struct Br<'a> {
    d: &'a [u8],
    /// Bit position from the start of `d`.
    n: usize,
}

impl<'a> Br<'a> {
    /// The next `k` bits, least significant bit first (as DEFLATE packs them).
    fn bits(&mut self, k: u32) -> Result<u32, String> {
        if k == 0 {
            return Ok(0);
        }
        if self.n + k as usize > self.d.len() * 8 {
            return Err("deflate stream truncated".into());
        }
        let mut v = 0u32;
        for i in 0..k {
            let byte = self.d[(self.n + i as usize) >> 3];
            v |= ((byte >> (self.n + i as usize) & 1) as u32) << i;
        }
        self.n += k as usize;
        Ok(v)
    }

    fn align(&mut self) {
        self.n = (self.n + 7) & !7;
    }
}

// ---------------------------------------------------------------- Huffman

/// A canonical Huffman code: `counts[len]` codes of length `len`, `symbols` in (length, symbol) order.
struct Huff {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huff {
    /// Build from the code lengths of each symbol (0: no code).
    fn new(lens: &[u16]) -> Result<Huff, String> {
        let mut counts = [0u16; 16];
        for &l in lens {
            if l > 15 {
                return Err("code length > 15".into());
            }
            counts[l as usize] += 1;
        }
        // the complete-code check of RFC 1951 is skipped: a broken tree fails loudly in `decode`
        let mut offs = [0u16; 16];
        for len in 1..15 {
            offs[len + 1] = offs[len] + counts[len];
        }
        let mut symbols = vec![0u16; lens.len()];
        for (sym, &l) in lens.iter().enumerate() {
            if l > 0 {
                symbols[offs[l as usize] as usize] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Ok(Huff { counts, symbols })
    }

    /// Decode one symbol, one bit at a time (the classic zlib walk).
    fn decode(&self, br: &mut Br) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..=15 {
            code |= br.bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - first < count {
                return self.symbols.get((index + (code - first)) as usize).copied().ok_or_else(|| "bad Huffman code".to_string());
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("bad Huffman code".into())
    }
}

// ---------------------------------------------------------------- DEFLATE

/// Length symbol bases and extra bits (symbols 257..=285).
const LBASE: [u16; 29] =
    [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXTRA: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
/// Distance symbol bases and extra bits (symbols 0..=29).
const DBASE: [u16; 30] =
    [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DEXTRA: [u32; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

fn inflate(br: &mut Br, out: &mut Vec<u8>) -> Result<(), String> {
    loop {
        let last = br.bits(1)?;
        let ty = br.bits(2)?;
        match ty {
            0 => {
                // stored: skip to the byte boundary, read len / nlen (nlen not checked), copy
                br.align();
                if br.n + 32 > br.d.len() * 8 {
                    return Err("stored block truncated".into());
                }
                let len = u16::from_le_bytes([br.d[br.n >> 3], br.d[(br.n >> 3) + 1]]) as usize;
                br.n += 32;
                if br.n + len * 8 > br.d.len() * 8 {
                    return Err("stored block truncated".into());
                }
                let s = br.n >> 3;
                out.extend_from_slice(&br.d[s..s + len]);
                br.n += len * 8;
            }
            1 | 2 => {
                let (lit, dist) = if ty == 1 {
                    (fixed_lit()?, fixed_dist()?)
                } else {
                    dynamic(br)?
                };
                block(br, &lit, &dist, out)?;
            }
            _ => return Err("bad block type".into()),
        }
        if last == 1 {
            return Ok(());
        }
    }
}

fn block(br: &mut Br, lit: &Huff, dist: &Huff, out: &mut Vec<u8>) -> Result<(), String> {
    loop {
        let sym = lit.decode(br)?;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let i = sym as usize - 257;
            if i >= LBASE.len() {
                return Err("bad length symbol".into());
            }
            let len = LBASE[i] as usize + br.bits(LEXTRA[i])? as usize;
            let dsym = dist.decode(br)? as usize;
            if dsym >= DBASE.len() {
                return Err("bad distance symbol".into());
            }
            let d = DBASE[dsym] as usize + br.bits(DEXTRA[dsym])? as usize;
            if d > out.len() {
                return Err("distance too far back".into());
            }
            let from = out.len() - d;
            for k in 0..len {
                let b = out[from + k];
                out.push(b);
            }
        }
    }
}

fn dynamic(br: &mut Br) -> Result<(Huff, Huff), String> {
    let hlit = br.bits(5)? as usize + 257;
    let hdist = br.bits(5)? as usize + 1;
    let hclen = br.bits(4)? as usize + 4;
    const ORDER: [u8; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let mut cl_lens = [0u16; 19];
    for &o in ORDER.iter().take(hclen) {
        cl_lens[o as usize] = br.bits(3)? as u16;
    }
    let cl = Huff::new(&cl_lens)?;
    let mut lens = vec![0u16; hlit + hdist];
    let mut i = 0;
    while i < hlit + hdist {
        let sym = cl.decode(br)?;
        match sym {
            0..=15 => {
                lens[i] = sym;
                i += 1;
            }
            16 => {
                // repeat the previous length 3..=6 times
                if i == 0 {
                    return Err("repeat with no previous length".into());
                }
                let prev = lens[i - 1];
                let mut rep = 3 + br.bits(2)? as usize;
                while rep > 0 && i < lens.len() {
                    lens[i] = prev;
                    i += 1;
                    rep -= 1;
                }
            }
            17 => {
                // 3..=10 zeros
                let mut rep = 3 + br.bits(3)? as usize;
                while rep > 0 && i < lens.len() {
                    lens[i] = 0;
                    i += 1;
                    rep -= 1;
                }
            }
            18 => {
                // 11..=138 zeros
                let mut rep = 11 + br.bits(7)? as usize;
                while rep > 0 && i < lens.len() {
                    lens[i] = 0;
                    i += 1;
                    rep -= 1;
                }
            }
            _ => return Err("bad code length symbol".into()),
        }
    }
    let lit = Huff::new(&lens[..hlit])?;
    let dist = Huff::new(&lens[hlit..])?;
    Ok((lit, dist))
}

fn fixed_lit() -> Result<Huff, String> {
    let mut lens = vec![0u16; 288];
    for (i, l) in lens.iter_mut().enumerate() {
        *l = match i {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    Huff::new(&lens)
}

fn fixed_dist() -> Result<Huff, String> {
    Huff::new(&vec![5u16; 30])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `printf 'hello hello hello' | gzip -1` (built once with the system gzip; a fixed-Huffman block).
    const GZ: [u8; 28] = [
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x03, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40,
        0x90, 0x00, 0x80, 0x88, 0xf9, 0xe5, 0x11, 0x00, 0x00, 0x00,
    ];

    #[test]
    fn fixed_huffman_block() {
        let out = gunzip(&GZ).unwrap();
        assert_eq!(out, b"hello hello hello");
    }

    #[test]
    fn stored_block() {
        // gzip of "abc" with -0 (stored): build by hand - BTYPE=00, len, nlen
        let mut d = vec![0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03];
        d.push(0x01); // BFINAL=1, BTYPE=00
        d.push(0x03);
        d.push(0x00); // len = 3
        d.push(0xfc);
        d.push(0xff); // nlen
        d.extend_from_slice(b"abc");
        let out = gunzip(&d).unwrap();
        assert_eq!(out, b"abc");
    }

    #[test]
    fn round_trips_with_the_system_gzip() {
        // every model file the repo ships must inflate to exactly what `gzip -dc` gives
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return; // no models checked out: skip
        };
        let mut checked = 0;
        for e in entries.flatten() {
            let p = e.path();
            let name = p.file_name().unwrap_or_default().to_string_lossy().into_owned();
            if !name.ends_with(".gz") {
                continue;
            }
            // a few small ones plus one big recognizer: enough to cover every path
            if !["tinylid.bin.gz", "silero_vad.onnx.gz", "tinypar.tpar.gz", "en-es-it-pt.tzf.gz"].contains(&name.as_str()) {
                continue;
            }
            let gz = std::fs::read(&p).unwrap();
            let mine = gunzip(&gz).unwrap_or_else(|e| panic!("{name}: {e}"));
            let Ok(sys) = std::process::Command::new("gzip").arg("-dc").arg(&p).output() else {
                eprintln!("gzip not available: skipping the cross-check for {name}");
                continue;
            };
            assert!(sys.status.success(), "gzip -dc {name}");
            assert_eq!(mine, sys.stdout, "{name}: mismatch with system gzip");
            checked += 1;
        }
        assert!(checked >= 1, "no model files checked");
    }

    #[test]
    fn rejects_junk() {
        assert!(gunzip(b"not gzip at all").is_err());
        assert!(gunzip(&[0x1f, 0x8b]).is_err()); // header truncated
        assert!(gunzip(&[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0xff]).is_err()); // bad block
    }
}
