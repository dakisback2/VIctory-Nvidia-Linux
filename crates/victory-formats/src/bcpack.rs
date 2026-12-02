//! BCPack: lossless packing of BC1-BC7 block streams, as the console's
//! DirectStorage hardware unpacks them. Decode only; BC2 is left out (no
//! title data uses it).
//!
//! A packed stream has no header. It is 12 or 16 interleaved rANS *lanes*;
//! each lane is a run of fragments (header byte, length, payload) coded with
//! one of 128 static models, and a fixed schedule decides which lane takes
//! the next input byte. The lanes' symbols form one record per block: two
//! back references (to one of the last 256 blocks, or to a per-format
//! dictionary that stands in for blocks -1 to -255) and the residuals of the
//! endpoints and indices against them. The models, the index rank tables,
//! the BC7 control codes and the dictionaries are constants of the format,
//! kept in `bcpack-tables.bin` beside this file ([`Tables::builtin`]).

use std::cell::RefCell;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BCPack: {}", self.0)
    }
}

impl std::error::Error for Error {}

const MODELS: usize = 128;
const BUCKETS: usize = 9;
const HISTORY: usize = 256;
const DICTIONARY: usize = 255;
/// rANS: decode while the state is above this, read while below.
const LOW: u32 = 1 << 24;
/// Input bytes per schedule round.
const ROUND_BYTES: usize = 8;
/// Blocks decoded per L1-resident chunk (avoids heap-allocating the whole record stream).
const CHUNK_BLOCKS: usize = 64;

/// Bytes of the table file (see [`Tables::parse`]).
pub const TABLES_SIZE: usize = MODELS * BUCKETS * 2
    + 256
    + 64
    + 256
    + 64
    + 64
    + 512 * 2
    + DICTIONARY * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

/// Precomputed per-bucket rANS decode constants. Bucket 0 is folded into the
/// same branchless equation as buckets 1..8 (`start = 1`, `freq = freq[0] - 1`,
/// `recip = 0`, `sym_base = 0`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BucketEntry {
    recip: u64,
    start: u32,
    freq: u16,
    sym_base: u8,
    _pad: u8,
}

/// Cache-friendly per-model rANS decode tables.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Model {
    bucket: [u8; 256],
    start: [u32; BUCKETS + 1],
    entries: [BucketEntry; BUCKETS],
    /// AVX-512 SoA thresholds `(start[b+1] - 1) as u16` for buckets `1..=8`.
    thresh16: [u16; BUCKETS - 1],
    /// Packed `(ent_freq16[b] << 16) | ent_start16[b]` for buckets `0..=8`
    /// (bucket 0 stores `start = 1`, `freq = freq[0] - 1`), halving AVX-512
    /// blend instructions & register pressure so all tables stay ZMM-resident.
    ent_sf32: [u32; BUCKETS],
    /// Exact 31-bit reciprocals `ceil(2^31 / freq[b])` for buckets `2..=8`
    /// (buckets 0 and 1 have 1 symbol each so `q == 0` always).
    ent_recip31: [u32; BUCKETS - 2],
    #[cfg(test)]
    ent_start16: [u16; BUCKETS - 1],
    #[cfg(test)]
    ent_freq16: [u16; BUCKETS],
}

impl Default for Model {
    fn default() -> Self {
        Self {
            bucket: [0; 256],
            start: [0; BUCKETS + 1],
            entries: [BucketEntry::default(); BUCKETS],
            thresh16: [u16::MAX; BUCKETS - 1],
            ent_sf32: [0; BUCKETS],
            ent_recip31: [0; BUCKETS - 2],
            #[cfg(test)]
            ent_start16: [0; BUCKETS - 1],
            #[cfg(test)]
            ent_freq16: [0; BUCKETS],
        }
    }
}

/// Compact per-format state for BC1/BC3/BC4/BC5 history & dictionaries.
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct Bc1State {
    ix: [u8; 16],
    ep: [u8; 6],
    _pad: [u8; 10],
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct Bc3State {
    ix_a: [u8; 16],
    ix_c: [u8; 16],
    ep: [u8; 8],
    _pad: [u8; 8],
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct Bc4State {
    ix: [u8; 16],
    ep: [u8; 2],
    _pad: [u8; 14],
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct Bc5State {
    ix_0: [u8; 16],
    ix_1: [u8; 16],
    ep: [u8; 4],
    _pad: [u8; 12],
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Default)]
struct Bc6Ep {
    /// Endpoint 0..=3 stored as `[r, g, b, 0]` per endpoint (16 x `u16` = 32 bytes),
    /// left-aligned and biased, enabling single-vector AVX2/AVX-512 unpack & bit-packing.
    e: [[u16; 4]; 4],
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Default)]
struct Bc6Ix {
    ix: [i16; 16],
    mode: u8,
    bits: u8,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct Bc7Ep {
    /// Per subset: R0 R1 G0 G1 B0 B1 A0 A1, left-aligned (48 bytes at offset 0).
    rows: [[u16; 8]; 3],
    ctrl: u16,
    subsets: u8,
    _pad: [u8; 13],
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Default)]
struct Bc7Ix {
    ix: [[i16; 16]; 2],
    bits: [u8; 2],
}

/// Precomputed metadata for each of the 512 BC7 control codes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct Bc7Ctrl {
    /// Per-column mask (`0xffff << (16 - prec[c/2])`, or `0` when `prec == 0`).
    mask8: [u16; 8],
    /// Per-column left-shift multiplier (`1 << (16 - prec[c/2])`, or `0` when `prec == 0`).
    mul8: [u16; 8],
    /// Precomputed BMI2 `_pext_u64` masks packing 16 4-bit nibbles into variable-width
    /// BC7 index bitstreams (anchor indices are `bits - 1` wide, others `bits` wide).
    ix_pext_mask: [u64; 2],
    /// Precomputed low header bits (mode + partition/rotation/index-mode).
    header_base: u64,
    ctrl: u16,
    anchor_mask: u16,
    mode: u8,
    subsets: u8,
    part: u8,
    rot: u8,
    pack_idx: u8,
    prec: [u8; 4],
    order: [u8; 4],
    bits: [u8; 2],
    has_pbits: bool,
}

/// The format's constant tables.
pub struct Tables {
    models: Box<[Model; MODELS]>,
    #[cfg(test)]
    freq: [[u32; BUCKETS]; MODELS],
    #[cfg(test)]
    start: [[u32; BUCKETS + 1]; MODELS],
    #[cfg(test)]
    bucket: Box<[[u8; 256]; MODELS]>,
    #[cfg(test)]
    recip: [[u64; BUCKETS]; MODELS],
    rank1_quad: [[u8; 4]; 256],
    rank3a_pair: [[u8; 2]; 64],
    rank3c_quad: [[u8; 4]; 256],
    rank4_pair: [[u8; 2]; 64],
    rank5_pair: [[u8; 2]; 64],
    #[cfg(target_arch = "x86_64")]
    rank1_quad_u32: [u32; 256],
    #[cfg(target_arch = "x86_64")]
    rank3c_quad_u32: [u32; 256],
    #[cfg(target_arch = "x86_64")]
    rank3a_pair_u16: [u16; 64],
    #[cfg(target_arch = "x86_64")]
    rank4_pair_u16: [u16; 64],
    #[cfg(target_arch = "x86_64")]
    rank5_pair_u16: [u16; 64],
    ctrl7_info: Box<[Bc7Ctrl; 512]>,
    bc1: Box<[Bc1State; DICTIONARY]>,
    bc3: Box<[Bc3State; DICTIONARY]>,
    bc4: Box<[Bc4State; DICTIONARY]>,
    bc5: Box<[Bc5State; DICTIONARY]>,
    bc6: Box<[(Bc6Ep, Bc6Ix); DICTIONARY]>,
    bc7: Box<[(Bc7Ep, Bc7Ix); DICTIONARY]>,
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let (head, rest) = self.0.split_at(N);
        self.0 = rest;
        head.try_into().unwrap_or([0; N])
    }
    fn u8(&mut self) -> u8 {
        self.bytes::<1>()[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.bytes())
    }
}

/// Precomputed bit-spread of 4 bits into even bit positions (0, 2, 4, 6).
const SPREAD4: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut v = 0usize;
    while v < 16 {
        let mut acc = 0u8;
        let mut k = 0;
        while k < 4 {
            acc |= (((v >> k) & 1) as u8) << (2 * k);
            k += 1;
        }
        t[v] = acc;
        v += 1;
    }
    t
};

/// Precomputed bit-spread of 8 bits into even bit positions (0, 2, ..., 14).
const SPREAD8: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut v = 0usize;
    while v < 256 {
        let mut acc = 0u16;
        let mut k = 0;
        while k < 8 {
            acc |= (((v >> k) & 1) as u16) << (2 * k);
            k += 1;
        }
        t[v] = acc;
        v += 1;
    }
    t
};

/// Precomputed `[even_zz, odd_zz]` 4-bit zigzag-decoded nibbles for every byte.
const NIBBLES_EVEN: [[i8; 2]; 256] = {
    let mut t = [[0i8; 2]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut even = 0u8;
        let mut odd = 0u8;
        let mut k = 0;
        while k < 4 {
            even |= (((b >> (2 * k)) & 1) as u8) << k;
            odd |= (((b >> (2 * k + 1)) & 1) as u8) << k;
            k += 1;
        }
        let ez = ((even >> 1) as i8) ^ -((even & 1) as i8);
        let oz = ((odd >> 1) as i8) ^ -((odd & 1) as i8);
        t[b] = [ez, oz];
        b += 1;
    }
    t
};

/// `pshufb` masks expanding contiguous input bytes into set bit lanes 0..8.
/// Inactive lanes hold `0x80` (zeros output in `pshufb` and marks keep-old in `blendv`).
#[cfg(target_arch = "x86_64")]
const EXPAND_LO: [[u8; 16]; 256] = {
    let mut t = [[0x80u8; 16]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut idx = 0u8;
        let mut j = 0;
        while j < 8 {
            if (mask >> j) & 1 != 0 {
                t[mask][j] = idx;
                idx += 1;
            }
            j += 1;
        }
        mask += 1;
    }
    t
};

/// `pshufb` masks expanding contiguous input bytes into set bit lanes 8..16.
#[cfg(target_arch = "x86_64")]
const EXPAND_HI: [[u8; 16]; 256] = {
    let mut t = [[0x80u8; 16]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut idx = 0u8;
        let mut j = 0;
        while j < 8 {
            if (mask >> j) & 1 != 0 {
                t[mask][8 + j] = idx;
                idx += 1;
            }
            j += 1;
        }
        mask += 1;
    }
    t
};

const fn make_pext_mask(bits: u8, anchor_mask: u16) -> u64 {
    if bits == 0 {
        return 0;
    }
    let full = (1u64 << bits) - 1;
    let short = (1u64 << (bits - 1)) - 1;
    let mut mask = 0u64;
    let mut p = 0u32;
    while p < 16 {
        let m = if ((anchor_mask >> p) & 1) != 0 {
            short
        } else {
            full
        };
        mask |= m << (4 * p);
        p += 1;
    }
    mask
}

fn build_bc7_ctrl(ctrl: u16) -> Bc7Ctrl {
    if ctrl == 0 {
        return Bc7Ctrl::default();
    }
    let mode = (ctrl & 7) as u8;
    let subsets = ((ctrl & 0xff) >> 6) as u8;
    let part = ((ctrl >> 8) & 63) as u8;
    let rot = ((ctrl >> 3) & 3) as u8;
    let prec = bc7_precision(ctrl);
    let mut order = [0u8, 1, 2, 3];
    if rot != 0 {
        order.swap(3, usize::from(rot - 1));
    }
    let anchor_mask = match subsets {
        2 => 1u16 | (1u16 << ANCHOR2[usize::from(part)]),
        3 => 1u16 | (1u16 << ANCHOR3A[usize::from(part)]) | (1u16 << ANCHOR3B[usize::from(part)]),
        _ => 1u16,
    };
    let mut mask8 = [0u16; 8];
    let mut mul8 = [0u16; 8];
    for c in 0..8 {
        let p = prec[c / 2];
        if p > 0 {
            let sh = 16 - u32::from(p);
            mask8[c] = 0xffffu16 << sh;
            mul8[c] = 1u16 << sh;
        }
    }
    let bits = BC7_INDEX[usize::from(mode)];
    let (header_base, pack_idx) = match mode {
        0 => (1u64 | (u64::from(part & 15) << 1), 0u8),
        1 => (2u64 | (u64::from(part) << 2), 1),
        2 => (4u64 | (u64::from(part) << 3), 2),
        3 => (8u64 | (u64::from(part) << 4), 3),
        4 => (
            16u64 | (u64::from(rot) << 5) | (u64::from((ctrl >> 5) & 1) << 7),
            4 + rot,
        ),
        5 => (32u64 | (u64::from(rot) << 6), 8 + rot),
        6 => (64u64, 12),
        _ => (128u64 | (u64::from(part) << 8), 13),
    };
    Bc7Ctrl {
        mask8,
        mul8,
        ix_pext_mask: [
            make_pext_mask(bits[0], anchor_mask),
            make_pext_mask(bits[1], anchor_mask),
        ],
        header_base,
        ctrl,
        anchor_mask,
        mode,
        subsets,
        part,
        rot,
        pack_idx,
        prec,
        order,
        bits,
        has_pbits: pbits(u16::from(mode)),
    }
}

fn expand_quads(raw: [u8; 256]) -> [[u8; 4]; 256] {
    let mut out = [[0u8; 4]; 256];
    for (i, &v) in raw.iter().enumerate() {
        out[i] = [v & 3, (v >> 2) & 3, (v >> 4) & 3, (v >> 6) & 3];
    }
    out
}

fn expand_pairs(raw: [u8; 64]) -> [[u8; 2]; 64] {
    let mut out = [[0u8; 2]; 64];
    for (i, &v) in raw.iter().enumerate() {
        out[i] = [v & 7, (v >> 4) & 7];
    }
    out
}

impl Tables {
    /// The tables VIctory ships with.
    pub fn builtin() -> Result<Tables, Error> {
        Tables::parse(include_bytes!("bcpack-tables.bin"))
    }

    /// Reads the table file: 128 x 9 u16 model frequencies (per bucket, the
    /// frequency of each of its symbols), the rank tables (BC1 256 B, BC3
    /// alpha 64 B and colour 256 B, BC4 64 B, BC5 64 B), 512 u16 BC7 control
    /// words, then 255 dictionary entries per format in format order: BC1
    /// 6 + 16 B, BC3 8 + 32 B, BC4 2 + 16 B, BC5 4 + 32 B, BC6H (u8 mode,
    /// 12 u16, u8 mode, 16 i16), BC7 (u16 control, 24 u16, 2 u8, 2 B,
    /// 16 + 15 i16). Little-endian, no padding. Every model must tile 65536.
    pub fn parse(bytes: &[u8]) -> Result<Tables, Error> {
        if bytes.len() != TABLES_SIZE {
            return Err(Error("table file has the wrong size"));
        }
        let mut r = Reader(bytes);
        let mut models = Box::new([Model::default(); MODELS]);
        #[cfg(test)]
        let mut freq = [[0u32; BUCKETS]; MODELS];
        #[cfg(test)]
        let mut start = [[0u32; BUCKETS + 1]; MODELS];
        #[cfg(test)]
        let mut bucket = Box::new([[0u8; 256]; MODELS]);
        #[cfg(test)]
        let mut recip = [[0u64; BUCKETS]; MODELS];
        for m in 0..MODELS {
            let mut mfreq = [0u32; BUCKETS];
            for f in &mut mfreq {
                *f = u32::from(r.u16());
            }
            // Model 16 g + shape has g + 2 buckets; bucket b > 0 holds 2^(b-1) symbols.
            let used = m / 16 + 2;
            let mut at = 0u32;
            let model = &mut models[m];
            for b in 0..used {
                if mfreq[b] == 0 {
                    return Err(Error("a model has an empty bucket"));
                }
                model.start[b] = at;
                let rec = (1u64 << 32).div_ceil(u64::from(mfreq[b]));
                model.entries[b] = if b == 0 {
                    let f0 = (mfreq[0] - 1) as u16;
                    model.ent_sf32[0] = (u32::from(f0) << 16) | 1;
                    #[cfg(test)]
                    {
                        model.ent_freq16[0] = f0;
                    }
                    BucketEntry {
                        recip: 0,
                        start: 1,
                        freq: f0,
                        sym_base: 0,
                        _pad: 0,
                    }
                } else {
                    let sb = at as u16;
                    let fb = mfreq[b] as u16;
                    model.ent_sf32[b] = (u32::from(fb) << 16) | u32::from(sb);
                    #[cfg(test)]
                    {
                        model.ent_start16[b - 1] = sb;
                        model.ent_freq16[b] = fb;
                    }
                    if b >= 2 {
                        model.ent_recip31[b - 2] =
                            ((1u64 << 31).div_ceil(u64::from(mfreq[b]))) as u32;
                    }
                    BucketEntry {
                        recip: rec,
                        start: at,
                        freq: fb,
                        sym_base: (1u32 << (b - 1)) as u8,
                        _pad: 0,
                    }
                };
                #[cfg(test)]
                {
                    freq[m][b] = mfreq[b];
                    start[m][b] = at;
                    recip[m][b] = rec;
                }
                at += mfreq[b] << b.saturating_sub(1);
            }
            if at != 1 << 16 {
                return Err(Error("a model does not tile 65536"));
            }
            model.start[used..].fill(1 << 16);
            for k in 0..(BUCKETS - 1) {
                model.thresh16[k] = (model.start[k + 1] - 1) as u16;
            }
            for (window, b) in model.bucket.iter_mut().enumerate() {
                let first = (window as u32) << 8;
                *b = model.start[1..].iter().filter(|&&s| s <= first).count() as u8;
            }
            #[cfg(test)]
            {
                start[m][used..].fill(1 << 16);
                bucket[m] = model.bucket;
            }
        }
        let rank1_quad = expand_quads(r.bytes());
        let rank3a_pair = expand_pairs(r.bytes());
        let rank3c_quad = expand_quads(r.bytes());
        let rank4_pair = expand_pairs(r.bytes());
        let rank5_pair = expand_pairs(r.bytes());
        #[cfg(target_arch = "x86_64")]
        let rank1_quad_u32 = rank1_quad.map(u32::from_ne_bytes);
        #[cfg(target_arch = "x86_64")]
        let rank3c_quad_u32 = rank3c_quad.map(u32::from_ne_bytes);
        #[cfg(target_arch = "x86_64")]
        let rank3a_pair_u16 = rank3a_pair.map(u16::from_ne_bytes);
        #[cfg(target_arch = "x86_64")]
        let rank4_pair_u16 = rank4_pair.map(u16::from_ne_bytes);
        #[cfg(target_arch = "x86_64")]
        let rank5_pair_u16 = rank5_pair.map(u16::from_ne_bytes);
        let mut ctrl7_info = Box::new([Bc7Ctrl::default(); 512]);
        for info in ctrl7_info.iter_mut() {
            *info = build_bc7_ctrl(r.u16());
        }
        let mut bc1 = Box::new([Bc1State::default(); DICTIONARY]);
        for entry in bc1.iter_mut() {
            entry.ep = r.bytes();
            entry.ix = r.bytes();
        }
        let mut bc3 = Box::new([Bc3State::default(); DICTIONARY]);
        for entry in bc3.iter_mut() {
            entry.ep = r.bytes();
            entry.ix_a = r.bytes();
            entry.ix_c = r.bytes();
        }
        let mut bc4 = Box::new([Bc4State::default(); DICTIONARY]);
        for entry in bc4.iter_mut() {
            entry.ep = r.bytes();
            entry.ix = r.bytes();
        }
        let mut bc5 = Box::new([Bc5State::default(); DICTIONARY]);
        for entry in bc5.iter_mut() {
            entry.ep = r.bytes();
            entry.ix_0 = r.bytes();
            entry.ix_1 = r.bytes();
        }
        let mut bc6 = Box::new([(Bc6Ep::default(), Bc6Ix::default()); DICTIONARY]);
        for entry in bc6.iter_mut() {
            // The endpoint entry's mode byte plays no part in decoding.
            r.u8();
            let mut ep = Bc6Ep::default();
            for row in &mut ep.e {
                for slot in &mut row[..3] {
                    *slot = r.u16();
                }
            }
            let mode = r.u8();
            let mut ix = Bc6Ix {
                mode,
                bits: bc6_index_bits(mode),
                ..Default::default()
            };
            for v in &mut ix.ix {
                *v = r.u16() as i16;
            }
            *entry = (ep, ix);
        }
        let mut bc7 = Box::new([(Bc7Ep::default(), Bc7Ix::default()); DICTIONARY]);
        for entry in bc7.iter_mut() {
            let ctrl = r.u16();
            let mut ep = Bc7Ep {
                ctrl,
                subsets: ((ctrl & 0xff) >> 6) as u8,
                ..Default::default()
            };
            for v in ep.rows.as_flattened_mut() {
                *v = r.u16();
            }
            let mut ix = Bc7Ix {
                bits: [r.u8(), r.u8()],
                ..Default::default()
            };
            // Unused: the widths again in all entries but the first.
            r.u16();
            // Only 15 slots for set 1, which no entry uses (0 bits).
            for v in &mut ix.ix.as_flattened_mut()[..31] {
                *v = r.u16() as i16;
            }
            *entry = (ep, ix);
        }
        Ok(Tables {
            models,
            #[cfg(test)]
            freq,
            #[cfg(test)]
            start,
            #[cfg(test)]
            bucket,
            #[cfg(test)]
            recip,
            rank1_quad,
            rank3a_pair,
            rank3c_quad,
            rank4_pair,
            rank5_pair,
            #[cfg(target_arch = "x86_64")]
            rank1_quad_u32,
            #[cfg(target_arch = "x86_64")]
            rank3c_quad_u32,
            #[cfg(target_arch = "x86_64")]
            rank3a_pair_u16,
            #[cfg(target_arch = "x86_64")]
            rank4_pair_u16,
            #[cfg(target_arch = "x86_64")]
            rank5_pair_u16,
            ctrl7_info,
            bc1,
            bc3,
            bc4,
            bc5,
            bc6,
            bc7,
        })
    }
}

/// Reusable thread-local scratch for all 256-block format histories so `decode()`
/// performs zero heap allocations and zero per-call 8–12 KiB stack zeroing.
struct Scratch {
    bc1: Box<[Bc1State; HISTORY]>,
    bc3: Box<[Bc3State; HISTORY]>,
    bc4: Box<[Bc4State; HISTORY]>,
    bc5: Box<[Bc5State; HISTORY]>,
    bc6: Box<[(Bc6Ep, Bc6Ix); HISTORY]>,
    bc7: Box<[(Bc7Ep, Bc7Ix); HISTORY]>,
}

impl Scratch {
    fn new() -> Self {
        Self {
            bc1: Box::new([Bc1State::default(); HISTORY]),
            bc3: Box::new([Bc3State::default(); HISTORY]),
            bc4: Box::new([Bc4State::default(); HISTORY]),
            bc5: Box::new([Bc5State::default(); HISTORY]),
            bc6: Box::new([(Bc6Ep::default(), Bc6Ix::default()); HISTORY]),
            bc7: Box::new([(Bc7Ep::default(), Bc7Ix::default()); HISTORY]),
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::new());
}

const BC1_WIDTHS: [u8; 12] = [7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7];
const BC3_WIDTHS: [u8; 12] = [3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7];
const BC4_WIDTHS: [u8; 12] = [7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5];
const BC5_WIDTHS: [u8; 12] = [3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5];
const BC6_WIDTHS: [u8; 16] = [3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4];
const BC7_WIDTHS: [u8; 16] = [3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4];

/// Unpacks `src` (BC number `bc`, 1 and 3-7) into `dst`, whose length gives
/// the block count. The stream carries no size: bytes after the last one the
/// lanes need are ignored, a stream that runs out is an error.
pub fn decode(bc: u8, src: &[u8], dst: &mut [u8], tables: &Tables) -> Result<(), Error> {
    let block = match bc {
        1 | 4 => 8,
        3 | 5 | 6 | 7 => 16,
        _ => return Err(Error("unsupported BC format")),
    };
    if dst.is_empty() || !dst.len().is_multiple_of(block) {
        return Err(Error("destination is not a whole number of blocks"));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vbmi2")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            // SAFETY: runtime check confirmed AVX-512F/BW/VL/VBMI2 + AVX2 + BMI2 + POPCNT support.
            return unsafe { decode_avx512(bc, src, dst, tables) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            // SAFETY: runtime check confirmed AVX2 + BMI2 + POPCNT support.
            return unsafe { decode_avx2_bmi2(bc, src, dst, tables) };
        }
    }
    decode_scalar(bc, src, dst, tables)
}

/// Unpacks a batch of independent BCPack streams `(bc, src, dst)` in parallel
/// across up to `max_threads` worker threads using dynamic work claiming so
/// mixed-size mip batches balance cleanly. Runs inline when `jobs.len() <= 1`
/// or `max_threads <= 1`. Returns the first error encountered if any job fails.
pub fn decode_batch(
    jobs: &mut [(u8, &[u8], &mut [u8])],
    tables: &Tables,
    max_threads: usize,
) -> Result<(), Error> {
    if jobs.is_empty() {
        return Ok(());
    }
    let workers = max_threads.min(jobs.len());
    if workers <= 1 {
        for (bc, src, dst) in jobs.iter_mut() {
            decode(*bc, src, dst, tables)?;
        }
        return Ok(());
    }
    let queue = std::sync::Mutex::new(jobs.iter_mut());
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers - 1);
        for _ in 0..(workers - 1) {
            handles.push(s.spawn(|| -> Result<(), Error> {
                loop {
                    let job = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
                    let Some((bc, src, dst)) = job else {
                        return Ok(());
                    };
                    decode(*bc, src, dst, tables)?;
                }
            }));
        }
        // Run one worker inline on the calling thread to save a thread spawn.
        let mut first_err = None;
        loop {
            let job = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
            let Some((bc, src, dst)) = job else {
                break;
            };
            if let Err(e) = decode(*bc, src, dst, tables)
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })
}

fn decode_scalar(bc: u8, src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    match bc {
        1 => decode_bc1_scalar(src, dst, t),
        3 => decode_bc3_scalar(src, dst, t),
        4 => decode_bc4_scalar(src, dst, t),
        5 => decode_bc5_scalar(src, dst, t),
        6 => decode_bc6_scalar(src, dst, t),
        _ => decode_bc7_scalar(src, dst, t),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2,popcnt")]
unsafe fn decode_avx2_bmi2(bc: u8, src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    // SAFETY: caller verified AVX2 + BMI2 + POPCNT.
    unsafe {
        match bc {
            1 => decode_bc1_avx2(src, dst, t),
            3 => decode_bc3_avx2(src, dst, t),
            4 => decode_bc4_avx2(src, dst, t),
            5 => decode_bc5_avx2(src, dst, t),
            6 => decode_bc6_avx2(src, dst, t),
            _ => decode_bc7_avx2(src, dst, t),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,bmi2,popcnt")]
unsafe fn decode_avx512(bc: u8, src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    // SAFETY: caller verified AVX-512F/BW/VL/VBMI2 + AVX2 + BMI2 + POPCNT.
    unsafe {
        match bc {
            1 => decode_bc1_avx512(src, dst, t),
            3 => decode_bc3_avx512(src, dst, t),
            4 => decode_bc4_avx512(src, dst, t),
            5 => decode_bc5_avx512(src, dst, t),
            6 => decode_bc6_avx512(src, dst, t),
            _ => decode_bc7_avx512(src, dst, t),
        }
    }
}

// Fast multi-lane rANS schedule engine.

#[repr(C, align(64))]
struct LaneEngine<const N: usize, const PER: usize> {
    x: [u32; 16],
    left: [u32; 16],
    /// Transposed SoA active-model tables for 16-lane AVX-512 rANS (updated only
    /// on fragment header transitions in cold `step_one_header`).
    ent_sf: [[u32; 16]; BUCKETS],
    ent_recip: [[u32; 16]; BUCKETS - 2],
    thresh: [[u16; 16]; BUCKETS - 1],
    model_ptr: [*const Model; N],
    latch: [u8; 16],
    out: [u8; 16],
    cur_sym: [u8; 16],
    saved_sym0: [u8; 16],
    width: [u8; N],
    phase: [u8; N],
    long_flag: u16,
    reset_flag: u16,
    has_latch: u16,
    has_out: u16,
    need: u16,
    stalled: u16,
    done: u16,
    phase3: u16,
    parity: u8,
    idle: u32,
    src_pos: usize,
}

impl<const N: usize, const PER: usize> LaneEngine<N, PER> {
    const FULL: u16 = ((1u32 << N) - 1) as u16;

    fn new(t: &Tables, widths: [u8; N]) -> Self {
        let m0: *const Model = t.models.as_ptr();
        Self {
            x: [0; 16],
            left: [0; 16],
            ent_sf: [[0; 16]; BUCKETS],
            ent_recip: [[0; 16]; BUCKETS - 2],
            thresh: [[u16::MAX; 16]; BUCKETS - 1],
            model_ptr: [m0; N],
            latch: [0; 16],
            out: [0; 16],
            cur_sym: [0; 16],
            saved_sym0: [0; 16],
            width: widths,
            phase: [0; N],
            long_flag: 0,
            reset_flag: 0,
            has_latch: 0,
            has_out: 0,
            need: Self::FULL,
            stalled: 0,
            done: 0,
            phase3: 0,
            parity: 0,
            idle: 0,
            src_pos: 0,
        }
    }

    #[inline(always)]
    fn rans_decode_lane(&mut self, j: usize) {
        // SAFETY: `j < N <= 16`, `model_ptr[j]` points into `Tables::models`,
        // `slot >> 8 < 256`, and `start[9] == 65536 > slot` guarantees `b < BUCKETS`.
        unsafe {
            let cur_x = *self.x.get_unchecked(j);
            let m = &**self.model_ptr.get_unchecked(j);
            let slot = cur_x & 0xffff;
            let mut b = usize::from(*m.bucket.get_unchecked((slot >> 8) as usize));
            while *m.start.get_unchecked(b + 1) <= slot {
                b += 1;
            }
            let e = *m.entries.get_unchecked(b);
            let offset = slot.wrapping_sub(e.start);
            let q = ((u64::from(offset).wrapping_mul(e.recip)) >> 32) as u32;
            let freq = u32::from(e.freq);
            // (H * freq) + (offset - q * freq) == (H - q) * freq + offset (mod 2^32).
            *self.x.get_unchecked_mut(j) = (cur_x >> 16)
                .wrapping_sub(q)
                .wrapping_mul(freq)
                .wrapping_add(offset);
            *self.out.get_unchecked_mut(j) = e.sym_base.wrapping_add(q as u8);
        }
    }

    #[inline(always)]
    fn min_left(&self) -> u32 {
        let mut m = u32::MAX;
        for j in 0..N {
            m = m.min(self.left[j]);
        }
        m
    }

    #[inline(always)]
    fn step_one_payload(&mut self, j: usize) {
        let bit = 1u16 << j;
        let old_x = self.x[j];
        let hl = u32::from((self.has_latch >> j) & 1);
        let take = u32::from(old_x < LOW) & hl;
        let shift = take << 3;
        let cur_x = (old_x << shift) | (u32::from(self.latch[j]) & take.wrapping_neg());
        let cur_left = self.left[j].wrapping_sub(take);
        self.left[j] = cur_left;
        self.has_latch ^= (take as u16) << j;
        let new_need = (cur_left != 0) && ((self.has_latch & bit) == 0);
        self.need = (self.need & !bit) | (u16::from(new_need) << j);
        if cur_x > LOW {
            self.x[j] = cur_x;
            self.rans_decode_lane(j);
            self.has_out |= bit;
        } else if cur_left != 0 {
            self.x[j] = cur_x;
        } else {
            self.phase[j] = 0;
            self.phase3 &= !bit;
            let n_end = (self.has_latch & bit) == 0;
            self.need = (self.need & !bit) | (u16::from(n_end) << j);
            if self.reset_flag & bit != 0 {
                self.x[j] = 0;
            }
        }
    }

    #[cold]
    fn step_one_header(&mut self, t: &Tables, j: usize) {
        let bit = 1u16 << j;
        if self.has_latch & bit == 0 {
            return;
        }
        self.has_latch &= !bit;
        let b = self.latch[j];
        self.need |= bit;
        match self.phase[j] {
            0 => {
                let group = self.width[j] - (b >> 6);
                let model = group * 16 + (b & 15);
                // SAFETY: `width[j] <= 7` and `b >> 6 <= 3`, so `model < MODELS`.
                let mp = unsafe { t.models.as_ptr().add(usize::from(model)) };
                self.model_ptr[j] = mp;
                // SAFETY: `mp` points to a valid `Model` inside `t.models`.
                let m = unsafe { &*mp };
                for k in 0..(BUCKETS - 1) {
                    self.thresh[k][j] = m.thresh16[k];
                }
                for k in 0..BUCKETS {
                    self.ent_sf[k][j] = m.ent_sf32[k];
                }
                for k in 0..(BUCKETS - 2) {
                    self.ent_recip[k][j] = m.ent_recip31[k];
                }
                if b & 0x10 != 0 {
                    self.reset_flag |= bit;
                } else {
                    self.reset_flag &= !bit;
                }
                if b & 0x20 != 0 {
                    self.long_flag |= bit;
                } else {
                    self.long_flag &= !bit;
                }
                self.left[j] = 0;
                self.phase[j] = 1;
            }
            1 if self.long_flag & bit != 0 => {
                self.left[j] = u32::from(b);
                self.phase[j] = 2;
            }
            1 => {
                self.left[j] = u32::from(b) + 1;
                self.phase[j] = 3;
                self.phase3 |= bit;
            }
            _ => {
                self.left[j] = (u32::from(b) << 8 | self.left[j]) + 257;
                self.phase[j] = 3;
                self.phase3 |= bit;
            }
        }
    }

    #[inline(always)]
    fn emit_record(&mut self, records: &mut [u8], block_idx: &mut usize) {
        let stride = N * PER;
        if PER == 1 {
            let dst = &mut records[*block_idx * stride..*block_idx * stride + N];
            dst.copy_from_slice(&self.cur_sym[..N]);
            *block_idx += 1;
        } else if self.parity == 0 {
            self.saved_sym0 = self.cur_sym;
            self.parity = 1;
        } else {
            let dst = &mut records[*block_idx * stride..*block_idx * stride + stride];
            for j in 0..N {
                dst[2 * j] = self.saved_sym0[j];
                dst[2 * j + 1] = self.cur_sym[j];
            }
            self.parity = 0;
            *block_idx += 1;
        }
    }

    #[cold]
    fn slow_round(
        &mut self,
        t: &Tables,
        src: &[u8],
        records: &mut [u8],
        block_idx: &mut usize,
    ) -> Result<(), Error> {
        let mut taken = 0usize;
        let mut moved = false;
        for j in 0..N {
            let bit = 1u16 << j;
            let before = taken;
            if self.stalled & bit == 0 {
                if self.phase[j] == 3 {
                    self.step_one_payload(j);
                } else {
                    self.step_one_header(t, j);
                }
            }
            let has_out_j = self.has_out & bit != 0;
            let waiting = has_out_j && self.done & bit != 0;
            let need_j = self.need & bit != 0;
            if need_j
                && !waiting
                && taken < ROUND_BYTES
                && let Some(&b) = src.get(self.src_pos)
            {
                self.src_pos += 1;
                self.latch[j] = b;
                self.has_latch |= bit;
                taken += 1;
            }
            let stalled_j = (need_j && before >= ROUND_BYTES) || waiting;
            if stalled_j {
                self.stalled |= bit;
            } else {
                self.stalled &= !bit;
                if has_out_j {
                    self.has_out &= !bit;
                    self.cur_sym[j] = self.out[j];
                    self.done |= bit;
                    moved = true;
                }
            }
        }
        if self.done == Self::FULL {
            self.emit_record(records, block_idx);
            self.done = 0;
            moved = true;
        }
        self.idle = if taken > 0 || moved { 0 } else { self.idle + 1 };
        if self.idle > 3 {
            return Err(Error("the stream ends early or is corrupt"));
        }
        Ok(())
    }

    fn decode_chunk_scalar(
        &mut self,
        t: &Tables,
        src: &[u8],
        blocks: usize,
        records: &mut [u8],
    ) -> Result<(), Error> {
        let mut block_idx = 0;
        while block_idx < blocks {
            let mut min_left = if self.phase3 == Self::FULL {
                self.min_left()
            } else {
                0
            };
            if self.phase3 == Self::FULL && min_left >= 2 && self.src_pos + ROUND_BYTES <= src.len()
            {
                let mut has_latch = self.has_latch;
                let mut need = self.need;
                let mut has_out = self.has_out;
                let mut stalled = self.stalled;
                let mut done = self.done;
                let mut idle = self.idle;
                let mut src_pos = self.src_pos;
                while block_idx < blocks && src_pos + ROUND_BYTES <= src.len() {
                    if min_left < 2 {
                        min_left = self.min_left();
                        if min_left < 2 {
                            break;
                        }
                    }
                    let active = (!stalled) & Self::FULL;
                    let old_hl = has_latch;
                    if stalled == 0 {
                        for j in 0..N {
                            self.step_one_fast_min2(j, &mut has_latch, &mut has_out);
                        }
                    } else {
                        let mut rem = active;
                        while rem != 0 {
                            let j = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            self.step_one_fast_min2(j, &mut has_latch, &mut has_out);
                        }
                    }
                    need = (need & !active) | (active & !has_latch);
                    min_left -= u32::from(has_latch != old_hl);

                    let waiting = has_out & done;
                    let elig = need & !waiting;
                    let served = lowest_8_bits_scalar(elig);
                    let mut rem = served;
                    let mut taken = 0usize;
                    while rem != 0 {
                        let j = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        // SAFETY: loop guard checks `src_pos + ROUND_BYTES <= src.len()`
                        // and `served` has at most `ROUND_BYTES` set bits.
                        self.latch[j] = unsafe { *src.get_unchecked(src_pos + taken) };
                        taken += 1;
                    }
                    src_pos += taken;
                    has_latch |= served;
                    stalled = waiting | (elig & !served);
                    let deliver = has_out & !stalled;
                    has_out &= !deliver;
                    let mut d = deliver;
                    while d != 0 {
                        let j = d.trailing_zeros() as usize;
                        d &= d - 1;
                        self.cur_sym[j] = self.out[j];
                    }
                    done |= deliver;
                    let mut moved = deliver != 0;
                    if done == Self::FULL {
                        self.emit_record(records, &mut block_idx);
                        done = 0;
                        moved = true;
                    }
                    idle = if taken > 0 || moved { 0 } else { idle + 1 };
                    if idle > 3 {
                        return Err(Error("the stream ends early or is corrupt"));
                    }
                }
                self.has_latch = has_latch;
                self.need = need;
                self.has_out = has_out;
                self.stalled = stalled;
                self.done = done;
                self.idle = idle;
                self.src_pos = src_pos;
            } else {
                self.slow_round(t, src, records, &mut block_idx)?;
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn step_one_fast_min2(&mut self, j: usize, has_latch: &mut u16, has_out: &mut u16) {
        let bit = 1u16 << j;
        // SAFETY: `j < N <= 16`.
        let old_x = unsafe { *self.x.get_unchecked(j) };
        let hl = u32::from((*has_latch & bit) != 0);
        let take = u32::from(old_x < LOW) & hl;
        let shift = take << 3;
        // SAFETY: `j < N <= 16`.
        let lb = unsafe { *self.latch.get_unchecked(j) };
        let cur_x = (old_x << shift) | (u32::from(lb) & take.wrapping_neg());
        // SAFETY: `j < N <= 16`.
        unsafe {
            let lf = self.left.get_unchecked_mut(j);
            *lf = lf.wrapping_sub(take);
        }
        *has_latch ^= (take as u16) << j;
        if cur_x > LOW {
            // SAFETY: `j < N <= 16`, `model_ptr[j]` points into `Tables::models`,
            // `slot >> 8 < 256`, and `start[9] == 65536 > slot` guarantees `b < BUCKETS`.
            unsafe {
                let m = &**self.model_ptr.get_unchecked(j);
                let slot = cur_x & 0xffff;
                let mut b = usize::from(*m.bucket.get_unchecked((slot >> 8) as usize));
                while *m.start.get_unchecked(b + 1) <= slot {
                    b += 1;
                }
                let e = *m.entries.get_unchecked(b);
                let offset = slot.wrapping_sub(e.start);
                let q = ((u64::from(offset).wrapping_mul(e.recip)) >> 32) as u32;
                let freq = u32::from(e.freq);
                *self.x.get_unchecked_mut(j) = (cur_x >> 16)
                    .wrapping_sub(q)
                    .wrapping_mul(freq)
                    .wrapping_add(offset);
                *self.out.get_unchecked_mut(j) = e.sym_base.wrapping_add(q as u8);
            }
            *has_out |= bit;
        } else {
            // SAFETY: `j < N <= 16`.
            unsafe { *self.x.get_unchecked_mut(j) = cur_x };
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi2,popcnt")]
    unsafe fn decode_chunk_avx2(
        &mut self,
        t: &Tables,
        src: &[u8],
        blocks: usize,
        records: &mut [u8],
    ) -> Result<(), Error> {
        use std::arch::x86_64::*;
        let mut block_idx = 0;
        let shuf_mask = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
        let bit_mask = _mm_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );
        while block_idx < blocks {
            let mut min_left = if self.phase3 == Self::FULL {
                self.min_left()
            } else {
                0
            };
            if self.phase3 == Self::FULL && min_left >= 2 && self.src_pos + 16 <= src.len() {
                let mut has_latch = self.has_latch;
                let mut need = self.need;
                let mut has_out = self.has_out;
                let mut stalled = self.stalled;
                let mut done = self.done;
                let mut idle = self.idle;
                let mut src_pos = self.src_pos;
                while block_idx < blocks && src_pos + 16 <= src.len() {
                    if min_left < 2 {
                        min_left = self.min_left();
                        if min_left < 2 {
                            break;
                        }
                    }
                    let active = (!stalled) & Self::FULL;
                    let old_hl = has_latch;
                    if stalled == 0 {
                        for j in 0..N {
                            self.step_one_fast_min2(j, &mut has_latch, &mut has_out);
                        }
                    } else {
                        let mut rem = active;
                        while rem != 0 {
                            let j = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            self.step_one_fast_min2(j, &mut has_latch, &mut has_out);
                        }
                    }
                    // Since `min_left >= 2`, `left[j]` remains >= 1 for every lane.
                    need = (need & !active) | (active & !has_latch);
                    min_left -= u32::from(has_latch != old_hl);

                    let waiting = has_out & done;
                    let elig = need & !waiting;
                    let served = _pdep_u32(0xff, u32::from(elig)) as u16;
                    let taken = served.count_ones() as usize;
                    if taken != 0 {
                        let lo = (served & 0xff) as usize;
                        let hi = (served >> 8) as usize;
                        let k_lo = (lo as u32).count_ones() as usize;
                        // SAFETY: `src_pos + 16 <= src.len()`, `k_lo <= 8`, and
                        // `self.latch` / `EXPAND_*` are 16-byte arrays.
                        unsafe {
                            let s_lo = _mm_loadl_epi64(src.as_ptr().add(src_pos).cast());
                            let s_hi = _mm_loadl_epi64(src.as_ptr().add(src_pos + k_lo).cast());
                            let sh_lo = _mm_loadu_si128(EXPAND_LO.get_unchecked(lo).as_ptr().cast());
                            let sh_hi = _mm_loadu_si128(EXPAND_HI.get_unchecked(hi).as_ptr().cast());
                            let new_bytes = _mm_or_si128(
                                _mm_shuffle_epi8(s_lo, sh_lo),
                                _mm_shuffle_epi8(s_hi, sh_hi),
                            );
                            let old_latch = _mm_load_si128(self.latch.as_ptr().cast());
                            let keep = _mm_and_si128(sh_lo, sh_hi);
                            let merged = _mm_blendv_epi8(new_bytes, old_latch, keep);
                            _mm_store_si128(self.latch.as_mut_ptr().cast(), merged);
                        }
                        src_pos += taken;
                        has_latch |= served;
                    }
                    stalled = waiting | (elig & !served);
                    let deliver = has_out & !stalled;
                    has_out &= !deliver;
                    if deliver != 0 {
                        // SAFETY: `self.out` and `self.cur_sym` are 16-byte aligned arrays.
                        unsafe {
                            let v = _mm_set1_epi16(deliver as i16);
                            let dmask = _mm_cmpeq_epi8(
                                _mm_and_si128(_mm_shuffle_epi8(v, shuf_mask), bit_mask),
                                bit_mask,
                            );
                            let cur = _mm_load_si128(self.cur_sym.as_ptr().cast());
                            let out_v = _mm_load_si128(self.out.as_ptr().cast());
                            _mm_store_si128(
                                self.cur_sym.as_mut_ptr().cast(),
                                _mm_blendv_epi8(cur, out_v, dmask),
                            );
                        }
                    }
                    done |= deliver;
                    let mut moved = deliver != 0;
                    if done == Self::FULL {
                        let stride = N * PER;
                        if PER == 1 {
                            let dst = &mut records[block_idx * stride..block_idx * stride + N];
                            dst.copy_from_slice(&self.cur_sym[..N]);
                            block_idx += 1;
                        } else if self.parity == 0 {
                            self.saved_sym0 = self.cur_sym;
                            self.parity = 1;
                        } else {
                            // SAFETY: `saved_sym0` and `cur_sym` are 16-byte aligned;
                            // `dst` has `2 * N` bytes (`24` or `32`).
                            unsafe {
                                let s0 = _mm_load_si128(self.saved_sym0.as_ptr().cast());
                                let s1 = _mm_load_si128(self.cur_sym.as_ptr().cast());
                                let lo = _mm_unpacklo_epi8(s0, s1);
                                let hi = _mm_unpackhi_epi8(s0, s1);
                                let dst_ptr = records.as_mut_ptr().add(block_idx * stride);
                                _mm_storeu_si128(dst_ptr.cast(), lo);
                                if N == 16 {
                                    _mm_storeu_si128(dst_ptr.add(16).cast(), hi);
                                } else {
                                    _mm_storel_epi64(dst_ptr.add(16).cast(), hi);
                                }
                            }
                            self.parity = 0;
                            block_idx += 1;
                        }
                        done = 0;
                        moved = true;
                    }
                    idle = if taken > 0 || moved { 0 } else { idle + 1 };
                    if idle > 3 {
                        return Err(Error("the stream ends early or is corrupt"));
                    }
                }
                self.has_latch = has_latch;
                self.need = need;
                self.has_out = has_out;
                self.stalled = stalled;
                self.done = done;
                self.idle = idle;
                self.src_pos = src_pos;
            } else {
                self.slow_round(t, src, records, &mut block_idx)?;
            }
        }
        Ok(())
    }

    /// 16-lane AVX-512F/BW/VL/VBMI2 + BMI2 rANS schedule engine. Keeps `x`,
    /// `left`, `latch`, `out`, `cur_sym`, and `saved_sym0` in vector registers
    /// across the hot loop, classifies buckets for all lanes in parallel via
    /// SoA threshold compares + binary-tree masked selects, divides all 16
    /// lanes with exact 31-bit reciprocals, and distributes input bytes in one
    /// `vpexpandb` instruction.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,bmi2,popcnt")]
    #[allow(clippy::incompatible_msrv)] // AVX-512 intrinsics stabilized in 1.89; workspace toolchain is 1.98.1 with runtime CPUID dispatch.
    unsafe fn decode_chunk_avx512(
        &mut self,
        t: &Tables,
        src: &[u8],
        blocks: usize,
        records: &mut [u8],
    ) -> Result<(), Error> {
        use std::arch::x86_64::*;
        let stride = N * PER;
        assert!(records.len() >= blocks.saturating_mul(stride));
        let mut block_idx = 0usize;

        let low_v = _mm512_set1_epi32(LOW as i32);
        let ones_v = _mm512_set1_epi32(1);
        let mask_ffff = _mm512_set1_epi32(0xffff);
        let ones8 = _mm_set1_epi8(1);
        let sym_base_lut = _mm_setr_epi8(0, 1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0);

        while block_idx < blocks {
            let min_left = if self.phase3 == Self::FULL {
                self.min_left()
            } else {
                0
            };
            if self.phase3 == Self::FULL && min_left >= 2 && self.src_pos + 16 <= src.len() {
                // SAFETY: `self.x`, `self.left`, `self.latch`, `self.out`, `self.cur_sym`,
                // and `self.saved_sym0` are fixed 64B/16B arrays inside `self`.
                let (mut x_v, mut left_v, mut latch_v, mut out_v, mut cur_sym_v, mut saved_sym0_v) = unsafe {
                    (
                        _mm512_loadu_si512(self.x.as_ptr().cast()),
                        _mm512_loadu_si512(self.left.as_ptr().cast()),
                        _mm_loadu_si128(self.latch.as_ptr().cast()),
                        _mm_loadu_si128(self.out.as_ptr().cast()),
                        _mm_loadu_si128(self.cur_sym.as_ptr().cast()),
                        _mm_loadu_si128(self.saved_sym0.as_ptr().cast()),
                    )
                };
                let mut has_latch = self.has_latch;
                let mut need = self.need;
                let mut has_out = self.has_out;
                let mut stalled = self.stalled;
                let mut done = self.done;
                let mut parity = self.parity;
                let mut idle = self.idle;
                let mut src_pos = self.src_pos;
                // Each round consumes at most 1 byte per lane, so every active lane
                // stays at `left >= 2` for at least `min_left - 1` rounds without
                // re-checking `left_v` in the hot loop.
                let mut safe_rounds = min_left - 1;

                while block_idx < blocks && safe_rounds > 0 && src_pos + 16 <= src.len() {
                    safe_rounds -= 1;
                    let active = (!stalled) & Self::FULL;

                    // 1. Branchless 16-lane rANS byte refill (shifted value computes in
                    // parallel with `need_refill` mask compare).
                    let need_refill =
                        _mm512_mask_cmplt_epu32_mask(active & has_latch, x_v, low_v);
                    let latch32 = _mm512_cvtepu8_epi32(latch_v);
                    let shifted = _mm512_or_si512(_mm512_slli_epi32(x_v, 8), latch32);
                    x_v = _mm512_mask_mov_epi32(x_v, need_refill, shifted);
                    left_v = _mm512_mask_sub_epi32(left_v, need_refill, left_v, ones_v);
                    has_latch ^= need_refill;
                    // Every active lane has `left >= 1`, so `need` is simply `!has_latch`.
                    need = (need & !active) | (active & !has_latch);

                    // 2. Parallel 16-lane rANS decode for all lanes with `cur_x > LOW`.
                    let decode_k = _mm512_mask_cmpgt_epu32_mask(active, x_v, low_v);
                    if decode_k != 0 {
                        let slot16 = _mm512_cvtepi32_epi16(x_v);
                        // SAFETY: SoA arrays are fixed-size 32B/64B fields inside `self`.
                        // Packing `(freq << 16) | start` into `ent_sf` cuts 17 YMM loads + 15 blends
                        // down to 9 ZMM loads + 8 blends, keeping tables resident in the 32 ZMM file
                        // and replacing `vpmovzxwd` (3c) with 1-cycle `vpandd`/`vpsrld`.
                        let (m1, m2, m3, m4, m5, m6, m7, m8, e_sf, e_recip) = unsafe {
                            let m1 = _mm256_cmpgt_epu16_mask(
                                slot16,
                                _mm256_loadu_si256(self.thresh[0].as_ptr().cast()),
                            );
                            let m2 = _mm256_cmpgt_epu16_mask(
                                slot16,
                                _mm256_loadu_si256(self.thresh[1].as_ptr().cast()),
                            );
                            let m3 = _mm256_cmpgt_epu16_mask(
                                slot16,
                                _mm256_loadu_si256(self.thresh[2].as_ptr().cast()),
                            );
                            let m4 = _mm256_cmpgt_epu16_mask(
                                slot16,
                                _mm256_loadu_si256(self.thresh[3].as_ptr().cast()),
                            );
                            let m5 = _mm256_cmpgt_epu16_mask(
                                slot16,
                                _mm256_loadu_si256(self.thresh[4].as_ptr().cast()),
                            );
                            let m6 = _mm256_cmpgt_epu16_mask(
                                slot16,
                                _mm256_loadu_si256(self.thresh[5].as_ptr().cast()),
                            );
                            let m7 = _mm256_cmpgt_epu16_mask(
                                slot16,
                                _mm256_loadu_si256(self.thresh[6].as_ptr().cast()),
                            );
                            let m8 = _mm256_cmpgt_epu16_mask(
                                slot16,
                                _mm256_loadu_si256(self.thresh[7].as_ptr().cast()),
                            );

                            // Binary-tree masked select (latency depth 4) over nested masks m1 >= .. >= m8.
                            let sf01 = _mm512_mask_mov_epi32(
                                _mm512_loadu_si512(self.ent_sf[0].as_ptr().cast()),
                                m1,
                                _mm512_loadu_si512(self.ent_sf[1].as_ptr().cast()),
                            );
                            let sf23 = _mm512_mask_mov_epi32(
                                _mm512_loadu_si512(self.ent_sf[2].as_ptr().cast()),
                                m3,
                                _mm512_loadu_si512(self.ent_sf[3].as_ptr().cast()),
                            );
                            let sf45 = _mm512_mask_mov_epi32(
                                _mm512_loadu_si512(self.ent_sf[4].as_ptr().cast()),
                                m5,
                                _mm512_loadu_si512(self.ent_sf[5].as_ptr().cast()),
                            );
                            let sf67 = _mm512_mask_mov_epi32(
                                _mm512_loadu_si512(self.ent_sf[6].as_ptr().cast()),
                                m7,
                                _mm512_loadu_si512(self.ent_sf[7].as_ptr().cast()),
                            );
                            let sf03 = _mm512_mask_mov_epi32(sf01, m2, sf23);
                            let sf47 = _mm512_mask_mov_epi32(sf45, m6, sf67);
                            let e_sf = _mm512_mask_mov_epi32(
                                _mm512_mask_mov_epi32(sf03, m4, sf47),
                                m8,
                                _mm512_loadu_si512(self.ent_sf[8].as_ptr().cast()),
                            );

                            let r23 = _mm512_mask_mov_epi32(
                                _mm512_loadu_si512(self.ent_recip[0].as_ptr().cast()),
                                m3,
                                _mm512_loadu_si512(self.ent_recip[1].as_ptr().cast()),
                            );
                            let r45 = _mm512_mask_mov_epi32(
                                _mm512_loadu_si512(self.ent_recip[2].as_ptr().cast()),
                                m5,
                                _mm512_loadu_si512(self.ent_recip[3].as_ptr().cast()),
                            );
                            let r67 = _mm512_mask_mov_epi32(
                                _mm512_loadu_si512(self.ent_recip[4].as_ptr().cast()),
                                m7,
                                _mm512_loadu_si512(self.ent_recip[5].as_ptr().cast()),
                            );
                            let r03 = _mm512_maskz_mov_epi32(m2, r23);
                            let r47 = _mm512_mask_mov_epi32(r45, m6, r67);
                            let e_recip = _mm512_mask_mov_epi32(
                                _mm512_mask_mov_epi32(r03, m4, r47),
                                m8,
                                _mm512_loadu_si512(self.ent_recip[6].as_ptr().cast()),
                            );
                            (m1, m2, m3, m4, m5, m6, m7, m8, e_sf, e_recip)
                        };

                        // Count bucket `0..=8` with masked `+1` adds (1 constant reg, no shift
                        // expansion) then map `b -> 0 | 1 << (b-1)` in one 1-cycle `vpshufb`.
                        let mut b_idx = _mm_maskz_mov_epi8(m1, ones8);
                        b_idx = _mm_mask_add_epi8(b_idx, m2, b_idx, ones8);
                        b_idx = _mm_mask_add_epi8(b_idx, m3, b_idx, ones8);
                        b_idx = _mm_mask_add_epi8(b_idx, m4, b_idx, ones8);
                        b_idx = _mm_mask_add_epi8(b_idx, m5, b_idx, ones8);
                        b_idx = _mm_mask_add_epi8(b_idx, m6, b_idx, ones8);
                        b_idx = _mm_mask_add_epi8(b_idx, m7, b_idx, ones8);
                        b_idx = _mm_mask_add_epi8(b_idx, m8, b_idx, ones8);
                        let e_sym_base = _mm_shuffle_epi8(sym_base_lut, b_idx);

                        // Exact 32-bit offset handles even malformed `slot == 0` identically to scalar.
                        let slot32 = _mm512_and_si512(x_v, mask_ffff);
                        let start32 = _mm512_and_si512(e_sf, mask_ffff);
                        let offset32 = _mm512_sub_epi32(slot32, start32);
                        let mul_even = _mm512_mul_epu32(offset32, e_recip);
                        let q_even = _mm512_srli_epi64(mul_even, 31);
                        let off_odd = _mm512_srli_epi64(offset32, 32);
                        let rec_odd = _mm512_srli_epi64(e_recip, 32);
                        let mul_odd = _mm512_mul_epu32(off_odd, rec_odd);
                        let q_odd_hi = _mm512_add_epi64(mul_odd, mul_odd);
                        let q32 = _mm512_mask_mov_epi32(q_even, 0xAAAA, q_odd_hi);

                        let freq32 = _mm512_srli_epi32::<16>(e_sf);
                        let h_sub_q = _mm512_sub_epi32(_mm512_srli_epi32(x_v, 16), q32);
                        let new_x =
                            _mm512_add_epi32(_mm512_mullo_epi32(h_sub_q, freq32), offset32);
                        x_v = _mm512_mask_mov_epi32(x_v, decode_k, new_x);
                        let sym8 = _mm_add_epi8(e_sym_base, _mm512_cvtepi32_epi8(q32));
                        out_v = _mm_mask_mov_epi8(out_v, decode_k, sym8);
                        has_out |= decode_k;
                    }

                    // 3. Input schedule & single-instruction `vpexpandb` byte distribution.
                    let waiting = has_out & done;
                    let elig = need & !waiting;
                    let served = _pdep_u32(0xff, u32::from(elig)) as u16;
                    let taken = served.count_ones() as usize;
                    // SAFETY: loop guard guarantees `src_pos + 16 <= src.len()`.
                    let src_v = unsafe { _mm_loadl_epi64(src.as_ptr().add(src_pos).cast()) };
                    latch_v = _mm_mask_expand_epi8(latch_v, served, src_v);
                    src_pos += taken;
                    has_latch |= served;

                    // 4. Single-instruction masked symbol delivery & record emission.
                    stalled = waiting | (elig & !served);
                    let deliver = has_out & !stalled;
                    has_out &= !deliver;
                    cur_sym_v = _mm_mask_mov_epi8(cur_sym_v, deliver, out_v);
                    done |= deliver;
                    let mut moved = deliver != 0;
                    if done == Self::FULL {
                        if PER == 1 {
                            // SAFETY: `block_idx < blocks` and `records.len() >= blocks * stride`.
                            unsafe {
                                let dst_ptr = records.as_mut_ptr().add(block_idx * stride);
                                if N == 16 {
                                    _mm_storeu_si128(dst_ptr.cast(), cur_sym_v);
                                } else {
                                    _mm_storel_epi64(dst_ptr.cast(), cur_sym_v);
                                    let hi32 = _mm_extract_epi32::<2>(cur_sym_v);
                                    (dst_ptr.add(8) as *mut i32).write_unaligned(hi32);
                                }
                            }
                            block_idx += 1;
                        } else if parity == 0 {
                            saved_sym0_v = cur_sym_v;
                            parity = 1;
                        } else {
                            // SAFETY: `block_idx < blocks` and `records.len() >= blocks * stride`.
                            unsafe {
                                let lo = _mm_unpacklo_epi8(saved_sym0_v, cur_sym_v);
                                let hi = _mm_unpackhi_epi8(saved_sym0_v, cur_sym_v);
                                let dst_ptr = records.as_mut_ptr().add(block_idx * stride);
                                _mm_storeu_si128(dst_ptr.cast(), lo);
                                if N == 16 {
                                    _mm_storeu_si128(dst_ptr.add(16).cast(), hi);
                                } else {
                                    _mm_storel_epi64(dst_ptr.add(16).cast(), hi);
                                }
                            }
                            parity = 0;
                            block_idx += 1;
                        }
                        done = 0;
                        moved = true;
                    }
                    idle = if taken > 0 || moved { 0 } else { idle + 1 };
                    if idle > 3 {
                        return Err(Error("the stream ends early or is corrupt"));
                    }
                }

                // Store vector state back to `self` before exiting fast loop.
                // SAFETY: all destination arrays are fixed 64B/16B arrays inside `self`.
                unsafe {
                    _mm512_storeu_si512(self.x.as_mut_ptr().cast(), x_v);
                    _mm512_storeu_si512(self.left.as_mut_ptr().cast(), left_v);
                    _mm_storeu_si128(self.latch.as_mut_ptr().cast(), latch_v);
                    _mm_storeu_si128(self.out.as_mut_ptr().cast(), out_v);
                    _mm_storeu_si128(self.cur_sym.as_mut_ptr().cast(), cur_sym_v);
                    _mm_storeu_si128(self.saved_sym0.as_mut_ptr().cast(), saved_sym0_v);
                }
                self.has_latch = has_latch;
                self.need = need;
                self.has_out = has_out;
                self.stalled = stalled;
                self.done = done;
                self.parity = parity;
                self.idle = idle;
                self.src_pos = src_pos;
            } else {
                self.slow_round(t, src, records, &mut block_idx)?;
            }
        }
        Ok(())
    }
}

#[inline(always)]
fn lowest_8_bits_scalar(mut mask: u16) -> u16 {
    if mask.count_ones() <= 8 {
        return mask;
    }
    let mut out = 0u16;
    for _ in 0..8 {
        let low = mask & mask.wrapping_neg();
        out |= low;
        mask ^= low;
    }
    out
}

// Reference lane decoder kept for unit tests and the test stream encoder.
#[cfg(test)]
#[derive(Clone, Copy, Default)]
struct Lane {
    /// Symbol bits - 1 at the full alphabet.
    width: u8,
    /// 0 header, 1 length (low byte), 2 length high byte, 3 payload.
    phase: u8,
    long: bool,
    reset: bool,
    model: u8,
    need: bool,
    latch: Option<u8>,
    out: Option<u8>,
    stalled: bool,
    x: u32,
    left: u32,
}

#[cfg(test)]
impl Lane {
    fn step(&mut self, t: &Tables) -> Result<(), Error> {
        if self.phase != 3 {
            let Some(b) = self.latch.take() else {
                return Ok(());
            };
            self.need = true;
            match self.phase {
                0 => {
                    let group = self.width - (b >> 6);
                    self.model = group * 16 + (b & 15);
                    self.reset = b & 0x10 != 0;
                    self.long = b & 0x20 != 0;
                    self.left = 0;
                    self.phase = 1;
                }
                1 if self.long => {
                    self.left = b.into();
                    self.phase = 2;
                }
                1 => {
                    self.left = u32::from(b) + 1;
                    self.phase = 3;
                }
                _ => {
                    self.left = (u32::from(b) << 8 | self.left) + 257;
                    self.phase = 3;
                }
            }
            return Ok(());
        }
        let mut x = self.x;
        if x < LOW
            && let Some(b) = self.latch.take()
        {
            self.left = self.left.wrapping_sub(1);
            x = x << 8 | u32::from(b);
        }
        self.need = self.left != 0 && self.latch.is_none();
        if x > LOW {
            let freq = &t.freq[usize::from(self.model)];
            let start = &t.start[usize::from(self.model)];
            let slot = x & 0xffff;
            let b = bucket_of(t, self.model, slot);
            let (sym, f, rem) = if b == 0 {
                (0, freq[0] - 1, slot.wrapping_sub(1))
            } else {
                let offset = slot - start[b];
                let q = ((u64::from(offset) * t.recip[usize::from(self.model)][b]) >> 32) as u32;
                ((1u32 << (b - 1)) + q, freq[b], offset - q * freq[b])
            };
            self.x = (x >> 16).wrapping_mul(f).wrapping_add(rem);
            self.out = Some(sym as u8);
        } else if self.left != 0 {
            self.x = x;
        } else {
            self.phase = 0;
            self.need = self.latch.is_none();
            if self.reset {
                self.x = 0;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[inline]
fn bucket_of(t: &Tables, model: u8, slot: u32) -> usize {
    let start = &t.start[usize::from(model)];
    let mut b = usize::from(t.bucket[usize::from(model)][(slot >> 8) as usize]);
    while start[b + 1] <= slot {
        b += 1;
    }
    b
}

#[cfg(test)]
fn lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    mut fetch: impl FnMut(usize) -> Option<u8>,
    records: &mut [u8],
) -> Result<(), Error> {
    let mut lanes = [Lane::default(); 16];
    let lanes = &mut lanes[..widths.len()];
    for (lane, &width) in lanes.iter_mut().zip(widths) {
        lane.width = width;
        lane.need = true;
    }
    let stride = widths.len() * per;
    let full = (1u32 << widths.len()) - 1;
    let (mut pos, mut done, mut idle) = (0, 0u32, 0);
    let mut at = 0;
    while pos < blocks * per {
        let (mut taken, mut moved) = (0, false);
        for (j, lane) in lanes.iter_mut().enumerate() {
            let bit = 1 << j;
            let before = taken;
            if !lane.stalled {
                lane.step(t)?;
            }
            let waiting = lane.out.is_some() && done & bit != 0;
            if lane.need
                && !waiting
                && taken < ROUND_BYTES
                && let Some(b) = fetch(j)
            {
                lane.latch = Some(b);
                taken += 1;
            }
            lane.stalled = (lane.need && before >= ROUND_BYTES) || waiting;
            if !lane.stalled
                && let Some(sym) = lane.out.take()
            {
                records[at + j * per] = sym;
                done |= bit;
                moved = true;
            }
        }
        if done == full {
            pos += 1;
            at += if pos.is_multiple_of(per) {
                stride - per + 1
            } else {
                1
            };
            done = 0;
            moved = true;
        }
        idle = if taken > 0 || moved { 0 } else { idle + 1 };
        if idle > 3 {
            return Err(Error("the stream ends early or is corrupt"));
        }
    }
    Ok(())
}

// Blocks.

/// The record's endpoint and index references.
#[inline(always)]
fn references(s: &[u8], paired: bool) -> (usize, usize) {
    let (d, ix) = if paired {
        (interleave(s[0], s[1]), interleave(s[2], s[3]))
    } else {
        (s[0], s[1])
    };
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

/// Branchless BMI2 paired reference decoder (zero `SPREAD4` table lookups).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
unsafe fn references_paired_bmi2(s: &[u8]) -> (usize, usize) {
    use std::arch::x86_64::*;
    // SAFETY: caller ensures `s.len() >= 4`.
    let w = unsafe { (s.as_ptr() as *const u32).read_unaligned().to_le() };
    let ev = _pdep_u32(_pext_u32(w, 0x000f_000f), 0x0055_0055);
    let od = _pdep_u32(_pext_u32(w, 0x0f00_0f00), 0x00AA_00AA);
    let both = ev | od;
    let d = both as u8;
    let ix = (both >> 16) as u8;
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

/// Two 4-bit symbols, the first on the even bits.
#[inline(always)]
fn interleave(a: u8, b: u8) -> u8 {
    SPREAD4[usize::from(a & 15)] | (SPREAD4[usize::from(b & 15)] << 1)
}

/// Block `i`'s reference `r`: 0 none, else `r` blocks back, before the first
/// block into the dictionary.
#[inline(always)]
fn pick<'a, T>(
    i: usize,
    r: usize,
    history: &'a [T; HISTORY],
    dictionary: &'a [T; DICTIONARY],
    zero: &'a T,
) -> &'a T {
    if r == 0 {
        zero
    } else if r <= i {
        &history[(i - r) & (HISTORY - 1)]
    } else {
        &dictionary[r - i - 1]
    }
}

/// Zigzag residual (0, -1, 1, -2, ...) modulo 2^BITS.
#[inline(always)]
fn zz_const<const BITS: u32>(v: u8) -> u8 {
    let mask = ((1u32 << BITS) - 1) as u8;
    ((v >> 1) ^ (v & 1).wrapping_neg()) & mask
}

/// Indices along the endpoint line -> BC1 and BC4 codes.
const BC1_CODE: [u32; 4] = [0, 2, 3, 1];
const BC4_CODE: [u64; 8] = [0, 2, 3, 4, 5, 6, 7, 1];

#[inline(always)]
fn unpack_quads(rank: &[[u8; 4]; 256], s: &[u8]) -> [u8; 16] {
    let q0 = rank[usize::from(s[0])];
    let q1 = rank[usize::from(s[1])];
    let q2 = rank[usize::from(s[2])];
    let q3 = rank[usize::from(s[3])];
    [
        q0[0], q0[1], q1[0], q1[1], q0[2], q0[3], q1[2], q1[3], q2[0], q2[1], q3[0], q3[1], q2[2],
        q2[3], q3[2], q3[3],
    ]
}

#[inline(always)]
fn unpack_pairs16(rank: &[[u8; 2]; 64], s: &[u8]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for k in 0..8 {
        let p = rank[usize::from(s[k] & 63)];
        out[2 * k] = p[0];
        out[2 * k + 1] = p[1];
    }
    out
}

#[inline(always)]
fn bc1_color_scalar(ep: &[u8; 6], ix: &[u8; 16], out: &mut [u8]) {
    let c0 = u16::from(ep[0]) << 11 | u16::from(ep[1]) << 5 | u16::from(ep[2]);
    let c1 = u16::from(ep[3]) << 11 | u16::from(ep[4]) << 5 | u16::from(ep[5]);
    let mut bits = 0u32;
    for p in 0..16 {
        bits |= BC1_CODE[usize::from(ix[p] & 3)] << (2 * p);
    }
    let word = u64::from(c0) | (u64::from(c1) << 16) | (u64::from(bits) << 32);
    out[..8].copy_from_slice(&word.to_le_bytes());
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_quads_xmm(rank_u32: &[u32; 256], s: &[u8]) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    // SAFETY: `s.len() >= 4` and every byte indexes `0..256`.
    unsafe {
        let q0 = *rank_u32.get_unchecked(usize::from(*s.get_unchecked(0))) as i32;
        let q1 = *rank_u32.get_unchecked(usize::from(*s.get_unchecked(1))) as i32;
        let q2 = *rank_u32.get_unchecked(usize::from(*s.get_unchecked(2))) as i32;
        let q3 = *rank_u32.get_unchecked(usize::from(*s.get_unchecked(3))) as i32;
        let shuf = _mm_setr_epi8(0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15);
        _mm_shuffle_epi8(_mm_setr_epi32(q0, q1, q2, q3), shuf)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_pairs16_xmm(rank_u16: &[u16; 64], s: &[u8]) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    // SAFETY: `s.len() >= 8` and `s[k] & 63 < 64`.
    unsafe {
        let p0 = u64::from(*rank_u16.get_unchecked(usize::from(*s.get_unchecked(0) & 63)));
        let p1 = u64::from(*rank_u16.get_unchecked(usize::from(*s.get_unchecked(1) & 63)));
        let p2 = u64::from(*rank_u16.get_unchecked(usize::from(*s.get_unchecked(2) & 63)));
        let p3 = u64::from(*rank_u16.get_unchecked(usize::from(*s.get_unchecked(3) & 63)));
        let lo = p0 | (p1 << 16) | (p2 << 32) | (p3 << 48);
        let p4 = u64::from(*rank_u16.get_unchecked(usize::from(*s.get_unchecked(4) & 63)));
        let p5 = u64::from(*rank_u16.get_unchecked(usize::from(*s.get_unchecked(5) & 63)));
        let p6 = u64::from(*rank_u16.get_unchecked(usize::from(*s.get_unchecked(6) & 63)));
        let p7 = u64::from(*rank_u16.get_unchecked(usize::from(*s.get_unchecked(7) & 63)));
        let hi = p4 | (p5 << 16) | (p6 << 32) | (p7 << 48);
        _mm_set_epi64x(hi as i64, lo as i64)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[inline]
unsafe fn bc1_color_reg_bmi2(
    ep: &[u8; 6],
    ix_v: std::arch::x86_64::__m128i,
    bc1_lut: std::arch::x86_64::__m128i,
    out_ptr: *mut u8,
) {
    use std::arch::x86_64::*;
    let c0 = u16::from(ep[0]) << 11 | u16::from(ep[1]) << 5 | u16::from(ep[2]);
    let c1 = u16::from(ep[3]) << 11 | u16::from(ep[4]) << 5 | u16::from(ep[5]);
    let c = _mm_shuffle_epi8(bc1_lut, ix_v);
    let lo64 = _mm_cvtsi128_si64(c) as u64;
    let hi64 = _mm_extract_epi64::<1>(c) as u64;
    let bits_lo = _pext_u64(lo64, 0x0303_0303_0303_0303);
    let bits_hi = _pext_u64(hi64, 0x0303_0303_0303_0303);
    let word = u64::from(c0) | (u64::from(c1) << 16) | (bits_lo << 32) | (bits_hi << 48);
    // SAFETY: caller guarantees `out_ptr` has at least 8 writable bytes.
    unsafe { (out_ptr as *mut u64).write_unaligned(word.to_le()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[inline]
unsafe fn bc4_alpha_reg_bmi2(
    e0: u8,
    e1: u8,
    ix_v: std::arch::x86_64::__m128i,
    bc4_lut: std::arch::x86_64::__m128i,
    out_ptr: *mut u8,
) {
    use std::arch::x86_64::*;
    let c = _mm_shuffle_epi8(bc4_lut, ix_v);
    let lo64 = _mm_cvtsi128_si64(c) as u64;
    let hi64 = _mm_extract_epi64::<1>(c) as u64;
    let lo24 = _pext_u64(lo64, 0x0707_0707_0707_0707);
    let hi24 = _pext_u64(hi64, 0x0707_0707_0707_0707);
    let word = u64::from(e0 ^ 0x80) | (u64::from(e1 ^ 0x80) << 8) | (lo24 << 16) | (hi24 << 40);
    // SAFETY: caller guarantees `out_ptr` has at least 8 writable bytes.
    unsafe { (out_ptr as *mut u64).write_unaligned(word.to_le()) };
}

#[inline(always)]
fn bc4_alpha_scalar(e0: u8, e1: u8, ix: &[u8; 16], out: &mut [u8]) {
    let mut bits = 0u64;
    for p in 0..16 {
        bits |= BC4_CODE[usize::from(ix[p] & 7)] << (16 + 3 * p);
    }
    let v = u64::from(e0 ^ 0x80) | u64::from(e1 ^ 0x80) << 8 | bits;
    out[..8].copy_from_slice(&v.to_le_bytes());
}

#[inline(always)]
fn add_mod4_16(res: [u8; 16], r: &[u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for k in 0..16 {
        out[k] = res[k].wrapping_add(r[k]) & 3;
    }
    out
}

#[inline(always)]
fn add_mod8_16(res: [u8; 16], r: &[u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for k in 0..16 {
        out[k] = res[k].wrapping_add(r[k]) & 7;
    }
    out
}

fn decode_bc1_scalar(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc1;
        let mut engine = LaneEngine::<12, 1>::new(t, BC1_WIDTHS);
        let zero = Bc1State::default();
        let mut records = [0u8; CHUNK_BLOCKS * 12];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 8) {
            let count = out_chunk.len() / 8;
            engine.decode_chunk_scalar(t, src, count, &mut records)?;
            for c in 0..count {
                let i = base + c;
                let s = &records[c * 12..c * 12 + 12];
                let (ep_ref, ix_ref) = references(s, false);
                let er = &pick(i, ep_ref, history, &t.bc1, &zero).ep;
                let ir = &pick(i, ix_ref, history, &t.bc1, &zero).ix;
                let ep = [
                    zz_const::<5>(s[2]).wrapping_add(er[0]) & 31,
                    zz_const::<6>(s[3]).wrapping_add(er[1]) & 63,
                    zz_const::<5>(s[4]).wrapping_add(er[2]) & 31,
                    zz_const::<5>(s[5]).wrapping_add(er[3]) & 31,
                    zz_const::<6>(s[6]).wrapping_add(er[4]) & 63,
                    zz_const::<5>(s[7]).wrapping_add(er[5]) & 31,
                ];
                let ix = add_mod4_16(unpack_quads(&t.rank1_quad, &s[8..12]), ir);
                let slot = &mut history[i & (HISTORY - 1)];
                slot.ep = ep;
                slot.ix = ix;
                bc1_color_scalar(&ep, &ix, &mut out_chunk[c * 8..c * 8 + 8]);
            }
            base += count;
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[inline]
unsafe fn unpack_bc1_chunk_avx2(
    records: &[u8],
    count: usize,
    base: usize,
    history: &mut [Bc1State; HISTORY],
    zero: &Bc1State,
    t: &Tables,
    out_chunk: &mut [u8],
) {
    use std::arch::x86_64::*;
    let mask3 = _mm_set1_epi8(3);
    let bc1_lut = _mm_setr_epi8(0, 2, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    let out_base = out_chunk.as_mut_ptr();
    for c in 0..count {
        let i = base + c;
        let s = &records[c * 12..c * 12 + 12];
        let (ep_ref, ix_ref) = references(s, false);
        let er = &pick(i, ep_ref, history, &t.bc1, zero).ep;
        let ir = &pick(i, ix_ref, history, &t.bc1, zero).ix;
        let ep = [
            zz_const::<5>(s[2]).wrapping_add(er[0]) & 31,
            zz_const::<6>(s[3]).wrapping_add(er[1]) & 63,
            zz_const::<5>(s[4]).wrapping_add(er[2]) & 31,
            zz_const::<5>(s[5]).wrapping_add(er[3]) & 31,
            zz_const::<6>(s[6]).wrapping_add(er[4]) & 63,
            zz_const::<5>(s[7]).wrapping_add(er[5]) & 31,
        ];
        // SAFETY: `s.len() == 12`, `ir` & `slot.ix` are 16-byte aligned arrays,
        // `out_chunk.len() >= count * 8`, and caller verified AVX2 + BMI2.
        unsafe {
            let res = unpack_quads_xmm(&t.rank1_quad_u32, &s[8..12]);
            let ix_v = _mm_and_si128(_mm_add_epi8(res, _mm_load_si128(ir.as_ptr().cast())), mask3);
            let slot = &mut history[i & (HISTORY - 1)];
            slot.ep = ep;
            _mm_store_si128(slot.ix.as_mut_ptr().cast(), ix_v);
            bc1_color_reg_bmi2(&ep, ix_v, bc1_lut, out_base.add(c * 8));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2,popcnt")]
unsafe fn decode_bc1_avx2(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc1;
        let mut engine = LaneEngine::<12, 1>::new(t, BC1_WIDTHS);
        let zero = Bc1State::default();
        let mut records = [0u8; CHUNK_BLOCKS * 12];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 8) {
            let count = out_chunk.len() / 8;
            // SAFETY: caller verified AVX2 + BMI2 + POPCNT.
            unsafe {
                engine.decode_chunk_avx2(t, src, count, &mut records)?;
                unpack_bc1_chunk_avx2(&records, count, base, history, &zero, t, out_chunk);
            }
            base += count;
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,bmi2,popcnt")]
unsafe fn decode_bc1_avx512(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc1;
        let mut engine = LaneEngine::<12, 1>::new(t, BC1_WIDTHS);
        let zero = Bc1State::default();
        let mut records = [0u8; CHUNK_BLOCKS * 12];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 8) {
            let count = out_chunk.len() / 8;
            // SAFETY: caller verified AVX-512F/BW/VL/VBMI2 + AVX2 + BMI2.
            unsafe {
                engine.decode_chunk_avx512(t, src, count, &mut records)?;
                unpack_bc1_chunk_avx2(&records, count, base, history, &zero, t, out_chunk);
            }
            base += count;
        }
        Ok(())
    })
}

fn decode_bc3_scalar(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc3;
        let mut engine = LaneEngine::<12, 2>::new(t, BC3_WIDTHS);
        let zero = Bc3State::default();
        let mut records = [0u8; CHUNK_BLOCKS * 24];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 16) {
            let count = out_chunk.len() / 16;
            engine.decode_chunk_scalar(t, src, count, &mut records)?;
            for c in 0..count {
                let i = base + c;
                let s = &records[c * 24..c * 24 + 24];
                let (ep_ref, ix_ref) = references(s, true);
                let er = &pick(i, ep_ref, history, &t.bc3, &zero).ep;
                let ir = pick(i, ix_ref, history, &t.bc3, &zero);
                let ep = [
                    zz_const::<5>(s[14]).wrapping_add(er[0]) & 31,
                    zz_const::<6>(s[16]).wrapping_add(er[1]) & 63,
                    zz_const::<5>(s[18]).wrapping_add(er[2]) & 31,
                    zz_const::<5>(s[15]).wrapping_add(er[3]) & 31,
                    zz_const::<6>(s[17]).wrapping_add(er[4]) & 63,
                    zz_const::<5>(s[19]).wrapping_add(er[5]) & 31,
                    zz_const::<8>(s[4]).wrapping_add(er[6]),
                    zz_const::<8>(s[5]).wrapping_add(er[7]),
                ];
                let ix_a = add_mod8_16(unpack_pairs16(&t.rank3a_pair, &s[6..14]), &ir.ix_a);
                let ix_c = add_mod4_16(unpack_quads(&t.rank3c_quad, &s[20..24]), &ir.ix_c);
                let slot = &mut history[i & (HISTORY - 1)];
                slot.ep = ep;
                slot.ix_a = ix_a;
                slot.ix_c = ix_c;
                let out = &mut out_chunk[c * 16..c * 16 + 16];
                bc4_alpha_scalar(ep[6], ep[7], &ix_a, &mut out[..8]);
                bc1_color_scalar(&[ep[0], ep[1], ep[2], ep[3], ep[4], ep[5]], &ix_c, &mut out[8..]);
            }
            base += count;
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[inline]
unsafe fn unpack_bc3_chunk_avx2(
    records: &[u8],
    count: usize,
    base: usize,
    history: &mut [Bc3State; HISTORY],
    zero: &Bc3State,
    t: &Tables,
    out_chunk: &mut [u8],
) {
    use std::arch::x86_64::*;
    let mask7 = _mm_set1_epi8(7);
    let mask3 = _mm_set1_epi8(3);
    let bc4_lut = _mm_setr_epi8(0, 2, 3, 4, 5, 6, 7, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let bc1_lut = _mm_setr_epi8(0, 2, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    let out_base = out_chunk.as_mut_ptr();
    for c in 0..count {
        let i = base + c;
        let s = &records[c * 24..c * 24 + 24];
        // SAFETY: `s.len() == 24` and caller verified BMI2.
        let (ep_ref, ix_ref) = unsafe { references_paired_bmi2(s) };
        let er = &pick(i, ep_ref, history, &t.bc3, zero).ep;
        let ir = pick(i, ix_ref, history, &t.bc3, zero);
        let ep = [
            zz_const::<5>(s[14]).wrapping_add(er[0]) & 31,
            zz_const::<6>(s[16]).wrapping_add(er[1]) & 63,
            zz_const::<5>(s[18]).wrapping_add(er[2]) & 31,
            zz_const::<5>(s[15]).wrapping_add(er[3]) & 31,
            zz_const::<6>(s[17]).wrapping_add(er[4]) & 63,
            zz_const::<5>(s[19]).wrapping_add(er[5]) & 31,
            zz_const::<8>(s[4]).wrapping_add(er[6]),
            zz_const::<8>(s[5]).wrapping_add(er[7]),
        ];
        // SAFETY: `s.len() == 24`, `ir.ix_a`/`ir.ix_c` and `slot.ix_a`/`slot.ix_c` are 16-byte
        // aligned, `out_chunk.len() >= count * 16`, and caller verified AVX2 + BMI2.
        unsafe {
            let res_a = unpack_pairs16_xmm(&t.rank3a_pair_u16, &s[6..14]);
            let ix_a =
                _mm_and_si128(_mm_add_epi8(res_a, _mm_load_si128(ir.ix_a.as_ptr().cast())), mask7);
            let res_c = unpack_quads_xmm(&t.rank3c_quad_u32, &s[20..24]);
            let ix_c =
                _mm_and_si128(_mm_add_epi8(res_c, _mm_load_si128(ir.ix_c.as_ptr().cast())), mask3);
            let slot = &mut history[i & (HISTORY - 1)];
            slot.ep = ep;
            _mm_store_si128(slot.ix_a.as_mut_ptr().cast(), ix_a);
            _mm_store_si128(slot.ix_c.as_mut_ptr().cast(), ix_c);
            let out = out_base.add(c * 16);
            bc4_alpha_reg_bmi2(ep[6], ep[7], ix_a, bc4_lut, out);
            bc1_color_reg_bmi2(&[ep[0], ep[1], ep[2], ep[3], ep[4], ep[5]], ix_c, bc1_lut, out.add(8));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2,popcnt")]
unsafe fn decode_bc3_avx2(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc3;
        let mut engine = LaneEngine::<12, 2>::new(t, BC3_WIDTHS);
        let zero = Bc3State::default();
        let mut records = [0u8; CHUNK_BLOCKS * 24];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 16) {
            let count = out_chunk.len() / 16;
            // SAFETY: caller verified AVX2 + BMI2 + POPCNT.
            unsafe {
                engine.decode_chunk_avx2(t, src, count, &mut records)?;
                unpack_bc3_chunk_avx2(&records, count, base, history, &zero, t, out_chunk);
            }
            base += count;
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,bmi2,popcnt")]
unsafe fn decode_bc3_avx512(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc3;
        let mut engine = LaneEngine::<12, 2>::new(t, BC3_WIDTHS);
        let zero = Bc3State::default();
        let mut records = [0u8; CHUNK_BLOCKS * 24];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 16) {
            let count = out_chunk.len() / 16;
            // SAFETY: caller verified AVX-512F/BW/VL/VBMI2 + AVX2 + BMI2.
            unsafe {
                engine.decode_chunk_avx512(t, src, count, &mut records)?;
                unpack_bc3_chunk_avx2(&records, count, base, history, &zero, t, out_chunk);
            }
            base += count;
        }
        Ok(())
    })
}

fn decode_bc4_scalar(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc4;
        let mut engine = LaneEngine::<12, 1>::new(t, BC4_WIDTHS);
        let zero = Bc4State::default();
        let mut records = [0u8; CHUNK_BLOCKS * 12];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 8) {
            let count = out_chunk.len() / 8;
            engine.decode_chunk_scalar(t, src, count, &mut records)?;
            for c in 0..count {
                let i = base + c;
                let s = &records[c * 12..c * 12 + 12];
                let (ep_ref, ix_ref) = references(s, false);
                let er = &pick(i, ep_ref, history, &t.bc4, &zero).ep;
                let ir = &pick(i, ix_ref, history, &t.bc4, &zero).ix;
                let ep = [
                    zz_const::<8>(s[2]).wrapping_add(er[0]),
                    zz_const::<8>(s[3]).wrapping_add(er[1]),
                ];
                let ix = add_mod8_16(unpack_pairs16(&t.rank4_pair, &s[4..12]), ir);
                let slot = &mut history[i & (HISTORY - 1)];
                slot.ep = ep;
                slot.ix = ix;
                bc4_alpha_scalar(ep[0], ep[1], &ix, &mut out_chunk[c * 8..c * 8 + 8]);
            }
            base += count;
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[inline]
unsafe fn unpack_bc4_chunk_avx2(
    records: &[u8],
    count: usize,
    base: usize,
    history: &mut [Bc4State; HISTORY],
    zero: &Bc4State,
    t: &Tables,
    out_chunk: &mut [u8],
) {
    use std::arch::x86_64::*;
    let mask7 = _mm_set1_epi8(7);
    let bc4_lut = _mm_setr_epi8(0, 2, 3, 4, 5, 6, 7, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let out_base = out_chunk.as_mut_ptr();
    for c in 0..count {
        let i = base + c;
        let s = &records[c * 12..c * 12 + 12];
        let (ep_ref, ix_ref) = references(s, false);
        let er = &pick(i, ep_ref, history, &t.bc4, zero).ep;
        let ir = &pick(i, ix_ref, history, &t.bc4, zero).ix;
        let ep = [
            zz_const::<8>(s[2]).wrapping_add(er[0]),
            zz_const::<8>(s[3]).wrapping_add(er[1]),
        ];
        // SAFETY: `s.len() == 12`, `ir` & `slot.ix` are 16-byte aligned arrays,
        // `out_chunk.len() >= count * 8`, and caller verified AVX2 + BMI2.
        unsafe {
            let res = unpack_pairs16_xmm(&t.rank4_pair_u16, &s[4..12]);
            let ix_v = _mm_and_si128(_mm_add_epi8(res, _mm_load_si128(ir.as_ptr().cast())), mask7);
            let slot = &mut history[i & (HISTORY - 1)];
            slot.ep = ep;
            _mm_store_si128(slot.ix.as_mut_ptr().cast(), ix_v);
            bc4_alpha_reg_bmi2(ep[0], ep[1], ix_v, bc4_lut, out_base.add(c * 8));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2,popcnt")]
unsafe fn decode_bc4_avx2(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc4;
        let mut engine = LaneEngine::<12, 1>::new(t, BC4_WIDTHS);
        let zero = Bc4State::default();
        let mut records = [0u8; CHUNK_BLOCKS * 12];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 8) {
            let count = out_chunk.len() / 8;
            // SAFETY: caller verified AVX2 + BMI2 + POPCNT.
            unsafe {
                engine.decode_chunk_avx2(t, src, count, &mut records)?;
                unpack_bc4_chunk_avx2(&records, count, base, history, &zero, t, out_chunk);
            }
            base += count;
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,bmi2,popcnt")]
unsafe fn decode_bc4_avx512(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc4;
        let mut engine = LaneEngine::<12, 1>::new(t, BC4_WIDTHS);
        let zero = Bc4State::default();
        let mut records = [0u8; CHUNK_BLOCKS * 12];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 8) {
            let count = out_chunk.len() / 8;
            // SAFETY: caller verified AVX-512F/BW/VL/VBMI2 + AVX2 + BMI2.
            unsafe {
                engine.decode_chunk_avx512(t, src, count, &mut records)?;
                unpack_bc4_chunk_avx2(&records, count, base, history, &zero, t, out_chunk);
            }
            base += count;
        }
        Ok(())
    })
}

fn decode_bc5_scalar(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc5;
        let mut engine = LaneEngine::<12, 2>::new(t, BC5_WIDTHS);
        let zero = Bc5State::default();
        let mut records = [0u8; CHUNK_BLOCKS * 24];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 16) {
            let count = out_chunk.len() / 16;
            engine.decode_chunk_scalar(t, src, count, &mut records)?;
            for c in 0..count {
                let i = base + c;
                let s = &records[c * 24..c * 24 + 24];
                let (ep_ref, ix_ref) = references(s, true);
                let er = &pick(i, ep_ref, history, &t.bc5, &zero).ep;
                let ir = pick(i, ix_ref, history, &t.bc5, &zero);
                let ep = [
                    zz_const::<8>(s[4]).wrapping_add(er[0]),
                    zz_const::<8>(s[5]).wrapping_add(er[1]),
                    zz_const::<8>(s[6]).wrapping_add(er[2]),
                    zz_const::<8>(s[7]).wrapping_add(er[3]),
                ];
                let ix_0 = add_mod8_16(unpack_pairs16(&t.rank5_pair, &s[8..16]), &ir.ix_0);
                let ix_1 = add_mod8_16(unpack_pairs16(&t.rank5_pair, &s[16..24]), &ir.ix_1);
                let slot = &mut history[i & (HISTORY - 1)];
                slot.ep = ep;
                slot.ix_0 = ix_0;
                slot.ix_1 = ix_1;
                let out = &mut out_chunk[c * 16..c * 16 + 16];
                bc4_alpha_scalar(ep[0], ep[1], &ix_0, &mut out[..8]);
                bc4_alpha_scalar(ep[2], ep[3], &ix_1, &mut out[8..]);
            }
            base += count;
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[inline]
unsafe fn unpack_bc5_chunk_avx2(
    records: &[u8],
    count: usize,
    base: usize,
    history: &mut [Bc5State; HISTORY],
    zero: &Bc5State,
    t: &Tables,
    out_chunk: &mut [u8],
) {
    use std::arch::x86_64::*;
    let mask7_y = _mm256_set1_epi8(7);
    let bc4_lut_y = _mm256_setr_epi8(
        0, 2, 3, 4, 5, 6, 7, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 2, 3, 4, 5, 6, 7, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let out_base = out_chunk.as_mut_ptr();
    for c in 0..count {
        let i = base + c;
        let s = &records[c * 24..c * 24 + 24];
        // SAFETY: `s.len() == 24` and caller verified BMI2.
        let (ep_ref, ix_ref) = unsafe { references_paired_bmi2(s) };
        let er = &pick(i, ep_ref, history, &t.bc5, zero).ep;
        let ir = pick(i, ix_ref, history, &t.bc5, zero);
        let ep = [
            zz_const::<8>(s[4]).wrapping_add(er[0]),
            zz_const::<8>(s[5]).wrapping_add(er[1]),
            zz_const::<8>(s[6]).wrapping_add(er[2]),
            zz_const::<8>(s[7]).wrapping_add(er[3]),
        ];
        // SAFETY: `Bc5State` is `#[repr(C)]` with contiguous 32-byte `ix_0` + `ix_1`,
        // `out_chunk.len() >= count * 16`, and caller verified AVX2 + BMI2.
        unsafe {
            let res0 = unpack_pairs16_xmm(&t.rank5_pair_u16, &s[8..16]);
            let res1 = unpack_pairs16_xmm(&t.rank5_pair_u16, &s[16..24]);
            let res_y = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(res0), res1);
            let ir_y = _mm256_loadu_si256(ir.ix_0.as_ptr().cast());
            let ix_y = _mm256_and_si256(_mm256_add_epi8(res_y, ir_y), mask7_y);
            let slot = &mut history[i & (HISTORY - 1)];
            slot.ep = ep;
            _mm256_storeu_si256(slot.ix_0.as_mut_ptr().cast(), ix_y);

            let c_y = _mm256_shuffle_epi8(bc4_lut_y, ix_y);
            let c0 = _mm256_castsi256_si128(c_y);
            let c1 = _mm256_extracti128_si256::<1>(c_y);
            let lo0 = _pext_u64(_mm_cvtsi128_si64(c0) as u64, 0x0707_0707_0707_0707);
            let hi0 = _pext_u64(_mm_extract_epi64::<1>(c0) as u64, 0x0707_0707_0707_0707);
            let lo1 = _pext_u64(_mm_cvtsi128_si64(c1) as u64, 0x0707_0707_0707_0707);
            let hi1 = _pext_u64(_mm_extract_epi64::<1>(c1) as u64, 0x0707_0707_0707_0707);
            let w0 = u64::from(ep[0] ^ 0x80)
                | (u64::from(ep[1] ^ 0x80) << 8)
                | (lo0 << 16)
                | (hi0 << 40);
            let w1 = u64::from(ep[2] ^ 0x80)
                | (u64::from(ep[3] ^ 0x80) << 8)
                | (lo1 << 16)
                | (hi1 << 40);
            let out = out_base.add(c * 16);
            (out as *mut u64).write_unaligned(w0.to_le());
            (out.add(8) as *mut u64).write_unaligned(w1.to_le());
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2,popcnt")]
unsafe fn decode_bc5_avx2(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc5;
        let mut engine = LaneEngine::<12, 2>::new(t, BC5_WIDTHS);
        let zero = Bc5State::default();
        let mut records = [0u8; CHUNK_BLOCKS * 24];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 16) {
            let count = out_chunk.len() / 16;
            // SAFETY: caller verified AVX2 + BMI2 + POPCNT.
            unsafe {
                engine.decode_chunk_avx2(t, src, count, &mut records)?;
                unpack_bc5_chunk_avx2(&records, count, base, history, &zero, t, out_chunk);
            }
            base += count;
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,bmi2,popcnt")]
unsafe fn decode_bc5_avx512(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc5;
        let mut engine = LaneEngine::<12, 2>::new(t, BC5_WIDTHS);
        let zero = Bc5State::default();
        let mut records = [0u8; CHUNK_BLOCKS * 24];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 16) {
            let count = out_chunk.len() / 16;
            // SAFETY: caller verified AVX-512F/BW/VL/VBMI2 + AVX2 + BMI2.
            unsafe {
                engine.decode_chunk_avx512(t, src, count, &mut records)?;
                unpack_bc5_chunk_avx2(&records, count, base, history, &zero, t, out_chunk);
            }
            base += count;
        }
        Ok(())
    })
}

#[inline(always)]
fn add_indices_16_scalar(
    cur: &[i16; 16],
    bits: u8,
    refv: &[i16; 16],
    ref_bits: u8,
    out: &mut [i16; 16],
) {
    let sh_cur = 16 - u32::from(bits);
    if ref_bits == 0 || ref_bits > 16 {
        for p in 0..16 {
            let sum = ((cur[p] as u16) << sh_cur) as i16;
            out[p] = sum >> sh_cur;
        }
    } else {
        let sh_ref = 16 - u32::from(ref_bits);
        for p in 0..16 {
            let sum = ((cur[p] as u16) << sh_cur).wrapping_add((refv[p] as u16) << sh_ref) as i16;
            out[p] = sum >> sh_cur;
        }
    }
}

/// Packs 16 16-bit indices (each using up to 4 low bits) into a variable-width
/// bitstream via AVX2 nibble packing + a single BMI2 `_pext_u64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[inline]
unsafe fn pack_indices_bmi2(ix_vec: std::arch::x86_64::__m256i, pext_mask: u64) -> u64 {
    use std::arch::x86_64::*;
    let v = _mm256_and_si256(ix_vec, _mm256_set1_epi16(0x000f));
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let bytes = _mm_packus_epi16(lo, hi);
    let pairs = _mm_maddubs_epi16(bytes, _mm_set1_epi16(0x1001));
    let packed = _mm_packus_epi16(pairs, pairs);
    let nibbles64 = _mm_cvtsi128_si64(packed) as u64;
    _pext_u64(nibbles64, pext_mask)
}

/// Zero-LUT BMI2 + AVX2 nibble decoder: extracts bit-deinterleaved 4-bit zigzag
/// residuals from 8 packed bytes (`[odd, even]` for bytes `0..6`, `[even, odd]` for `6..8`)
/// into 16 sign-extended `i16` lanes with zero memory table lookups.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[inline]
unsafe fn load_nibbles_u64_bmi2(raw: u64) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let evens = _pext_u64(raw, 0x5555_5555_5555_5555);
    let odds = _pext_u64(raw, 0xAAAA_AAAA_AAAA_AAAA);
    let packed = _mm_cvtsi64_si128(((evens << 32) | odds) as i64);
    let mask0f = _mm_set1_epi8(0x0f);
    let lo_n = _mm_and_si128(packed, mask0f);
    let hi_n = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask0f);
    let unp = _mm_unpacklo_epi8(lo_n, hi_n);
    let ord = _mm_setr_epi8(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 14, 6, 15, 7);
    let zz4 = _mm_setr_epi8(0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8);
    let decoded = _mm_shuffle_epi8(zz4, _mm_shuffle_epi8(unp, ord));
    _mm256_cvtepi8_epi16(decoded)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[inline]
unsafe fn load_bc7_nibbles0_avx2(s: &[u8]) -> std::arch::x86_64::__m256i {
    // SAFETY: caller ensures `s.len() >= 30`; offsets `[22, 24, 26, 28]` are contiguous `s[22..30]`.
    unsafe {
        let raw = (s.as_ptr().add(22) as *const u64).read_unaligned().to_le();
        load_nibbles_u64_bmi2(raw)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[inline]
unsafe fn load_bc7_nibbles1_avx2(s: &[u8]) -> std::arch::x86_64::__m256i {
    // SAFETY: caller ensures `s.len() >= 22`; offsets `[12, 14, 16, 20]` read `s[12..18]` and `s[20..22]`.
    unsafe {
        let p = s.as_ptr();
        let lo32 = u64::from((p.add(12) as *const u32).read_unaligned().to_le());
        let mid16 = u64::from((p.add(16) as *const u16).read_unaligned().to_le());
        let hi16 = u64::from((p.add(20) as *const u16).read_unaligned().to_le());
        load_nibbles_u64_bmi2(lo32 | (mid16 << 32) | (hi16 << 48))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[inline]
unsafe fn load_bc6_nibbles_avx2(s: &[u8]) -> std::arch::x86_64::__m256i {
    // SAFETY: caller ensures `s.len() >= 30`; offsets `22..30` are 8 contiguous bytes.
    unsafe {
        let raw = (s.as_ptr().add(22) as *const u64).read_unaligned().to_le();
        load_nibbles_u64_bmi2(raw)
    }
}

#[inline(always)]
fn unpack_bc7_nibbles(s: &[u8], offsets: [usize; 4]) -> [i16; 16] {
    let mut cur = [0i16; 16];
    for k in 0..3 {
        let o = offsets[k];
        let p0 = NIBBLES_EVEN[usize::from(s[o])];
        let p1 = NIBBLES_EVEN[usize::from(s[o + 1])];
        cur[4 * k] = i16::from(p0[1]);
        cur[4 * k + 1] = i16::from(p0[0]);
        cur[4 * k + 2] = i16::from(p1[1]);
        cur[4 * k + 3] = i16::from(p1[0]);
    }
    let o = offsets[3];
    let p0 = NIBBLES_EVEN[usize::from(s[o])];
    let p1 = NIBBLES_EVEN[usize::from(s[o + 1])];
    cur[12] = i16::from(p0[0]);
    cur[13] = i16::from(p0[1]);
    cur[14] = i16::from(p1[0]);
    cur[15] = i16::from(p1[1]);
    cur
}

/// Little-endian bit writer for one 128-bit block.
#[derive(Default)]
struct Bits {
    v: u128,
    at: u32,
}

impl Bits {
    #[cfg(test)]
    #[inline(always)]
    fn put(&mut self, value: u64, n: u32) {
        if n > 0 && self.at < 128 {
            self.v |= (u128::from(value) & ((1u128 << n) - 1)) << self.at;
        }
        self.at += n;
    }

    #[inline(always)]
    fn put_raw(&mut self, value: u64, n: u32) {
        self.v |= u128::from(value) << self.at;
        self.at += n;
    }
}

// BC7.

/// Public BC7 anchor indices: second subset of two; second and third of three.
const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];
const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// Endpoint bits of R G B A per mode (public), before p-bits and rotation.
const BC7_BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0],
    [6, 6, 6, 0],
    [5, 5, 5, 0],
    [7, 7, 7, 0],
    [5, 5, 5, 6],
    [7, 7, 7, 8],
    [7, 7, 7, 7],
    [5, 5, 5, 5],
];
/// Index bits of the primary and secondary sets per mode.
const BC7_INDEX: [[u8; 2]; 8] = [
    [3, 0],
    [3, 0],
    [2, 0],
    [2, 0],
    [3, 2],
    [2, 2],
    [4, 0],
    [2, 0],
];

const fn pbits(mode: u16) -> bool {
    matches!(mode, 0 | 1 | 3 | 6 | 7)
}

/// Channel precisions: the p-bit is red's lowest bit; rotation swaps alpha
/// with the rotated channel.
fn bc7_precision(ctrl: u16) -> [u8; 4] {
    let (mode, rot) = (ctrl & 7, usize::from(ctrl >> 3 & 3));
    let mut p = BC7_BITS[usize::from(mode)];
    if rot != 0 {
        p.swap(3, rot - 1);
    } else if pbits(mode) {
        p[0] += 1;
    }
    p
}

#[inline(always)]
fn bc7_ep_row_scalar(st: [u8; 8], ref_row: &[u16; 8], info: &Bc7Ctrl) -> [u16; 8] {
    let mut row = [0u16; 8];
    for c in 0..8 {
        let v = st[c];
        let zz = u16::from(v >> 1) ^ 0u16.wrapping_sub(u16::from(v & 1));
        let residual = zz.wrapping_mul(info.mul8[c]);
        let base = ref_row[c] & info.mask8[c];
        row[c] = base.wrapping_add(residual);
    }
    row
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bc7_ep_row_xmm_avx2(
    bytes: std::arch::x86_64::__m128i,
    ref_row: &[u16; 8],
    info: &Bc7Ctrl,
) -> [u16; 8] {
    use std::arch::x86_64::*;
    let mut row = [0u16; 8];
    // SAFETY: `ref_row`, `info.mask8`, `info.mul8`, and `row` are 16-byte arrays.
    unsafe {
        let zero = _mm_setzero_si128();
        let ones = _mm_set1_epi16(1);
        let v16 = _mm_unpacklo_epi8(bytes, zero);
        let half = _mm_srli_epi16(v16, 1);
        let sign = _mm_sub_epi16(zero, _mm_and_si128(v16, ones));
        let zz = _mm_xor_si128(half, sign);
        let mul = _mm_loadu_si128(info.mul8.as_ptr().cast());
        let mask = _mm_loadu_si128(info.mask8.as_ptr().cast());
        let r = _mm_loadu_si128(ref_row.as_ptr().cast());
        let residual = _mm_mullo_epi16(zz, mul);
        let base = _mm_and_si128(r, mask);
        _mm_storeu_si128(row.as_mut_ptr().cast(), _mm_add_epi16(base, residual));
    }
    row
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bc7_ep_rows2_avx2(
    st_ptr: *const u8,
    ref0: &[u16; 8],
    ref1: &[u16; 8],
    info: &Bc7Ctrl,
) -> ([u16; 8], [u16; 8]) {
    use std::arch::x86_64::*;
    let mut row0 = [0u16; 8];
    let mut row1 = [0u16; 8];
    // SAFETY: caller guarantees `st_ptr` points to 16 readable bytes; `ref0`, `ref1`,
    // `info.mul8`, `info.mask8`, `row0`, and `row1` are 16-byte arrays.
    unsafe {
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let bytes16 = _mm_loadu_si128(st_ptr.cast());
        let v16 = _mm256_cvtepu8_epi16(bytes16);
        let half = _mm256_srli_epi16(v16, 1);
        let sign = _mm256_sub_epi16(zero, _mm256_and_si256(v16, ones));
        let zz = _mm256_xor_si256(half, sign);
        let mul = _mm256_broadcastsi128_si256(_mm_loadu_si128(info.mul8.as_ptr().cast()));
        let mask = _mm256_broadcastsi128_si256(_mm_loadu_si128(info.mask8.as_ptr().cast()));
        let r0 = _mm_loadu_si128(ref0.as_ptr().cast());
        let r1 = _mm_loadu_si128(ref1.as_ptr().cast());
        let r = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r0), r1);
        let res = _mm256_add_epi16(_mm256_and_si256(r, mask), _mm256_mullo_epi16(zz, mul));
        _mm_storeu_si128(row0.as_mut_ptr().cast(), _mm256_castsi256_si128(res));
        _mm_storeu_si128(row1.as_mut_ptr().cast(), _mm256_extracti128_si256::<1>(res));
    }
    (row0, row1)
}

/// Fast specialized BC7 block packer using compile-time constant bit offsets
/// across all 8 BC7 modes and pre-packed BMI2 index bitstreams `ix0`/`ix1`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn bc7_pack_fast(rows: &[[u16; 8]; 3], ix0: u64, ix1: u64, info: &Bc7Ctrl, out: &mut [u8]) {
    #[inline(always)]
    fn pack6<const SH: u32, const W: u32>(r: &[[u16; 8]; 3], ch: usize) -> u64 {
        let c = 2 * ch;
        u64::from(r[0][c] >> SH)
            | (u64::from(r[0][c + 1] >> SH) << W)
            | (u64::from(r[1][c] >> SH) << (2 * W))
            | (u64::from(r[1][c + 1] >> SH) << (3 * W))
            | (u64::from(r[2][c] >> SH) << (4 * W))
            | (u64::from(r[2][c + 1] >> SH) << (5 * W))
    }
    #[inline(always)]
    fn pack4<const SH: u32, const W: u32>(r: &[[u16; 8]; 3], ch: usize) -> u64 {
        let c = 2 * ch;
        u64::from(r[0][c] >> SH)
            | (u64::from(r[0][c + 1] >> SH) << W)
            | (u64::from(r[1][c] >> SH) << (2 * W))
            | (u64::from(r[1][c + 1] >> SH) << (3 * W))
    }
    #[inline(always)]
    fn pack2<const SH: u32, const W: u32>(r: &[u16; 8], ch: usize) -> u64 {
        let c = 2 * ch;
        u64::from(r[c] >> SH) | (u64::from(r[c + 1] >> SH) << W)
    }

    let (lo, hi): (u64, u64) = match info.mode {
        0 => {
            let rb = pack6::<12, 4>(rows, 0);
            let gb = pack6::<12, 4>(rows, 1);
            let bb = pack6::<12, 4>(rows, 2);
            let p = u64::from((rows[0][0] >> 11) & 1)
                | (u64::from((rows[0][1] >> 11) & 1) << 1)
                | (u64::from((rows[1][0] >> 11) & 1) << 2)
                | (u64::from((rows[1][1] >> 11) & 1) << 3)
                | (u64::from((rows[2][0] >> 11) & 1) << 4)
                | (u64::from((rows[2][1] >> 11) & 1) << 5);
            let lo = 1u64 | (u64::from(info.part & 15) << 1) | (rb << 5) | (gb << 29) | (bb << 53);
            let hi = (bb >> 11) | (p << 13) | (ix0 << 19);
            (lo, hi)
        }
        1 => {
            let rb = pack4::<10, 6>(rows, 0);
            let gb = pack4::<10, 6>(rows, 1);
            let bb = pack4::<10, 6>(rows, 2);
            let p = u64::from((rows[0][0] >> 9) & 1) | (u64::from((rows[1][0] >> 9) & 1) << 1);
            let lo = 2u64 | (u64::from(info.part) << 2) | (rb << 8) | (gb << 32) | (bb << 56);
            let hi = (bb >> 8) | (p << 16) | (ix0 << 18);
            (lo, hi)
        }
        2 => {
            let rb = pack6::<11, 5>(rows, 0);
            let gb = pack6::<11, 5>(rows, 1);
            let bb = pack6::<11, 5>(rows, 2);
            let lo = 4u64 | (u64::from(info.part) << 3) | (rb << 9) | (gb << 39);
            let hi = (gb >> 25) | (bb << 5) | (ix0 << 35);
            (lo, hi)
        }
        3 => {
            let rb = pack4::<9, 7>(rows, 0);
            let gb = pack4::<9, 7>(rows, 1);
            let bb = pack4::<9, 7>(rows, 2);
            let p = u64::from((rows[0][0] >> 8) & 1)
                | (u64::from((rows[0][1] >> 8) & 1) << 1)
                | (u64::from((rows[1][0] >> 8) & 1) << 2)
                | (u64::from((rows[1][1] >> 8) & 1) << 3);
            let lo = 8u64 | (u64::from(info.part) << 4) | (rb << 10) | (gb << 38);
            let hi = (gb >> 26) | (bb << 2) | (p << 30) | (ix0 << 34);
            (lo, hi)
        }
        4 => {
            let r0 = &rows[0];
            let e0 = pack2::<11, 5>(r0, usize::from(info.order[0]));
            let e1 = pack2::<11, 5>(r0, usize::from(info.order[1]));
            let e2 = pack2::<11, 5>(r0, usize::from(info.order[2]));
            let e3 = pack2::<10, 6>(r0, usize::from(info.order[3]));
            let lo = 16u64
                | (u64::from(info.rot) << 5)
                | (u64::from((info.ctrl >> 5) & 1) << 7)
                | (e0 << 8)
                | (e1 << 18)
                | (e2 << 28)
                | (e3 << 38)
                | (ix1 << 50);
            let hi = (ix1 >> 14) | (ix0 << 17);
            (lo, hi)
        }
        5 => {
            let r0 = &rows[0];
            let e0 = pack2::<9, 7>(r0, usize::from(info.order[0]));
            let e1 = pack2::<9, 7>(r0, usize::from(info.order[1]));
            let e2 = pack2::<9, 7>(r0, usize::from(info.order[2]));
            let e3 = pack2::<8, 8>(r0, usize::from(info.order[3]));
            let lo = 32u64
                | (u64::from(info.rot) << 6)
                | (e0 << 8)
                | (e1 << 22)
                | (e2 << 36)
                | (e3 << 50);
            let hi = (e3 >> 14) | (ix0 << 2) | (ix1 << 33);
            (lo, hi)
        }
        6 => {
            let r0 = &rows[0];
            let e0 = pack2::<9, 7>(r0, 0);
            let e1 = pack2::<9, 7>(r0, 1);
            let e2 = pack2::<9, 7>(r0, 2);
            let e3 = pack2::<9, 7>(r0, 3);
            let p0 = u64::from((r0[0] >> 8) & 1);
            let p1 = u64::from((r0[1] >> 8) & 1);
            let lo = 64u64 | (e0 << 7) | (e1 << 21) | (e2 << 35) | (e3 << 49) | (p0 << 63);
            let hi = p1 | (ix0 << 1);
            (lo, hi)
        }
        _ => {
            let rb = pack4::<11, 5>(rows, 0);
            let gb = pack4::<11, 5>(rows, 1);
            let bb = pack4::<11, 5>(rows, 2);
            let ab = pack4::<11, 5>(rows, 3);
            let p = u64::from((rows[0][0] >> 10) & 1)
                | (u64::from((rows[0][1] >> 10) & 1) << 1)
                | (u64::from((rows[1][0] >> 10) & 1) << 2)
                | (u64::from((rows[1][1] >> 10) & 1) << 3);
            let lo = 128u64 | (u64::from(info.part) << 8) | (rb << 14) | (gb << 34) | (bb << 54);
            let hi = (bb >> 10) | (ab << 10) | (p << 30) | (ix0 << 34);
            (lo, hi)
        }
    };
    out[..8].copy_from_slice(&lo.to_le_bytes());
    out[8..16].copy_from_slice(&hi.to_le_bytes());
}

#[inline(always)]
fn pack_bc7_indices(ix: &[i16; 16], bits: u8, anchor_mask: u16) -> (u64, u32) {
    let bits = u32::from(bits);
    let full_mask = (1u64 << bits) - 1;
    let short_mask = (1u64 << (bits - 1)) - 1;
    let mut acc = 0u64;
    let mut at = 0u32;
    for (p, &v) in ix.iter().enumerate() {
        let is_anchor = (anchor_mask >> p) & 1 != 0;
        let (n, mask) = if is_anchor {
            (bits - 1, short_mask)
        } else {
            (bits, full_mask)
        };
        acc |= (u64::from(v as u16) & mask) << at;
        at += n;
    }
    (acc, at)
}

#[inline(always)]
fn bc7_pack(ep: &Bc7Ep, ix: &Bc7Ix, info: &Bc7Ctrl, out: &mut [u8]) {
    let mode = u32::from(info.mode);
    let subsets = usize::from(info.subsets);
    let mut w = Bits::default();
    w.put_raw(1u64 << mode, mode + 1);
    match info.mode {
        0 => w.put_raw(u64::from(info.part & 15), 4),
        1 | 2 | 3 | 7 => w.put_raw(u64::from(info.part), 6),
        4 => {
            w.put_raw(u64::from(info.rot), 2);
            w.put_raw(u64::from((info.ctrl >> 5) & 1), 1);
        }
        5 => w.put_raw(u64::from(info.rot), 2),
        _ => {}
    }
    let ends = 2 * subsets;
    for ch in info.order {
        let ch = usize::from(ch);
        let p = info.prec[ch];
        if p == 0 {
            continue;
        }
        let drop = u32::from(ch == 0 && info.has_pbits);
        let sh = 16 - u32::from(p) + drop;
        let width = u32::from(p) - drop;
        for e in 0..ends {
            let val = u64::from(ep.rows[e >> 1][2 * ch + (e & 1)] >> sh);
            w.put_raw(val, width);
        }
    }
    if info.mode == 1 {
        let sh = 16 - u32::from(info.prec[0]);
        for row in 0..subsets {
            w.put_raw(u64::from((ep.rows[row][0] >> sh) & 1), 1);
        }
    } else if info.has_pbits {
        let sh = 16 - u32::from(info.prec[0]);
        for e in 0..ends {
            w.put_raw(u64::from((ep.rows[e >> 1][e & 1] >> sh) & 1), 1);
        }
    }
    match info.mode {
        4 => {
            let (v1, n1) = pack_bc7_indices(&ix.ix[1], info.bits[1], info.anchor_mask);
            w.put_raw(v1, n1);
            let (v0, n0) = pack_bc7_indices(&ix.ix[0], info.bits[0], info.anchor_mask);
            w.put_raw(v0, n0);
        }
        5 => {
            let (v0, n0) = pack_bc7_indices(&ix.ix[0], info.bits[0], info.anchor_mask);
            w.put_raw(v0, n0);
            let (v1, n1) = pack_bc7_indices(&ix.ix[1], info.bits[1], info.anchor_mask);
            w.put_raw(v1, n1);
        }
        _ => {
            let (v0, n0) = pack_bc7_indices(&ix.ix[0], info.bits[0], info.anchor_mask);
            w.put_raw(v0, n0);
        }
    }
    out[..16].copy_from_slice(&w.v.to_le_bytes());
}

fn decode_bc7_scalar(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc7;
        let zero = (Bc7Ep::default(), Bc7Ix::default());
        let mut engine = LaneEngine::<16, 2>::new(t, BC7_WIDTHS);
        let mut records = [0u8; CHUNK_BLOCKS * 32];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 16) {
            let count = out_chunk.len() / 16;
            engine.decode_chunk_scalar(t, src, count, &mut records)?;
            for c in 0..count {
                let i = base + c;
                let s = &records[c * 32..c * 32 + 32];
                let (ep_ref, ix_ref) = references(s, true);
                let info = &t.ctrl7_info[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
                if info.ctrl == 0 {
                    return Err(Error("unused BC7 control code"));
                }
                let subsets = usize::from(info.subsets);
                let r = &pick(i, ep_ref, history, &t.bc7, &zero).0;
                let common = subsets.min(usize::from(r.subsets));
                let mut ep = Bc7Ep {
                    ctrl: info.ctrl,
                    subsets: info.subsets,
                    rows: [[0; 8]; 3],
                    _pad: [0; 13],
                };
                if subsets == 1 {
                    let st0 = [s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11]];
                    ep.rows[0] = bc7_ep_row_scalar(st0, &r.rows[0], info);
                } else if subsets == 2 {
                    let st0 = [s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11]];
                    let st1 = [s[12], s[13], s[14], s[15], s[16], s[17], s[18], s[19]];
                    ep.rows[0] = bc7_ep_row_scalar(st0, &r.rows[0], info);
                    let r1 = &r.rows[usize::from(1 < common)];
                    ep.rows[1] = bc7_ep_row_scalar(st1, r1, info);
                } else {
                    let st0 = [s[4], s[5], s[6], s[7], s[8], s[9], 0, 0];
                    let st1 = [s[12], s[13], s[14], s[15], s[16], s[17], 0, 0];
                    let st2 = [s[20], s[21], s[10], s[11], s[18], s[19], 0, 0];
                    ep.rows[0] = bc7_ep_row_scalar(st0, &r.rows[0], info);
                    ep.rows[1] = bc7_ep_row_scalar(st1, &r.rows[usize::from(1 < common)], info);
                    let r2 = &r.rows[if 2 < common { 2 } else { 0 }];
                    ep.rows[2] = bc7_ep_row_scalar(st2, r2, info);
                }
                let rx = &pick(i, ix_ref, history, &t.bc7, &zero).1;
                let mut ix = Bc7Ix {
                    bits: info.bits,
                    ix: [[0; 16]; 2],
                };
                if info.bits[0] != 0 {
                    let cur = unpack_bc7_nibbles(s, [22, 24, 26, 28]);
                    add_indices_16_scalar(&cur, info.bits[0], &rx.ix[0], rx.bits[0], &mut ix.ix[0]);
                }
                if info.bits[1] != 0 {
                    let cur = unpack_bc7_nibbles(s, [12, 14, 16, 20]);
                    add_indices_16_scalar(&cur, info.bits[1], &rx.ix[1], rx.bits[1], &mut ix.ix[1]);
                }
                history[i & (HISTORY - 1)] = (ep, ix);
                bc7_pack(&ep, &ix, info, &mut out_chunk[c * 16..c * 16 + 16]);
            }
            base += count;
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
#[allow(clippy::incompatible_msrv)] // AVX-512 intrinsics stabilized in 1.89; workspace toolchain is 1.98.1 with runtime CPUID dispatch.
#[inline]
unsafe fn pack_indices_bmi2_avx512(ix_vec: std::arch::x86_64::__m256i, pext_mask: u64) -> u64 {
    use std::arch::x86_64::*;
    let bytes = _mm_and_si128(_mm256_cvtepi16_epi8(ix_vec), _mm_set1_epi8(0x0f));
    let pairs = _mm_maddubs_epi16(bytes, _mm_set1_epi16(0x1001));
    let packed = _mm_packus_epi16(pairs, pairs);
    let nibbles64 = _mm_cvtsi128_si64(packed) as u64;
    _pext_u64(nibbles64, pext_mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn add_indices_16_avx2_reg(
    cur_vec: std::arch::x86_64::__m256i,
    bits: u8,
    refv: &[i16; 16],
    ref_bits: u8,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // SAFETY: `refv` is a 32-byte array; `bits` is in `1..=4`.
    // Per x86 `VPSLLW`, any unsigned 64-bit shift count `>= 16` yields all zeros, so
    // `16u32.wrapping_sub(ref_bits)` handles `ref_bits == 0` and `ref_bits > 16` branchlessly.
    unsafe {
        let sh_cur = _mm_cvtsi32_si128(16 - i32::from(bits));
        let cv = _mm256_sll_epi16(cur_vec, sh_cur);
        let sh_ref = _mm_cvtsi32_si128(16u32.wrapping_sub(u32::from(ref_bits)) as i32);
        let rv = _mm256_sll_epi16(_mm256_loadu_si256(refv.as_ptr().cast()), sh_ref);
        _mm256_sra_epi16(_mm256_add_epi16(cv, rv), sh_cur)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[inline]
unsafe fn unpack_bc7_chunk_avx2(
    records: &[u8],
    count: usize,
    base: usize,
    history: &mut [(Bc7Ep, Bc7Ix); HISTORY],
    zero: &(Bc7Ep, Bc7Ix),
    t: &Tables,
    out_chunk: &mut [u8],
) -> Result<(), Error> {
    use std::arch::x86_64::*;
    for c in 0..count {
        let i = base + c;
        let s = &records[c * 32..c * 32 + 32];
        // Software-prefetch next block's history/dictionary entries and control metadata.
        if c + 1 < count {
            let ns = &records[(c + 1) * 32..(c + 1) * 32 + 32];
            let (nep, nix) = references(ns, true);
            let np_ep = pick(i + 1, nep, history, &t.bc7, zero) as *const (Bc7Ep, Bc7Ix);
            let np_ix = pick(i + 1, nix, history, &t.bc7, zero) as *const (Bc7Ep, Bc7Ix);
            // SAFETY: `np_ep` and `np_ix` point to valid `(Bc7Ep, Bc7Ix)` entries.
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(np_ep.cast());
                _mm_prefetch::<_MM_HINT_T0>(np_ix.cast::<u8>().add(64).cast());
            }
        }
        let (ep_ref, ix_ref) = references(s, true);
        let info = &t.ctrl7_info[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if info.ctrl == 0 {
            return Err(Error("unused BC7 control code"));
        }
        let subsets = usize::from(info.subsets);
        let mut rows = [[0u16; 8]; 3];
        // SAFETY: `s.len() == 32`, and caller verified AVX2 + BMI2.
        let (ix0_v, ix1_v, ix0_bits, ix1_bits) = unsafe {
            let r = &pick(i, ep_ref, history, &t.bc7, zero).0;
            let common = subsets.min(usize::from(r.subsets));
            if subsets == 1 {
                let bytes0 = _mm_loadl_epi64(s.as_ptr().add(4).cast());
                rows[0] = bc7_ep_row_xmm_avx2(bytes0, &r.rows[0], info);
            } else if subsets == 2 {
                let r1 = &r.rows[usize::from(1 < common)];
                let (rw0, rw1) = bc7_ep_rows2_avx2(s.as_ptr().add(4), &r.rows[0], r1, info);
                rows[0] = rw0;
                rows[1] = rw1;
            } else {
                // Modes 0 & 2 have `prec[3] == 0` (`mul8[6..8] == mask8[6..8] == 0`),
                // so trailing bytes `s[10..12]` / `s[18..20]` are masked to zero.
                let r1 = &r.rows[usize::from(1 < common)];
                let (rw0, rw1) = bc7_ep_rows2_avx2(s.as_ptr().add(4), &r.rows[0], r1, info);
                rows[0] = rw0;
                rows[1] = rw1;
                let w20 = u64::from(u16::from_le_bytes([s[20], s[21]]));
                let w10 = u64::from(u16::from_le_bytes([s[10], s[11]]));
                let w18 = u64::from(u16::from_le_bytes([s[18], s[19]]));
                let bytes2 = _mm_cvtsi64_si128((w20 | (w10 << 16) | (w18 << 32)) as i64);
                let r2 = &r.rows[if 2 < common { 2 } else { 0 }];
                rows[2] = bc7_ep_row_xmm_avx2(bytes2, r2, info);
            }

            let rx = &pick(i, ix_ref, history, &t.bc7, zero).1;
            let (v0, p0) = if info.bits[0] != 0 {
                let cur = load_bc7_nibbles0_avx2(s);
                let res = add_indices_16_avx2_reg(cur, info.bits[0], &rx.ix[0], rx.bits[0]);
                (res, pack_indices_bmi2(res, info.ix_pext_mask[0]))
            } else {
                (_mm256_setzero_si256(), 0u64)
            };
            let (v1, p1) = if info.bits[1] != 0 {
                let cur = load_bc7_nibbles1_avx2(s);
                let res = add_indices_16_avx2_reg(cur, info.bits[1], &rx.ix[1], rx.bits[1]);
                (res, pack_indices_bmi2(res, info.ix_pext_mask[1]))
            } else {
                (_mm256_setzero_si256(), 0u64)
            };
            (v0, v1, p0, p1)
        };

        // Write only live fields directly into the history ring slot.
        let slot = &mut history[i & (HISTORY - 1)];
        slot.0.ctrl = info.ctrl;
        slot.0.subsets = info.subsets;
        slot.0.rows[0] = rows[0];
        if subsets >= 2 {
            slot.0.rows[1] = rows[1];
            if subsets == 3 {
                slot.0.rows[2] = rows[2];
            }
        }
        slot.1.bits = info.bits;
        // SAFETY: `slot.1.ix[0]` and `slot.1.ix[1]` are 32-byte arrays.
        unsafe {
            if info.bits[0] != 0 {
                _mm256_storeu_si256(slot.1.ix[0].as_mut_ptr().cast(), ix0_v);
            }
            if info.bits[1] != 0 {
                _mm256_storeu_si256(slot.1.ix[1].as_mut_ptr().cast(), ix1_v);
            }
        }
        bc7_pack_fast(&rows, ix0_bits, ix1_bits, info, &mut out_chunk[c * 16..c * 16 + 16]);
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2,popcnt")]
unsafe fn decode_bc7_avx2(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc7;
        let zero = (Bc7Ep::default(), Bc7Ix::default());
        let mut engine = LaneEngine::<16, 2>::new(t, BC7_WIDTHS);
        let mut records = [0u8; CHUNK_BLOCKS * 32];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 16) {
            let count = out_chunk.len() / 16;
            // SAFETY: caller verified AVX2 + BMI2 + POPCNT.
            unsafe {
                engine.decode_chunk_avx2(t, src, count, &mut records)?;
                unpack_bc7_chunk_avx2(&records, count, base, history, &zero, t, out_chunk)?;
            }
            base += count;
        }
        Ok(())
    })
}

/// Precomputed `vpermb` + `vpshufbitqmb` bit-packing tables for all 14 BC7 `(mode, rot)`
/// header layouts (`0..=3`, `4+rot`, `8+rot`, `12=mode6`, `13=mode7`).
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Bc7PackMeta {
    byte_perm_lo: [u8; 64],
    bit_perm_lo: [u8; 64],
    byte_perm_hi: [u8; 64],
    bit_perm_hi: [u8; 64],
    ix1_lo_mask: u64,
    ix0_hi_sh: u32,
    ix1_hi_rsh: u32,
    ix1_hi_lsh: u32,
}

/// Compile-time helper compiling up to 64 arbitrary `(src_bit: u16)` mappings (or `u16::MAX`
/// for a constant zero bit) into a `(byte_perm, bit_perm)` pair for `vpermb` + `vpshufbitqmb`.
#[cfg(target_arch = "x86_64")]
const fn compile_bitshuffle_64(
    src_bits: &[u16; 64],
    zero_byte: u8,
) -> ([u8; 64], [u8; 64]) {
    let mut byte_perm = [zero_byte; 64];
    let mut bit_perm = [0u8; 64];
    let mut q = 0usize;
    while q < 8 {
        let mut used = [0xffu8; 8];
        let mut n_used = 0usize;
        let mut has_zero = false;
        let mut j = 0usize;
        while j < 8 {
            let sb = src_bits[q * 8 + j];
            if sb == u16::MAX {
                has_zero = true;
            } else {
                let b = (sb >> 3) as u8;
                let mut found = false;
                let mut u = 0usize;
                while u < n_used {
                    if used[u] == b {
                        found = true;
                        break;
                    }
                    u += 1;
                }
                if !found {
                    assert!(n_used < 8);
                    used[n_used] = b;
                    n_used += 1;
                }
            }
            j += 1;
        }
        let zero_slot = if has_zero {
            let mut z_slot = 0xffusize;
            let mut u = 0usize;
            while u < n_used {
                if used[u] == zero_byte {
                    z_slot = u;
                    break;
                }
                u += 1;
            }
            if z_slot == 0xff {
                assert!(n_used < 8);
                z_slot = n_used;
                used[n_used] = zero_byte;
                n_used += 1;
            }
            z_slot
        } else {
            0
        };
        let mut u = 0usize;
        while u < n_used {
            byte_perm[q * 8 + u] = used[u];
            u += 1;
        }
        let mut j = 0usize;
        while j < 8 {
            let sb = src_bits[q * 8 + j];
            if sb == u16::MAX {
                bit_perm[q * 8 + j] = (zero_slot * 8) as u8;
            } else {
                let b = (sb >> 3) as u8;
                let bit = (sb & 7) as u8;
                let mut slot = 0usize;
                while slot < n_used {
                    if used[slot] == b {
                        break;
                    }
                    slot += 1;
                }
                bit_perm[q * 8 + j] = (slot * 8) as u8 + bit;
            }
            j += 1;
        }
        q += 1;
    }
    (byte_perm, bit_perm)
}

#[cfg(target_arch = "x86_64")]
const BC7_PACK_META: [Bc7PackMeta; 14] = {
    let modes_rots: [(u8, u8); 14] = [
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 0),
        (4, 1),
        (4, 2),
        (4, 3),
        (5, 0),
        (5, 1),
        (5, 2),
        (5, 3),
        (6, 0),
        (7, 0),
    ];
    let empty = Bc7PackMeta {
        byte_perm_lo: [63; 64],
        bit_perm_lo: [0; 64],
        byte_perm_hi: [63; 64],
        bit_perm_hi: [0; 64],
        ix1_lo_mask: 0,
        ix0_hi_sh: 0,
        ix1_hi_rsh: 0,
        ix1_hi_lsh: 0,
    };
    let mut out = [empty; 14];
    let mut idx = 0usize;
    while idx < 14 {
        let (mode, rot) = modes_rots[idx];
        let subsets: usize = match mode {
            0 | 2 => 3,
            1 | 3 | 7 => 2,
            _ => 1,
        };
        let has_p = pbits(mode as u16);
        let mut prec = BC7_BITS[mode as usize];
        let mut order = [0usize, 1, 2, 3];
        if rot != 0 {
            let r = (rot - 1) as usize;
            let tp = prec[3];
            prec[3] = prec[r];
            prec[r] = tp;
            let to = order[3];
            order[3] = order[r];
            order[r] = to;
        } else if has_p {
            prec[0] += 1;
        }
        let mut at: usize = match mode {
            0 => 5,
            1 => 8,
            2 => 9,
            3 => 10,
            4 => 8,
            5 => 8,
            6 => 7,
            _ => 14,
        };
        let mut bits = [u16::MAX; 128];
        let ends = 2 * subsets;
        let mut oi = 0usize;
        while oi < 4 {
            let ch = order[oi];
            let p = prec[ch];
            if p > 0 {
                let drop = if ch == 0 && has_p { 1u8 } else { 0u8 };
                let sh = 16 - p + drop;
                let width = p - drop;
                let mut e = 0usize;
                while e < ends {
                    let u16_slot = (e >> 1) * 8 + 2 * ch + (e & 1);
                    let mut b = 0u8;
                    while b < width {
                        bits[at] = (u16_slot as u16) * 16 + (sh + b) as u16;
                        at += 1;
                        b += 1;
                    }
                    e += 1;
                }
            }
            oi += 1;
        }
        if mode == 1 {
            let sh = 16 - prec[0];
            let mut row = 0usize;
            while row < subsets {
                bits[at] = (row as u16 * 8) * 16 + sh as u16;
                at += 1;
                row += 1;
            }
        } else if has_p {
            let sh = 16 - prec[0];
            let mut e = 0usize;
            while e < ends {
                let u16_slot = (e >> 1) * 8 + (e & 1);
                bits[at] = (u16_slot as u16) * 16 + sh as u16;
                at += 1;
                e += 1;
            }
        }
        let mut lo_bits = [u16::MAX; 64];
        let mut hi_bits = [u16::MAX; 64];
        let mut k = 0usize;
        while k < 64 {
            lo_bits[k] = bits[k];
            hi_bits[k] = bits[64 + k];
            k += 1;
        }
        let (byte_perm_lo, bit_perm_lo) = compile_bitshuffle_64(&lo_bits, 63);
        let (byte_perm_hi, bit_perm_hi) = compile_bitshuffle_64(&hi_bits, 63);
        let (ix1_lo_mask, ix0_hi_sh, ix1_hi_rsh, ix1_hi_lsh) = match mode {
            4 => {
                assert!(at == 50);
                (u64::MAX, 17u32, 14u32, 0u32)
            }
            5 => {
                assert!(at == 66);
                (0u64, 2u32, 0u32, 33u32)
            }
            _ => {
                assert!(at >= 65);
                (0u64, (at - 64) as u32, 0u32, 0u32)
            }
        };
        out[idx] = Bc7PackMeta {
            byte_perm_lo,
            bit_perm_lo,
            byte_perm_hi,
            bit_perm_hi,
            ix1_lo_mask,
            ix0_hi_sh,
            ix1_hi_rsh,
            ix1_hi_lsh,
        };
        idx += 1;
    }
    out
};

/// Single-ZMM AVX-512VBMI + BITALG BC7 unpacker & branchless bit-packer:
/// decodes 1, 2, or 3 endpoint subsets in one 512-bit ZMM pass and packs all
/// 8 BC7 modes (all 14 `(mode, rot)` layouts) directly out of ZMM registers via
/// `vpermb` + `vpshufbitqmb` with zero mode/subset branches.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx2,bmi2")]
#[allow(clippy::incompatible_msrv)] // AVX-512 intrinsics stabilized in 1.89; workspace toolchain is 1.98.1 with runtime CPUID dispatch.
#[inline]
unsafe fn unpack_bc7_chunk_avx512(
    records: &[u8],
    count: usize,
    base: usize,
    history: &mut [(Bc7Ep, Bc7Ix); HISTORY],
    zero: &(Bc7Ep, Bc7Ix),
    t: &Tables,
    out_chunk: &mut [u8],
) -> Result<(), Error> {
    use std::arch::x86_64::*;
    #[repr(C, align(64))]
    struct RefPermTable([[i64; 8]; 4]);
    const REF_PERMS: RefPermTable = RefPermTable([
        [0, 1, 0, 1, 0, 1, 0, 1],
        [0, 1, 0, 1, 0, 1, 0, 1],
        [0, 1, 2, 3, 0, 1, 0, 1],
        [0, 1, 2, 3, 4, 5, 0, 1],
    ]);
    let ep_perm_12 = _mm256_setr_epi8(
        4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let ep_perm_3 = _mm256_setr_epi8(
        4, 5, 6, 7, 8, 9, 0, 0, 12, 13, 14, 15, 16, 17, 0, 0,
        20, 21, 10, 11, 18, 19, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let zero_z = _mm512_setzero_si512();
    let ones16_z = _mm512_set1_epi16(1);
    let out_base = out_chunk.as_mut_ptr();
    if count == 0 {
        return Ok(());
    }
    // SAFETY: `count > 0` guarantees `records.len() >= 32`.
    let (mut cur_ep_ref, mut cur_ix_ref) = unsafe { references_paired_bmi2(&records[..32]) };

    for c in 0..count {
        let i = base + c;
        let s = &records[c * 32..c * 32 + 32];
        let ep_ref = cur_ep_ref;
        let ix_ref = cur_ix_ref;
        if c + 1 < count {
            let ns = &records[(c + 1) * 32..(c + 1) * 32 + 32];
            // SAFETY: `ns.len() == 32` and caller verified BMI2.
            let (nep, nix) = unsafe { references_paired_bmi2(ns) };
            cur_ep_ref = nep;
            cur_ix_ref = nix;
            let np_ep = pick(i + 1, nep, history, &t.bc7, zero) as *const (Bc7Ep, Bc7Ix);
            let np_ix = pick(i + 1, nix, history, &t.bc7, zero) as *const (Bc7Ep, Bc7Ix);
            // SAFETY: `np_ep` and `np_ix` point to valid `(Bc7Ep, Bc7Ix)` entries.
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(np_ep.cast());
                _mm_prefetch::<_MM_HINT_T0>(np_ix.cast::<u8>().add(64).cast());
            }
        }
        let info = &t.ctrl7_info[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if info.ctrl == 0 {
            return Err(Error("unused BC7 control code"));
        }
        let r = &pick(i, ep_ref, history, &t.bc7, zero).0;
        let rx = &pick(i, ix_ref, history, &t.bc7, zero).1;
        // SAFETY: `s.len() == 32`, `Bc7Ep` is 64B-aligned & 64B-sized, `BC7_PACK_META` is
        // 64B-aligned, `slot.1.ix` is 32B-aligned, and `out_chunk.len() >= count * 16`.
        unsafe {
            let s_ymm = _mm256_loadu_si256(s.as_ptr().cast());
            let perm = if info.subsets == 3 { ep_perm_3 } else { ep_perm_12 };
            let ep_bytes = _mm256_permutexvar_epi8(perm, s_ymm);
            let v16 = _mm512_cvtepu8_epi16(ep_bytes);
            let half = _mm512_srli_epi16::<1>(v16);
            let sign = _mm512_sub_epi16(zero_z, _mm512_and_si512(v16, ones16_z));
            let zz = _mm512_xor_si512(half, sign);

            let mul = _mm512_broadcast_i32x4(_mm_loadu_si128(info.mul8.as_ptr().cast()));
            let mask = _mm512_broadcast_i32x4(_mm_loadu_si128(info.mask8.as_ptr().cast()));
            let r_raw = _mm512_loadu_si512((r as *const Bc7Ep).cast());
            let r_perm = _mm512_loadu_si512(
                REF_PERMS.0.get_unchecked(usize::from(r.subsets & 3)).as_ptr().cast(),
            );
            let r_z = _mm512_permutexvar_epi64(r_perm, r_raw);
            // Zero lanes 24..32 (`bytes 48..64`) so byte 63 is guaranteed `0` for `vpshufbitqmb`.
            let ep_z = _mm512_maskz_add_epi16(
                0x00ff_ffff,
                _mm512_and_si512(r_z, mask),
                _mm512_mullo_epi16(zz, mul),
            );

            // All valid BC7 modes have `info.bits[0] >= 2`.
            let cur0 = load_bc7_nibbles0_avx2(s);
            let ix0_v = add_indices_16_avx2_reg(cur0, info.bits[0], &rx.ix[0], rx.bits[0]);
            let ix0 = pack_indices_bmi2_avx512(ix0_v, info.ix_pext_mask[0]);
            let (ix1_v, ix1) = if info.bits[1] != 0 {
                let cur1 = load_bc7_nibbles1_avx2(s);
                let res1 = add_indices_16_avx2_reg(cur1, info.bits[1], &rx.ix[1], rx.bits[1]);
                (res1, pack_indices_bmi2_avx512(res1, info.ix_pext_mask[1]))
            } else {
                (_mm256_setzero_si256(), 0u64)
            };

            let slot = &mut history[i & (HISTORY - 1)];
            slot.0.ctrl = info.ctrl;
            slot.0.subsets = info.subsets;
            _mm512_mask_storeu_epi16(slot.0.rows.as_mut_ptr().cast(), 0x00ff_ffff, ep_z);
            slot.1.bits = info.bits;
            _mm256_storeu_si256(slot.1.ix[0].as_mut_ptr().cast(), ix0_v);
            if info.bits[1] != 0 {
                _mm256_storeu_si256(slot.1.ix[1].as_mut_ptr().cast(), ix1_v);
            }

            let pm = BC7_PACK_META.get_unchecked(usize::from(info.pack_idx));
            let src_lo = _mm512_permutexvar_epi8(
                _mm512_loadu_si512(pm.byte_perm_lo.as_ptr().cast()),
                ep_z,
            );
            let ep_lo = _mm512_bitshuffle_epi64_mask(
                src_lo,
                _mm512_loadu_si512(pm.bit_perm_lo.as_ptr().cast()),
            );
            let src_hi = _mm512_permutexvar_epi8(
                _mm512_loadu_si512(pm.byte_perm_hi.as_ptr().cast()),
                ep_z,
            );
            let ep_hi = _mm512_bitshuffle_epi64_mask(
                src_hi,
                _mm512_loadu_si512(pm.bit_perm_hi.as_ptr().cast()),
            );
            let lo = info.header_base | ep_lo | ((ix1 << 50) & pm.ix1_lo_mask);
            let hi = ep_hi | (ix0 << pm.ix0_hi_sh) | ((ix1 >> pm.ix1_hi_rsh) << pm.ix1_hi_lsh);
            let out = out_base.add(c * 16);
            (out as *mut u64).write_unaligned(lo.to_le());
            (out.add(8) as *mut u64).write_unaligned(hi.to_le());
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,bmi2,popcnt")]
unsafe fn decode_bc7_avx512(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    let has_vbmi_bitalg = std::arch::is_x86_feature_detected!("avx512vbmi")
        && std::arch::is_x86_feature_detected!("avx512bitalg");
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc7;
        let zero = (Bc7Ep::default(), Bc7Ix::default());
        let mut engine = LaneEngine::<16, 2>::new(t, BC7_WIDTHS);
        let mut records = [0u8; CHUNK_BLOCKS * 32];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 16) {
            let count = out_chunk.len() / 16;
            // SAFETY: caller verified AVX-512F/BW/VL/VBMI2 + AVX2 + BMI2 + POPCNT,
            // and `has_vbmi_bitalg` confirmed AVX-512VBMI + AVX-512BITALG.
            unsafe {
                engine.decode_chunk_avx512(t, src, count, &mut records)?;
                if has_vbmi_bitalg {
                    unpack_bc7_chunk_avx512(&records, count, base, history, &zero, t, out_chunk)?;
                } else {
                    unpack_bc7_chunk_avx2(&records, count, base, history, &zero, t, out_chunk)?;
                }
            }
            base += count;
        }
        Ok(())
    })
}

// BC6H.

/// Bits of endpoint 0, then of the other endpoints' R, G, B, per mode 1-14.
const BC6_BITS: [[u8; 4]; 15] = [
    [0; 4],
    [10, 5, 5, 5],
    [7, 6, 6, 6],
    [11, 5, 4, 4],
    [11, 4, 5, 4],
    [11, 4, 4, 5],
    [9, 5, 5, 5],
    [8, 6, 5, 5],
    [8, 5, 6, 5],
    [8, 5, 5, 6],
    [6, 6, 6, 6],
    [10, 10, 10, 10],
    [11, 9, 9, 9],
    [12, 8, 8, 8],
    [16, 4, 4, 4],
];
/// Mode code and its width, modes 1-14.
const BC6_CODE: [(u64, u32); 15] = [
    (0, 0),
    (0, 2),
    (1, 2),
    (2, 5),
    (6, 5),
    (10, 5),
    (14, 5),
    (18, 5),
    (22, 5),
    (26, 5),
    (30, 5),
    (3, 5),
    (7, 5),
    (11, 5),
    (15, 5),
];

/// A run of the public BC6H layout: `len` bits of channel `ch` (0-2; 3 is
/// the partition) of endpoint `ep`, from bit `first` up.
#[derive(Clone, Copy)]
struct Run {
    /// Flat index into `[u16; 16]` (`ep * 4 + ch`), or `12` for partition.
    slot: u8,
    first: u8,
    len: u8,
    mask: u16,
}

const fn r(ch: u8, ep: u8, first: u8, len: u8) -> Run {
    Run {
        slot: if ch == 3 { 15 } else { ep * 4 + ch },
        first,
        len,
        mask: ((1u32 << len) - 1) as u16,
    }
}

const R: u8 = 0;
const G: u8 = 1;
const B: u8 = 2;
const D: Run = r(3, 0, 0, 5);

/// The header after the mode bits, per mode 1-14. Modes 13 and 14 write the
/// high base bits in ascending order (what the console's packer does).
#[rustfmt::skip]
const BC6_LAYOUT: [&[Run]; 15] = [
    &[],
    &[
        r(G, 2, 4, 1), r(B, 2, 4, 1), r(B, 3, 4, 1), r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(G, 2, 5, 1), r(G, 3, 4, 1), r(G, 3, 5, 1), r(R, 0, 0, 7), r(B, 3, 0, 1), r(B, 3, 1, 1),
        r(B, 2, 4, 1), r(G, 0, 0, 7), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 7),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 5), r(R, 0, 10, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(G, 3, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 5), r(G, 0, 10, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 0, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(G, 2, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(B, 2, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5),
        r(B, 0, 10, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 1, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(B, 3, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 9), r(B, 2, 4, 1), r(G, 0, 0, 9), r(G, 2, 4, 1), r(B, 0, 0, 9), r(B, 3, 4, 1),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(G, 3, 4, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 3, 2, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 3, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 5),
        r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 6),
        r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 0, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(G, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(G, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 6), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 6), r(G, 3, 4, 1), r(B, 3, 0, 1), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 6),
        r(G, 2, 5, 1), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 6), r(G, 3, 5, 1),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 10), r(G, 1, 0, 10), r(B, 1, 0, 10)],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 9), r(R, 0, 10, 1), r(G, 1, 0, 9),
        r(G, 0, 10, 1), r(B, 1, 0, 9), r(B, 0, 10, 1),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 8), r(R, 0, 10, 2), r(G, 1, 0, 8),
        r(G, 0, 10, 2), r(B, 1, 0, 8), r(B, 0, 10, 2),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 6), r(G, 1, 0, 4),
        r(G, 0, 10, 6), r(B, 1, 0, 4), r(B, 0, 10, 6),
    ],
];

const fn bc6_index_bits(mode: u8) -> u8 {
    match mode {
        1..=10 => 3,
        11..=14 => 4,
        _ => 0,
    }
}

#[inline(always)]
fn wide16(a: u8, b: u8) -> u16 {
    SPREAD8[usize::from(a)] | (SPREAD8[usize::from(b)] << 1)
}

#[inline(always)]
fn zz16(v: u16) -> u16 {
    (v >> 1) ^ (v & 1).wrapping_neg()
}

#[inline(always)]
fn unpack_bc6_nibbles(s: &[u8]) -> [i16; 16] {
    let mut cur = [0i16; 16];
    for k in 0..6 {
        let p = NIBBLES_EVEN[usize::from(s[22 + k])];
        cur[2 * k] = i16::from(p[1]);
        cur[2 * k + 1] = i16::from(p[0]);
    }
    for k in 6..8 {
        let p = NIBBLES_EVEN[usize::from(s[22 + k])];
        cur[2 * k] = i16::from(p[0]);
        cur[2 * k + 1] = i16::from(p[1]);
    }
    cur
}

/// Compiled BC6H header run with its precomputed output bit offset `at` and width `len`.
#[derive(Clone, Copy)]
struct CompiledRun {
    slot: u8,
    first: u8,
    at: u8,
    len: u8,
    mask: u16,
}

#[derive(Clone, Copy)]
struct Bc6ModeLayout {
    code: u64,
    header_bits: u32,
    count: usize,
    runs: [CompiledRun; 24],
}

const BC6_COMPILED: [Bc6ModeLayout; 15] = {
    let empty_run = CompiledRun {
        slot: 0,
        first: 0,
        at: 0,
        len: 0,
        mask: 0,
    };
    let mut out = [Bc6ModeLayout {
        code: 0,
        header_bits: 0,
        count: 0,
        runs: [empty_run; 24],
    }; 15];
    let mut m = 1;
    while m <= 14 {
        let (code, mut at) = BC6_CODE[m];
        let layout = BC6_LAYOUT[m];
        let mut runs = [empty_run; 24];
        let mut i = 0;
        while i < layout.len() {
            let run = layout[i];
            runs[i] = CompiledRun {
                slot: run.slot,
                first: run.first,
                at: at as u8,
                len: run.len,
                mask: run.mask,
            };
            at += run.len as u32;
            i += 1;
        }
        out[m] = Bc6ModeLayout {
            code,
            header_bits: at,
            count: layout.len(),
            runs,
        };
        m += 1;
    }
    out
};

#[inline(always)]
fn bc6_pack(ep: &Bc6Ep, ix: &Bc6Ix, mode: u8, part: u8, shift: [u32; 4], out: &mut [u8]) {
    let mut fields = [0u16; 16];
    let s0 = shift[0];
    let s1 = shift[1];
    let s2 = shift[2];
    let s3 = shift[3];
    fields[0] = (ep.e[0][0] ^ 0x8000) >> s0;
    fields[1] = (ep.e[0][1] ^ 0x8000) >> s0;
    fields[2] = (ep.e[0][2] ^ 0x8000) >> s0;
    fields[4] = (ep.e[1][0] ^ 0x8000) >> s1;
    fields[5] = (ep.e[1][1] ^ 0x8000) >> s2;
    fields[6] = (ep.e[1][2] ^ 0x8000) >> s3;
    let two = mode < 11;
    if two {
        fields[8] = (ep.e[2][0] ^ 0x8000) >> s1;
        fields[9] = (ep.e[2][1] ^ 0x8000) >> s2;
        fields[10] = (ep.e[2][2] ^ 0x8000) >> s3;
        fields[12] = (ep.e[3][0] ^ 0x8000) >> s1;
        fields[13] = (ep.e[3][1] ^ 0x8000) >> s2;
        fields[14] = (ep.e[3][2] ^ 0x8000) >> s3;
        fields[15] = u16::from(part);
    }
    let layout = &BC6_COMPILED[usize::from(mode)];
    let mut v = u128::from(layout.code);
    for run in &layout.runs[..layout.count] {
        // SAFETY: `run.slot < 16` by construction in `r()`.
        let f = unsafe { *fields.get_unchecked(usize::from(run.slot)) };
        let val = u128::from((f >> run.first) & run.mask);
        v |= val << run.at;
    }
    let bits = u32::from(ix.bits);
    let bias = 1u16 << (bits - 1);
    let anchor_mask = if two {
        1u16 | (1u16 << ANCHOR2[usize::from(part)])
    } else {
        1u16
    };
    let full_mask = (1u64 << bits) - 1;
    let short_mask = (1u64 << (bits - 1)) - 1;
    let mut acc = 0u64;
    let mut at = 0u32;
    for (p, &val) in ix.ix.iter().enumerate() {
        let is_anchor = (anchor_mask >> p) & 1 != 0;
        let (n, mask) = if is_anchor {
            (bits - 1, short_mask)
        } else {
            (bits, full_mask)
        };
        let biased = (val as u16).wrapping_add(bias);
        acc |= (u64::from(biased) & mask) << at;
        at += n;
    }
    v |= u128::from(acc) << layout.header_bits;
    out[..16].copy_from_slice(&v.to_le_bytes());
}

fn decode_bc6_scalar(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc6;
        let zero = (
            Bc6Ep::default(),
            Bc6Ix {
                mode: 11,
                bits: 4,
                ..Default::default()
            },
        );
        let mut engine = LaneEngine::<16, 2>::new(t, BC6_WIDTHS);
        let mut records = [0u8; CHUNK_BLOCKS * 32];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 16) {
            let count = out_chunk.len() / 16;
            engine.decode_chunk_scalar(t, src, count, &mut records)?;
            for c in 0..count {
                let i = base + c;
                let s = &records[c * 32..c * 32 + 32];
                let (ep_ref, ix_ref) = references(s, true);
                let mode = s[30].wrapping_add(1);
                if !(1..=14).contains(&mode) {
                    return Err(Error("BC6H mode out of range"));
                }
                let two = mode < 11;
                let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
                let e0 = [
                    zz16(wide16(s[4], s[5])),
                    zz16(wide16(s[6], s[7])),
                    zz16(wide16(s[8], s[9])),
                ];
                let e1 = [
                    zz16(wide16(s[10], s[11])),
                    zz16(wide16(s[12], s[13])),
                    zz16(wide16(s[14], s[15])),
                ];
                let r = &pick(i, ep_ref, history, &t.bc6, &zero).0;
                let mut ep = Bc6Ep::default();
                let m0 = 0xffffu16 << shift[0];
                let m1 = [0xffffu16 << shift[1], 0xffffu16 << shift[2], 0xffffu16 << shift[3]];
                for ch in 0..3 {
                    ep.e[0][ch] = r.e[0][ch].wrapping_add(e0[ch] << shift[0]) & m0;
                    ep.e[1][ch] = r.e[1][ch].wrapping_add(e1[ch] << shift[1 + ch]) & m1[ch];
                }
                if two {
                    let e2 = [zz16(s[16].into()), zz16(s[18].into()), zz16(s[20].into())];
                    let e3 = [zz16(s[17].into()), zz16(s[19].into()), zz16(s[21].into())];
                    for ch in 0..3 {
                        ep.e[2][ch] = r.e[2][ch].wrapping_add(e2[ch] << shift[1 + ch]) & m1[ch];
                        ep.e[3][ch] = r.e[3][ch].wrapping_add(e3[ch] << shift[1 + ch]) & m1[ch];
                    }
                } else {
                    for ch in 0..3 {
                        ep.e[2][ch] = (ep.e[0][ch] >> shift[0]) << shift[1];
                    }
                    ep.e[3] = ep.e[1];
                }
                let rx = &pick(i, ix_ref, history, &t.bc6, &zero).1;
                let bits = bc6_index_bits(mode);
                let mut ix = Bc6Ix {
                    mode,
                    bits,
                    ix: [0; 16],
                };
                let cur = unpack_bc6_nibbles(s);
                add_indices_16_scalar(&cur, bits, &rx.ix, rx.bits, &mut ix.ix);
                history[i & (HISTORY - 1)] = (ep, ix);
                bc6_pack(&ep, &ix, mode, s[31] & 31, shift, &mut out_chunk[c * 16..c * 16 + 16]);
            }
            base += count;
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
const BC6_PEXT_2SUB: [u64; 32] = {
    let mut t = [0u64; 32];
    let mut part = 0usize;
    while part < 32 {
        t[part] = make_pext_mask(3, 1u16 | (1u16 << ANCHOR2[part]));
        part += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
const BC6_PEXT_1SUB: u64 = make_pext_mask(4, 1u16);

/// Compile-time-specialized pure-`u64` BC6H block packer for mode `MODE` (`1..=14`):
/// every run offset, shift, and mask folds to immediate instructions with zero `u128` shifts.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn bc6_pack_mode<const MODE: usize>(ep: &Bc6Ep, ix_bits: u64, part: u8, out: &mut [u8]) {
    const {
        assert!(MODE >= 1 && MODE <= 14);
    }
    let s0 = 16 - u32::from(BC6_BITS[MODE][0]);
    let s1 = 16 - u32::from(BC6_BITS[MODE][1]);
    let s2 = 16 - u32::from(BC6_BITS[MODE][2]);
    let s3 = 16 - u32::from(BC6_BITS[MODE][3]);
    let mut fields = [0u16; 16];
    fields[0] = (ep.e[0][0] ^ 0x8000) >> s0;
    fields[1] = (ep.e[0][1] ^ 0x8000) >> s0;
    fields[2] = (ep.e[0][2] ^ 0x8000) >> s0;
    fields[4] = (ep.e[1][0] ^ 0x8000) >> s1;
    fields[5] = (ep.e[1][1] ^ 0x8000) >> s2;
    fields[6] = (ep.e[1][2] ^ 0x8000) >> s3;
    if MODE < 11 {
        fields[8] = (ep.e[2][0] ^ 0x8000) >> s1;
        fields[9] = (ep.e[2][1] ^ 0x8000) >> s2;
        fields[10] = (ep.e[2][2] ^ 0x8000) >> s3;
        fields[12] = (ep.e[3][0] ^ 0x8000) >> s1;
        fields[13] = (ep.e[3][1] ^ 0x8000) >> s2;
        fields[14] = (ep.e[3][2] ^ 0x8000) >> s3;
        fields[15] = u16::from(part);
    }
    let layout = BC6_COMPILED[MODE];
    let mut lo = layout.code;
    let mut hi = ix_bits << (layout.header_bits - 64);
    let mut i = 0usize;
    while i < layout.count {
        let run = layout.runs[i];
        let val = u64::from((fields[usize::from(run.slot)] >> run.first) & run.mask);
        let at = u32::from(run.at);
        let end = at + u32::from(run.len);
        if end <= 64 {
            lo |= val << at;
        } else if at >= 64 {
            hi |= val << (at - 64);
        } else {
            lo |= val << at;
            hi |= val >> (64 - at);
        }
        i += 1;
    }
    out[..8].copy_from_slice(&lo.to_le_bytes());
    out[8..16].copy_from_slice(&hi.to_le_bytes());
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn bc6_pack_fast(ep: &Bc6Ep, ix_bits: u64, mode: u8, part: u8, out: &mut [u8]) {
    match mode {
        1 => bc6_pack_mode::<1>(ep, ix_bits, part, out),
        2 => bc6_pack_mode::<2>(ep, ix_bits, part, out),
        3 => bc6_pack_mode::<3>(ep, ix_bits, part, out),
        4 => bc6_pack_mode::<4>(ep, ix_bits, part, out),
        5 => bc6_pack_mode::<5>(ep, ix_bits, part, out),
        6 => bc6_pack_mode::<6>(ep, ix_bits, part, out),
        7 => bc6_pack_mode::<7>(ep, ix_bits, part, out),
        8 => bc6_pack_mode::<8>(ep, ix_bits, part, out),
        9 => bc6_pack_mode::<9>(ep, ix_bits, part, out),
        10 => bc6_pack_mode::<10>(ep, ix_bits, part, out),
        11 => bc6_pack_mode::<11>(ep, ix_bits, part, out),
        12 => bc6_pack_mode::<12>(ep, ix_bits, part, out),
        13 => bc6_pack_mode::<13>(ep, ix_bits, part, out),
        _ => bc6_pack_mode::<14>(ep, ix_bits, part, out),
    }
}

/// Precomputed SIMD endpoint unpack & `vpermb` + `vpshufbitqmb` bit-packing metadata
/// for all 14 BC6H modes (`1..=14`, index `0` unused).
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Bc6PackMeta {
    byte_perm_lo: [u8; 64],
    bit_perm_lo: [u8; 64],
    shl_mul: [u16; 16],
    ep_mask: [u16; 16],
    shr_cnt: [u16; 16],
    byte_perm_hi: [u8; 32],
    bit_perm_hi: [u8; 16],
    one_sub_mul: [u16; 8],
    code: u64,
    ix_shift: u32,
    part_mask: u8,
}

#[cfg(target_arch = "x86_64")]
const BC6_PACK_META: [Bc6PackMeta; 15] = {
    let empty = Bc6PackMeta {
        shl_mul: [0; 16],
        ep_mask: [0; 16],
        shr_cnt: [0; 16],
        byte_perm_lo: [31; 64],
        bit_perm_lo: [0; 64],
        byte_perm_hi: [31; 32],
        bit_perm_hi: [0; 16],
        one_sub_mul: [0; 8],
        code: 0,
        ix_shift: 0,
        part_mask: 0,
    };
    let mut out = [empty; 15];
    let mut m = 1usize;
    while m <= 14 {
        let b = BC6_BITS[m];
        let s0 = 16u16 - b[0] as u16;
        let s1 = 16u16 - b[1] as u16;
        let s2 = 16u16 - b[2] as u16;
        let s3 = 16u16 - b[3] as u16;
        let shl_mul = [
            1u16 << s0, 1u16 << s0, 1u16 << s0, 0,
            1u16 << s1, 1u16 << s2, 1u16 << s3, 0,
            1u16 << s1, 1u16 << s2, 1u16 << s3, 0,
            1u16 << s1, 1u16 << s2, 1u16 << s3, 0,
        ];
        let ep_mask = [
            0xffffu16 << s0, 0xffffu16 << s0, 0xffffu16 << s0, 0,
            0xffffu16 << s1, 0xffffu16 << s2, 0xffffu16 << s3, 0,
            0xffffu16 << s1, 0xffffu16 << s2, 0xffffu16 << s3, 0,
            0xffffu16 << s1, 0xffffu16 << s2, 0xffffu16 << s3, 0,
        ];
        let shr_cnt = [
            s0, s0, s0, 0,
            s1, s2, s3, 0,
            s1, s2, s3, 0,
            s1, s2, s3, 0,
        ];
        let one_sub_mul = if m >= 11 {
            let d = s1 - s0;
            let k = 1u16 << d;
            [k, k, k, 0, 1, 1, 1, 0]
        } else {
            [0; 8]
        };
        let layout = BC6_COMPILED[m];
        let mut lo_bits = [u16::MAX; 64];
        let mut hi_bits = [u16::MAX; 64];
        let mut i = 0usize;
        while i < layout.count {
            let run = layout.runs[i];
            if run.slot == 15 {
                assert!(m < 11 && run.at == 77 && run.len == 5);
            } else {
                let mut k = 0u8;
                while k < run.len {
                    let dst = run.at as usize + k as usize;
                    let src = (run.slot as u16) * 16 + (run.first + k) as u16;
                    if dst < 64 {
                        lo_bits[dst] = src;
                    } else {
                        assert!(dst < 77);
                        hi_bits[dst - 64] = src;
                    }
                    k += 1;
                }
            }
            i += 1;
        }
        if m < 11 {
            assert!(layout.header_bits == 82);
        } else {
            assert!(layout.header_bits == 65);
        }
        let (byte_perm_lo, bit_perm_lo) = compile_bitshuffle_64(&lo_bits, 31);
        let (bhi64, bit_hi64) = compile_bitshuffle_64(&hi_bits, 31);
        let mut byte_perm_hi = [31u8; 32];
        let mut bit_perm_hi = [0u8; 16];
        let mut k = 0usize;
        while k < 16 {
            byte_perm_hi[k] = bhi64[k];
            bit_perm_hi[k] = bit_hi64[k];
            k += 1;
        }
        out[m] = Bc6PackMeta {
            shl_mul,
            ep_mask,
            shr_cnt,
            byte_perm_lo,
            bit_perm_lo,
            byte_perm_hi,
            bit_perm_hi,
            one_sub_mul,
            code: layout.code,
            ix_shift: if m < 11 { 18 } else { 1 },
            part_mask: if m < 11 { 31 } else { 0 },
        };
        m += 1;
    }
    out
};

/// Unpacks all 12 BC6H endpoint residuals from record `s` into a single 256-bit YMM
/// `[e0r,e0g,e0b,0, e1r,e1g,e1b,0, e2r,e2g,e2b,0, e3r,e3g,e3b,0]` and adds the
/// reference endpoints in parallel using BMI2 `_pdep_u64` + AVX2 arithmetic.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[inline]
unsafe fn decode_bc6_ep_avx2(
    s: &[u8],
    r: &Bc6Ep,
    meta: &Bc6PackMeta,
    two: bool,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `s.len() == 32`, `r.e` & `meta` are 32B/64B-aligned.
    unsafe {
        let p = s.as_ptr();
        let w_lo = (p.add(4) as *const u64).read_unaligned().to_le();
        let w_hi = u64::from((p.add(12) as *const u32).read_unaligned().to_le());
        let ev0 = _pext_u64(w_lo, 0x00ff_00ff_00ff_00ff);
        let od0 = _pext_u64(w_lo, 0xff00_ff00_ff00_ff00);
        let p0123 = _pdep_u64(ev0, 0x5555_5555_5555_5555) | _pdep_u64(od0, 0xAAAA_AAAA_AAAA_AAAA);
        let ev1 = _pext_u64(w_hi, 0x00ff_00ff);
        let od1 = _pext_u64(w_hi, 0xff00_ff00);
        let p45 = _pdep_u64(ev1, 0x5555_5555) | _pdep_u64(od1, 0xAAAA_AAAA);
        let lane0 = p0123 & 0x0000_ffff_ffff_ffff;
        let lane1 = (p0123 >> 48) | (p45 << 16);
        let raw23 = (p.add(16) as *const u64).read_unaligned().to_le();
        let lane2 = raw23 & 0x0000_00ff_00ff_00ff;
        let lane3 = (raw23 >> 8) & 0x0000_00ff_00ff_00ff;
        let raw_v = _mm256_set_epi64x(lane3 as i64, lane2 as i64, lane1 as i64, lane0 as i64);

        let zero_y = _mm256_setzero_si256();
        let ones_y = _mm256_set1_epi16(1);
        let zz = _mm256_xor_si256(
            _mm256_srli_epi16::<1>(raw_v),
            _mm256_sub_epi16(zero_y, _mm256_and_si256(raw_v, ones_y)),
        );
        let r_v = _mm256_loadu_si256(r.e.as_ptr().cast());
        let delta = _mm256_mullo_epi16(zz, _mm256_loadu_si256(meta.shl_mul.as_ptr().cast()));
        let mut ep_v = _mm256_and_si256(
            _mm256_add_epi16(r_v, delta),
            _mm256_loadu_si256(meta.ep_mask.as_ptr().cast()),
        );
        if !two {
            let e01 = _mm256_castsi256_si128(ep_v);
            let e23 = _mm_mullo_epi16(e01, _mm_loadu_si128(meta.one_sub_mul.as_ptr().cast()));
            ep_v = _mm256_inserti128_si256::<1>(ep_v, e23);
        }
        ep_v
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[inline]
unsafe fn unpack_bc6_chunk_avx2(
    records: &[u8],
    count: usize,
    base: usize,
    history: &mut [(Bc6Ep, Bc6Ix); HISTORY],
    zero: &(Bc6Ep, Bc6Ix),
    t: &Tables,
    out_chunk: &mut [u8],
) -> Result<(), Error> {
    use std::arch::x86_64::*;
    for c in 0..count {
        let i = base + c;
        let s = &records[c * 32..c * 32 + 32];
        if c + 1 < count {
            let ns = &records[(c + 1) * 32..(c + 1) * 32 + 32];
            let (nep, nix) = references(ns, true);
            let np_ep = pick(i + 1, nep, history, &t.bc6, zero) as *const (Bc6Ep, Bc6Ix);
            let np_ix = pick(i + 1, nix, history, &t.bc6, zero) as *const (Bc6Ep, Bc6Ix);
            _mm_prefetch::<_MM_HINT_T0>(np_ep.cast());
            _mm_prefetch::<_MM_HINT_T0>(np_ix.cast());
        }
        let (ep_ref, ix_ref) = references(s, true);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        let two = mode < 11;
        let part = s[31] & 31;
        let r = &pick(i, ep_ref, history, &t.bc6, zero).0;
        let rx = &pick(i, ix_ref, history, &t.bc6, zero).1;
        let bits = bc6_index_bits(mode);
        let pext_mask = if two {
            BC6_PEXT_2SUB[usize::from(part)]
        } else {
            BC6_PEXT_1SUB
        };
        let bias = 1i16 << (bits - 1);
        let mut ep = Bc6Ep::default();
        // SAFETY: `mode` is in `1..=14`, `ep.e` & `slot.1.ix` are 32B-aligned, caller verified AVX2 + BMI2.
        let (ix_v, ix_bits) = unsafe {
            let meta = BC6_PACK_META.get_unchecked(usize::from(mode));
            let ep_v = decode_bc6_ep_avx2(s, r, meta, two);
            _mm256_store_si256(ep.e.as_mut_ptr().cast(), ep_v);
            let cur = load_bc6_nibbles_avx2(s);
            let res = add_indices_16_avx2_reg(cur, bits, &rx.ix, rx.bits);
            let biased = _mm256_add_epi16(res, _mm256_set1_epi16(bias));
            (res, pack_indices_bmi2(biased, pext_mask))
        };
        let slot = &mut history[i & (HISTORY - 1)];
        slot.0 = ep;
        slot.1.mode = mode;
        slot.1.bits = bits;
        // SAFETY: `slot.1.ix` is a 32-byte aligned array.
        unsafe { _mm256_store_si256(slot.1.ix.as_mut_ptr().cast(), ix_v) };
        bc6_pack_fast(&ep, ix_bits, mode, part, &mut out_chunk[c * 16..c * 16 + 16]);
    }
    Ok(())
}

/// Branchless AVX-512VBMI + BITALG BC6H unpacker & bit-packer: decodes all 12
/// endpoints in one YMM register and packs all 14 BC6H modes with zero mode-dispatch
/// branches via `vpsrlvw` + `vpermb` + `vpshufbitqmb`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx2,bmi2")]
#[allow(clippy::incompatible_msrv)] // AVX-512 intrinsics stabilized in 1.89; workspace toolchain is 1.98.1 with runtime CPUID dispatch.
#[inline]
unsafe fn unpack_bc6_chunk_avx512(
    records: &[u8],
    count: usize,
    base: usize,
    history: &mut [(Bc6Ep, Bc6Ix); HISTORY],
    zero: &(Bc6Ep, Bc6Ix),
    t: &Tables,
    out_chunk: &mut [u8],
) -> Result<(), Error> {
    use std::arch::x86_64::*;
    // Keep lanes 3, 7, 11, 15 equal to 0 so byte 31 of `fields_v` is always 0 for `vpshufbitqmb`.
    let sign_mask = _mm256_setr_epi16(
        i16::MIN, i16::MIN, i16::MIN, 0,
        i16::MIN, i16::MIN, i16::MIN, 0,
        i16::MIN, i16::MIN, i16::MIN, 0,
        i16::MIN, i16::MIN, i16::MIN, 0,
    );
    let out_base = out_chunk.as_mut_ptr();
    if count == 0 {
        return Ok(());
    }
    // SAFETY: `count > 0` guarantees `records.len() >= 32` and caller verified BMI2.
    let (mut cur_ep_ref, mut cur_ix_ref) = unsafe { references_paired_bmi2(&records[..32]) };
    for c in 0..count {
        let i = base + c;
        let s = &records[c * 32..c * 32 + 32];
        let ep_ref = cur_ep_ref;
        let ix_ref = cur_ix_ref;
        if c + 1 < count {
            let ns = &records[(c + 1) * 32..(c + 1) * 32 + 32];
            // SAFETY: `ns.len() == 32` and caller verified BMI2.
            let (nep, nix) = unsafe { references_paired_bmi2(ns) };
            cur_ep_ref = nep;
            cur_ix_ref = nix;
            let np_ep = pick(i + 1, nep, history, &t.bc6, zero) as *const (Bc6Ep, Bc6Ix);
            let np_ix = pick(i + 1, nix, history, &t.bc6, zero) as *const (Bc6Ep, Bc6Ix);
            _mm_prefetch::<_MM_HINT_T0>(np_ep.cast());
            _mm_prefetch::<_MM_HINT_T0>(np_ix.cast());
        }
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        let two = mode < 11;
        let part = s[31] & 31;
        let r = &pick(i, ep_ref, history, &t.bc6, zero).0;
        let rx = &pick(i, ix_ref, history, &t.bc6, zero).1;
        let bits = bc6_index_bits(mode);
        let pext_mask = if two {
            BC6_PEXT_2SUB[usize::from(part)]
        } else {
            BC6_PEXT_1SUB
        };
        let bias = 1i16 << (bits - 1);
        // SAFETY: `mode` is in `1..=14`, `Bc6Ep`/`Bc6Ix`/`BC6_PACK_META` are 32B/64B-aligned,
        // `out_chunk.len() >= count * 16`, and caller verified AVX-512F/BW/VL/VBMI/BITALG + AVX2 + BMI2.
        unsafe {
            let meta = BC6_PACK_META.get_unchecked(usize::from(mode));
            let ep_v = decode_bc6_ep_avx2(s, r, meta, two);
            let cur = load_bc6_nibbles_avx2(s);
            let ix_v = add_indices_16_avx2_reg(cur, bits, &rx.ix, rx.bits);
            let biased = _mm256_add_epi16(ix_v, _mm256_set1_epi16(bias));
            let ix_bits = pack_indices_bmi2_avx512(biased, pext_mask);

            let slot = &mut history[i & (HISTORY - 1)];
            _mm256_storeu_si256(slot.0.e.as_mut_ptr().cast(), ep_v);
            slot.1.mode = mode;
            slot.1.bits = bits;
            _mm256_storeu_si256(slot.1.ix.as_mut_ptr().cast(), ix_v);

            let fields_v = _mm256_srlv_epi16(
                _mm256_xor_si256(ep_v, sign_mask),
                _mm256_loadu_si256(meta.shr_cnt.as_ptr().cast()),
            );
            let fields_z = _mm512_castsi256_si512(fields_v);
            let src_lo = _mm512_permutexvar_epi8(
                _mm512_loadu_si512(meta.byte_perm_lo.as_ptr().cast()),
                fields_z,
            );
            let lo = meta.code
                | _mm512_bitshuffle_epi64_mask(
                    src_lo,
                    _mm512_loadu_si512(meta.bit_perm_lo.as_ptr().cast()),
                );
            let src_hi = _mm256_castsi256_si128(_mm256_permutexvar_epi8(
                _mm256_loadu_si256(meta.byte_perm_hi.as_ptr().cast()),
                fields_v,
            ));
            let hi_ep = u64::from(_mm_bitshuffle_epi64_mask(
                src_hi,
                _mm_loadu_si128(meta.bit_perm_hi.as_ptr().cast()),
            ));
            let hi = hi_ep
                | (u64::from(part & meta.part_mask) << 13)
                | (ix_bits << meta.ix_shift);
            let out = out_base.add(c * 16);
            (out as *mut u64).write_unaligned(lo.to_le());
            (out.add(8) as *mut u64).write_unaligned(hi.to_le());
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2,popcnt")]
unsafe fn decode_bc6_avx2(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc6;
        let zero = (
            Bc6Ep::default(),
            Bc6Ix {
                mode: 11,
                bits: 4,
                ..Default::default()
            },
        );
        let mut engine = LaneEngine::<16, 2>::new(t, BC6_WIDTHS);
        let mut records = [0u8; CHUNK_BLOCKS * 32];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 16) {
            let count = out_chunk.len() / 16;
            // SAFETY: caller verified AVX2 + BMI2 + POPCNT.
            unsafe {
                engine.decode_chunk_avx2(t, src, count, &mut records)?;
                unpack_bc6_chunk_avx2(&records, count, base, history, &zero, t, out_chunk)?;
            }
            base += count;
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,bmi2,popcnt")]
unsafe fn decode_bc6_avx512(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    let has_vbmi_bitalg = std::arch::is_x86_feature_detected!("avx512vbmi")
        && std::arch::is_x86_feature_detected!("avx512bitalg");
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let history = &mut scratch.bc6;
        let zero = (
            Bc6Ep::default(),
            Bc6Ix {
                mode: 11,
                bits: 4,
                ..Default::default()
            },
        );
        let mut engine = LaneEngine::<16, 2>::new(t, BC6_WIDTHS);
        let mut records = [0u8; CHUNK_BLOCKS * 32];
        let mut base = 0usize;
        for out_chunk in dst.chunks_mut(CHUNK_BLOCKS * 16) {
            let count = out_chunk.len() / 16;
            // SAFETY: caller verified AVX-512F/BW/VL/VBMI2 + AVX2 + BMI2 + POPCNT,
            // and `has_vbmi_bitalg` confirmed AVX-512VBMI + AVX-512BITALG.
            unsafe {
                engine.decode_chunk_avx512(t, src, count, &mut records)?;
                if has_vbmi_bitalg {
                    unpack_bc6_chunk_avx512(&records, count, base, history, &zero, t, out_chunk)?;
                } else {
                    unpack_bc6_chunk_avx2(&records, count, base, history, &zero, t, out_chunk)?;
                }
            }
            base += count;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_shipped_tables_parse() {
        assert!(super::Tables::builtin().is_ok());
    }

    use super::*;

    /// Tables we made: uniform models, identity ranks, a BC7 code per mode,
    /// empty dictionaries.
    fn tables() -> Vec<u8> {
        let mut t = Vec::new();
        for m in 0..MODELS {
            let g = m / 16;
            for b in 0..BUCKETS {
                let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                t.extend_from_slice(&f.to_le_bytes());
            }
        }
        t.extend((0..=255u8).map(|v| v & 0x77)); // rank1 (unused by the tests beyond 2-bit fields)
        t.extend(0..64u8); // rank3a
        t.extend(0..=255u8); // rank3c
        t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4)); // rank4: low 3 bits, next 3 bits
        t.extend(0..64u8); // rank5
        for code in 0..512u16 {
            // Code c: mode 6 (one subset), the only one the tests use.
            let ctrl: u16 = if code == 0 { 0x46 } else { 0 };
            t.extend_from_slice(&ctrl.to_le_bytes());
        }
        t.resize(TABLES_SIZE, 0);
        t
    }

    /// A lane's symbols as one fragment: uniform model, rANS from 2^24, no
    /// reset, so the lane keeps 2^24 when it ends.
    fn fragment(width: u8, symbols: &[u8]) -> Vec<u8> {
        let f = 1u32 << (15 - width);
        let mut x = LOW;
        let mut bytes = Vec::new();
        for &s in symbols.iter().rev() {
            let (freq, start) = if s == 0 {
                (f - 1, 1)
            } else {
                (f, u32::from(s) * f)
            };
            while x >= (freq << 16) {
                bytes.push(x as u8);
                x >>= 8;
            }
            x = ((x / freq) << 16) + x % freq + start;
        }
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.reverse();
        let mut out = vec![0];
        if bytes.len() > 256 {
            out[0] |= 0x20;
            let n = bytes.len() - 257;
            out.extend_from_slice(&[n as u8, (n >> 8) as u8]);
        } else {
            out.push((bytes.len() - 1) as u8);
        }
        out.extend(bytes);
        out
    }

    /// Interleaves per-lane fragments the way the decoder takes bytes. A lane
    /// that has finished still asks: a filler fragment (two payload bytes)
    /// brings its state to 2^24 with a byte latched, which parks it for good.
    fn stream(t: &Tables, widths: &[u8], per: usize, records: &[Vec<u8>]) -> Vec<u8> {
        let stride = widths.len() * per;
        let mut queues: Vec<std::collections::VecDeque<u8>> = (0..widths.len())
            .map(|j| {
                let syms: Vec<u8> = records
                    .iter()
                    .flat_map(|r| r[j * per..j * per + per].to_vec())
                    .collect();
                let mut bytes = fragment(widths[j], &syms);
                bytes.extend([0, 1, 0, 0]);
                bytes.into()
            })
            .collect();
        let mut out = Vec::new();
        let mut check = vec![0; records.len() * stride];
        let fetch = |j: usize| {
            let b = queues[j]
                .pop_front()
                .expect("a parked lane asked for input");
            out.push(b);
            Some(b)
        };
        lanes(t, widths, per, records.len(), fetch, &mut check).unwrap();
        assert_eq!(check, records.concat());
        out
    }

    const BC4_LANES: [u8; 12] = [7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5];

    fn zigzag(v: i32) -> u8 {
        if v >= 0 {
            (2 * v) as u8
        } else {
            (-2 * v - 1) as u8
        }
    }

    #[test]
    fn bc4_blocks_with_and_without_references() {
        let t = Tables::parse(&tables()).unwrap();
        // Block 0: endpoints 10, -3 (+128 stored), indices p -> p & 7.
        let mut b0 = vec![0, 0, zigzag(10), zigzag(-3)];
        b0.extend((0..8).map(|k| ((2 * k) & 7) | ((2 * k + 1) & 7) << 3));
        // Block 1 refers to block 0 for both: residual endpoints +1, +1; indices +1.
        let mut b1 = vec![0, 1, zigzag(1), zigzag(1)];
        b1.extend((0..8).map(|_| 1 | 1 << 3));
        let src = stream(&t, &BC4_LANES, 1, &[b0, b1]);
        let mut dst = [0u8; 16];
        decode(4, &src, &mut dst, &t).unwrap();
        let block = |e0: u8, e1: u8, ix: &dyn Fn(usize) -> usize| {
            let bits = (0..16).fold(0u64, |a, p| a | BC4_CODE[ix(p)] << (16 + 3 * p));
            (u64::from(e0) | u64::from(e1) << 8 | bits).to_le_bytes()
        };
        assert_eq!(dst[..8], block(138, 125, &|p| p & 7));
        assert_eq!(dst[8..], block(139, 126, &|p| (p + 1) & 7));
    }

    #[test]
    fn lanes_take_bytes_in_schedule_order_and_long_fragments() {
        let t = Tables::parse(&tables()).unwrap();
        // Many blocks: long fragments (over 256 payload bytes) on the wide lanes.
        let records: Vec<Vec<u8>> = (0..400u32)
            .map(|i| {
                let mut r = vec![0, 0, (i * 7) as u8, (i * 13) as u8];
                r.extend((0..8).map(|k| ((i + k) * 5 % 64) as u8));
                r
            })
            .collect();
        let src = stream(&t, &BC4_LANES, 1, &records);
        let mut got = vec![0u8; records.len() * 12];
        let mut next = src.iter().copied();
        lanes(&t, &BC4_LANES, 1, records.len(), |_| next.next(), &mut got).unwrap();
        assert_eq!(got, records.concat());
    }

    #[test]
    fn bc7_mode6_block() {
        let t = Tables::parse(&tables()).unwrap();
        // Control code 0 -> mode 6; endpoints R 8 bits (p-bit low), G B A 7 bits.
        let mut s = vec![0u8; 32];
        s[4] = zigzag(0x55); // R0 = 0x55: field 0x2a, p-bit 1
        s[5] = zigzag(-1); // R1 = 0xff (8 bits)
        s[6] = zigzag(3);
        s[10] = zigzag(0x7f >> 1);
        let src = stream(
            &t,
            &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4],
            2,
            &[s],
        );
        let mut dst = [0u8; 16];
        decode(7, &src, &mut dst, &t).unwrap();
        let mut w = Bits::default();
        w.put(1 << 6, 7);
        for (v, n) in [
            (0x2a, 7),
            (0x7f, 7),
            (3, 7),
            (0, 7),
            (0, 7),
            (0, 7),
            (0x3f, 7),
            (0, 7),
        ] {
            w.put(v, n);
        }
        w.put(1, 1);
        w.put(1, 1);
        assert_eq!(dst, w.v.to_le_bytes());
    }

    #[test]
    fn malformed_input_is_an_error() {
        let t = Tables::parse(&tables()).unwrap();
        let records: Vec<Vec<u8>> = (0..64u8)
            .map(|i| vec![0, 0, i, i, 1, 2, 3, 4, 5, 6, 7, 8])
            .collect();
        let src = stream(&t, &BC4_LANES, 1, &records);
        let mut dst = vec![0u8; 64 * 8];
        decode(4, &src, &mut dst, &t).unwrap();
        // Truncated.
        assert!(decode(4, &src[..src.len() / 2], &mut dst, &t).is_err());
        // Headers promising more payload than the stream holds. (Other corrupt
        // headers decode to garbage: the format has no redundancy.)
        let headers = [[0x30; 8], [0xff; 8]].concat();
        assert!(decode(4, &headers, &mut dst[..8], &t).is_err());
        assert!(decode(4, &[], &mut dst, &t).is_err());
        // Destination not a whole number of blocks, empty, more blocks than coded.
        assert!(decode(4, &src, &mut dst[..12], &t).is_err());
        assert!(decode(4, &src, &mut [], &t).is_err());
        assert!(decode(4, &src, &mut vec![0u8; 65 * 8], &t).is_err());
        // Unsupported formats, bad tables.
        assert!(decode(2, &src, &mut dst, &t).is_err());
        assert!(Tables::parse(&[0; 16]).is_err());
        let mut no_tiling = tables();
        no_tiling[0] = 1;
        assert!(Tables::parse(&no_tiling).is_err());
    }

    #[test]
    fn noise_never_panics() {
        let t = Tables::parse(&tables()).unwrap();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for round in 0..300 {
            let len = round * 7 % 900;
            let src: Vec<u8> = (0..len)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed as u8
                })
                .collect();
            for bc in [1, 3, 4, 5, 6, 7] {
                let mut dst = vec![0u8; 16 * (1 + round % 40)];
                let _ = decode(bc, &src, &mut dst, &t);
            }
        }
    }

    /// The window table finds the bucket a scan of the starts finds, for
    /// every slot of every model, in the shipped tables and in ours (whose
    /// buckets are wide) and in tables whose buckets are one slot wide.
    #[test]
    fn bucket_lookup_matches_a_scan_of_the_starts() {
        let mut narrow = tables();
        for m in 0..MODELS {
            // Buckets 1.. of one slot each where they fit; bucket 0 takes the rest.
            let used = m / 16 + 2;
            let rest = (1u32 << 16) - (1..used).map(|b| 1u32 << (b - 1)).sum::<u32>();
            for b in 0..used {
                let f = if b == 0 { rest } else { 1 };
                narrow[(m * BUCKETS + b) * 2..][..2].copy_from_slice(&(f as u16).to_le_bytes());
            }
        }
        for t in [
            Tables::builtin().unwrap(),
            Tables::parse(&tables()).unwrap(),
            Tables::parse(&narrow).unwrap(),
        ] {
            for model in 0..MODELS as u8 {
                let start = &t.start[usize::from(model)];
                for slot in 0..1u32 << 16 {
                    let scan = start[1..].iter().filter(|&&s| s <= slot).count();
                    assert_eq!(
                        bucket_of(&t, model, slot),
                        scan,
                        "model {model} slot {slot}"
                    );
                }
            }
        }
    }

    /// One rANS decode as first written: scan for the bucket, divide for the
    /// symbol, rebuild its frequency and start from the symbol.
    fn reference_decode(t: &Tables, model: u8, x: u32) -> (u8, u32) {
        let (freq, start) = (&t.freq[usize::from(model)], &t.start[usize::from(model)]);
        let slot = x & 0xffff;
        let b = start[1..BUCKETS].iter().filter(|&&s| s <= slot).count();
        let sym = match b {
            0 => 0,
            1 => 1,
            _ => (1u32 << (b - 1)) + (slot - start[b]) / freq[b],
        } as u8;
        let (f, c) = if sym == 0 {
            (freq[0] - 1, 1)
        } else {
            let k = (8 - sym.leading_zeros()) as usize;
            let f = freq[k];
            (
                f,
                ((u32::from(sym) - (1 << (k - 1))) * f + start[k]) & 0xffff,
            )
        };
        (
            sym,
            (x >> 16).wrapping_mul(f).wrapping_sub(c).wrapping_add(slot),
        )
    }

    /// A payload step decodes the symbol and state the first version did, for
    /// every model and slot of the shipped tables and ours, at assorted states.
    #[test]
    fn payload_step_matches_the_reference_decode() {
        for t in [
            Tables::builtin().unwrap(),
            Tables::parse(&tables()).unwrap(),
        ] {
            for model in 0..MODELS as u8 {
                for high in [0x100u32, 0x1234, 0xffff] {
                    for slot in 0..1u32 << 16 {
                        let x = high << 16 | slot;
                        if x <= LOW {
                            continue;
                        }
                        let mut lane = Lane {
                            phase: 3,
                            model,
                            x,
                            left: 1,
                            ..Default::default()
                        };
                        lane.step(&t).unwrap();
                        let (sym, next) = reference_decode(&t, model, x);
                        assert_eq!(
                            (lane.out, lane.x),
                            (Some(sym), next),
                            "model {model} x {x:#x}"
                        );
                    }
                }
            }
        }
    }

    /// Pseudo-random records that fit each lane's alphabet; BC7 keeps control
    /// code 0 (mode 6), the only one the synthetic tables define.
    fn random_records(widths: &[u8], per: usize, blocks: usize, bc7: bool) -> Vec<Vec<u8>> {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        (0..blocks)
            .map(|_| {
                let mut r: Vec<u8> = (0..widths.len() * per)
                    .map(|k| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let alphabet = 1u32 << (widths[k / per] + 1);
                        (seed as u32 % alphabet) as u8
                    })
                    .collect();
                if bc7 {
                    r[30] = 0;
                    r[31] = 0;
                }
                r
            })
            .collect()
    }

    /// The fast paths decode exactly what one lane step at a time does, on
    /// every format's lane layout, with short and long fragments.
    #[test]
    fn every_layout_round_trips_through_the_lanes() {
        let t = Tables::parse(&tables()).unwrap();
        let layouts: [(&[u8], usize); 6] = [
            (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
            (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
            (&BC4_LANES, 1),
            (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
            (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
            (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
        ];
        for (widths, per) in layouts {
            for blocks in [1, 2, 17, 300, 1000] {
                let records = random_records(widths, per, blocks, false);
                let src = stream(&t, widths, per, &records);
                let mut got = vec![0u8; records.concat().len()];
                let mut next = src.iter().copied();
                lanes(&t, widths, per, blocks, |_| next.next(), &mut got).unwrap();
                assert_eq!(got, records.concat(), "{widths:?} x{per}, {blocks} blocks");
            }
        }
    }

    /// Decode throughput on synthetic streams (no game data):
    /// `cargo test --release -p victory-formats bcpack_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn bcpack_throughput() {
        let t = Tables::parse(&tables()).unwrap();
        let cases: [(u8, &[u8], usize, usize); 6] = [
            (1, &[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1, 8),
            (3, &[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2, 16),
            (4, &BC4_LANES, 1, 8),
            (5, &[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2, 16),
            (6, &[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2, 16),
            (7, &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2, 16),
        ];
        for (bc, widths, per, block) in cases {
            // One fragment per lane holds at most 65792 bytes.
            let blocks = 1 << 14;
            let mut records = random_records(widths, per, blocks, bc == 7);
            if bc == 6 {
                for r in &mut records {
                    r[30] %= 14;
                }
            }
            let src = stream(&t, widths, per, &records);
            let mut dst = vec![0u8; blocks * block];
            decode(bc, &src, &mut dst, &t).unwrap();
            let runs = 40;
            let started = std::time::Instant::now();
            for _ in 0..runs {
                decode(bc, std::hint::black_box(&src), &mut dst, &t).unwrap();
            }
            let secs = started.elapsed().as_secs_f64() / f64::from(runs);
            // Also measure fast LaneEngine-only time to see the split.
            let mut rec_buf = [0u8; CHUNK_BLOCKS * 32];
            let t_lanes = std::time::Instant::now();
            for _ in 0..runs {
                let src_bb = std::hint::black_box(&src);
                if widths.len() == 12 && per == 1 {
                    let mut eng = LaneEngine::<12, 1>::new(&t, widths.try_into().unwrap());
                    for rem in (0..blocks).step_by(CHUNK_BLOCKS) {
                        let c = (blocks - rem).min(CHUNK_BLOCKS);
                        #[cfg(target_arch = "x86_64")]
                        if std::arch::is_x86_feature_detected!("avx512f")
                            && std::arch::is_x86_feature_detected!("avx512bw")
                            && std::arch::is_x86_feature_detected!("avx512vl")
                            && std::arch::is_x86_feature_detected!("avx512vbmi2")
                            && std::arch::is_x86_feature_detected!("avx2")
                            && std::arch::is_x86_feature_detected!("bmi2")
                            && std::arch::is_x86_feature_detected!("popcnt")
                        {
                            // SAFETY: runtime check confirmed AVX-512F/BW/VL/VBMI2 + AVX2 + BMI2 + POPCNT.
                            unsafe { eng.decode_chunk_avx512(&t, src_bb, c, &mut rec_buf).unwrap() };
                            continue;
                        }
                        #[cfg(target_arch = "x86_64")]
                        if std::arch::is_x86_feature_detected!("avx2")
                            && std::arch::is_x86_feature_detected!("bmi2")
                            && std::arch::is_x86_feature_detected!("popcnt")
                        {
                            // SAFETY: runtime check confirmed AVX2 + BMI2 + POPCNT.
                            unsafe { eng.decode_chunk_avx2(&t, src_bb, c, &mut rec_buf).unwrap() };
                            continue;
                        }
                        eng.decode_chunk_scalar(&t, src_bb, c, &mut rec_buf).unwrap();
                    }
                } else if widths.len() == 12 && per == 2 {
                    let mut eng = LaneEngine::<12, 2>::new(&t, widths.try_into().unwrap());
                    for rem in (0..blocks).step_by(CHUNK_BLOCKS) {
                        let c = (blocks - rem).min(CHUNK_BLOCKS);
                        #[cfg(target_arch = "x86_64")]
                        if std::arch::is_x86_feature_detected!("avx512f")
                            && std::arch::is_x86_feature_detected!("avx512bw")
                            && std::arch::is_x86_feature_detected!("avx512vl")
                            && std::arch::is_x86_feature_detected!("avx512vbmi2")
                            && std::arch::is_x86_feature_detected!("avx2")
                            && std::arch::is_x86_feature_detected!("bmi2")
                            && std::arch::is_x86_feature_detected!("popcnt")
                        {
                            // SAFETY: runtime check confirmed AVX-512F/BW/VL/VBMI2 + AVX2 + BMI2 + POPCNT.
                            unsafe { eng.decode_chunk_avx512(&t, src_bb, c, &mut rec_buf).unwrap() };
                            continue;
                        }
                        #[cfg(target_arch = "x86_64")]
                        if std::arch::is_x86_feature_detected!("avx2")
                            && std::arch::is_x86_feature_detected!("bmi2")
                            && std::arch::is_x86_feature_detected!("popcnt")
                        {
                            // SAFETY: runtime check confirmed AVX2 + BMI2 + POPCNT.
                            unsafe { eng.decode_chunk_avx2(&t, src_bb, c, &mut rec_buf).unwrap() };
                            continue;
                        }
                        eng.decode_chunk_scalar(&t, src_bb, c, &mut rec_buf).unwrap();
                    }
                } else {
                    let mut eng = LaneEngine::<16, 2>::new(&t, widths.try_into().unwrap());
                    for rem in (0..blocks).step_by(CHUNK_BLOCKS) {
                        let c = (blocks - rem).min(CHUNK_BLOCKS);
                        #[cfg(target_arch = "x86_64")]
                        if std::arch::is_x86_feature_detected!("avx512f")
                            && std::arch::is_x86_feature_detected!("avx512bw")
                            && std::arch::is_x86_feature_detected!("avx512vl")
                            && std::arch::is_x86_feature_detected!("avx512vbmi2")
                            && std::arch::is_x86_feature_detected!("avx2")
                            && std::arch::is_x86_feature_detected!("bmi2")
                            && std::arch::is_x86_feature_detected!("popcnt")
                        {
                            // SAFETY: runtime check confirmed AVX-512F/BW/VL/VBMI2 + AVX2 + BMI2 + POPCNT.
                            unsafe { eng.decode_chunk_avx512(&t, src_bb, c, &mut rec_buf).unwrap() };
                            continue;
                        }
                        #[cfg(target_arch = "x86_64")]
                        if std::arch::is_x86_feature_detected!("avx2")
                            && std::arch::is_x86_feature_detected!("bmi2")
                            && std::arch::is_x86_feature_detected!("popcnt")
                        {
                            // SAFETY: runtime check confirmed AVX2 + BMI2 + POPCNT.
                            unsafe { eng.decode_chunk_avx2(&t, src_bb, c, &mut rec_buf).unwrap() };
                            continue;
                        }
                        eng.decode_chunk_scalar(&t, src_bb, c, &mut rec_buf).unwrap();
                    }
                }
            }
            let lane_secs = t_lanes.elapsed().as_secs_f64() / f64::from(runs);
            // Also time small-mip (64 blocks = 32x32 BC texture) decode latency.
            let small_blocks = 64usize;
            let mut small_recs = random_records(widths, per, small_blocks, bc == 7);
            if bc == 6 {
                for r in &mut small_recs {
                    r[30] %= 14;
                }
            }
            let small_src = stream(&t, widths, per, &small_recs);
            let mut small_dst = vec![0u8; small_blocks * block];
            decode(bc, &small_src, &mut small_dst, &t).unwrap();
            let small_runs = 2000u32;
            let ts0 = std::time::Instant::now();
            for _ in 0..small_runs {
                decode(bc, std::hint::black_box(&small_src), &mut small_dst, &t).unwrap();
            }
            let small_ns = ts0.elapsed().as_secs_f64() * 1e9 / f64::from(small_runs) / small_blocks as f64;
            println!(
                "BC{bc}: {blocks} blocks, {:6.1} MB out/s, {:6.1} ns/block (lanes {:5.1} ns, block {:5.1} ns) | 64-blk: {:5.1} ns/blk",
                (blocks * block) as f64 / secs / 1e6,
                secs * 1e9 / blocks as f64,
                lane_secs * 1e9 / blocks as f64,
                (secs - lane_secs).max(0.0) * 1e9 / blocks as f64,
                small_ns,
            );
        }
        // Realistic mixed-mode BC7 benchmark across all valid builtin modes (0..=7, 1/2/3 subsets & rotations).
        {
            let tb = Tables::builtin().unwrap();
            let valid_ctrl7: Vec<u16> = (0..512u16)
                .filter(|&i| tb.ctrl7_info[usize::from(i)].ctrl != 0)
                .collect();
            let blocks = 1usize << 14;
            let mut records = random_records(&BC7_WIDTHS, 2, blocks, false);
            for (idx, r) in records.iter_mut().enumerate() {
                let code = valid_ctrl7[idx % valid_ctrl7.len()];
                r[30] = (code & 31) as u8;
                r[31] = ((code >> 5) & 15) as u8;
            }
            let src = multi_fragment_stream(&tb, &BC7_WIDTHS, 2, &records, 4096);
            let mut dst = vec![0u8; blocks * 16];
            decode(7, &src, &mut dst, &tb).unwrap();
            let runs = 40u32;
            let t0 = std::time::Instant::now();
            for _ in 0..runs {
                decode(7, std::hint::black_box(&src), &mut dst, &tb).unwrap();
            }
            let secs = t0.elapsed().as_secs_f64() / f64::from(runs);
            println!(
                "BC7-mix: {blocks} blocks, {:6.1} MB out/s, {:6.1} ns/block (all 8 builtin modes)",
                (blocks * 16) as f64 / secs / 1e6,
                secs * 1e9 / blocks as f64,
            );
        }
    }

    /// Compares with reference outputs made outside the repository:
    /// `VICTORY_BCPACK_TABLES` (the table file) and `VICTORY_BCPACK_CASES`, a
    /// directory of `<name>.bc<n>` packed chunks with `<name>.out` beside them.
    #[test]
    #[ignore = "needs the format tables and reference chunks"]
    fn reference_chunks() {
        let tables = std::env::var_os("VICTORY_BCPACK_TABLES").expect("VICTORY_BCPACK_TABLES");
        let cases = std::env::var_os("VICTORY_BCPACK_CASES").expect("VICTORY_BCPACK_CASES");
        let t = Tables::parse(&std::fs::read(tables).unwrap()).unwrap();
        let mut n = 0;
        for entry in std::fs::read_dir(cases).unwrap() {
            let path = entry.unwrap().path();
            let Some(bc) = path
                .extension()
                .and_then(|e| e.to_str()?.strip_prefix("bc")?.parse().ok())
            else {
                continue;
            };
            let want = std::fs::read(path.with_extension("out")).unwrap();
            let mut got = vec![0u8; want.len()];
            decode(bc, &std::fs::read(&path).unwrap(), &mut got, &t).unwrap();
            assert!(got == want, "{}", path.display());
            n += 1;
        }
        assert!(n > 0);
    }

    /// A dictionary entry stands in for a block the decoder made: a set with
    /// 0 index bits holds no indices, and pixel 0 is the anchor (top bit clear).
    #[test]
    fn bc7_dictionary_indices_line_up() {
        let t = Tables::builtin().unwrap();
        for (k, (_, ix)) in t.bc7.iter().enumerate() {
            let anchor = 0..1 << (ix.bits[0] - 1);
            let ok = (ix.bits[1] != 0 || ix.ix[1] == [0; 16]) && anchor.contains(&ix.ix[0][0]);
            assert!(ok, "entry {k}: {:?}", ix.ix);
        }
    }

    /// Reference rANS fragment encoder for ANY model in `Tables` (including
    /// skewed models from `Tables::builtin()`), with optional `reset` flag.
    fn fragment_with_model(
        t: &Tables,
        width: u8,
        shrink: u8,
        shape: u8,
        reset: bool,
        symbols: &[u8],
    ) -> Vec<u8> {
        let group = width - shrink;
        let model = usize::from(group * 16 + shape);
        let freq_t = &t.freq[model];
        let start_t = &t.start[model];
        let mut x = LOW;
        let mut bytes = Vec::new();
        for &s in symbols.iter().rev() {
            let (f, start) = if s == 0 {
                (freq_t[0] - 1, 1)
            } else {
                let b = (8 - s.leading_zeros()) as usize;
                let f = freq_t[b];
                (f, start_t[b] + (u32::from(s) - (1 << (b - 1))) * f)
            };
            while x >= (f << 16) {
                bytes.push(x as u8);
                x >>= 8;
            }
            x = ((x / f) << 16) + x % f + start;
        }
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.reverse();
        let mut header = (shrink << 6) | (shape & 15) | if reset { 0x10 } else { 0 };
        let mut out = Vec::with_capacity(bytes.len() + 3);
        if bytes.len() > 256 {
            header |= 0x20;
            let n = bytes.len() - 257;
            out.push(header);
            out.extend_from_slice(&[n as u8, (n >> 8) as u8]);
        } else {
            out.push(header);
            out.push((bytes.len() - 1) as u8);
        }
        out.extend(bytes);
        out
    }

    /// Multi-fragment stream encoder using real skewed models from `Tables::builtin()`.
    fn multi_fragment_stream(
        t: &Tables,
        widths: &[u8],
        per: usize,
        records: &[Vec<u8>],
        frag_syms: usize,
    ) -> Vec<u8> {
        let stride = widths.len() * per;
        let mut queues: Vec<std::collections::VecDeque<u8>> = (0..widths.len())
            .map(|j| {
                let syms: Vec<u8> = records
                    .iter()
                    .flat_map(|r| r[j * per..j * per + per].to_vec())
                    .collect();
                let mut bytes = Vec::new();
                for (fi, chunk) in syms.chunks(frag_syms).enumerate() {
                    let shape = ((j * 3 + fi * 5) & 15) as u8;
                    let is_last = (fi + 1) * frag_syms >= syms.len();
                    // Non-last fragments use `reset = true` so the next fragment starts from x = 0;
                    // the final fragment uses `reset = false` so x = 2^24 carries into the filler.
                    let reset = !is_last;
                    bytes.extend(fragment_with_model(t, widths[j], 0, shape, reset, chunk));
                }
                // Filler fragment parks the lane at 2^24.
                bytes.extend([0, 1, 0, 0]);
                bytes.into()
            })
            .collect();
        let mut out = Vec::new();
        let mut check = vec![0; records.len() * stride];
        let fetch = |j: usize| {
            let b = queues[j]
                .pop_front()
                .expect("a parked lane asked for input");
            out.push(b);
            Some(b)
        };
        lanes(t, widths, per, records.len(), fetch, &mut check).unwrap();
        assert_eq!(check, records.concat());
        out
    }

    /// Original scalar reference decoder (independent of the optimized paths)
    /// used to verify 100% bit-exact output across all formats and tables.
    fn reference_decode_stream(bc: u8, src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
        let (widths, per, block): (&[u8], usize, usize) = match bc {
            1 => (&BC1_WIDTHS, 1, 8),
            3 => (&BC3_WIDTHS, 2, 16),
            4 => (&BC4_WIDTHS, 1, 8),
            5 => (&BC5_WIDTHS, 2, 16),
            6 => (&BC6_WIDTHS, 2, 16),
            7 => (&BC7_WIDTHS, 2, 16),
            _ => return Err(Error("unsupported BC format")),
        };
        let blocks = dst.len() / block;
        let stride = widths.len() * per;
        let mut records = vec![0u8; blocks * stride];
        let mut next = src.iter().copied();
        lanes(t, widths, per, blocks, |_| next.next(), &mut records)?;

        let ref_interleave = |a: u8, b: u8| -> u8 {
            let spread = |v: u8| (0..4).fold(0u8, |acc, k| acc | ((v >> k) & 1) << (2 * k));
            spread(a) | (spread(b) << 1)
        };
        let ref_refs = |s: &[u8], paired: bool| -> (usize, usize) {
            let (d, ix) = if paired {
                (ref_interleave(s[0], s[1]), ref_interleave(s[2], s[3]))
            } else {
                (s[0], s[1])
            };
            let delta = (d >> 1) ^ (d & 1).wrapping_neg();
            (usize::from(ix.wrapping_add(delta)), usize::from(ix))
        };
        let ref_zz = |v: u8, bits: u32| -> u8 {
            let mask = ((1u32 << bits) - 1) as u8;
            ((v >> 1) ^ if v & 1 != 0 { mask } else { 0 }) & mask
        };
        let ref_nibbles = |b: u8, odd_first: bool| -> [i16; 2] {
            let half = |v: u8| (0..4).fold(0u8, |acc, k| acc | ((v >> (2 * k)) & 1) << k);
            let z = |u: u8| i16::from(u >> 1) ^ -i16::from(u & 1);
            let (even, odd) = (z(half(b)), z(half(b >> 1)));
            if odd_first { [odd, even] } else { [even, odd] }
        };
        let ref_add_index = |cur: i16, bits: u8, refv: i16, ref_bits: u8| -> i16 {
            let up = |v: i16, b: u8| {
                if b == 0 || b > 16 {
                    0u16
                } else {
                    (v as u16) << (16 - b)
                }
            };
            let sum = up(cur, bits).wrapping_add(up(refv, ref_bits)) as i16;
            if bits == 0 { 0 } else { sum >> (16 - bits) }
        };

        let out_blocks = dst.chunks_exact_mut(block);
        match bc {
            1 => {
                let mut hist = vec![Bc1State::default(); HISTORY];
                let zero = Bc1State::default();
                for (i, (s, blk)) in records.chunks_exact(stride).zip(out_blocks).enumerate() {
                    let (er_i, ir_i) = ref_refs(s, false);
                    let er = &pick(i, er_i, hist.as_slice().try_into().unwrap(), &t.bc1, &zero).ep;
                    let ir = &pick(i, ir_i, hist.as_slice().try_into().unwrap(), &t.bc1, &zero).ix;
                    let mut st = Bc1State::default();
                    for (k, b) in [5u32, 6, 5, 5, 6, 5].into_iter().enumerate() {
                        st.ep[k] = ref_zz(s[2 + k], b).wrapping_add(er[k]) & ((1u16 << b) - 1) as u8;
                    }
                    let q = unpack_quads(&t.rank1_quad, &s[8..12]);
                    for k in 0..16 {
                        st.ix[k] = q[k].wrapping_add(ir[k]) & 3;
                    }
                    hist[i % HISTORY] = st;
                    bc1_color_scalar(&st.ep, &st.ix, blk);
                }
            }
            3 => {
                let mut hist = vec![Bc3State::default(); HISTORY];
                let zero = Bc3State::default();
                for (i, (s, blk)) in records.chunks_exact(stride).zip(out_blocks).enumerate() {
                    let (er_i, ir_i) = ref_refs(s, true);
                    let er = &pick(i, er_i, hist.as_slice().try_into().unwrap(), &t.bc3, &zero).ep;
                    let ir = pick(i, ir_i, hist.as_slice().try_into().unwrap(), &t.bc3, &zero);
                    let raw = [
                        (s[14], 5u32),
                        (s[16], 6),
                        (s[18], 5),
                        (s[15], 5),
                        (s[17], 6),
                        (s[19], 5),
                        (s[4], 8),
                        (s[5], 8),
                    ];
                    let mut st = Bc3State::default();
                    for (k, (v, b)) in raw.into_iter().enumerate() {
                        st.ep[k] = ref_zz(v, b).wrapping_add(er[k]) & ((1u16 << b) - 1) as u8;
                    }
                    let pa = unpack_pairs16(&t.rank3a_pair, &s[6..14]);
                    let qc = unpack_quads(&t.rank3c_quad, &s[20..24]);
                    for k in 0..16 {
                        st.ix_a[k] = pa[k].wrapping_add(ir.ix_a[k]) & 7;
                        st.ix_c[k] = qc[k].wrapping_add(ir.ix_c[k]) & 3;
                    }
                    hist[i % HISTORY] = st;
                    bc4_alpha_scalar(st.ep[6], st.ep[7], &st.ix_a, &mut blk[..8]);
                    let ep6 = [st.ep[0], st.ep[1], st.ep[2], st.ep[3], st.ep[4], st.ep[5]];
                    bc1_color_scalar(&ep6, &st.ix_c, &mut blk[8..]);
                }
            }
            4 => {
                let mut hist = vec![Bc4State::default(); HISTORY];
                let zero = Bc4State::default();
                for (i, (s, blk)) in records.chunks_exact(stride).zip(out_blocks).enumerate() {
                    let (er_i, ir_i) = ref_refs(s, false);
                    let er = &pick(i, er_i, hist.as_slice().try_into().unwrap(), &t.bc4, &zero).ep;
                    let ir = &pick(i, ir_i, hist.as_slice().try_into().unwrap(), &t.bc4, &zero).ix;
                    let mut st = Bc4State::default();
                    st.ep[0] = ref_zz(s[2], 8).wrapping_add(er[0]);
                    st.ep[1] = ref_zz(s[3], 8).wrapping_add(er[1]);
                    let p4 = unpack_pairs16(&t.rank4_pair, &s[4..12]);
                    for k in 0..16 {
                        st.ix[k] = p4[k].wrapping_add(ir[k]) & 7;
                    }
                    hist[i % HISTORY] = st;
                    bc4_alpha_scalar(st.ep[0], st.ep[1], &st.ix, blk);
                }
            }
            5 => {
                let mut hist = vec![Bc5State::default(); HISTORY];
                let zero = Bc5State::default();
                for (i, (s, blk)) in records.chunks_exact(stride).zip(out_blocks).enumerate() {
                    let (er_i, ir_i) = ref_refs(s, true);
                    let er = &pick(i, er_i, hist.as_slice().try_into().unwrap(), &t.bc5, &zero).ep;
                    let ir = pick(i, ir_i, hist.as_slice().try_into().unwrap(), &t.bc5, &zero);
                    let mut st = Bc5State::default();
                    for k in 0..4 {
                        st.ep[k] = ref_zz(s[4 + k], 8).wrapping_add(er[k]);
                    }
                    let p0 = unpack_pairs16(&t.rank5_pair, &s[8..16]);
                    let p1 = unpack_pairs16(&t.rank5_pair, &s[16..24]);
                    for k in 0..16 {
                        st.ix_0[k] = p0[k].wrapping_add(ir.ix_0[k]) & 7;
                        st.ix_1[k] = p1[k].wrapping_add(ir.ix_1[k]) & 7;
                    }
                    hist[i % HISTORY] = st;
                    bc4_alpha_scalar(st.ep[0], st.ep[1], &st.ix_0, &mut blk[..8]);
                    bc4_alpha_scalar(st.ep[2], st.ep[3], &st.ix_1, &mut blk[8..]);
                }
            }
            6 => {
                let mut hist = vec![(Bc6Ep::default(), Bc6Ix::default()); HISTORY];
                let zero = (
                    Bc6Ep::default(),
                    Bc6Ix {
                        mode: 11,
                        bits: 4,
                        ..Default::default()
                    },
                );
                let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
                let wide = |a: u8, b: u8| {
                    (0..8).fold(0u16, |acc, k| {
                        acc | u16::from((a >> k) & 1) << (2 * k)
                            | u16::from((b >> k) & 1) << (2 * k + 1)
                    })
                };
                for (i, (s, blk)) in records.chunks_exact(stride).zip(out_blocks).enumerate() {
                    let (er_i, ir_i) = ref_refs(s, true);
                    let mode = s[30].wrapping_add(1);
                    if !(1..=14).contains(&mode) {
                        return Err(Error("BC6H mode out of range"));
                    }
                    let two = mode < 11;
                    let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
                    let e0 = [wide(s[4], s[5]), wide(s[6], s[7]), wide(s[8], s[9])].map(z);
                    let e1 = [wide(s[10], s[11]), wide(s[12], s[13]), wide(s[14], s[15])].map(z);
                    let (e2, e3) = if two {
                        (
                            [s[16], s[18], s[20]].map(|v| z(v.into())),
                            [s[17], s[19], s[21]].map(|v| z(v.into())),
                        )
                    } else {
                        (e0, e1)
                    };
                    let r = &pick(i, er_i, hist.as_slice().try_into().unwrap(), &t.bc6, &zero).0;
                    let mut ep = Bc6Ep::default();
                    let mask = |sh: u32| 0xffffu16 << sh;
                    for ((e, &rv), res) in ep.e[0].iter_mut().zip(&r.e[0]).zip(e0) {
                        *e = rv.wrapping_add(res << shift[0]) & mask(shift[0]);
                    }
                    for (k, res) in [e1, e2, e3].iter().enumerate().take(if two { 3 } else { 1 }) {
                        for c in 0..3 {
                            ep.e[k + 1][c] = r.e[k + 1][c].wrapping_add(res[c] << shift[1 + c])
                                & mask(shift[1 + c]);
                        }
                    }
                    if !two {
                        for c in 0..3 {
                            ep.e[2][c] = (ep.e[0][c] >> shift[0]) << shift[1];
                        }
                        ep.e[3] = ep.e[1];
                    }
                    let rx = &pick(i, ir_i, hist.as_slice().try_into().unwrap(), &t.bc6, &zero).1;
                    let bits = bc6_index_bits(mode);
                    let mut ix = Bc6Ix {
                        mode,
                        bits,
                        ..Default::default()
                    };
                    for k in 0..8 {
                        for (h, v) in ref_nibbles(s[22 + k], k < 6).into_iter().enumerate() {
                            let p = 2 * k + h;
                            ix.ix[p] = ref_add_index(v, bits, rx.ix[p], bc6_index_bits(rx.mode));
                        }
                    }
                    hist[i % HISTORY] = (ep, ix);
                    let field = |k: usize, c: usize| {
                        let sh = if k == 0 { shift[0] } else { shift[1 + c] };
                        u64::from((ep.e[k][c] ^ 0x8000) >> sh)
                    };
                    let mut w = Bits::default();
                    let (code, n) = BC6_CODE[usize::from(mode)];
                    w.put(code, n);
                    let part = s[31] & 31;
                    for run in BC6_LAYOUT[usize::from(mode)] {
                        if run.slot == 15 {
                            w.put(part.into(), 5);
                        } else {
                            w.put(
                                field(usize::from(run.slot >> 2), usize::from(run.slot & 3))
                                    >> run.first,
                                run.len.into(),
                            );
                        }
                    }
                    let anchor = if two { ANCHOR2[usize::from(part)] } else { 0 };
                    for (p, &v) in ix.ix.iter().enumerate() {
                        let short = p == 0 || p == usize::from(anchor);
                        let v = (v as u16).wrapping_add(1 << (bits - 1));
                        w.put(v.into(), u32::from(bits) - u32::from(short));
                    }
                    blk.copy_from_slice(&w.v.to_le_bytes());
                }
            }
            _ => {
                let mut hist = vec![(Bc7Ep::default(), Bc7Ix::default()); HISTORY];
                let zero = (Bc7Ep::default(), Bc7Ix::default());
                for (i, (s, blk)) in records.chunks_exact(stride).zip(out_blocks).enumerate() {
                    let (er_i, ir_i) = ref_refs(s, true);
                    let ctrl = t.ctrl7_info[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)].ctrl;
                    if ctrl == 0 {
                        return Err(Error("unused BC7 control code"));
                    }
                    let mode = usize::from(ctrl & 7);
                    let subsets = usize::from((ctrl & 0xff) >> 6);
                    let prec = bc7_precision(ctrl);
                    let three = subsets == 3;
                    let or0 = |v: u8| if three { 0 } else { v };
                    let if3 = |v: u8| if three { v } else { 0 };
                    let stored = [
                        [s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])],
                        [s[12], s[13], s[14], s[15], s[16], s[17], or0(s[18]), or0(s[19])],
                        [s[20], s[21], if3(s[10]), if3(s[11]), if3(s[18]), if3(s[19]), 0, 0],
                    ];
                    let r = &pick(i, er_i, hist.as_slice().try_into().unwrap(), &t.bc7, &zero).0;
                    let mut ep = Bc7Ep {
                        ctrl,
                        subsets: subsets as u8,
                        ..Default::default()
                    };
                    let common = subsets.min(usize::from((r.ctrl & 0xff) >> 6));
                    let columns = if prec[3] > 0 { 8 } else { 6 };
                    for c in 0..columns {
                        let p = prec[c / 2];
                        if p == 0 {
                            continue;
                        }
                        let mask = 0xffffu16 << (16 - p);
                        for (row, st) in stored.iter().enumerate().take(subsets) {
                            let v = st[c];
                            let residual =
                                (u16::from(v >> 1) ^ (v & 1).wrapping_neg() as i8 as u16) << (16 - p);
                            let base = r.rows[if row < common { row } else { 0 }][c] & mask;
                            ep.rows[row][c] = base.wrapping_add(residual);
                        }
                    }
                    let bits = BC7_INDEX[mode];
                    let rx = &pick(i, ir_i, hist.as_slice().try_into().unwrap(), &t.bc7, &zero).1;
                    let mut ix = Bc7Ix {
                        bits,
                        ..Default::default()
                    };
                    for (set, offsets) in [[22, 24, 26, 28], [12, 14, 16, 20]].into_iter().enumerate() {
                        if bits[set] == 0 {
                            continue;
                        }
                        for (k, o) in offsets.into_iter().enumerate() {
                            for (b, &byte) in s[o..o + 2].iter().enumerate() {
                                let pair = ref_nibbles(byte, k < 3);
                                for (h, &v) in pair.iter().enumerate() {
                                    let p = 4 * k + 2 * b + h;
                                    ix.ix[set][p] = ref_add_index(v, bits[set], rx.ix[set][p], rx.bits[set]);
                                }
                            }
                        }
                    }
                    hist[i % HISTORY] = (ep, ix);
                    let mut w = Bits::default();
                    let mode_u16 = ctrl & 7;
                    let part = usize::from((ctrl >> 8) & 63);
                    let rot = usize::from((ctrl >> 3) & 3);
                    w.put(1 << mode_u16, u32::from(mode_u16) + 1);
                    match mode_u16 {
                        0 => w.put(part as u64, 4),
                        1 | 2 | 3 | 7 => w.put(part as u64, 6),
                        4 => {
                            w.put(rot as u64, 2);
                            w.put(u64::from((ctrl >> 5) & 1), 1);
                        }
                        5 => w.put(rot as u64, 2),
                        _ => {}
                    }
                    let ends = 2 * subsets;
                    let field = |row: usize, col: usize, p: u8| u64::from(ep.rows[row][col] >> (16 - p));
                    let mut order = [0, 1, 2, 3];
                    if rot != 0 {
                        order.swap(3, rot - 1);
                    }
                    for ch in order {
                        let p = prec[ch];
                        if p == 0 {
                            continue;
                        }
                        let drop = u32::from(ch == 0 && pbits(mode_u16));
                        for e in 0..ends {
                            w.put(field(e / 2, 2 * ch + e % 2, p) >> drop, u32::from(p) - drop);
                        }
                    }
                    match mode_u16 {
                        1 => (0..subsets).for_each(|row| w.put(field(row, 0, prec[0]) & 1, 1)),
                        m if pbits(m) => (0..ends).for_each(|e| w.put(field(e / 2, e % 2, prec[0]) & 1, 1)),
                        _ => {}
                    }
                    let anchors: &[u8] = match subsets {
                        2 => &[0, ANCHOR2[part]],
                        3 => &[0, ANCHOR3A[part], ANCHOR3B[part]],
                        _ => &[0],
                    };
                    let mut indices = |set: usize| {
                        let bits = ix.bits[set];
                        for (p, &v) in ix.ix[set].iter().enumerate() {
                            let n = u32::from(bits) - u32::from(anchors.contains(&(p as u8)));
                            w.put(u64::from(v as u16), n);
                        }
                    };
                    match mode_u16 {
                        4 => {
                            indices(1);
                            indices(0);
                        }
                        5 => {
                            indices(0);
                            indices(1);
                        }
                        _ => indices(0),
                    }
                    blk.copy_from_slice(&w.v.to_le_bytes());
                }
            }
        }
        Ok(())
    }

    /// Exhaustive bit-exact regression test comparing `decode` (AVX2+BMI2),
    /// `decode_scalar`, and `decode_batch` against the reference decoder across
    /// all 6 formats (`BC1`, `BC3`, `BC4`, `BC5`, `BC6H` modes 1-14, `BC7` all
    /// valid builtin modes 0-7 with 1/2/3 subsets, rotations, p-bits, and real
    /// dictionaries) using the shipped `Tables::builtin()` with multiple
    /// skewed fragments per lane.
    #[test]
    fn optimized_decode_matches_reference_all_formats_and_builtin_tables() {
        let t = Tables::builtin().unwrap();
        let valid_ctrl7: Vec<u16> = (0..512u16)
            .filter(|&i| t.ctrl7_info[usize::from(i)].ctrl != 0)
            .collect();
        assert!(!valid_ctrl7.is_empty());

        let formats: [(u8, &[u8], usize, usize); 6] = [
            (1, &BC1_WIDTHS, 1, 8),
            (3, &BC3_WIDTHS, 2, 16),
            (4, &BC4_WIDTHS, 1, 8),
            (5, &BC5_WIDTHS, 2, 16),
            (6, &BC6_WIDTHS, 2, 16),
            (7, &BC7_WIDTHS, 2, 16),
        ];

        let mut batch_inputs: Vec<(u8, Vec<u8>, Vec<u8>)> = Vec::new();
        for (bc, widths, per, block) in formats {
            for (blocks, frag_syms) in [(1, 8), (37, 13), (320, 97), (600, 311)] {
                let mut records = random_records(widths, per, blocks, false);
                if bc == 6 {
                    for (idx, r) in records.iter_mut().enumerate() {
                        r[30] = (idx % 14) as u8;
                    }
                } else if bc == 7 {
                    for (idx, r) in records.iter_mut().enumerate() {
                        let code = valid_ctrl7[idx % valid_ctrl7.len()];
                        r[30] = (code & 31) as u8;
                        r[31] = ((code >> 5) & 15) as u8;
                    }
                }
                let src = multi_fragment_stream(&t, widths, per, &records, frag_syms);
                let mut expected = vec![0u8; blocks * block];
                reference_decode_stream(bc, &src, &mut expected, &t).unwrap();

                let mut got_fast = vec![0u8; blocks * block];
                decode(bc, &src, &mut got_fast, &t).unwrap();
                assert_eq!(
                    got_fast, expected,
                    "fast decode mismatch for BC{bc}, {blocks} blocks, frag {frag_syms}"
                );

                let mut got_scalar = vec![0u8; blocks * block];
                decode_scalar(bc, &src, &mut got_scalar, &t).unwrap();
                assert_eq!(
                    got_scalar, expected,
                    "scalar decode mismatch for BC{bc}, {blocks} blocks, frag {frag_syms}"
                );

                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("bmi2")
                    && std::arch::is_x86_feature_detected!("popcnt")
                {
                    let mut got_avx2 = vec![0u8; blocks * block];
                    // SAFETY: runtime check confirmed AVX2 + BMI2 + POPCNT.
                    unsafe { decode_avx2_bmi2(bc, &src, &mut got_avx2, &t).unwrap() };
                    assert_eq!(
                        got_avx2, expected,
                        "AVX2 decode mismatch for BC{bc}, {blocks} blocks, frag {frag_syms}"
                    );
                }

                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                    && std::arch::is_x86_feature_detected!("avx512vbmi2")
                    && std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("bmi2")
                    && std::arch::is_x86_feature_detected!("popcnt")
                {
                    let mut got_avx512 = vec![0u8; blocks * block];
                    // SAFETY: runtime check confirmed AVX-512F/BW/VL/VBMI2 + AVX2 + BMI2 + POPCNT.
                    unsafe { decode_avx512(bc, &src, &mut got_avx512, &t).unwrap() };
                    assert_eq!(
                        got_avx512, expected,
                        "AVX-512 decode mismatch for BC{bc}, {blocks} blocks, frag {frag_syms}"
                    );
                }

                if blocks == 320 || (bc == 7 && blocks == 600) || (bc == 1 && blocks == 1) {
                    batch_inputs.push((bc, src, expected));
                }
            }
        }

        // Verify parallel `decode_batch` across uneven mixed-size jobs (1 to 600 blocks).
        let mut outputs: Vec<Vec<u8>> = batch_inputs
            .iter()
            .map(|(_, _, exp)| vec![0u8; exp.len()])
            .collect();
        let mut jobs: Vec<(u8, &[u8], &mut [u8])> = batch_inputs
            .iter()
            .zip(&mut outputs)
            .map(|((bc, src, _), dst)| (*bc, src.as_slice(), dst.as_mut_slice()))
            .collect();
        decode_batch(&mut jobs, &t, 6).unwrap();
        for ((bc, _, exp), got) in batch_inputs.iter().zip(&outputs) {
            assert_eq!(got, exp, "decode_batch mismatch for BC{bc}");
        }
    }

    /// Exhaustively verifies the AVX-512 SoA threshold classifier and 31-bit
    /// reciprocal division across every slot `0..65536` of every model `0..128`
    /// in `Tables::builtin()`.
    #[test]
    fn avx512_model_tables_match_reference_all_128_models_all_65536_slots() {
        let t = Tables::builtin().unwrap();
        for m in 0..MODELS {
            let model = &t.models[m];
            let freq = &t.freq[m];
            let start = &t.start[m];
            for slot in 0..65536u32 {
                let b_ref = bucket_of(&t, m as u8, slot);
                let mut b_soa = 0usize;
                for k in 0..(BUCKETS - 1) {
                    if slot > u32::from(model.thresh16[k]) {
                        b_soa += 1;
                    }
                }
                assert_eq!(b_soa, b_ref, "model {m} slot {slot} bucket mismatch");
                let e_start = if b_soa == 0 {
                    1u32
                } else {
                    u32::from(model.ent_start16[b_soa - 1])
                };
                let e_freq = u32::from(model.ent_freq16[b_soa]);
                let e_recip = if b_soa < 2 {
                    0u32
                } else {
                    model.ent_recip31[b_soa - 2]
                };
                let sym_base = if b_soa == 0 { 0u32 } else { 1u32 << (b_soa - 1) };
                let offset = slot.wrapping_sub(e_start);
                let q = ((u64::from(offset) * u64::from(e_recip)) >> 31) as u32;
                let sym_soa = sym_base + q;
                let (sym_ref, f_ref, rem_ref) = if b_ref == 0 {
                    (0u32, freq[0] - 1, slot.wrapping_sub(1))
                } else {
                    let off = slot - start[b_ref];
                    let q_ref = off / freq[b_ref];
                    ((1u32 << (b_ref - 1)) + q_ref, freq[b_ref], off - q_ref * freq[b_ref])
                };
                assert_eq!(sym_soa, sym_ref, "model {m} slot {slot} sym mismatch");
                assert_eq!(e_freq, f_ref, "model {m} slot {slot} freq mismatch");
                // Check `(H - q) * f + offset == H * f + rem` for representative H = 0x0101.
                let h = 0x0101u32;
                let x_soa = h.wrapping_sub(q).wrapping_mul(e_freq).wrapping_add(offset);
                let x_ref = h.wrapping_mul(f_ref).wrapping_add(rem_ref);
                assert_eq!(x_soa, x_ref, "model {m} slot {slot} state mismatch");
            }
        }
    }

    /// Wave 3 regression test verifying:
    /// 1. Thread-local `SCRATCH` history reuse across back-to-back streams never leaks stale
    ///    history slots (even when `ep_ref`/`ix_ref` points before block 0) across all 6 formats;
    /// 2. All 14 BC6H specialized compile-time modes (`0..=13`) match `reference_decode_stream`
    ///    byte-for-byte across scalar, AVX2+BMI2, and AVX-512 paths.
    #[test]
    fn wave3_scratch_reuse_and_all_bc6_modes_match_reference() {
        let t = Tables::builtin().unwrap();
        let valid_ctrl7: Vec<u16> = (0..512u16)
            .filter(|&i| t.ctrl7_info[usize::from(i)].ctrl != 0)
            .collect();
        let formats: [(u8, &[u8], usize, usize); 6] = [
            (1, &BC1_WIDTHS, 1, 8),
            (3, &BC3_WIDTHS, 2, 16),
            (4, &BC4_WIDTHS, 1, 8),
            (5, &BC5_WIDTHS, 2, 16),
            (6, &BC6_WIDTHS, 2, 16),
            (7, &BC7_WIDTHS, 2, 16),
        ];

        for (bc, widths, per, block) in formats {
            // Step A: Poison every single slot `0..256` of thread-local `SCRATCH` with a 512-block stream.
            let mut poison_rec = random_records(widths, per, 512, false);
            if bc == 6 {
                for (i, r) in poison_rec.iter_mut().enumerate() {
                    r[30] = (i % 14) as u8;
                }
            } else if bc == 7 {
                for (i, r) in poison_rec.iter_mut().enumerate() {
                    let code = valid_ctrl7[i % valid_ctrl7.len()];
                    r[30] = (code & 31) as u8;
                    r[31] = ((code >> 5) & 15) as u8;
                }
            }
            let poison_src = multi_fragment_stream(&t, widths, per, &poison_rec, 127);
            let mut poison_dst = vec![0u8; 512 * block];
            decode(bc, &poison_src, &mut poison_dst, &t).unwrap();

            // Step B: Immediately decode small & medium streams on the SAME thread whose initial blocks
            // deliberately reference history slots before block 0 (must resolve to `zero`, never stale `SCRATCH`!).
            for blocks in [1usize, 17, 64, 255, 300] {
                let mut records = random_records(widths, per, blocks, false);
                for (i, r) in records.iter_mut().enumerate() {
                    // Force early blocks to reference history distances > i (must pick `zero`!).
                    if i < 16 {
                        if per == 1 {
                            r[0] = (i as u8) + 3;
                            r[1] = 200;
                        } else {
                            let ep_r = (i + 5) as u8;
                            let ix_r = 210u8;
                            r[0] = ep_r & 0xf;
                            r[1] = ep_r >> 4;
                            r[2] = ix_r & 0xf;
                            r[3] = ix_r >> 4;
                        }
                    }
                    if bc == 6 {
                        r[30] = ((i * 5 + blocks) % 14) as u8;
                    } else if bc == 7 {
                        let code = valid_ctrl7[(i * 7 + blocks) % valid_ctrl7.len()];
                        r[30] = (code & 31) as u8;
                        r[31] = ((code >> 5) & 15) as u8;
                    }
                }
                let src = multi_fragment_stream(&t, widths, per, &records, 41);
                let mut expected = vec![0u8; blocks * block];
                reference_decode_stream(bc, &src, &mut expected, &t).unwrap();

                let mut got_fast = vec![0u8; blocks * block];
                decode(bc, &src, &mut got_fast, &t).unwrap();
                assert_eq!(got_fast, expected, "SCRATCH reuse fast mismatch BC{bc} blocks={blocks}");

                let mut got_scalar = vec![0u8; blocks * block];
                decode_scalar(bc, &src, &mut got_scalar, &t).unwrap();
                assert_eq!(got_scalar, expected, "SCRATCH reuse scalar mismatch BC{bc} blocks={blocks}");

                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("bmi2")
                    && std::arch::is_x86_feature_detected!("popcnt")
                {
                    let mut got_avx2 = vec![0u8; blocks * block];
                    // SAFETY: runtime check confirmed AVX2 + BMI2 + POPCNT.
                    unsafe { decode_avx2_bmi2(bc, &src, &mut got_avx2, &t).unwrap() };
                    assert_eq!(got_avx2, expected, "SCRATCH reuse avx2 mismatch BC{bc} blocks={blocks}");
                }

                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                    && std::arch::is_x86_feature_detected!("avx512vbmi2")
                    && std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("bmi2")
                    && std::arch::is_x86_feature_detected!("popcnt")
                {
                    let mut got_avx512 = vec![0u8; blocks * block];
                    // SAFETY: runtime check confirmed AVX-512F/BW/VL/VBMI2 + AVX2 + BMI2 + POPCNT.
                    unsafe { decode_avx512(bc, &src, &mut got_avx512, &t).unwrap() };
                    assert_eq!(got_avx512, expected, "SCRATCH reuse avx512 mismatch BC{bc} blocks={blocks}");
                }
            }
        }

        // Dedicated per-mode BC6H sweep covering every single compile-time specialized mode `0..=13`.
        for mode in 0..14u8 {
            let mut records = random_records(&BC6_WIDTHS, 2, 128, false);
            for r in &mut records {
                r[30] = mode;
            }
            let src = multi_fragment_stream(&t, &BC6_WIDTHS, 2, &records, 37);
            let mut expected = vec![0u8; 128 * 16];
            reference_decode_stream(6, &src, &mut expected, &t).unwrap();

            let mut got_fast = vec![0u8; 128 * 16];
            decode(6, &src, &mut got_fast, &t).unwrap();
            assert_eq!(got_fast, expected, "BC6H mode {mode} fast mismatch");

            let mut got_scalar = vec![0u8; 128 * 16];
            decode_scalar(6, &src, &mut got_scalar, &t).unwrap();
            assert_eq!(got_scalar, expected, "BC6H mode {mode} scalar mismatch");
        }
    }

    /// Wave 4 bit-exact regression test verifying:
    /// 1. Packed `Model::ent_sf32` matches `(ent_freq16 << 16) | ent_start16` across all 128 models;
    /// 2. Zero-LUT BMI2 `references_paired_bmi2`, `load_nibbles_u64_bmi2`, branchless
    ///    `add_indices_16_avx2_reg` (explicitly testing `ref_bits == 0`, `1..=4`, `16`, `20`),
    ///    and `pack_indices_bmi2_avx512` match scalar reference identically;
    /// 3. Branchless AVX-512VBMI + BITALG `unpack_bc6_chunk_avx512` (all 14 modes) and
    ///    `unpack_bc7_chunk_avx512` (ALL 512 control codes, 1/2/3 subsets, rotations, p-bits,
    ///    and cross-subset history references) match `unpack_bc*_chunk_avx2` and
    ///    `reference_decode_stream` byte-for-byte.
    #[test]
    fn wave4_avx512_bc6_bc7_pack_bmi2_helpers_and_packed_ent_sf_match_reference() {
        let t = Tables::builtin().unwrap();

        // 1. Packed `ent_sf32` matches `(entries[b].freq << 16) | entries[b].start` for all 128 models.
        for (mi, model) in t.models.iter().enumerate() {
            for b in 0..BUCKETS {
                let ent = model.entries[b];
                let expected = (u32::from(ent.freq) << 16) | ent.start;
                assert_eq!(
                    model.ent_sf32[b], expected,
                    "ent_sf32 mismatch model={mi} bucket={b}"
                );
            }
        }

        // 2. BMI2 paired references, zero-LUT nibble unpack, branchless `add_indices_16_avx2_reg`,
        //    and AVX-512 `pack_indices_bmi2_avx512` match scalar across edge cases.
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi2")
        {
            let mut rng = 0x51a7_9c3d_beef_4321u64;
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            for round in 0..500usize {
                let mut rec = [0u8; 32];
                for chunk in rec.as_chunks_mut::<8>().0 {
                    *chunk = next_u64().to_le_bytes();
                }
                // SAFETY: runtime check confirmed AVX2 + BMI2.
                let got_ref = unsafe { references_paired_bmi2(&rec) };
                assert_eq!(got_ref, references(&rec, true), "references_paired_bmi2 round={round}");

                let raw = (rec[22..30]).try_into().map(u64::from_le_bytes).unwrap();
                // SAFETY: runtime check confirmed AVX2 + BMI2.
                let got_nib = unsafe {
                    let v = load_nibbles_u64_bmi2(raw);
                    let mut arr = [0i16; 16];
                    std::arch::x86_64::_mm256_storeu_si256(arr.as_mut_ptr().cast(), v);
                    arr
                };
                let exp_nib = unpack_bc7_nibbles(&rec, [22, 24, 26, 28]);
                assert_eq!(got_nib, exp_nib, "load_nibbles_u64_bmi2 round={round}");

                let mut refv = [0i16; 16];
                for slot in &mut refv {
                    *slot = ((next_u64() & 0xf) as i16) - 8;
                }
                for bits in 2..=4u8 {
                    let mask = ((1u64 << (bits * 4)) - 1) * 0x0001_0001_0001_0001u64;
                    let pext_mask = match bits {
                        2 => 0x3333_3333_3333_3333u64,
                        3 => 0x7777_7777_7777_7777u64,
                        _ => 0xffff_ffff_ffff_ffffu64,
                    } & (mask | 0x3333_3333_3333_3333u64);
                    for ref_bits in [0u8, 1, 2, 3, 4, 16, 20] {
                        let mut exp_ix = [0i16; 16];
                        add_indices_16_scalar(&exp_nib, bits, &refv, ref_bits, &mut exp_ix);
                        // SAFETY: runtime check confirmed AVX2 + BMI2.
                        let (got_ix, got_pack2) = unsafe {
                            let cur_v = load_nibbles_u64_bmi2(raw);
                            let res_v = add_indices_16_avx2_reg(cur_v, bits, &refv, ref_bits);
                            let mut arr = [0i16; 16];
                            std::arch::x86_64::_mm256_storeu_si256(arr.as_mut_ptr().cast(), res_v);
                            (arr, pack_indices_bmi2(res_v, pext_mask))
                        };
                        assert_eq!(
                            got_ix, exp_ix,
                            "add_indices_16_avx2_reg bits={bits} ref_bits={ref_bits} round={round}"
                        );
                        if std::arch::is_x86_feature_detected!("avx512f")
                            && std::arch::is_x86_feature_detected!("avx512bw")
                            && std::arch::is_x86_feature_detected!("avx512vl")
                        {
                            // SAFETY: runtime check confirmed AVX-512F/BW/VL + AVX2 + BMI2.
                            let got_pack512 = unsafe {
                                let cur_v = load_nibbles_u64_bmi2(raw);
                                let res_v = add_indices_16_avx2_reg(cur_v, bits, &refv, ref_bits);
                                pack_indices_bmi2_avx512(res_v, pext_mask)
                            };
                            assert_eq!(
                                got_pack512, got_pack2,
                                "pack_indices_bmi2_avx512 bits={bits} ref_bits={ref_bits}"
                            );
                        }
                    }
                }
            }
        }

        // 3. Exhaustive BC7 (all valid control codes + cross-subset refs) and BC6H (all 14 modes)
        //    verifying AVX-512VBMI+BITALG unpackers directly against AVX2 unpackers and reference.
        let valid_ctrl7: Vec<u16> = (0..512u16)
            .filter(|&i| t.ctrl7_info[usize::from(i)].ctrl != 0)
            .collect();
        let mut bc7_records = random_records(&BC7_WIDTHS, 2, valid_ctrl7.len() * 2, false);
        for (i, r) in bc7_records.iter_mut().enumerate() {
            // Alternate across all valid control codes to stress cross-subset refs (1<->2<->3).
            let code = valid_ctrl7[(i * 13 + (i >> 3)) % valid_ctrl7.len()];
            r[30] = (code & 31) as u8;
            r[31] = ((code >> 5) & 15) as u8;
        }
        let bc7_src = multi_fragment_stream(&t, &BC7_WIDTHS, 2, &bc7_records, 61);
        let mut bc7_ref = vec![0u8; bc7_records.len() * 16];
        reference_decode_stream(7, &bc7_src, &mut bc7_ref, &t).unwrap();

        let mut bc7_fast = vec![0u8; bc7_records.len() * 16];
        decode(7, &bc7_src, &mut bc7_fast, &t).unwrap();
        assert_eq!(bc7_fast, bc7_ref, "Wave 4 BC7 all-ctrl fast mismatch");

        let mut bc6_records = random_records(&BC6_WIDTHS, 2, 14 * 32, false);
        for (i, r) in bc6_records.iter_mut().enumerate() {
            r[30] = ((i * 5 + (i / 14)) % 14) as u8;
        }
        let bc6_src = multi_fragment_stream(&t, &BC6_WIDTHS, 2, &bc6_records, 59);
        let mut bc6_ref = vec![0u8; bc6_records.len() * 16];
        reference_decode_stream(6, &bc6_src, &mut bc6_ref, &t).unwrap();

        let mut bc6_fast = vec![0u8; bc6_records.len() * 16];
        decode(6, &bc6_src, &mut bc6_fast, &t).unwrap();
        assert_eq!(bc6_fast, bc6_ref, "Wave 4 BC6H mixed-mode fast mismatch");

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
            && std::arch::is_x86_feature_detected!("avx512bitalg")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi2")
        {
            let flat7: Vec<u8> = bc7_records.iter().flat_map(|r| r.iter().copied()).collect();
            let mut hist_a = [(Bc7Ep::default(), Bc7Ix::default()); HISTORY];
            let mut hist_b = [(Bc7Ep::default(), Bc7Ix::default()); HISTORY];
            let zero7 = (Bc7Ep::default(), Bc7Ix::default());
            let mut out_avx2 = vec![0u8; bc7_records.len() * 16];
            let mut out_avx512 = vec![0u8; bc7_records.len() * 16];
            // SAFETY: runtime check confirmed AVX-512F/BW/VL/VBMI/BITALG + AVX2 + BMI2.
            unsafe {
                unpack_bc7_chunk_avx2(&flat7, bc7_records.len(), 0, &mut hist_a, &zero7, &t, &mut out_avx2)
                    .unwrap();
                unpack_bc7_chunk_avx512(
                    &flat7,
                    bc7_records.len(),
                    0,
                    &mut hist_b,
                    &zero7,
                    &t,
                    &mut out_avx512,
                )
                .unwrap();
            }
            assert_eq!(out_avx512, out_avx2, "unpack_bc7_chunk_avx512 vs avx2 mismatch");
            assert_eq!(out_avx512, bc7_ref, "unpack_bc7_chunk_avx512 vs ref mismatch");

            let flat6: Vec<u8> = bc6_records.iter().flat_map(|r| r.iter().copied()).collect();
            let mut hist6_a = [(Bc6Ep::default(), Bc6Ix::default()); HISTORY];
            let mut hist6_b = [(Bc6Ep::default(), Bc6Ix::default()); HISTORY];
            let zero6 = (Bc6Ep::default(), Bc6Ix::default());
            let mut out6_avx2 = vec![0u8; bc6_records.len() * 16];
            let mut out6_avx512 = vec![0u8; bc6_records.len() * 16];
            // SAFETY: runtime check confirmed AVX-512F/BW/VL/VBMI/BITALG + AVX2 + BMI2.
            unsafe {
                unpack_bc6_chunk_avx2(
                    &flat6,
                    bc6_records.len(),
                    0,
                    &mut hist6_a,
                    &zero6,
                    &t,
                    &mut out6_avx2,
                )
                .unwrap();
                unpack_bc6_chunk_avx512(
                    &flat6,
                    bc6_records.len(),
                    0,
                    &mut hist6_b,
                    &zero6,
                    &t,
                    &mut out6_avx512,
                )
                .unwrap();
            }
            assert_eq!(out6_avx512, out6_avx2, "unpack_bc6_chunk_avx512 vs avx2 mismatch");
            assert_eq!(out6_avx512, bc6_ref, "unpack_bc6_chunk_avx512 vs ref mismatch");
        }
    }
}
