//! XMA2, the console's hardware audio codec: mono or stereo WMA Pro frames of
//! 512 samples per channel, packed into 2048-byte packets.
//!
//! A packet starts with a 32-bit header (MSB first): the number of frames
//! that begin in it (6 bits), the number of bits that finish the previous
//! frame before the first new one (15), metadata (3) and how many packets of
//! other streams follow before this stream's next packet (8). Every frame
//! starts with its length in bits (15) and ends with a "more frames" bit.
//!
//! The frame decoder follows FFmpeg's `wmaprodec.c` (LGPL-2.1-or-later, used
//! under GPL-3.0-or-later) restricted to what XMA needs: at most two
//! channels, four subframe sizes (512 down to 128), no LFE channel.

mod tables;

use std::sync::OnceLock;

use tables::*;

pub const PACKET_BYTES: usize = 2048;
const PACKET_BITS: usize = PACKET_BYTES * 8;
const HEADER_BITS: usize = 32;
/// Samples per channel in one frame.
pub const FRAME_SAMPLES: usize = 512;
/// Samples per channel in one subframe, the unit of skips and loop ends.
pub const SUBFRAME_SAMPLES: usize = 128;
const LENGTH_BITS: u32 = 15;
/// 512 >> 2: the smallest subframe.
const MIN_SUBFRAME: usize = SUBFRAME_SAMPLES;
const BLOCK_SIZES: usize = 3;
const MAX_BANDS: usize = 29;
const MAX_SUBFRAMES: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "XMA: {}", self.0)
    }
}

impl std::error::Error for Error {}

// Packets.

/// A packet's header fields.
#[derive(Debug, Clone, Copy)]
pub struct Packet {
    pub frames: u32,
    pub first_frame_bit: u32,
    pub skip: u32,
}

pub fn packet(data: &[u8], index: usize) -> Option<Packet> {
    let start = index.checked_mul(PACKET_BYTES)?;
    let b = data.get(start..)?.get(..4)?;
    let h = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
    Some(Packet {
        frames: h >> 26,
        first_frame_bit: (h >> 11) & 0x7fff,
        skip: h & 0xff,
    })
}

/// One frame's bits gathered out of its packets.
#[derive(Debug, Clone)]
pub struct Frame {
    /// The frame from its length field on, MSB first.
    pub data: Vec<u8>,
    pub bits: usize,
    /// Bit offset in the buffer where it starts, and where the next frame
    /// starts (`None` when the buffer has no further frame).
    pub start: usize,
    pub next: Option<usize>,
}

/// Metadata for a frame read into a caller-owned buffer by [`read_frame_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameMeta {
    pub bits: usize,
    pub start: usize,
    pub next: Option<usize>,
}

/// Bit positions in a buffer of packets, skipping each packet's header and
/// the packets of other streams.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    #[inline]
    fn bit(&mut self) -> Option<u32> {
        if self.pos.is_multiple_of(PACKET_BITS) {
            // Leaving a packet: jump over the other streams' packets.
            let previous = self.pos / PACKET_BITS;
            if previous > 0 {
                let skip = packet(self.data, previous - 1)?.skip as usize;
                self.pos = (previous + skip) * PACKET_BITS;
            }
            self.pos += HEADER_BITS;
        }
        let byte = *self.data.get(self.pos >> 3)?;
        let bit = (byte >> (7 - (self.pos & 7))) & 1;
        self.pos += 1;
        Some(bit as u32)
    }

    #[inline]
    fn bits(&mut self, n: u32) -> Option<u32> {
        let in_packet = self.pos % PACKET_BITS;
        if n > 0 && n <= 24 && in_packet > 0 && in_packet + n as usize <= PACKET_BITS {
            let at = self.pos >> 3;
            let shift = (self.pos & 7) as u32;
            let bytes_needed = ((shift + n + 7) >> 3) as usize;
            if at + bytes_needed <= self.data.len() {
                let mut raw = 0u32;
                for i in 0..bytes_needed {
                    // SAFETY: `at + bytes_needed <= self.data.len()`.
                    raw = (raw << 8) | u32::from(unsafe { *self.data.get_unchecked(at + i) });
                }
                let total_bits = (bytes_needed as u32) * 8;
                let v = (raw >> (total_bits - shift - n)) & ((1u32 << n) - 1);
                self.pos += n as usize;
                return Some(v);
            }
        }
        (0..n).try_fold(0, |v, _| Some(v << 1 | self.bit()?))
    }

    /// A payload byte, MSB first. At a packet edge the individual bits
    /// may be separated by a header and other streams' packets.
    #[inline]
    fn byte(&mut self) -> Option<u8> {
        let in_packet = self.pos % PACKET_BITS;
        if in_packet == 0 || in_packet > PACKET_BITS - 8 {
            return self.bits(8).map(|v| v as u8);
        }
        let at = self.pos >> 3;
        let shift = self.pos & 7;
        let first = *self.data.get(at)?;
        let byte = if shift == 0 {
            first
        } else {
            (first << shift) | (self.data.get(at + 1)? >> (8 - shift))
        };
        self.pos += 8;
        Some(byte)
    }

    /// Bulk-copies `total_bytes` payload bytes into `out`, using wide unaligned
    /// reads within each packet and falling back to [`Cursor::byte`] only at
    /// packet edges.
    fn copy_bytes(&mut self, mut total_bytes: usize, out: &mut Vec<u8>) -> Option<()> {
        while total_bytes > 0 {
            let in_packet = self.pos % PACKET_BITS;
            if in_packet == 0 || in_packet > PACKET_BITS - 8 {
                out.push(self.byte()?);
                total_bytes -= 1;
                continue;
            }
            let avail_bytes = (PACKET_BITS - in_packet) >> 3;
            let take = total_bytes.min(avail_bytes);
            let at = self.pos >> 3;
            let shift = (self.pos & 7) as u32;
            if shift == 0 {
                let end = at.checked_add(take)?;
                let slice = self.data.get(at..end)?;
                out.extend_from_slice(slice);
            } else {
                let end = at.checked_add(take)?.checked_add(1)?;
                if end > self.data.len() {
                    return None;
                }
                let src = &self.data[at..end];
                out.reserve(take);
                let base = out.len();
                // SAFETY: `out.reserve(take)` guarantees `take` spare bytes at `base`,
                // `copy_shifted_bytes` initializes every byte in `0..take`, and `src.len() == take + 1`.
                unsafe {
                    let dst_ptr = out.as_mut_ptr().add(base);
                    copy_shifted_bytes(src, dst_ptr, take, shift);
                    out.set_len(base + take);
                }
            }
            self.pos += take * 8;
            total_bytes -= take;
        }
        Some(())
    }
}

/// Copies `take` left-shifted bytes `dst[i] = (src[i] << shift) | (src[i+1] >> (8 - shift))`
/// for `shift` in `1..=7`, initializing every byte in `dst[0..take]`.
///
/// # Safety
/// `src.len() >= take + 1` and `dst` must be valid for `take` writable bytes.
#[inline]
unsafe fn copy_shifted_bytes(src: &[u8], dst: *mut u8, take: usize, shift: u32) {
    debug_assert!((1..=7).contains(&shift) && src.len() > take);
    #[cfg(target_arch = "x86_64")]
    if take >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime check confirmed AVX2, and caller guarantees `src`/`dst` bounds.
        unsafe { copy_shifted_avx2(src, dst, take, shift) };
        return;
    }
    // SAFETY: caller guarantees `src.len() >= take + 1` and `dst` has `take` writable bytes.
    unsafe { copy_shifted_scalar(src, dst, take, shift) };
}

#[inline]
unsafe fn copy_shifted_scalar(src: &[u8], dst: *mut u8, take: usize, shift: u32) {
    let rshift = 8 - shift;
    let mut i = 0usize;
    while i + 8 <= take {
        // SAFETY: `i + 8 <= take` and `src.len() >= take + 1`.
        let (w, next_b) = unsafe {
            let w = u64::from_be_bytes((src.as_ptr().add(i) as *const [u8; 8]).read_unaligned());
            let nb = *src.get_unchecked(i + 8);
            (w, nb)
        };
        let shifted = (w << shift) | (u64::from(next_b) >> rshift);
        // SAFETY: `i + 8 <= take`.
        unsafe {
            (dst.add(i) as *mut [u8; 8]).write_unaligned(shifted.to_be_bytes());
        }
        i += 8;
    }
    while i < take {
        // SAFETY: `i + 1 < src.len()` and `i < take`.
        unsafe {
            let a = *src.get_unchecked(i);
            let b = *src.get_unchecked(i + 1);
            dst.add(i).write((a << shift) | (b >> rshift));
        }
        i += 1;
    }
}

/// AVX2 32-byte/iter (plus 16B SSE2 / 8B / 1B tails) bit-shifted frame unpacker.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_shifted_avx2(src: &[u8], dst: *mut u8, take: usize, shift: u32) {
    use std::arch::x86_64::*;
    let rshift = 8 - shift;
    let sh = _mm_cvtsi32_si128(shift as i32);
    let rsh = _mm_cvtsi32_si128(rshift as i32);
    let lo_mask256 = _mm256_set1_epi8((0xffu8 << shift) as i8);
    let hi_mask256 = _mm256_set1_epi8((0xffu8 >> rshift) as i8);
    let mut i = 0usize;
    while i + 32 <= take {
        // SAFETY: `i + 32 <= take` and `src.len() >= take + 1`, so `src[i..i+33]` is valid.
        unsafe {
            let a = _mm256_loadu_si256(src.as_ptr().add(i).cast());
            let b = _mm256_loadu_si256(src.as_ptr().add(i + 1).cast());
            let left = _mm256_and_si256(_mm256_sll_epi16(a, sh), lo_mask256);
            let right = _mm256_and_si256(_mm256_srl_epi16(b, rsh), hi_mask256);
            _mm256_storeu_si256(dst.add(i).cast(), _mm256_or_si256(left, right));
        }
        i += 32;
    }
    if i + 16 <= take {
        let lo_mask128 = _mm256_castsi256_si128(lo_mask256);
        let hi_mask128 = _mm256_castsi256_si128(hi_mask256);
        // SAFETY: `i + 16 <= take` and `src.len() >= take + 1`, so `src[i..i+17]` is valid.
        unsafe {
            let a = _mm_loadu_si128(src.as_ptr().add(i).cast());
            let b = _mm_loadu_si128(src.as_ptr().add(i + 1).cast());
            let left = _mm_and_si128(_mm_sll_epi16(a, sh), lo_mask128);
            let right = _mm_and_si128(_mm_srl_epi16(b, rsh), hi_mask128);
            _mm_storeu_si128(dst.add(i).cast(), _mm_or_si128(left, right));
        }
        i += 16;
    }
    if i < take {
        // SAFETY: `src[i..]` has length `>= (take - i) + 1` and `dst.add(i)` has `take - i` bytes.
        unsafe { copy_shifted_scalar(&src[i..], dst.add(i), take - i, shift) };
    }
}

/// Reads the frame starting at bit `start` into a caller-reusable byte buffer
/// `buf` without allocating when `buf` already has sufficient capacity.
pub fn read_frame_into(data: &[u8], start: usize, buf: &mut Vec<u8>) -> Option<FrameMeta> {
    let mut cursor = Cursor { data, pos: start };
    let bits = cursor.bits(LENGTH_BITS)? as usize;
    if bits <= LENGTH_BITS as usize || bits == 0x7fff {
        return None;
    }
    buf.clear();
    buf.reserve(bits.div_ceil(8));
    let mut cursor = Cursor { data, pos: start };
    cursor.copy_bytes(bits >> 3, buf)?;
    let tail = (bits & 7) as u32;
    if tail != 0 {
        buf.push((cursor.bits(tail)? << (8 - tail)) as u8);
    }
    let end = cursor.pos;
    let next = next_frame(data, start, end);
    Some(FrameMeta { bits, start, next })
}

/// Reads the frame starting at bit `start` (a frame start inside a packet's
/// payload) of `data`, a buffer of whole packets of one stream.
pub fn read_frame(data: &[u8], start: usize) -> Option<Frame> {
    let mut out = Vec::new();
    let meta = read_frame_into(data, start, &mut out)?;
    Some(Frame {
        data: out,
        bits: meta.bits,
        start: meta.start,
        next: meta.next,
    })
}

/// Where the frame after the one at `start`..`end` begins: right after it,
/// unless it was the last frame to begin in its packet and the rest of that
/// packet is padding.
fn next_frame(data: &[u8], start: usize, end: usize) -> Option<usize> {
    let index = start / PACKET_BITS;
    let header = packet(data, index)?;
    let mut at = index * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
    let mut number = 0;
    while at < start {
        let mut cursor = Cursor { data, pos: at };
        let bits = cursor.bits(LENGTH_BITS)? as usize;
        // The same rule as `read_frame`: a length that does not cover its own
        // field is not a frame. A zero length would never move `at`, so a
        // damaged packet would loop here for good.
        if bits <= LENGTH_BITS as usize {
            return None;
        }
        at += bits;
        number += 1;
    }
    let last = number + 1 >= header.frames;
    let mut end = end;
    // A frame that ends in a packet where no frame begins (the tail of a frame
    // that crossed packets, then padding) is the last one before the next
    // packet that has frames.
    let ends_in_packet_without_frames =
        end / PACKET_BITS != index && !end.is_multiple_of(PACKET_BITS) && packet(data, end / PACKET_BITS)?.frames == 0;
    if end.is_multiple_of(PACKET_BITS) || (last && end / PACKET_BITS == index) || ends_in_packet_without_frames {
        // The next frame begins in the next packet of this stream that has one;
        // a packet with none (a frame spans all of it) holds no start.
        let mut next = (end - 1) / PACKET_BITS + 1 + packet(data, (end - 1) / PACKET_BITS)?.skip as usize;
        let mut header = packet(data, next)?;
        while header.frames == 0 {
            next += 1 + header.skip as usize;
            header = packet(data, next)?;
        }
        end = next * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
    }
    (end / 8 < data.len()).then_some(end)
}

// Bitstream reading inside a frame.

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
}

impl Bits<'_> {
    #[inline(always)]
    fn peek32(&self) -> u32 {
        let byte = self.pos >> 3;
        let bit = (self.pos & 7) as u32;
        if byte + 8 <= self.data.len() {
            // SAFETY: `byte + 8 <= self.data.len()`.
            let raw = unsafe { (self.data.as_ptr().add(byte) as *const [u8; 8]).read_unaligned() };
            ((u64::from_be_bytes(raw) << bit) >> 32) as u32
        } else {
            self.peek32_slow(byte, bit)
        }
    }

    #[cold]
    fn peek32_slow(&self, byte: usize, bit: u32) -> u32 {
        let mut v = 0u64;
        for i in 0..5 {
            v = (v << 8) | u64::from(*self.data.get(byte + i).unwrap_or(&0));
        }
        ((v << (24 + bit)) >> 32) as u32
    }

    #[inline(always)]
    fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek32() >> (32 - n);
        self.pos += n as usize;
        v
    }

    #[inline(always)]
    fn bit(&mut self) -> bool {
        self.read(1) != 0
    }

    #[inline(always)]
    fn signed(&mut self, n: u32) -> i32 {
        ((self.read(n) << (32 - n)) as i32) >> (32 - n)
    }

    #[inline(always)]
    fn consumed(&self) -> usize {
        self.pos
    }

    #[inline(always)]
    fn overread(&self) -> bool {
        self.pos > self.end
    }
}

/// Primary lookup width for 2-level Huffman VLC tables (1024 entries = 4 KiB
/// per table, 28 KiB total across all 7 tables — stays resident in L1D cache).
const VLC_PRIMARY_BITS: u32 = 10;
const VLC_PRIMARY_SIZE: usize = 1 << VLC_PRIMARY_BITS;
/// Maximum secondary subtable width (handles codes up to 18 bits in 2 lookups;
/// rarer 19..22-bit codes fall back to exact subrange binary search).
const VLC_MAX_SUB_BITS: u32 = 8;

/// Packed 4-byte entry in the primary/secondary VLC lookup tables.
///
/// - `len > 0`: terminal symbol (`value` as `i16`, `len` bits consumed).
/// - `len == 0 && sub_bits > 0`: secondary subtable starting at `secondary[value as u16]`
///   indexed by the next `sub_bits` bits.
/// - `len == 0 && sub_bits == 0`: exact subrange fallback into `codes`.
#[derive(Clone, Copy, Default)]
struct VlcEntry {
    value: i16,
    len: u8,
    sub_bits: u8,
}

/// A prefix code built like FFmpeg's `ff_vlc_init_from_lengths`: codes are
/// handed out in table order, each the next free one of its length.
struct Vlc {
    primary: Box<[VlcEntry; VLC_PRIMARY_SIZE]>,
    secondary: Vec<VlcEntry>,
    /// Left-aligned code, length, symbol; sorted by code (used for >18-bit
    /// escape codes and bit-exact verification).
    codes: Vec<(u32, u8, i32)>,
}

impl Vlc {
    fn new(entries: impl Iterator<Item = (i32, u8)>) -> Vlc {
        let mut code = 0u64;
        let mut codes = Vec::new();
        for (symbol, len) in entries {
            codes.push((code as u32, len, symbol));
            code += 1 << (32 - len);
        }
        let mut primary = Box::new([VlcEntry::default(); VLC_PRIMARY_SIZE]);
        let mut secondary = Vec::new();
        let shift = 32 - VLC_PRIMARY_BITS;
        for prefix in 0..VLC_PRIMARY_SIZE {
            let lo_v = (prefix as u32) << shift;
            let hi_v = lo_v | ((1u32 << shift) - 1);
            let i_lo = codes.partition_point(|c| c.0 <= lo_v) - 1;
            let i_hi = codes.partition_point(|c| c.0 <= hi_v) - 1;
            if i_lo == i_hi {
                let (_, len, sym) = codes[i_lo];
                primary[prefix] = VlcEntry {
                    value: sym as i16,
                    len,
                    sub_bits: 0,
                };
            } else {
                let max_len = codes[i_lo..=i_hi]
                    .iter()
                    .map(|c| u32::from(c.1))
                    .max()
                    .unwrap_or(VLC_PRIMARY_BITS);
                let sub_bits = max_len.saturating_sub(VLC_PRIMARY_BITS);
                if sub_bits <= VLC_MAX_SUB_BITS && secondary.len() + (1 << sub_bits) <= i16::MAX as usize {
                    let base = secondary.len();
                    let sub_shift = shift - sub_bits;
                    for s in 0..(1usize << sub_bits) {
                        let sv = lo_v | ((s as u32) << sub_shift);
                        let idx = codes.partition_point(|c| c.0 <= sv) - 1;
                        let (_, len, sym) = codes[idx];
                        secondary.push(VlcEntry {
                            value: sym as i16,
                            len,
                            sub_bits: 0,
                        });
                    }
                    primary[prefix] = VlcEntry {
                        value: base as i16,
                        len: 0,
                        sub_bits: sub_bits as u8,
                    };
                } else {
                    // Prefix has >18-bit codes; store start index in `codes` for fast fallback.
                    primary[prefix] = VlcEntry {
                        value: i_lo as i16,
                        len: 0,
                        sub_bits: 0,
                    };
                }
            }
        }
        Vlc {
            primary,
            secondary,
            codes,
        }
    }

    #[inline(always)]
    fn read(&self, bits: &mut Bits) -> i32 {
        let v = bits.peek32();
        let idx = (v >> (32 - VLC_PRIMARY_BITS)) as usize;
        // SAFETY: `idx < VLC_PRIMARY_SIZE`.
        let e = unsafe { *self.primary.get_unchecked(idx) };
        if e.len != 0 {
            bits.pos += usize::from(e.len);
            return i32::from(e.value);
        }
        self.read_long(bits, v, e)
    }

    /// Decodes one VLC symbol and returns `(symbol, tail_bits)` where `tail_bits`
    /// holds the bits immediately following the code, left-aligned at bit 31
    /// (valid for up to `32 - code_len` trailing bits; all XMA VLC tables have
    /// `code_len <= 22`, leaving at least 10 valid trailing bits).
    #[inline(always)]
    fn read_with_tail(&self, bits: &mut Bits) -> (i32, u32) {
        let v = bits.peek32();
        let idx = (v >> (32 - VLC_PRIMARY_BITS)) as usize;
        // SAFETY: `idx < VLC_PRIMARY_SIZE`.
        let e = unsafe { *self.primary.get_unchecked(idx) };
        if e.len != 0 {
            let len = u32::from(e.len);
            bits.pos += len as usize;
            return (i32::from(e.value), v << len);
        }
        self.read_long_with_tail(bits, v, e)
    }

    #[cold]
    fn read_long(&self, bits: &mut Bits, v: u32, e: VlcEntry) -> i32 {
        self.read_long_with_tail(bits, v, e).0
    }

    #[cold]
    fn read_long_with_tail(&self, bits: &mut Bits, v: u32, e: VlcEntry) -> (i32, u32) {
        if e.sub_bits != 0 {
            let sub_shift = 32 - VLC_PRIMARY_BITS - u32::from(e.sub_bits);
            let sub_mask = (1u32 << e.sub_bits) - 1;
            let sub_idx = (e.value as u16 as usize) + (((v >> sub_shift) & sub_mask) as usize);
            // SAFETY: `sub_idx` was bounded when constructing `secondary`.
            let se = unsafe { *self.secondary.get_unchecked(sub_idx) };
            let len = u32::from(se.len);
            bits.pos += len as usize;
            return (i32::from(se.value), v.wrapping_shl(len));
        }
        let start = e.value as u16 as usize;
        let i = start + self.codes[start..].partition_point(|c| c.0 <= v) - 1;
        let (_, len, symbol) = self.codes[i];
        let len32 = u32::from(len);
        bits.pos += len32 as usize;
        (symbol, v.wrapping_shl(len32))
    }
}

struct Codes {
    scale: Vlc,
    scale_rl: Vlc,
    coef: [Vlc; 2],
    vec4: Vlc,
    vec2: Vlc,
    vec1: Vlc,
}

fn codes() -> &'static Codes {
    static CODES: OnceLock<Codes> = OnceLock::new();
    CODES.get_or_init(|| {
        let pairs = |t: &'static [(u16, u8)], offset: i32| {
            Vlc::new(t.iter().map(move |&(s, l)| (s as i32 + offset, l)))
        };
        Codes {
            scale: pairs(&SCALE, -60),
            scale_rl: pairs(&SCALE_RL, 0),
            coef: [
                Vlc::new(COEF0_SYMS.iter().zip(COEF0_LENS).map(|(&s, l)| (s as i32, l))),
                pairs(&COEF1, 0),
            ],
            vec4: Vlc::new(VEC4_SYMS.iter().zip(VEC4_LENS).map(|(&s, l)| (s as i32 - 1, l))),
            vec2: pairs(&VEC2, -1),
            vec1: pairs(&VEC1, 0),
        }
    })
}

/// `ff_wma_get_large_val`.
fn large_value(bits: &mut Bits) -> u32 {
    let mut n = 8;
    if bits.bit() {
        n += 8;
        if bits.bit() {
            n += 8;
            if bits.bit() {
                n += 7;
            }
        }
    }
    bits.read(n)
}

fn log2(v: usize) -> u32 {
    usize::BITS - 1 - v.max(1).leading_zeros()
}

// The inverse transform.

/// Half-length inverse MDCT as FFmpeg defines it (`av_tx` MDCT, inverse):
/// `n` coefficients to the middle `n` samples of the 2n-sample window,
/// negated and scaled by `scale`. Computed as a DCT-IV through an
/// n/2-point complex FFT.
///
/// The rotations come from [`Rotations`], built once per subframe size, so
/// a subframe costs no sines or cosines and no allocation.
fn imdct_half(input: &[f32], out: &mut [f32], scale: f32) {
    let n = input.len();
    if n == 0 {
        return;
    }
    let m = n / 2;
    let built;
    let rotations = match rotations().get(log2(n).wrapping_sub(7) as usize) {
        Some(r) if r.pre_re_rev.len() == m => r,
        _ => {
            built = Rotations::new(n);
            &built
        }
    };
    #[cfg(target_arch = "x86_64")]
    if m.is_power_of_two() && n == 2 * m && out.len() >= n {
        if m >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: runtime check confirmed AVX-512F support, `m >= 16` is a power of two,
            // `input.len() == n == 2 * m`, `out.len() >= n`, and `rotations` was built for `n`.
            unsafe { imdct_half_avx512(input, out, scale, rotations) };
            return;
        }
        if m >= 4 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime check confirmed AVX2 support, `m >= 4` is a power of two,
            // `input.len() == n == 2 * m`, `out.len() >= n`, and `rotations` was built for `n`.
            unsafe { imdct_half_avx2(input, out, scale, rotations) };
            return;
        }
    }
    imdct_half_scalar(input, out, scale, rotations);
}

fn imdct_half_scalar(input: &[f32], out: &mut [f32], scale: f32, rotations: &Rotations) {
    let n = input.len();
    let m = n / 2;
    let mut stack = [std::mem::MaybeUninit::<f64>::uninit(); FRAME_SAMPLES];
    let mut heap = Vec::new();
    let (re_ptr, im_ptr): (*mut f64, *mut f64) = if m <= FRAME_SAMPLES / 2 {
        let ptr = stack.as_mut_ptr().cast::<f64>();
        // SAFETY: `2 * m <= FRAME_SAMPLES == stack.len()`.
        (ptr, unsafe { ptr.add(m) })
    } else {
        heap.resize(2 * m, 0f64);
        let ptr = heap.as_mut_ptr();
        // SAFETY: `heap.len() == 2 * m`.
        (ptr, unsafe { ptr.add(m) })
    };
    // Write every `0..m` element through raw pointers before forming `&mut [f64]`.
    for i in 0..m {
        let k = rotations.reversed[i] as usize;
        let (a, b) = (input[2 * k] as f64, input[n - 1 - 2 * k] as f64);
        let (c, s) = (rotations.pre_re_rev[i], rotations.pre_im_rev[i]);
        // SAFETY: `i < m` and `re_ptr`/`im_ptr` point to disjoint `m`-element regions.
        unsafe {
            re_ptr.add(i).write(a * c - b * s);
            im_ptr.add(i).write(a * s + b * c);
        }
    }
    // SAFETY: all `0..m` elements of both disjoint `m`-element regions were just initialized.
    let (re, im) = unsafe {
        (
            std::slice::from_raw_parts_mut(re_ptr, m),
            std::slice::from_raw_parts_mut(im_ptr, m),
        )
    };
    rotations.butterflies(re, im);
    let post = rotations.post_re.iter().zip(&rotations.post_im);
    for (k, ((&re, &im), (&c, &s))) in re.iter().zip(im.iter()).zip(post).enumerate() {
        let (wr, wi) = (re * c - im * s, re * s + im * c);
        // DCT-IV: c[2k] = Re, c[n-1-2k] = -Im; output j is c[n-1-j].
        out[n - 1 - 2 * k] = (wr as f32) * scale;
        out[2 * k] = -(wi as f32) * scale;
    }
}

/// IEEE-754 bit-exact AVX2 inverse MDCT (no FMA, exact `vmulpd` + `vaddpd`/`vsubpd`
/// matching scalar `f64` rounding bit-for-bit).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn imdct_half_avx2(input: &[f32], out: &mut [f32], scale: f32, rotations: &Rotations) {
    use std::arch::x86_64::*;
    let n = input.len();
    let m = n / 2;
    let mut stack = [std::mem::MaybeUninit::<f64>::uninit(); FRAME_SAMPLES];
    let mut heap = Vec::new();
    let (re_ptr, im_ptr): (*mut f64, *mut f64) = if m <= FRAME_SAMPLES / 2 {
        let ptr = stack.as_mut_ptr().cast::<f64>();
        // SAFETY: `2 * m <= FRAME_SAMPLES == stack.len()`.
        (ptr, unsafe { ptr.add(m) })
    } else {
        heap.resize(2 * m, 0f64);
        let ptr = heap.as_mut_ptr();
        // SAFETY: `heap.len() == 2 * m`.
        (ptr, unsafe { ptr.add(m) })
    };

    // Pre-rotation: initialize every `0..m` element via raw pointers before forming `&mut [f64]`.
    // Caller guarantees `m >= 4` is a power of two, so `m` is an exact multiple of 4.
    let mut i = 0usize;
    while i + 4 <= m {
        // SAFETY: `i + 4 <= m`, `reversed[i..i+4] < m`, `2*k < n`, `n-1-2*k < n`,
        // and `re_ptr`/`im_ptr` point to disjoint `m`-element allocations.
        unsafe {
            let k0 = *rotations.reversed.get_unchecked(i) as usize;
            let k1 = *rotations.reversed.get_unchecked(i + 1) as usize;
            let k2 = *rotations.reversed.get_unchecked(i + 2) as usize;
            let k3 = *rotations.reversed.get_unchecked(i + 3) as usize;
            let a = _mm256_setr_pd(
                *input.get_unchecked(2 * k0) as f64,
                *input.get_unchecked(2 * k1) as f64,
                *input.get_unchecked(2 * k2) as f64,
                *input.get_unchecked(2 * k3) as f64,
            );
            let b = _mm256_setr_pd(
                *input.get_unchecked(n - 1 - 2 * k0) as f64,
                *input.get_unchecked(n - 1 - 2 * k1) as f64,
                *input.get_unchecked(n - 1 - 2 * k2) as f64,
                *input.get_unchecked(n - 1 - 2 * k3) as f64,
            );
            let c = _mm256_loadu_pd(rotations.pre_re_rev.as_ptr().add(i));
            let s = _mm256_loadu_pd(rotations.pre_im_rev.as_ptr().add(i));
            let rr = _mm256_sub_pd(_mm256_mul_pd(a, c), _mm256_mul_pd(b, s));
            let ii = _mm256_add_pd(_mm256_mul_pd(a, s), _mm256_mul_pd(b, c));
            _mm256_storeu_pd(re_ptr.add(i), rr);
            _mm256_storeu_pd(im_ptr.add(i), ii);
        }
        i += 4;
    }
    // SAFETY: `m` is a multiple of 4, so the loop above initialized every element in `0..m`
    // of both disjoint `m`-element regions.
    let (re, im) = unsafe {
        (
            std::slice::from_raw_parts_mut(re_ptr, m),
            std::slice::from_raw_parts_mut(im_ptr, m),
        )
    };

    // FFT butterfly stages (100% IEEE-754 exact).
    // Stage 1: len = 2, half = 1, twiddle = (1.0, 0.0).
    let one = _mm256_set1_pd(1.0);
    let zero = _mm256_setzero_pd();
    if m >= 8 {
        let mut p = 0usize;
        while p + 8 <= m {
            // SAFETY: `p + 8 <= m`.
            unsafe {
                let r0 = _mm256_loadu_pd(re.as_ptr().add(p));
                let r1 = _mm256_loadu_pd(re.as_ptr().add(p + 4));
                let i0 = _mm256_loadu_pd(im.as_ptr().add(p));
                let i1 = _mm256_loadu_pd(im.as_ptr().add(p + 4));
                let ar = _mm256_unpacklo_pd(r0, r1);
                let br = _mm256_unpackhi_pd(r0, r1);
                let ai = _mm256_unpacklo_pd(i0, i1);
                let bi = _mm256_unpackhi_pd(i0, i1);
                let tr = _mm256_sub_pd(_mm256_mul_pd(br, one), _mm256_mul_pd(bi, zero));
                let ti = _mm256_add_pd(_mm256_mul_pd(br, zero), _mm256_mul_pd(bi, one));
                let sum_r = _mm256_add_pd(ar, tr);
                let dif_r = _mm256_sub_pd(ar, tr);
                let sum_i = _mm256_add_pd(ai, ti);
                let dif_i = _mm256_sub_pd(ai, ti);
                _mm256_storeu_pd(re.as_mut_ptr().add(p), _mm256_unpacklo_pd(sum_r, dif_r));
                _mm256_storeu_pd(re.as_mut_ptr().add(p + 4), _mm256_unpackhi_pd(sum_r, dif_r));
                _mm256_storeu_pd(im.as_mut_ptr().add(p), _mm256_unpacklo_pd(sum_i, dif_i));
                _mm256_storeu_pd(im.as_mut_ptr().add(p + 4), _mm256_unpackhi_pd(sum_i, dif_i));
            }
            p += 8;
        }
    } else {
        for p in (0..m).step_by(2) {
            let (ar, ai, br, bi) = (re[p], im[p], re[p + 1], im[p + 1]);
            let (tr, ti) = (br * 1.0 - bi * 0.0, br * 0.0 + bi * 1.0);
            re[p + 1] = ar - tr;
            im[p + 1] = ai - ti;
            re[p] = ar + tr;
            im[p] = ai + ti;
        }
    }

    // Stage 2: len = 4, half = 2.
    if m >= 8 {
        let wr0 = rotations.twiddle_re[1];
        let wr1 = rotations.twiddle_re[2];
        let wi0 = rotations.twiddle_im[1];
        let wi1 = rotations.twiddle_im[2];
        let cr = _mm256_setr_pd(wr0, wr1, wr0, wr1);
        let ci = _mm256_setr_pd(wi0, wi1, wi0, wi1);
        let mut p = 0usize;
        while p + 8 <= m {
            // SAFETY: `p + 8 <= m`.
            unsafe {
                let r0 = _mm256_loadu_pd(re.as_ptr().add(p));
                let r1 = _mm256_loadu_pd(re.as_ptr().add(p + 4));
                let i0 = _mm256_loadu_pd(im.as_ptr().add(p));
                let i1 = _mm256_loadu_pd(im.as_ptr().add(p + 4));
                let ar = _mm256_permute2f128_pd::<0x20>(r0, r1);
                let br = _mm256_permute2f128_pd::<0x31>(r0, r1);
                let ai = _mm256_permute2f128_pd::<0x20>(i0, i1);
                let bi = _mm256_permute2f128_pd::<0x31>(i0, i1);
                let tr = _mm256_sub_pd(_mm256_mul_pd(br, cr), _mm256_mul_pd(bi, ci));
                let ti = _mm256_add_pd(_mm256_mul_pd(br, ci), _mm256_mul_pd(bi, cr));
                let sum_r = _mm256_add_pd(ar, tr);
                let dif_r = _mm256_sub_pd(ar, tr);
                let sum_i = _mm256_add_pd(ai, ti);
                let dif_i = _mm256_sub_pd(ai, ti);
                _mm256_storeu_pd(re.as_mut_ptr().add(p), _mm256_permute2f128_pd::<0x20>(sum_r, dif_r));
                _mm256_storeu_pd(
                    re.as_mut_ptr().add(p + 4),
                    _mm256_permute2f128_pd::<0x31>(sum_r, dif_r),
                );
                _mm256_storeu_pd(im.as_mut_ptr().add(p), _mm256_permute2f128_pd::<0x20>(sum_i, dif_i));
                _mm256_storeu_pd(
                    im.as_mut_ptr().add(p + 4),
                    _mm256_permute2f128_pd::<0x31>(sum_i, dif_i),
                );
            }
            p += 8;
        }
    } else if m == 4 {
        let wr = &rotations.twiddle_re[1..3];
        let wi = &rotations.twiddle_im[1..3];
        let (are, bre) = re.split_at_mut(2);
        let (aim, bim) = im.split_at_mut(2);
        butterfly_block(are, aim, bre, bim, wr, wi);
    }

    // Stages 3+: len >= 8, half >= 4 (exact multiples of 4 f64 lanes).
    let mut len = 8usize;
    while len <= m {
        let half = len / 2;
        // SAFETY: `half - 1 + half == len - 1 <= m - 1 == twiddle_re.len()`.
        let wr_ptr = unsafe { rotations.twiddle_re.as_ptr().add(half - 1) };
        // SAFETY: `half - 1 + half == len - 1 <= m - 1 == twiddle_im.len()`.
        let wi_ptr = unsafe { rotations.twiddle_im.as_ptr().add(half - 1) };
        let mut start = 0usize;
        while start < m {
            let mut k = 0usize;
            while k < half {
                // SAFETY: `start + k + half + 4 <= start + len <= m` and `k + 4 <= half`.
                unsafe {
                    let ar = _mm256_loadu_pd(re.as_ptr().add(start + k));
                    let ai = _mm256_loadu_pd(im.as_ptr().add(start + k));
                    let br = _mm256_loadu_pd(re.as_ptr().add(start + half + k));
                    let bi = _mm256_loadu_pd(im.as_ptr().add(start + half + k));
                    let cr = _mm256_loadu_pd(wr_ptr.add(k));
                    let ci = _mm256_loadu_pd(wi_ptr.add(k));
                    let tr = _mm256_sub_pd(_mm256_mul_pd(br, cr), _mm256_mul_pd(bi, ci));
                    let ti = _mm256_add_pd(_mm256_mul_pd(br, ci), _mm256_mul_pd(bi, cr));
                    _mm256_storeu_pd(re.as_mut_ptr().add(start + half + k), _mm256_sub_pd(ar, tr));
                    _mm256_storeu_pd(im.as_mut_ptr().add(start + half + k), _mm256_sub_pd(ai, ti));
                    _mm256_storeu_pd(re.as_mut_ptr().add(start + k), _mm256_add_pd(ar, tr));
                    _mm256_storeu_pd(im.as_mut_ptr().add(start + k), _mm256_add_pd(ai, ti));
                }
                k += 4;
            }
            start += len;
        }
        len <<= 1;
    }

    // Post-rotation: 4 complex points per iteration -> 8 f32 outputs.
    let scale_v = _mm_set1_ps(scale);
    let sign_mask = _mm_set1_ps(-0.0f32);
    let mut k = 0usize;
    while k + 4 <= m {
        // SAFETY: `k + 4 <= m`, `2 * (k + 3) < n`, `n - 1 - 2 * (k + 3) < n`.
        unsafe {
            let rv = _mm256_loadu_pd(re.as_ptr().add(k));
            let iv = _mm256_loadu_pd(im.as_ptr().add(k));
            let cv = _mm256_loadu_pd(rotations.post_re.as_ptr().add(k));
            let sv = _mm256_loadu_pd(rotations.post_im.as_ptr().add(k));
            let wr = _mm256_sub_pd(_mm256_mul_pd(rv, cv), _mm256_mul_pd(iv, sv));
            let wi = _mm256_add_pd(_mm256_mul_pd(rv, sv), _mm256_mul_pd(iv, cv));
            let wr_f = _mm_mul_ps(_mm256_cvtpd_ps(wr), scale_v);
            let wi_f = _mm_mul_ps(_mm_xor_ps(_mm256_cvtpd_ps(wi), sign_mask), scale_v);
            let mut wr_arr = [0f32; 4];
            let mut wi_arr = [0f32; 4];
            _mm_storeu_ps(wr_arr.as_mut_ptr(), wr_f);
            _mm_storeu_ps(wi_arr.as_mut_ptr(), wi_f);
            *out.get_unchecked_mut(n - 1 - 2 * k) = wr_arr[0];
            *out.get_unchecked_mut(2 * k) = wi_arr[0];
            *out.get_unchecked_mut(n - 3 - 2 * k) = wr_arr[1];
            *out.get_unchecked_mut(2 * k + 2) = wi_arr[1];
            *out.get_unchecked_mut(n - 5 - 2 * k) = wr_arr[2];
            *out.get_unchecked_mut(2 * k + 4) = wi_arr[2];
            *out.get_unchecked_mut(n - 7 - 2 * k) = wr_arr[3];
            *out.get_unchecked_mut(2 * k + 6) = wi_arr[3];
        }
        k += 4;
    }
}

/// IEEE-754 bit-exact AVX-512F 8-wide `f64` inverse MDCT (strict separate
/// `vmulpd` + `vaddpd`/`vsubpd`, never FMA, matching scalar `f64` rounding bit-for-bit).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)] // AVX-512 intrinsics stabilized in 1.89; workspace toolchain is 1.98.1 with runtime CPUID dispatch.
unsafe fn imdct_half_avx512(input: &[f32], out: &mut [f32], scale: f32, rotations: &Rotations) {
    use std::arch::x86_64::*;
    let n = input.len();
    let m = n / 2;
    let mut stack = [std::mem::MaybeUninit::<f64>::uninit(); FRAME_SAMPLES];
    let mut heap = Vec::new();
    let (re_ptr, im_ptr): (*mut f64, *mut f64) = if m <= FRAME_SAMPLES / 2 {
        let ptr = stack.as_mut_ptr().cast::<f64>();
        // SAFETY: `2 * m <= FRAME_SAMPLES == stack.len()`.
        (ptr, unsafe { ptr.add(m) })
    } else {
        heap.resize(2 * m, 0f64);
        let ptr = heap.as_mut_ptr();
        // SAFETY: `heap.len() == 2 * m`.
        (ptr, unsafe { ptr.add(m) })
    };

    // Pre-rotation: initialize every `0..m` element via raw pointers before forming `&mut [f64]`.
    // Caller guarantees `m >= 16` is a power of two, so `m` is an exact multiple of 16.
    let mut i = 0usize;
    while i + 8 <= m {
        // SAFETY: `i + 8 <= m`, `reversed[i..i+8] < m`, `2*k < n`, `n-1-2*k < n`,
        // and `re_ptr`/`im_ptr` point to disjoint `m`-element allocations.
        unsafe {
            let k0 = *rotations.reversed.get_unchecked(i) as usize;
            let k1 = *rotations.reversed.get_unchecked(i + 1) as usize;
            let k2 = *rotations.reversed.get_unchecked(i + 2) as usize;
            let k3 = *rotations.reversed.get_unchecked(i + 3) as usize;
            let k4 = *rotations.reversed.get_unchecked(i + 4) as usize;
            let k5 = *rotations.reversed.get_unchecked(i + 5) as usize;
            let k6 = *rotations.reversed.get_unchecked(i + 6) as usize;
            let k7 = *rotations.reversed.get_unchecked(i + 7) as usize;
            let a = _mm512_setr_pd(
                *input.get_unchecked(2 * k0) as f64,
                *input.get_unchecked(2 * k1) as f64,
                *input.get_unchecked(2 * k2) as f64,
                *input.get_unchecked(2 * k3) as f64,
                *input.get_unchecked(2 * k4) as f64,
                *input.get_unchecked(2 * k5) as f64,
                *input.get_unchecked(2 * k6) as f64,
                *input.get_unchecked(2 * k7) as f64,
            );
            let b = _mm512_setr_pd(
                *input.get_unchecked(n - 1 - 2 * k0) as f64,
                *input.get_unchecked(n - 1 - 2 * k1) as f64,
                *input.get_unchecked(n - 1 - 2 * k2) as f64,
                *input.get_unchecked(n - 1 - 2 * k3) as f64,
                *input.get_unchecked(n - 1 - 2 * k4) as f64,
                *input.get_unchecked(n - 1 - 2 * k5) as f64,
                *input.get_unchecked(n - 1 - 2 * k6) as f64,
                *input.get_unchecked(n - 1 - 2 * k7) as f64,
            );
            let c = _mm512_loadu_pd(rotations.pre_re_rev.as_ptr().add(i));
            let s = _mm512_loadu_pd(rotations.pre_im_rev.as_ptr().add(i));
            let rr = _mm512_sub_pd(_mm512_mul_pd(a, c), _mm512_mul_pd(b, s));
            let ii = _mm512_add_pd(_mm512_mul_pd(a, s), _mm512_mul_pd(b, c));
            _mm512_storeu_pd(re_ptr.add(i), rr);
            _mm512_storeu_pd(im_ptr.add(i), ii);
        }
        i += 8;
    }
    // SAFETY: `m` is a multiple of 16, so all `0..m` elements in both regions were just initialized.
    let (re, im) = unsafe {
        (
            std::slice::from_raw_parts_mut(re_ptr, m),
            std::slice::from_raw_parts_mut(im_ptr, m),
        )
    };

    // Stage 1: len = 2, half = 1, twiddle = (1.0, 0.0). 16 points per iteration.
    let one = _mm512_set1_pd(1.0);
    let zero = _mm512_setzero_pd();
    let mut p = 0usize;
    while p + 16 <= m {
        // SAFETY: `p + 16 <= m`.
        unsafe {
            let r0 = _mm512_loadu_pd(re.as_ptr().add(p));
            let r1 = _mm512_loadu_pd(re.as_ptr().add(p + 8));
            let i0 = _mm512_loadu_pd(im.as_ptr().add(p));
            let i1 = _mm512_loadu_pd(im.as_ptr().add(p + 8));
            let ar = _mm512_unpacklo_pd(r0, r1);
            let br = _mm512_unpackhi_pd(r0, r1);
            let ai = _mm512_unpacklo_pd(i0, i1);
            let bi = _mm512_unpackhi_pd(i0, i1);
            let tr = _mm512_sub_pd(_mm512_mul_pd(br, one), _mm512_mul_pd(bi, zero));
            let ti = _mm512_add_pd(_mm512_mul_pd(br, zero), _mm512_mul_pd(bi, one));
            let sum_r = _mm512_add_pd(ar, tr);
            let dif_r = _mm512_sub_pd(ar, tr);
            let sum_i = _mm512_add_pd(ai, ti);
            let dif_i = _mm512_sub_pd(ai, ti);
            _mm512_storeu_pd(re.as_mut_ptr().add(p), _mm512_unpacklo_pd(sum_r, dif_r));
            _mm512_storeu_pd(re.as_mut_ptr().add(p + 8), _mm512_unpackhi_pd(sum_r, dif_r));
            _mm512_storeu_pd(im.as_mut_ptr().add(p), _mm512_unpacklo_pd(sum_i, dif_i));
            _mm512_storeu_pd(im.as_mut_ptr().add(p + 8), _mm512_unpackhi_pd(sum_i, dif_i));
        }
        p += 16;
    }

    // Stage 2: len = 4, half = 2. 16 points per iteration.
    {
        let wr0 = rotations.twiddle_re[1];
        let wr1 = rotations.twiddle_re[2];
        let wi0 = rotations.twiddle_im[1];
        let wi1 = rotations.twiddle_im[2];
        let cr = _mm512_setr_pd(wr0, wr1, wr0, wr1, wr0, wr1, wr0, wr1);
        let ci = _mm512_setr_pd(wi0, wi1, wi0, wi1, wi0, wi1, wi0, wi1);
        let mut p = 0usize;
        while p + 16 <= m {
            // SAFETY: `p + 16 <= m`.
            unsafe {
                let r0 = _mm512_loadu_pd(re.as_ptr().add(p));
                let r1 = _mm512_loadu_pd(re.as_ptr().add(p + 8));
                let i0 = _mm512_loadu_pd(im.as_ptr().add(p));
                let i1 = _mm512_loadu_pd(im.as_ptr().add(p + 8));
                let ar = _mm512_shuffle_f64x2::<0x88>(r0, r1);
                let br = _mm512_shuffle_f64x2::<0xDD>(r0, r1);
                let ai = _mm512_shuffle_f64x2::<0x88>(i0, i1);
                let bi = _mm512_shuffle_f64x2::<0xDD>(i0, i1);
                let tr = _mm512_sub_pd(_mm512_mul_pd(br, cr), _mm512_mul_pd(bi, ci));
                let ti = _mm512_add_pd(_mm512_mul_pd(br, ci), _mm512_mul_pd(bi, cr));
                let sum_r = _mm512_add_pd(ar, tr);
                let dif_r = _mm512_sub_pd(ar, tr);
                let sum_i = _mm512_add_pd(ai, ti);
                let dif_i = _mm512_sub_pd(ai, ti);
                let tr0 = _mm512_shuffle_f64x2::<0x44>(sum_r, dif_r);
                let tr1 = _mm512_shuffle_f64x2::<0xEE>(sum_r, dif_r);
                let ti0 = _mm512_shuffle_f64x2::<0x44>(sum_i, dif_i);
                let ti1 = _mm512_shuffle_f64x2::<0xEE>(sum_i, dif_i);
                _mm512_storeu_pd(re.as_mut_ptr().add(p), _mm512_shuffle_f64x2::<0xD8>(tr0, tr0));
                _mm512_storeu_pd(
                    re.as_mut_ptr().add(p + 8),
                    _mm512_shuffle_f64x2::<0xD8>(tr1, tr1),
                );
                _mm512_storeu_pd(im.as_mut_ptr().add(p), _mm512_shuffle_f64x2::<0xD8>(ti0, ti0));
                _mm512_storeu_pd(
                    im.as_mut_ptr().add(p + 8),
                    _mm512_shuffle_f64x2::<0xD8>(ti1, ti1),
                );
            }
            p += 16;
        }
    }

    // Stage 3: len = 8, half = 4. 16 points per iteration.
    {
        // SAFETY: `m >= 16` guarantees `twiddle_re/im.len() == m - 1 >= 15 >= 7`.
        let (cr, ci) = unsafe {
            let cr4 = _mm256_loadu_pd(rotations.twiddle_re.as_ptr().add(3));
            let ci4 = _mm256_loadu_pd(rotations.twiddle_im.as_ptr().add(3));
            (
                _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(cr4), cr4),
                _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(ci4), ci4),
            )
        };
        let mut p = 0usize;
        while p + 16 <= m {
            // SAFETY: `p + 16 <= m`.
            unsafe {
                let r0 = _mm512_loadu_pd(re.as_ptr().add(p));
                let r1 = _mm512_loadu_pd(re.as_ptr().add(p + 8));
                let i0 = _mm512_loadu_pd(im.as_ptr().add(p));
                let i1 = _mm512_loadu_pd(im.as_ptr().add(p + 8));
                let ar = _mm512_shuffle_f64x2::<0x44>(r0, r1);
                let br = _mm512_shuffle_f64x2::<0xEE>(r0, r1);
                let ai = _mm512_shuffle_f64x2::<0x44>(i0, i1);
                let bi = _mm512_shuffle_f64x2::<0xEE>(i0, i1);
                let tr = _mm512_sub_pd(_mm512_mul_pd(br, cr), _mm512_mul_pd(bi, ci));
                let ti = _mm512_add_pd(_mm512_mul_pd(br, ci), _mm512_mul_pd(bi, cr));
                let sum_r = _mm512_add_pd(ar, tr);
                let dif_r = _mm512_sub_pd(ar, tr);
                let sum_i = _mm512_add_pd(ai, ti);
                let dif_i = _mm512_sub_pd(ai, ti);
                _mm512_storeu_pd(re.as_mut_ptr().add(p), _mm512_shuffle_f64x2::<0x44>(sum_r, dif_r));
                _mm512_storeu_pd(
                    re.as_mut_ptr().add(p + 8),
                    _mm512_shuffle_f64x2::<0xEE>(sum_r, dif_r),
                );
                _mm512_storeu_pd(im.as_mut_ptr().add(p), _mm512_shuffle_f64x2::<0x44>(sum_i, dif_i));
                _mm512_storeu_pd(
                    im.as_mut_ptr().add(p + 8),
                    _mm512_shuffle_f64x2::<0xEE>(sum_i, dif_i),
                );
            }
            p += 16;
        }
    }

    // Stages 4+: len >= 16, half >= 8 (exact multiples of 8 f64 lanes).
    let mut len = 16usize;
    while len <= m {
        let half = len / 2;
        // SAFETY: `half - 1 + half == len - 1 <= m - 1 == twiddle_re.len()`.
        let wr_ptr = unsafe { rotations.twiddle_re.as_ptr().add(half - 1) };
        // SAFETY: `half - 1 + half == len - 1 <= m - 1 == twiddle_im.len()`.
        let wi_ptr = unsafe { rotations.twiddle_im.as_ptr().add(half - 1) };
        let mut start = 0usize;
        while start < m {
            let mut k = 0usize;
            while k < half {
                // SAFETY: `start + k + half + 8 <= start + len <= m` and `k + 8 <= half`.
                unsafe {
                    let ar = _mm512_loadu_pd(re.as_ptr().add(start + k));
                    let ai = _mm512_loadu_pd(im.as_ptr().add(start + k));
                    let br = _mm512_loadu_pd(re.as_ptr().add(start + half + k));
                    let bi = _mm512_loadu_pd(im.as_ptr().add(start + half + k));
                    let cr = _mm512_loadu_pd(wr_ptr.add(k));
                    let ci = _mm512_loadu_pd(wi_ptr.add(k));
                    let tr = _mm512_sub_pd(_mm512_mul_pd(br, cr), _mm512_mul_pd(bi, ci));
                    let ti = _mm512_add_pd(_mm512_mul_pd(br, ci), _mm512_mul_pd(bi, cr));
                    _mm512_storeu_pd(re.as_mut_ptr().add(start + half + k), _mm512_sub_pd(ar, tr));
                    _mm512_storeu_pd(im.as_mut_ptr().add(start + half + k), _mm512_sub_pd(ai, ti));
                    _mm512_storeu_pd(re.as_mut_ptr().add(start + k), _mm512_add_pd(ar, tr));
                    _mm512_storeu_pd(im.as_mut_ptr().add(start + k), _mm512_add_pd(ai, ti));
                }
                k += 8;
            }
            start += len;
        }
        len <<= 1;
    }

    // Post-rotation: pair symmetric blocks `k` and `m - 8 - k` so `wi(k)` (even
    // outputs) and reversed `wr(m - 8 - k)` (odd outputs) interleave directly into
    // contiguous 64-byte ZMM stores with zero scalar scatter or STLF stalls.
    let scale_v = _mm256_set1_ps(scale);
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let interleave_rev =
        _mm512_setr_epi32(0, 15, 1, 14, 2, 13, 3, 12, 4, 11, 5, 10, 6, 9, 7, 8);
    let half_m = m / 2;
    let mut k = 0usize;
    while k + 8 <= half_m {
        let k2 = m - 8 - k;
        // SAFETY: `k + 8 <= half_m <= k2` and `k2 + 8 <= m`, so `2 * k + 16 <= n`
        // and `n - 16 - 2 * k >= 2 * k + 16` (disjoint 16-element output windows).
        unsafe {
            let rv0 = _mm512_loadu_pd(re.as_ptr().add(k));
            let iv0 = _mm512_loadu_pd(im.as_ptr().add(k));
            let cv0 = _mm512_loadu_pd(rotations.post_re.as_ptr().add(k));
            let sv0 = _mm512_loadu_pd(rotations.post_im.as_ptr().add(k));
            let wr0 = _mm512_sub_pd(_mm512_mul_pd(rv0, cv0), _mm512_mul_pd(iv0, sv0));
            let wi0 = _mm512_add_pd(_mm512_mul_pd(rv0, sv0), _mm512_mul_pd(iv0, cv0));
            let wr0_f = _mm256_mul_ps(_mm512_cvtpd_ps(wr0), scale_v);
            let wi0_f = _mm256_mul_ps(_mm256_xor_ps(_mm512_cvtpd_ps(wi0), sign_mask), scale_v);

            let rv1 = _mm512_loadu_pd(re.as_ptr().add(k2));
            let iv1 = _mm512_loadu_pd(im.as_ptr().add(k2));
            let cv1 = _mm512_loadu_pd(rotations.post_re.as_ptr().add(k2));
            let sv1 = _mm512_loadu_pd(rotations.post_im.as_ptr().add(k2));
            let wr1 = _mm512_sub_pd(_mm512_mul_pd(rv1, cv1), _mm512_mul_pd(iv1, sv1));
            let wi1 = _mm512_add_pd(_mm512_mul_pd(rv1, sv1), _mm512_mul_pd(iv1, cv1));
            let wr1_f = _mm256_mul_ps(_mm512_cvtpd_ps(wr1), scale_v);
            let wi1_f = _mm256_mul_ps(_mm256_xor_ps(_mm512_cvtpd_ps(wi1), sign_mask), scale_v);

            let lo_pair = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(wi0_f), wr1_f);
            let hi_pair = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(wi1_f), wr0_f);
            _mm512_storeu_ps(
                out.as_mut_ptr().add(2 * k),
                _mm512_permutexvar_ps(interleave_rev, lo_pair),
            );
            _mm512_storeu_ps(
                out.as_mut_ptr().add(n - 16 - 2 * k),
                _mm512_permutexvar_ps(interleave_rev, hi_pair),
            );
        }
        k += 8;
    }
}

/// Everything [`imdct_half`] needs for one size `n` that does not depend on
/// the coefficients: the pre-rotation `exp(-iπk/n)` and post-rotation
/// `exp(-iπ(4k+1)/4n)` of each of the n/2 FFT points, the FFT's bit-reversed
/// order and its butterfly rotations. Each value is computed with the same
/// expression (for the butterflies the same running product) the transform
/// used to work out on every call, so it gives the same bits.
struct Rotations {
    #[cfg(test)]
    pre_re: Vec<f64>,
    #[cfg(test)]
    pre_im: Vec<f64>,
    /// Pre-rotation factors permuted into bit-reversed order for sequential FFT init.
    pre_re_rev: Vec<f64>,
    pre_im_rev: Vec<f64>,
    post_re: Vec<f64>,
    post_im: Vec<f64>,
    /// Where the bit-reversal permutation puts each point.
    reversed: Vec<u16>,
    /// The butterfly rotations of every stage, the stage of length `len`
    /// starting at `len / 2 - 1`.
    twiddle_re: Vec<f64>,
    twiddle_im: Vec<f64>,
}

impl Rotations {
    fn new(n: usize) -> Rotations {
        let m = n / 2;
        let (pre_re, pre_im): (Vec<f64>, Vec<f64>) = (0..m)
            .map(|k| {
                let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
                (c, s)
            })
            .unzip();
        let (post_re, post_im) = (0..m)
            .map(|k| {
                let (s, c) =
                    (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
                (c, s)
            })
            .unzip();
        // The swaps of the in-place bit-reversal, applied to the identity.
        let mut reversed: Vec<u16> = (0..m as u16).collect();
        let mut j = 0;
        for i in 1..m {
            let mut bit = m >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                reversed.swap(i, j);
            }
        }
        let pre_re_rev: Vec<f64> = reversed.iter().map(|&k| pre_re[k as usize]).collect();
        let pre_im_rev: Vec<f64> = reversed.iter().map(|&k| pre_im[k as usize]).collect();
        let mut twiddle_re = Vec::with_capacity(m.saturating_sub(1));
        let mut twiddle_im = Vec::with_capacity(m.saturating_sub(1));
        let mut len = 2;
        while len <= m {
            let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
            let (mut cr, mut ci) = (1.0, 0.0);
            for _ in 0..len / 2 {
                twiddle_re.push(cr);
                twiddle_im.push(ci);
                (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
            }
            len <<= 1;
        }
        Rotations {
            #[cfg(test)]
            pre_re,
            #[cfg(test)]
            pre_im,
            pre_re_rev,
            pre_im_rev,
            post_re,
            post_im,
            reversed,
            twiddle_re,
            twiddle_im,
        }
    }

    /// The butterfly stages of an in-place radix-2 forward DFT
    /// (`exp(-2πi nk/N)`) on points already in bit-reversed order.
    fn butterflies(&self, re: &mut [f64], im: &mut [f64]) {
        let m = re.len().min(im.len());
        let mut len = 2;
        while len <= m {
            let half = len / 2;
            let wr = &self.twiddle_re[half - 1..][..half];
            let wi = &self.twiddle_im[half - 1..][..half];
            let blocks = re[..m]
                .chunks_exact_mut(len)
                .zip(im[..m].chunks_exact_mut(len));
            for (re, im) in blocks {
                let (are, bre) = re.split_at_mut(half);
                let (aim, bim) = im.split_at_mut(half);
                butterfly_block(are, aim, bre, bim, wr, wi);
            }
            len <<= 1;
        }
    }
}

/// One block of butterflies: `a + w·b` into `a`, `a − w·b` into `b`.
#[inline(always)]
fn butterfly_block(
    are: &mut [f64],
    aim: &mut [f64],
    bre: &mut [f64],
    bim: &mut [f64],
    wr: &[f64],
    wi: &[f64],
) {
    let lanes = are
        .iter_mut()
        .zip(aim)
        .zip(bre.iter_mut().zip(bim))
        .zip(wr.iter().zip(wi));
    for (((ar, ai), (br, bi)), (&cr, &ci)) in lanes {
        let (tr, ti) = (*br * cr - *bi * ci, *br * ci + *bi * cr);
        (*br, *bi) = (*ar - tr, *ai - ti);
        (*ar, *ai) = (*ar + tr, *ai + ti);
    }
}

/// [`Rotations`] for subframes of 128, 256 and 512 samples.
fn rotations() -> &'static [Rotations; 3] {
    static ROTATIONS: OnceLock<[Rotations; 3]> = OnceLock::new();
    ROTATIONS.get_or_init(|| {
        [
            Rotations::new(128),
            Rotations::new(256),
            Rotations::new(512),
        ]
    })
}

/// `ff_sine_windows`: the rising half of a sine window of length `n`.
fn sine_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin() as f32)
        .collect()
}

// The frame decoder.

#[derive(Clone)]
struct Channel {
    prev_block_len: usize,
    transmit_coefs: bool,
    num_subframes: usize,
    subframe_len: [usize; MAX_SUBFRAMES],
    cur_subframe: usize,
    decoded_samples: usize,
    quant_step: i32,
    reuse_sf: bool,
    scale_factor_step: i32,
    max_scale_factor: i32,
    saved_scale_factors: [[i32; MAX_BANDS]; 2],
    scale_factor_idx: usize,
    /// Which of the two saved sets is in use for this subframe.
    scale_factors: usize,
    table_idx: usize,
    num_vec_coeffs: usize,
    coeffs: [f32; FRAME_SAMPLES],
    /// The frame's output, then half a frame of overlap for the next one.
    out: [f32; FRAME_SAMPLES + FRAME_SAMPLES / 2],
}

impl Channel {
    fn new() -> Self {
        Channel {
            prev_block_len: FRAME_SAMPLES,
            transmit_coefs: false,
            num_subframes: 0,
            subframe_len: [0; MAX_SUBFRAMES],
            cur_subframe: 0,
            decoded_samples: 0,
            quant_step: 0,
            reuse_sf: false,
            scale_factor_step: 1,
            max_scale_factor: 0,
            saved_scale_factors: [[0; MAX_BANDS]; 2],
            scale_factor_idx: 0,
            scale_factors: 0,
            table_idx: 0,
            num_vec_coeffs: 0,
            coeffs: [0.0; FRAME_SAMPLES],
            out: [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2],
        }
    }
}

/// Decodes the frames of one mono or stereo stream.
#[derive(Clone)]
pub struct Decoder {
    channels: usize,
    num_sfb: [usize; BLOCK_SIZES],
    sfb_offsets: [[usize; MAX_BANDS + 1]; BLOCK_SIZES],
    sf_offsets: [[[usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES],
    ch: [Channel; 2],
    // Per subframe.
    subframe_len: usize,
    channels_for_cur_subframe: usize,
    channel_indexes: [usize; 2],
    num_bands: usize,
    table_idx: usize,
    esc_len: u32,
    transmit_num_vec_coeffs: bool,
    transform: bool,
    transform_band: [bool; MAX_BANDS],
    parsed_all_subframes: bool,
}

/// What the decoder needs from the stream format: the channel count and
/// the sample rate, which sets the scale factor band layout.
impl Decoder {
    pub fn new(channels: usize, sample_rate: u32) -> Decoder {
        let channels = channels.clamp(1, 2);
        let rate = match sample_rate {
            r if r > 44_100 => 48_000,
            r if r > 32_000 => 44_100,
            r if r > 24_000 => 32_000,
            _ => 24_000,
        };
        let mut sfb_offsets = [[0usize; MAX_BANDS + 1]; BLOCK_SIZES];
        let mut num_sfb = [0usize; BLOCK_SIZES];
        for i in 0..BLOCK_SIZES {
            let subframe_len = FRAME_SAMPLES >> i;
            let offsets = &mut sfb_offsets[i];
            let mut band = 1;
            for &freq in CRITICAL_FREQ.iter().take(MAX_BANDS - 1) {
                if offsets[band - 1] >= subframe_len {
                    break;
                }
                let offset = ((subframe_len * 2 * freq as usize) / rate + 2) & !3;
                if offset > offsets[band - 1] {
                    offsets[band] = offset;
                    band += 1;
                }
                if offset >= subframe_len {
                    break;
                }
            }
            offsets[band - 1] = subframe_len;
            num_sfb[i] = band - 1;
        }
        let mut sf_offsets = [[[0usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES];
        for i in 0..BLOCK_SIZES {
            for b in 0..num_sfb[i] {
                let offset = ((sfb_offsets[i][b] + sfb_offsets[i][b + 1] - 1) << i) >> 1;
                for x in 0..BLOCK_SIZES {
                    let mut v = 0;
                    while v + 1 < MAX_BANDS && (sfb_offsets[x][v + 1] << x) < offset {
                        v += 1;
                    }
                    sf_offsets[i][x][b] = v;
                }
            }
        }
        Decoder {
            channels,
            num_sfb,
            sfb_offsets,
            sf_offsets,
            ch: [Channel::new(), Channel::new()],
            subframe_len: FRAME_SAMPLES,
            channels_for_cur_subframe: 0,
            channel_indexes: [0, 1],
            num_bands: 0,
            table_idx: 0,
            esc_len: 0,
            transmit_num_vec_coeffs: false,
            transform: false,
            transform_band: [false; MAX_BANDS],
            parsed_all_subframes: false,
        }
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Forgets the overlap with earlier frames (a new stream or a seek).
    pub fn reset(&mut self) {
        self.ch = [Channel::new(), Channel::new()];
    }

    /// Decodes one frame (`frame.data`, `frame.bits`) into a caller-provided
    /// slice of at least `FRAME_SAMPLES * self.channels()` interleaved samples,
    /// returning the number of samples written (zero heap allocations).
    pub fn decode_into(
        &mut self,
        data: &[u8],
        bits: usize,
        out: &mut [i16],
    ) -> Result<usize, Error> {
        let samples = FRAME_SAMPLES * self.channels;
        if out.len() < samples {
            return Err(Error("output buffer too small"));
        }
        let mut b = Bits {
            data,
            pos: 0,
            // Past the data there are only zeros to read. A count beyond it
            // would never let a stereo tile header overread, and its loop
            // takes no subframe on zero bits, so it would spin for good.
            end: bits.min(data.len().saturating_mul(8)),
        };
        let len = b.read(LENGTH_BITS) as usize;
        let result = self.frame(&mut b, len);
        if result.is_err() {
            // Whatever the frame held is lost; keep the stream's timing.
            for c in 0..self.channels {
                self.ch[c].out = [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2];
            }
        }
        if self.channels == 1 {
            pcm_convert_mono(&self.ch[0].out[..FRAME_SAMPLES], &mut out[..FRAME_SAMPLES]);
        } else {
            pcm_convert_stereo(
                &self.ch[0].out[..FRAME_SAMPLES],
                &self.ch[1].out[..FRAME_SAMPLES],
                &mut out[..FRAME_SAMPLES * 2],
            );
        }
        for c in 0..self.channels {
            self.ch[c].out.copy_within(FRAME_SAMPLES.., 0);
        }
        result.map(|()| samples)
    }

    /// Decodes one frame (`frame.data`, `frame.bits`) and appends
    /// `FRAME_SAMPLES` interleaved samples per channel to `out`.
    pub fn decode(&mut self, data: &[u8], bits: usize, out: &mut Vec<i16>) -> Result<(), Error> {
        let samples = FRAME_SAMPLES * self.channels;
        let base = out.len();
        out.resize(base + samples, 0);
        self.decode_into(data, bits, &mut out[base..base + samples])
            .map(|_| ())
    }

    /// The overlap left after the last frame, then silence: half a frame of
    /// samples per channel.
    pub fn flush(&mut self, out: &mut Vec<i16>) {
        out.reserve((FRAME_SAMPLES / 2) * self.channels);
        for i in 0..FRAME_SAMPLES / 2 {
            for c in 0..self.channels {
                out.push(to_i16(self.ch[c].out[i]));
            }
        }
        self.reset();
    }

    fn frame(&mut self, b: &mut Bits, len: usize) -> Result<(), Error> {
        self.tile_header(b)?;
        // Post-processing transform.
        if self.channels > 1 && b.bit() && b.bit() {
            b.read((self.channels * self.channels * 4) as u32);
        }
        // Dynamic range compression gain, unused.
        b.read(8);
        if b.bit() {
            // Trim at start and end, which only WMA Pro files apply.
            if b.bit() {
                b.read(log2(FRAME_SAMPLES * 2));
            }
            if b.bit() {
                b.read(log2(FRAME_SAMPLES * 2));
            }
        }
        self.parsed_all_subframes = false;
        for c in 0..self.channels {
            let ch = &mut self.ch[c];
            ch.decoded_samples = 0;
            ch.cur_subframe = 0;
            ch.reuse_sf = false;
        }
        while !self.parsed_all_subframes {
            self.subframe(b)?;
        }
        // FFmpeg flags `len != consumed + 2` but keeps the samples; so do we.
        if b.overread() || b.consumed() > len {
            return Err(Error("frame overread"));
        }
        Ok(())
    }

    fn subframe_length(&self, b: &mut Bits, offset: usize) -> Result<usize, Error> {
        if offset == FRAME_SAMPLES - MIN_SUBFRAME {
            return Ok(MIN_SUBFRAME);
        }
        // Four subframe sizes: a 1-bit "not maximal", then 1 bit of shift.
        let shift = if b.bit() { 1 + b.read(1) } else { 0 };
        let len = FRAME_SAMPLES >> shift;
        if len < MIN_SUBFRAME {
            return Err(Error("subframe length"));
        }
        Ok(len)
    }

    fn tile_header(&mut self, b: &mut Bits) -> Result<(), Error> {
        let mut num_samples = [0usize; 2];
        let mut contains = [false; 2];
        let mut channels_for_cur_subframe = self.channels;
        let mut min_channel_len = 0;
        for c in 0..self.channels {
            self.ch[c].num_subframes = 0;
        }
        let fixed = b.bit();
        loop {
            for c in 0..self.channels {
                contains[c] = num_samples[c] == min_channel_len
                    && (fixed
                        || channels_for_cur_subframe == 1
                        || min_channel_len == FRAME_SAMPLES - MIN_SUBFRAME
                        || b.bit());
            }
            let subframe_len = self.subframe_length(b, min_channel_len)?;
            min_channel_len += subframe_len;
            for c in 0..self.channels {
                let ch = &mut self.ch[c];
                if contains[c] {
                    if ch.num_subframes >= MAX_SUBFRAMES {
                        return Err(Error("too many subframes"));
                    }
                    ch.subframe_len[ch.num_subframes] = subframe_len;
                    num_samples[c] += subframe_len;
                    ch.num_subframes += 1;
                    if num_samples[c] > FRAME_SAMPLES {
                        return Err(Error("channel longer than a frame"));
                    }
                } else if num_samples[c] <= min_channel_len {
                    if num_samples[c] < min_channel_len {
                        channels_for_cur_subframe = 0;
                        min_channel_len = num_samples[c];
                    }
                    channels_for_cur_subframe += 1;
                }
            }
            if min_channel_len >= FRAME_SAMPLES || b.overread() {
                break;
            }
        }
        if b.overread() {
            return Err(Error("tile header"));
        }
        Ok(())
    }

    fn channel_transform(&mut self, b: &mut Bits) -> Result<(), Error> {
        self.transform = false;
        if self.channels == 1 {
            return Ok(());
        }
        if b.bit() {
            return Err(Error("channel transform bit"));
        }
        // One group holding every channel of the subframe.
        if self.channels_for_cur_subframe == 2 {
            if b.bit() {
                if b.bit() {
                    return Err(Error("channel transform type"));
                }
            } else {
                self.transform = true;
            }
        }
        if self.transform {
            if !b.bit() {
                for i in 0..self.num_bands {
                    self.transform_band[i] = b.bit();
                }
            } else {
                self.transform_band = [true; MAX_BANDS];
            }
        }
        Ok(())
    }

    fn coefficients(&mut self, b: &mut Bits, c: usize) -> Result<(), Error> {
        /// Bit patterns for `0.0..=15.0` as `f32`, avoiding int->float conversion in `vec4`.
        const VEC4_F32_BITS: [u32; 16] = [
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            4.0f32.to_bits(),
            5.0f32.to_bits(),
            6.0f32.to_bits(),
            7.0f32.to_bits(),
            8.0f32.to_bits(),
            9.0f32.to_bits(),
            10.0f32.to_bits(),
            11.0f32.to_bits(),
            12.0f32.to_bits(),
            13.0f32.to_bits(),
            14.0f32.to_bits(),
            15.0f32.to_bits(),
        ];
        let codes = codes();
        let table = b.bit() as usize;
        let (run, level): (&[u16], &[f32]) = if table == 1 {
            (&COEF1_RUN, &COEF1_LEVEL)
        } else {
            (&COEF0_RUN, &COEF0_LEVEL)
        };
        let subframe_len = self.subframe_len;
        let zero_limit = subframe_len >> 8;
        let ch = &mut self.ch[c];
        let mut rl_mode = false;
        let mut cur = 0;
        let mut num_zeros = 0;
        while (self.transmit_num_vec_coeffs || !rl_mode) && cur + 3 < ch.num_vec_coeffs {
            let (idx, mut tail) = codes.vec4.read_with_tail(b);
            if idx == 0 {
                ch.coeffs[cur] = 0.0;
                ch.coeffs[cur + 1] = 0.0;
                ch.coeffs[cur + 2] = 0.0;
                ch.coeffs[cur + 3] = 0.0;
                num_zeros += 4;
                rl_mode |= num_zeros > zero_limit;
                cur += 4;
            } else if idx > 0 {
                // `VEC4` max code length is 14 bits, so all <= 4 sign bits sit in `tail`.
                let vals = [
                    (idx >> 12) as usize,
                    ((idx >> 8) & 0xf) as usize,
                    ((idx >> 4) & 0xf) as usize,
                    (idx & 0xf) as usize,
                ];
                let mut signs = 0usize;
                for v in vals {
                    if v != 0 {
                        let neg_bit = ((tail >> 31) ^ 1) << 31;
                        tail <<= 1;
                        signs += 1;
                        ch.coeffs[cur] = f32::from_bits(VEC4_F32_BITS[v] | neg_bit);
                        num_zeros = 0;
                    } else {
                        ch.coeffs[cur] = 0.0;
                        num_zeros += 1;
                        rl_mode |= num_zeros > zero_limit;
                    }
                    cur += 1;
                }
                b.pos += signs;
            } else {
                let mut vals = [0u32; 4];
                for i in (0..4).step_by(2) {
                    let idx = codes.vec2.read(b);
                    if idx < 0 {
                        for v in &mut vals[i..i + 2] {
                            let mut x = codes.vec1.read(b) as u32;
                            if x as usize == VEC1.len() - 1 {
                                x += large_value(b);
                            }
                            *v = x;
                        }
                    } else {
                        vals[i] = (idx >> 4) as u32;
                        vals[i + 1] = (idx & 0xf) as u32;
                    }
                }
                let mut sign_bits = b.peek32();
                let mut signs = 0usize;
                for v in vals {
                    if v != 0 {
                        let negative = (sign_bits >> 31) == 0;
                        sign_bits <<= 1;
                        signs += 1;
                        ch.coeffs[cur] = if negative { -(v as f32) } else { v as f32 };
                        num_zeros = 0;
                    } else {
                        ch.coeffs[cur] = 0.0;
                        num_zeros += 1;
                        rl_mode |= num_zeros > zero_limit;
                    }
                    cur += 1;
                }
                b.pos += signs;
            }
            if b.overread() {
                return Err(Error("vector coefficients"));
            }
        }
        if cur < subframe_len {
            ch.coeffs[cur..subframe_len].fill(0.0);
            // `ff_wma_run_level_decode`, version 1.
            let mask = subframe_len - 1;
            let mut offset = cur;
            while offset < subframe_len {
                // `COEF0`/`COEF1` max code length is 22 bits, so the trailing sign bit sits at bit 31 of `tail`.
                let (code, tail) = codes.coef[table].read_with_tail(b);
                if code > 1 {
                    offset += run[code as usize] as usize;
                    b.pos += 1;
                    let negative = (tail >> 31) == 0;
                    let v = level[code as usize];
                    ch.coeffs[offset & mask] = if negative { -v } else { v };
                } else if code == 1 {
                    break;
                } else {
                    let value = large_value(b) as i32;
                    if b.bit() {
                        if b.bit() {
                            if b.bit() {
                                // A broken escape ends the channel's
                                // coefficients, as in FFmpeg.
                                break;
                            }
                            offset += b.read(self.esc_len) as usize + 4;
                        } else {
                            offset += b.read(2) as usize + 1;
                        }
                    }
                    let negative = !b.bit();
                    ch.coeffs[offset & mask] = if negative { -value } else { value } as f32;
                }
                if b.overread() {
                    return Err(Error("run level coefficients"));
                }
                offset += 1;
            }
        }
        Ok(())
    }

    fn scale_factors(&mut self, b: &mut Bits) -> Result<(), Error> {
        let codes = codes();
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            let sf_offsets = self.sf_offsets[self.table_idx][self.ch[c].table_idx];
            let ch = &mut self.ch[c];
            let target = 1 - ch.scale_factor_idx;
            ch.scale_factors = target;
            if ch.reuse_sf {
                let from = ch.saved_scale_factors[ch.scale_factor_idx];
                for (sf, &offset) in ch.saved_scale_factors[target].iter_mut().zip(&sf_offsets).take(self.num_bands) {
                    *sf = from[offset];
                }
            }
            if ch.cur_subframe == 0 || b.bit() {
                if !ch.reuse_sf {
                    ch.scale_factor_step = b.read(2) as i32 + 1;
                    let mut val = 45 / ch.scale_factor_step;
                    for band in 0..self.num_bands {
                        val += codes.scale.read(b);
                        ch.saved_scale_factors[target][band] = val;
                    }
                } else {
                    let mut band = 0;
                    while band < self.num_bands {
                        let (idx, tail) = codes.scale_rl.read_with_tail(b);
                        let (skip, val, negative) = match idx {
                            0 => {
                                let code = b.read(14);
                                ((code & 0x3f) >> 1, (code >> 6) as i32, code & 1 == 0)
                            }
                            1 => break,
                            _ => {
                                b.pos += 1;
                                (
                                    SCALE_RL_RUN[idx as usize] as u32,
                                    SCALE_RL_LEVEL[idx as usize] as i32,
                                    (tail >> 31) == 0,
                                )
                            }
                        };
                        band += skip as usize;
                        if band >= self.num_bands {
                            return Err(Error("scale factor run"));
                        }
                        ch.saved_scale_factors[target][band] += if negative { -val } else { val };
                        band += 1;
                    }
                }
                ch.scale_factor_idx = target;
                ch.table_idx = self.table_idx;
                ch.reuse_sf = true;
            }
            let sf = &ch.saved_scale_factors[ch.scale_factors][..self.num_bands];
            ch.max_scale_factor = sf.iter().copied().max().unwrap_or(0);
        }
        Ok(())
    }

    fn subframe(&mut self, b: &mut Bits) -> Result<(), Error> {
        let mut offset = FRAME_SAMPLES;
        let mut subframe_len = FRAME_SAMPLES;
        let mut total_samples = FRAME_SAMPLES * self.channels;
        for c in 0..self.channels {
            let ch = &self.ch[c];
            if offset > ch.decoded_samples {
                offset = ch.decoded_samples;
                subframe_len = ch.subframe_len[ch.cur_subframe.min(MAX_SUBFRAMES - 1)];
            }
        }
        self.channels_for_cur_subframe = 0;
        for c in 0..self.channels {
            let ch = &mut self.ch[c];
            total_samples -= ch.decoded_samples;
            if offset == ch.decoded_samples
                && ch.cur_subframe < ch.num_subframes
                && subframe_len == ch.subframe_len[ch.cur_subframe]
            {
                total_samples -= subframe_len;
                ch.decoded_samples += subframe_len;
                self.channel_indexes[self.channels_for_cur_subframe] = c;
                self.channels_for_cur_subframe += 1;
            }
        }
        if self.channels_for_cur_subframe == 0 {
            return Err(Error("no channel in subframe"));
        }
        if total_samples == 0 {
            self.parsed_all_subframes = true;
        }
        self.table_idx = log2(FRAME_SAMPLES / subframe_len) as usize;
        self.num_bands = self.num_sfb[self.table_idx];
        self.subframe_len = subframe_len;
        self.esc_len = log2(subframe_len - 1) + 1;

        // Extended header: fill bits.
        if b.bit() {
            let mut fill = b.read(2) as usize;
            if fill == 0 {
                let len = b.read(4);
                fill = b.read(len) as usize + 1;
            }
            b.pos += fill;
        }
        if b.bit() {
            return Err(Error("reserved bit"));
        }
        self.channel_transform(b)?;

        let mut transmit_coeffs = false;
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            self.ch[c].transmit_coefs = b.bit();
            transmit_coeffs |= self.ch[c].transmit_coefs;
        }
        if transmit_coeffs {
            self.transmit_num_vec_coeffs = b.bit();
            if self.transmit_num_vec_coeffs {
                let num_bits = log2(subframe_len.div_ceil(4)) + 1;
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes[i];
                    let n = (b.read(num_bits) << 2) as usize;
                    if n > subframe_len {
                        return Err(Error("vector coefficient count"));
                    }
                    self.ch[c].num_vec_coeffs = n;
                }
            } else {
                for i in 0..self.channels_for_cur_subframe {
                    self.ch[self.channel_indexes[i]].num_vec_coeffs = subframe_len;
                }
            }
            // Quantisation step (16-bit samples: 90 * 16 >> 4).
            let mut quant_step = 90;
            let mut step = b.signed(6);
            quant_step += step;
            if step == -32 || step == 31 {
                let negative = step == -32;
                let mut quant = 0;
                while b.pos + 5 < b.end {
                    step = b.read(5) as i32;
                    if step != 31 {
                        break;
                    }
                    quant += 31;
                }
                quant_step += if negative { -(quant + step) } else { quant + step };
            }
            if self.channels_for_cur_subframe == 1 {
                self.ch[self.channel_indexes[0]].quant_step = quant_step;
            } else {
                let modifier_len = b.read(3);
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes[i];
                    self.ch[c].quant_step = quant_step;
                    if b.bit() {
                        self.ch[c].quant_step += if modifier_len > 0 {
                            b.read(modifier_len) as i32 + 1
                        } else {
                            1
                        };
                    }
                }
            }
            self.scale_factors(b)?;
        }

        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            if self.ch[c].transmit_coefs && b.pos < b.end {
                self.coefficients(b, c)?;
            } else {
                self.ch[c].coeffs[..subframe_len].fill(0.0);
            }
        }

        // Where this subframe's samples go in the channel output.
        let at = offset + FRAME_SAMPLES / 2;
        if transmit_coeffs {
            self.inverse_channel_transform();
            // Output in [-1, 1] for 16-bit streams.
            let scale = 2.0 / subframe_len as f32 / 32768.0;
            let sfb = self.sfb_offsets[self.table_idx];
            let mut tmp = [0f32; FRAME_SAMPLES];
            for i in 0..self.channels_for_cur_subframe {
                let ch = &mut self.ch[self.channel_indexes[i]];
                let sf = ch.saved_scale_factors[ch.scale_factors];
                for band in 0..self.num_bands {
                    let start = sfb[band];
                    let end = sfb[band + 1].min(subframe_len);
                    let exp = ch.quant_step - (ch.max_scale_factor - sf[band]) * ch.scale_factor_step;
                    let quant = pow10_db(exp);
                    scale_band_f32(&ch.coeffs[start..end], &mut tmp[start..end], quant);
                }
                imdct_half(&tmp[..subframe_len], &mut ch.out[at..at + subframe_len], scale);
            }
        } else {
            for i in 0..self.channels_for_cur_subframe {
                self.ch[self.channel_indexes[i]].out[at..at + subframe_len].fill(0.0);
            }
        }

        // Window and overlap-add with the previous block.
        for i in 0..self.channels_for_cur_subframe {
            let ch = &mut self.ch[self.channel_indexes[i]];
            let mut winlen = ch.prev_block_len;
            let mut start = at - winlen / 2;
            if subframe_len < winlen {
                start += (winlen - subframe_len) / 2;
                winlen = subframe_len;
            }
            window_overlap(&mut ch.out[start..start + winlen], &windows()[log2(winlen) as usize - 7]);
            ch.prev_block_len = subframe_len;
        }

        for i in 0..self.channels_for_cur_subframe {
            let ch = &mut self.ch[self.channel_indexes[i]];
            if ch.cur_subframe >= ch.num_subframes {
                return Err(Error("subframe overrun"));
            }
            ch.cur_subframe += 1;
        }
        if b.overread() {
            return Err(Error("subframe overread"));
        }
        Ok(())
    }

    fn inverse_channel_transform(&mut self) {
        if !self.transform || self.channels_for_cur_subframe != 2 {
            return;
        }
        let sfb = self.sfb_offsets[self.table_idx];
        let [a, b] = &mut self.ch;
        for band in 0..self.num_bands {
            let start = sfb[band];
            let end = sfb[band + 1].min(self.subframe_len);
            if self.transform_band[band] {
                butterfly_channel_band(&mut a.coeffs[start..end], &mut b.coeffs[start..end]);
            } else {
                scale_band_inplace(&mut a.coeffs[start..end], 181.0 / 128.0);
                scale_band_inplace(&mut b.coeffs[start..end], 181.0 / 128.0);
            }
        }
    }
}

/// Bit-exact cached lookup for `10f32.powf(exp as f32 / 20.0)`.
#[inline(always)]
fn pow10_db(exp: i32) -> f32 {
    const MIN_EXP: i32 = -128;
    const LEN: usize = 384;
    static TABLE: OnceLock<[f32; LEN]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        std::array::from_fn(|i| 10f32.powf((i as i32 + MIN_EXP) as f32 / 20.0))
    });
    let idx = exp.wrapping_sub(MIN_EXP) as usize;
    if idx < LEN {
        table[idx]
    } else {
        10f32.powf(exp as f32 / 20.0)
    }
}

/// Sine windows for blocks of 128, 256 and 512 samples.
fn windows() -> &'static [Vec<f32>; 3] {
    static WINDOWS: OnceLock<[Vec<f32>; 3]> = OnceLock::new();
    WINDOWS.get_or_init(|| [sine_window(128), sine_window(256), sine_window(512)])
}

/// FFmpeg's `vector_fmul_window` in place: the first half of `block` holds
/// the previous block's tail, the second half the current block's head.
fn window_overlap(block: &mut [f32], window: &[f32]) {
    let len = block.len() / 2;
    #[cfg(target_arch = "x86_64")]
    if window.len() >= 2 * len {
        if len >= 16 && len.is_multiple_of(16) && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: runtime check confirmed AVX-512F support, `len` is a positive multiple of 16,
            // `block.len() >= 2 * len`, and `window.len() >= 2 * len`.
            unsafe { window_overlap_avx512(block, window, len) };
            return;
        }
        if len >= 8 && len.is_multiple_of(8) && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime check confirmed AVX2 support, `len` is a positive multiple of 8,
            // `block.len() >= 2 * len`, and `window.len() >= 2 * len`.
            unsafe { window_overlap_avx2(block, window, len) };
            return;
        }
    }
    window_overlap_scalar(block, window, len);
}

fn window_overlap_scalar(block: &mut [f32], window: &[f32], len: usize) {
    for k in 0..len {
        let (i, j) = (k, 2 * len - 1 - k);
        let (s0, s1) = (block[i], block[j]);
        let (wi, wj) = (window[i], window[j]);
        block[i] = s0 * wj - s1 * wi;
        block[j] = s0 * wi + s1 * wj;
    }
}

/// IEEE-754 bit-exact AVX-512F 16-wide `window_overlap` (no FMA).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)] // AVX-512 intrinsics stabilized in 1.89; workspace toolchain is 1.98.1 with runtime CPUID dispatch.
unsafe fn window_overlap_avx512(block: &mut [f32], window: &[f32], len: usize) {
    use std::arch::x86_64::*;
    debug_assert!(2 * len <= block.len() && 2 * len <= window.len() && len.is_multiple_of(16));
    let rev = _mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let total = 2 * len;
    let mut k = 0usize;
    while k < len {
        let hi_off = total - 16 - k;
        // SAFETY: `k + 16 <= len` and `hi_off >= len`, so `[k..k+16]` and
        // `[hi_off..hi_off+16]` are disjoint and within `block` and `window`.
        unsafe {
            let s0 = _mm512_loadu_ps(block.as_ptr().add(k));
            let s1 = _mm512_permutexvar_ps(rev, _mm512_loadu_ps(block.as_ptr().add(hi_off)));
            let wi = _mm512_loadu_ps(window.as_ptr().add(k));
            let wj = _mm512_permutexvar_ps(rev, _mm512_loadu_ps(window.as_ptr().add(hi_off)));
            let out_i = _mm512_sub_ps(_mm512_mul_ps(s0, wj), _mm512_mul_ps(s1, wi));
            let out_j = _mm512_add_ps(_mm512_mul_ps(s0, wi), _mm512_mul_ps(s1, wj));
            let out_j_rev = _mm512_permutexvar_ps(rev, out_j);
            _mm512_storeu_ps(block.as_mut_ptr().add(k), out_i);
            _mm512_storeu_ps(block.as_mut_ptr().add(hi_off), out_j_rev);
        }
        k += 16;
    }
}

/// IEEE-754 bit-exact AVX2 8-wide `window_overlap` (no FMA).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn window_overlap_avx2(block: &mut [f32], window: &[f32], len: usize) {
    use std::arch::x86_64::*;
    debug_assert!(2 * len <= block.len() && 2 * len <= window.len());
    let mut k = 0usize;
    let total = 2 * len;
    while k < len {
        let hi_off = total - 8 - k;
        // SAFETY: `k + 8 <= len` and `hi_off >= len`, so `[k..k+8]` and
        // `[hi_off..hi_off+8]` are disjoint and within `block` and `window`.
        unsafe {
            let s0 = _mm256_loadu_ps(block.as_ptr().add(k));
            let s1_raw = _mm256_loadu_ps(block.as_ptr().add(hi_off));
            let s1_p = _mm256_permute_ps::<0x1B>(s1_raw);
            let s1 = _mm256_permute2f128_ps::<0x01>(s1_p, s1_p);
            let wi = _mm256_loadu_ps(window.as_ptr().add(k));
            let wj_raw = _mm256_loadu_ps(window.as_ptr().add(hi_off));
            let wj_p = _mm256_permute_ps::<0x1B>(wj_raw);
            let wj = _mm256_permute2f128_ps::<0x01>(wj_p, wj_p);
            let out_i = _mm256_sub_ps(_mm256_mul_ps(s0, wj), _mm256_mul_ps(s1, wi));
            let out_j = _mm256_add_ps(_mm256_mul_ps(s0, wi), _mm256_mul_ps(s1, wj));
            let out_j_p = _mm256_permute_ps::<0x1B>(out_j);
            let out_j_rev = _mm256_permute2f128_ps::<0x01>(out_j_p, out_j_p);
            _mm256_storeu_ps(block.as_mut_ptr().add(k), out_i);
            _mm256_storeu_ps(block.as_mut_ptr().add(hi_off), out_j_rev);
        }
        k += 8;
    }
}

#[inline]
fn scale_band_f32(src: &[f32], dst: &mut [f32], quant: f32) {
    let len = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if len >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime check confirmed AVX2 and `len <= src.len().min(dst.len())`.
        unsafe { scale_band_f32_avx2(src, dst, len, quant) };
        return;
    }
    for i in 0..len {
        dst[i] = src[i] * quant;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_band_f32_avx2(src: &[f32], dst: &mut [f32], len: usize, quant: f32) {
    use std::arch::x86_64::*;
    let qv = _mm256_set1_ps(quant);
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len <= src.len().min(dst.len())`.
        unsafe {
            let v = _mm256_loadu_ps(src.as_ptr().add(i));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_mul_ps(v, qv));
        }
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len <= src.len().min(dst.len())`.
        unsafe { *dst.get_unchecked_mut(i) = *src.get_unchecked(i) * quant };
        i += 1;
    }
}

#[inline]
fn scale_band_inplace(data: &mut [f32], factor: f32) {
    let len = data.len();
    #[cfg(target_arch = "x86_64")]
    if len >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime check confirmed AVX2 and `len == data.len()`.
        unsafe { scale_band_inplace_avx2(data, len, factor) };
        return;
    }
    for v in data {
        *v *= factor;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_band_inplace_avx2(data: &mut [f32], len: usize, factor: f32) {
    use std::arch::x86_64::*;
    let fv = _mm256_set1_ps(factor);
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len == data.len()`.
        unsafe {
            let p = data.as_mut_ptr().add(i);
            _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), fv));
        }
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len == data.len()`.
        unsafe { *data.get_unchecked_mut(i) *= factor };
        i += 1;
    }
}

#[inline]
fn butterfly_channel_band(a: &mut [f32], b: &mut [f32]) {
    let len = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    if len >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime check confirmed AVX2 and `len <= a.len().min(b.len())`.
        unsafe { butterfly_channel_band_avx2(a, b, len) };
        return;
    }
    for i in 0..len {
        let (l, r) = (a[i], b[i]);
        (a[i], b[i]) = (l - r, l + r);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn butterfly_channel_band_avx2(a: &mut [f32], b: &mut [f32], len: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len <= a.len().min(b.len())`, and `a` & `b` are disjoint `&mut` slices.
        unsafe {
            let pa = a.as_mut_ptr().add(i);
            let pb = b.as_mut_ptr().add(i);
            let l = _mm256_loadu_ps(pa);
            let r = _mm256_loadu_ps(pb);
            _mm256_storeu_ps(pa, _mm256_sub_ps(l, r));
            _mm256_storeu_ps(pb, _mm256_add_ps(l, r));
        }
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len <= a.len().min(b.len())`.
        unsafe {
            let l = *a.get_unchecked(i);
            let r = *b.get_unchecked(i);
            *a.get_unchecked_mut(i) = l - r;
            *b.get_unchecked_mut(i) = l + r;
        }
        i += 1;
    }
}

/// Bit-exact AVX2 conversion of 8 `f32` samples matching `to_i16(v)`:
/// `(v * 32768.0).round().clamp(-32768.0, 32767.0) as i16` (ties away from zero,
/// NaN -> 0, ±Inf -> ±max).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn f32x8_to_i32_exact_avx2(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let scale = _mm256_set1_ps(32768.0);
    let sign_bit = _mm256_set1_ps(-0.0);
    // Largest f32 strictly less than 0.5 (`0.5 - 2^-25`): adding copysign(half_down, s)
    // and truncating toward zero matches IEEE round-ties-away-from-zero bit-for-bit across
    // all f32 values within [-32768, 32767].
    let half_down = _mm256_set1_ps(f32::from_bits(0x3eff_ffff));
    let lo = _mm256_set1_ps(-32768.0);
    let hi = _mm256_set1_ps(32767.0);
    let s = _mm256_mul_ps(v, scale);
    let bias = _mm256_or_ps(half_down, _mm256_and_ps(s, sign_bit));
    let biased = _mm256_add_ps(s, bias);
    let clamped = _mm256_min_ps(_mm256_max_ps(biased, lo), hi);
    let ordered = _mm256_cmp_ps::<_CMP_ORD_Q>(s, s);
    _mm256_cvttps_epi32(_mm256_and_ps(clamped, ordered))
}

fn pcm_convert_mono(src: &[f32], dst: &mut [i16]) {
    let len = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if len >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime check confirmed AVX2 and `len <= src.len().min(dst.len())`.
        unsafe { pcm_convert_mono_avx2(src, dst, len) };
        return;
    }
    for i in 0..len {
        dst[i] = to_i16(src[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pcm_convert_mono_avx2(src: &[f32], dst: &mut [i16], len: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len <= src.len().min(dst.len())`.
        unsafe {
            let a = f32x8_to_i32_exact_avx2(_mm256_loadu_ps(src.as_ptr().add(i)));
            let b = f32x8_to_i32_exact_avx2(_mm256_loadu_ps(src.as_ptr().add(i + 8)));
            let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(a, b));
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), packed);
        }
        i += 16;
    }
    while i < len {
        // SAFETY: `i < len <= src.len().min(dst.len())`.
        unsafe { *dst.get_unchecked_mut(i) = to_i16(*src.get_unchecked(i)) };
        i += 1;
    }
}

fn pcm_convert_stereo(s0: &[f32], s1: &[f32], dst: &mut [i16]) {
    let frames = s0.len().min(s1.len()).min(dst.len() / 2);
    #[cfg(target_arch = "x86_64")]
    if frames >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime check confirmed AVX2 and `frames <= s0.len().min(s1.len())`
        // with `2 * frames <= dst.len()`.
        unsafe { pcm_convert_stereo_avx2(s0, s1, dst, frames) };
        return;
    }
    for i in 0..frames {
        dst[2 * i] = to_i16(s0[i]);
        dst[2 * i + 1] = to_i16(s1[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pcm_convert_stereo_avx2(s0: &[f32], s1: &[f32], dst: &mut [i16], frames: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= frames {
        // SAFETY: `i + 8 <= frames`, so `s0[i..i+8]`, `s1[i..i+8]`, and `dst[2*i..2*i+16]` are valid.
        unsafe {
            let l = f32x8_to_i32_exact_avx2(_mm256_loadu_ps(s0.as_ptr().add(i)));
            let r = f32x8_to_i32_exact_avx2(_mm256_loadu_ps(s1.as_ptr().add(i)));
            let lo = _mm256_unpacklo_epi32(l, r);
            let hi = _mm256_unpackhi_epi32(l, r);
            let interleaved = _mm256_packs_epi32(lo, hi);
            _mm256_storeu_si256(dst.as_mut_ptr().add(2 * i).cast(), interleaved);
        }
        i += 8;
    }
    while i < frames {
        // SAFETY: `i < frames` and `2 * i + 1 < dst.len()`.
        unsafe {
            *dst.get_unchecked_mut(2 * i) = to_i16(*s0.get_unchecked(i));
            *dst.get_unchecked_mut(2 * i + 1) = to_i16(*s1.get_unchecked(i));
        }
        i += 1;
    }
}

fn to_i16(v: f32) -> i16 {
    (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes `value` as `n` bits, MSB first, at bit `pos`.
    fn put_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
        for i in 0..n as usize {
            if value >> (n as usize - 1 - i) & 1 == 1 {
                data[(pos + i) / 8] |= 1 << (7 - (pos + i) % 8);
            }
        }
    }

    /// A damaged packet whose first frame says it is 0 bits long: finding
    /// the frame after a later one must give up, not walk in place forever
    /// (found by random-input testing).
    #[test]
    fn a_zero_length_frame_before_the_start_ends_the_search() {
        let mut data = vec![0u8; PACKET_BYTES];
        // Two frames, the first at payload bit 0; its 15-bit length stays 0.
        put_bits(&mut data, 0, 32, 2 << 26);
        let start = HEADER_BITS + 100;
        put_bits(&mut data, start, LENGTH_BITS, 200);
        let frame = read_frame(&data, start).expect("the frame at `start` is well formed");
        assert_eq!(frame.bits, 200);
        assert_eq!(frame.next, None);
    }

    /// A frame that crosses a packet where no frame begins (a full
    /// continuation) and ends in another such packet, followed by padding: the
    /// next frame is the first one of the next packet that has frames, not the
    /// padding the frame ended in.
    #[test]
    fn the_frame_after_continuation_packets_starts_in_the_next_packet_with_frames() {
        let mut data = vec![0u8; 4 * PACKET_BYTES];
        let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
        put_bits(&mut data, 0, 32, header(2, 0));
        // Packet 1 is all of one frame; packet 2 holds only its last 64 bits.
        put_bits(&mut data, PACKET_BITS, 32, header(0, 0x7fff));
        put_bits(&mut data, 2 * PACKET_BITS, 32, header(0, 64));
        put_bits(&mut data, 3 * PACKET_BITS, 32, header(1, 0));
        // A first frame of 16000 bits, then one from the end of its payload
        // through packets 1 and 2.
        let second = HEADER_BITS + 16000;
        put_bits(&mut data, HEADER_BITS, LENGTH_BITS, 16000);
        let tail = PACKET_BITS - second;
        let bits = tail + (PACKET_BITS - HEADER_BITS) + 64;
        put_bits(&mut data, second, LENGTH_BITS, bits as u32);
        put_bits(&mut data, 3 * PACKET_BITS + HEADER_BITS, LENGTH_BITS, 100);
        let first = read_frame(&data, HEADER_BITS).unwrap();
        assert_eq!(first.next, Some(second));
        let frame = read_frame(&data, second).unwrap();
        assert_eq!(frame.bits, bits);
        assert_eq!(frame.next, Some(3 * PACKET_BITS + HEADER_BITS));
        assert_eq!(read_frame(&data, 3 * PACKET_BITS + HEADER_BITS).unwrap().next, None);
    }

    /// The direct sum `imdct_half` stands for (FFmpeg's naive inverse MDCT:
    /// the standard formula, negated).
    fn imdct_reference(input: &[f32]) -> Vec<f32> {
        let n = input.len();
        (0..n)
            .map(|j| {
                let t = (j + n / 2) as f64 + 0.5 + n as f64 / 2.0;
                -(input
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| x as f64 * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos())
                    .sum::<f64>() as f32)
            })
            .collect()
    }

    #[test]
    fn fast_imdct_matches_the_direct_sum() {
        for n in [128usize, 256, 512] {
            let input: Vec<f32> = (0..n).map(|i| ((i * 7919) % 97) as f32 - 48.0).collect();
            let mut fast = vec![0f32; n];
            imdct_half(&input, &mut fast, 1.0);
            let reference = imdct_reference(&input);
            for (a, b) in fast.iter().zip(&reference) {
                assert!((a - b).abs() < 1e-2 * (1.0 + b.abs()), "n {n}: {a} vs {b}");
            }
        }
    }

    /// The transform as it was before [`Rotations`]: every rotation worked
    /// out again on each call, the FFT on two fresh buffers.
    fn imdct_half_untabled(input: &[f32], out: &mut [f32], scale: f32) {
        let n = input.len();
        let m = n / 2;
        let mut re = vec![0f64; m];
        let mut im = vec![0f64; m];
        for k in 0..m {
            let (a, b) = (input[2 * k] as f64, input[n - 1 - 2 * k] as f64);
            let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
            (re[k], im[k]) = (a * c - b * s, a * s + b * c);
        }
        let mut j = 0;
        for i in 1..m {
            let mut bit = m >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= m {
            let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
            for start in (0..m).step_by(len) {
                let (mut cr, mut ci) = (1.0, 0.0);
                for k in 0..len / 2 {
                    let (a, b) = (start + k, start + k + len / 2);
                    let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                    (re[b], im[b]) = (re[a] - tr, im[a] - ti);
                    (re[a], im[a]) = (re[a] + tr, im[a] + ti);
                    (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
                }
            }
            len <<= 1;
        }
        for k in 0..m {
            let (s, c) = (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
            let (wr, wi) = (re[k] * c - im[k] * s, re[k] * s + im[k] * c);
            out[n - 1 - 2 * k] = (wr as f32) * scale;
            out[2 * k] = -(wi as f32) * scale;
        }
    }

    /// Pseudo-random coefficients spread over many magnitudes, as dequantised
    /// subframes are.
    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let mantissa = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                mantissa * 2f32.powi((state % 24) as i32 - 4)
            })
            .collect()
    }

    /// The tables change nothing: every subframe size (and sizes the decoder
    /// never uses, which build their tables on the spot) gives the bits the
    /// untabled transform gives.
    #[test]
    fn tabled_imdct_gives_the_same_bits() {
        for n in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            for seed in 0..16 {
                let input = noise(n, seed * 7919 + n as u64);
                let scale = 2.0 / n as f32 / 32768.0;
                let mut tabled = vec![0f32; n];
                let mut untabled = vec![0f32; n];
                imdct_half(&input, &mut tabled, scale);
                imdct_half_untabled(&input, &mut untabled, scale);
                let tabled: Vec<u32> = tabled.iter().map(|v| v.to_bits()).collect();
                let untabled: Vec<u32> = untabled.iter().map(|v| v.to_bits()).collect();
                assert_eq!(tabled, untabled, "n {n}, seed {seed}");
            }
        }
        let mut out = [0f32; 0];
        imdct_half(&[], &mut out, 1.0);
    }

    /// The cached tables are the ones the sizes ask for.
    #[test]
    fn cached_rotations_match_their_sizes() {
        for (r, n) in rotations().iter().zip([128usize, 256, 512]) {
            let fresh = Rotations::new(n);
            assert_eq!((&r.pre_re, &r.pre_im), (&fresh.pre_re, &fresh.pre_im));
            assert_eq!((&r.post_re, &r.post_im), (&fresh.post_re, &fresh.post_im));
            assert_eq!(r.reversed, fresh.reversed);
            assert_eq!(
                (&r.twiddle_re, &r.twiddle_im),
                (&fresh.twiddle_re, &fresh.twiddle_im)
            );
            assert_eq!(r.pre_re.len(), n / 2);
            assert_eq!(r.twiddle_re.len(), n / 2 - 1);
            // The order is a permutation that undoes itself.
            for (i, &to) in r.reversed.iter().enumerate() {
                assert_eq!(r.reversed[to as usize] as usize, i);
            }
        }
    }

    /// Release benchmark of one inverse transform per subframe size, tabled
    /// against untabled:
    /// `cargo test --release -p victory-formats imdct_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn imdct_throughput() {
        for n in [128usize, 256, 512] {
            let inputs: Vec<Vec<f32>> = (0..64).map(|seed| noise(n, seed)).collect();
            let mut out = vec![0f32; n];
            let rounds = 20_000;
            let mut time = |f: fn(&[f32], &mut [f32], f32)| {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let started = std::time::Instant::now();
                    for i in 0..rounds {
                        f(
                            std::hint::black_box(&inputs[i % inputs.len()]),
                            &mut out,
                            1.0,
                        );
                        std::hint::black_box(&out);
                    }
                    best = best.min(started.elapsed().as_secs_f64() * 1e9 / rounds as f64);
                }
                best
            };
            let before = time(imdct_half_untabled);
            let after = time(imdct_half);
            println!(
                "n {n}: untabled {before:.0} ns, tabled {after:.0} ns, {:.1}x",
                before / after
            );
        }
    }

    /// Windowed MDCT blocks of a signal, put back together the way the
    /// decoder does (half IMDCT, then window and overlap), give the signal.
    #[test]
    fn imdct_and_window_reconstruct_a_signal() {
        let n = 256;
        let signal: Vec<f32> = (0..n * 6).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        // The 2n-sample sine window; its rising half is `sine_window(n)`.
        let window = |i: usize| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin();
        let mut out = vec![0f32; n * 7];
        for block in 0..5 {
            let base = block * n;
            let coeffs: Vec<f32> = (0..n)
                .map(|k| {
                    (0..2 * n)
                        .map(|i| {
                            let t = i as f64 + 0.5 + n as f64 / 2.0;
                            // FFmpeg's forward MDCT pairs with its inverse
                            // by sign.
                            -signal[base + i] as f64
                                * window(i)
                                * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos()
                        })
                        .sum::<f64>() as f32
                })
                .collect();
            // The half output is the middle of the 2n window.
            let at = base + n / 2;
            imdct_half(&coeffs, &mut out[at..at + n], 2.0 / n as f32);
            if block > 0 {
                window_overlap(&mut out[at - n / 2..at + n / 2], &sine_window(n));
            }
        }
        for i in n..5 * n {
            assert!((out[i] - signal[i]).abs() < 1e-3, "{i}: {} vs {}", out[i], signal[i]);
        }
    }

    #[test]
    fn packet_rejects_out_of_range_indices_and_partial_headers() {
        assert!(packet(&[0; 4], usize::MAX / PACKET_BYTES + 1).is_none());
        assert!(packet(&[0; 3], 0).is_none());
    }

    #[test]
    fn payload_bytes_match_bit_reads_at_packet_edges() {
        let mut data: Vec<u8> = (0..3 * PACKET_BYTES).map(|i| (i * 37 + 11) as u8).collect();
        data[..4].copy_from_slice(&1u32.to_be_bytes()); // packet 1 belongs to another stream
        data[PACKET_BYTES..2 * PACKET_BYTES].fill(0xee);
        for edge in [HEADER_BITS + 8, PACKET_BITS, 3 * PACKET_BITS] {
            for pos in edge - 8..=edge {
                let mut bytes = Cursor { data: &data, pos };
                let mut bits = Cursor { data: &data, pos };
                let expected = bits.bits(8).map(|v| v as u8);
                assert_eq!(bytes.byte(), expected, "bit {pos}");
                if expected.is_some() {
                    assert_eq!(bytes.pos, bits.pos);
                }
            }
        }
    }

    #[test]
    fn packet_headers_and_frame_walk() {
        // Two packets: frame A (100 bits) and B (16300 bits, crossing into
        // packet 1 by 48 bits), then C (60 bits) in packet 1; the rest is
        // padding.
        let mut data = vec![0xffu8; 2 * PACKET_BYTES];
        let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
        let bits = [(0, header(2, 0), 32), (PACKET_BITS, header(1, 48), 32)];
        let put = |data: &mut Vec<u8>, at: usize, value: u32, width: u32| {
            for i in 0..width as usize {
                let bit = (value >> (width as usize - 1 - i)) & 1;
                let p = at + i;
                data[p / 8] = (data[p / 8] & !(1 << (7 - p % 8))) | ((bit as u8) << (7 - p % 8));
            }
        };
        for &(at, v, w) in &bits {
            put(&mut data, at, v, w);
        }
        put(&mut data, 32, 100, 15);
        put(&mut data, 132, 16300, 15);
        let c_start = PACKET_BITS + 32 + 48;
        put(&mut data, c_start, 60, 15);
        let a = read_frame(&data, 32).unwrap();
        assert_eq!((a.bits, a.next), (100, Some(132)));
        let b = read_frame(&data, 132).unwrap();
        assert_eq!((b.bits, b.next), (16300, Some(c_start)));
        // Its last bits come from after packet 1's header.
        assert_eq!(b.data.len(), 16300usize.div_ceil(8));
        assert_eq!(b.data.last(), Some(&0xf0)); // unused bits stay zero
        let c = read_frame(&data, c_start).unwrap();
        assert_eq!(c.bits, 60);
        // C was packet 1's only frame: the next would be in packet 2.
        assert_eq!(c.next, None);
    }

    /// Deterministic noise: xorshift64, as in BCPack's noise test.
    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// A number below `n`.
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        /// `len` bytes of even noise, or of mostly zeros (`density` 1) or
        /// mostly ones (2), which take other paths through a frame.
        fn bytes(&mut self, len: usize, density: usize) -> Vec<u8> {
            (0..len)
                .map(|_| {
                    let r = self.next();
                    let (a, b, c) = (r as u8, (r >> 8) as u8, (r >> 16) as u8);
                    match density {
                        0 => a,
                        1 => a & b & c,
                        _ => a | b | c,
                    }
                })
                .collect()
        }
    }

    /// Writes `value` as `n` bits, MSB first, at bit `pos`, over what is there.
    fn set_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
        for i in 0..n as usize {
            let (p, bit) = (pos + i, (value >> (n as usize - 1 - i)) & 1);
            data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
        }
    }

    /// `packets` packets of one stream: back-to-back frames of noise after
    /// their length fields, 300 to 4299 bits long (so every packet but the
    /// last has a frame start, and at most 55 do), then padding of ones.
    /// The headers count the frames that begin in each packet. Also gives
    /// the number of frames.
    fn noise_stream(noise: &mut Noise, packets: usize, density: usize) -> (Vec<u8>, usize) {
        const PAYLOAD: usize = PACKET_BITS - HEADER_BITS;
        let mut data = noise.bytes(packets * PACKET_BYTES, density);
        // Where payload bit `q` of the stream is in the buffer.
        let at = |q: usize| q / PAYLOAD * PACKET_BITS + HEADER_BITS + q % PAYLOAD;
        let mut headers = vec![(0u32, 0u32); packets];
        let (mut q, mut frames) = (0, 0);
        loop {
            let len = 300 + noise.below(4000);
            if q + len > packets * PAYLOAD {
                break;
            }
            let header = &mut headers[q / PAYLOAD];
            if header.0 == 0 {
                header.1 = (q % PAYLOAD) as u32;
            }
            header.0 += 1;
            for i in 0..LENGTH_BITS {
                let bit = (len >> (LENGTH_BITS - 1 - i)) as u32 & 1;
                set_bits(&mut data, at(q + i as usize), 1, bit);
            }
            q += len;
            frames += 1;
        }
        for padding in q..packets * PAYLOAD {
            set_bits(&mut data, at(padding), 1, 1);
        }
        for (p, &(count, first)) in headers.iter().enumerate() {
            set_bits(&mut data, p * PACKET_BITS, 32, count << 26 | first << 11);
        }
        (data, frames)
    }

    /// Packets of noise, streams of frames of noise, and such streams with
    /// headers and bits damaged: walking the frames from the first packet
    /// and decoding each, mono and stereo, gives a frame of samples per
    /// frame and ends within the frames the buffer can hold (each is over
    /// 15 bits and the walk only moves on).
    #[test]
    fn noise_packets_walk_and_decode() {
        let mut noise = Noise(0x2545_f491_4f6c_dd1d);
        for round in 0..60 {
            let packets = 1 + round % 4;
            let density = [0, 0, 1, 2][round / 3 % 4];
            let (mut data, written) = match round % 3 {
                0 => (noise.bytes(packets * PACKET_BYTES, density), 0),
                _ => noise_stream(&mut noise, packets, density),
            };
            if round % 3 == 2 {
                for _ in 0..1 + noise.below(3) {
                    let p = noise.below(packets);
                    set_bits(&mut data, p * PACKET_BITS, 32, noise.next() as u32);
                }
                for _ in 0..noise.below(16) {
                    let bit = noise.below(data.len() * 8);
                    data[bit / 8] ^= 0x80 >> (bit % 8);
                }
            }
            let budget = data.len() * 8 / 16;
            for channels in [1, 2] {
                let mut decoder = Decoder::new(channels, 48_000);
                let per_frame = FRAME_SAMPLES * channels;
                let (mut pcm, mut frames) = (Vec::new(), 0);
                let mut at = packet(&data, 0).map(|p| HEADER_BITS + p.first_frame_bit as usize);
                while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                    frames += 1;
                    let moves_on = frame.next.is_none_or(|next| next > frame.start);
                    assert!(frames <= budget && moves_on, "round {round}");
                    let _ = decoder.decode(&frame.data, frame.bits, &mut pcm);
                    assert_eq!(pcm.len(), frames * per_frame, "round {round}");
                    at = frame.next;
                }
                if round % 3 == 1 {
                    // A clean stream: every frame is walked.
                    assert_eq!(frames, written, "round {round}");
                }
                decoder.flush(&mut pcm);
                assert_eq!(pcm.len(), frames * per_frame + per_frame / 2);
            }
        }
    }

    /// Frames of noise, mono and stereo at each sample rate, with bit
    /// counts up to the end of the data: every decode gives one frame of
    /// samples, whether the frame decodes or not.
    #[test]
    fn noise_frames_decode_to_a_frame_of_samples() {
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        for channels in [1, 2] {
            for rate in [24_000, 32_000, 44_100, 48_000] {
                let mut decoder = Decoder::new(channels, rate);
                let mut pcm = Vec::new();
                for round in 0..48 {
                    let data = noise.bytes(round * 89 % 4096, [0, 0, 1, 2][round % 4]);
                    let bits = match round % 2 {
                        0 => data.len() * 8,
                        _ => noise.below(data.len() * 8 + 1),
                    };
                    pcm.clear();
                    let _ = decoder.decode(&data, bits, &mut pcm);
                    assert_eq!(
                        pcm.len(),
                        FRAME_SAMPLES * channels,
                        "{channels} channels, {rate} Hz, round {round}"
                    );
                    if round % 16 == 15 {
                        decoder.reset();
                    }
                }
                pcm.clear();
                decoder.flush(&mut pcm);
                assert_eq!(pcm.len(), FRAME_SAMPLES / 2 * channels);
            }
        }
    }

    /// Bit counts past the end of a frame's data, up to `usize::MAX`: the
    /// decoding ends, with a frame of samples. A stereo tile header that ran
    /// out of data used to loop on the zeros past it for good (found by
    /// this test).
    #[test]
    fn noise_frames_with_bit_counts_past_the_data() {
        let mut noise = Noise(0xd1b5_4a32_d192_ed03);
        for channels in [1, 2] {
            let mut decoder = Decoder::new(channels, 48_000);
            let mut pcm = Vec::new();
            for round in 0..48 {
                let len = [0, 1, 2, 3, 5, 8, 40, 300][round % 8];
                let data = noise.bytes(len, [0, 0, 1, 2][round / 8 % 4]);
                let bits = match round % 3 {
                    0 => data.len() * 8 + 1 + noise.below(1 << 16),
                    1 => usize::MAX / 2 + noise.below(1 << 20),
                    _ => usize::MAX,
                };
                pcm.clear();
                let _ = decoder.decode(&data, bits, &mut pcm);
                assert_eq!(
                    pcm.len(),
                    FRAME_SAMPLES * channels,
                    "{channels} channels, round {round}"
                );
            }
        }
    }

    /// `read_frame` from any bit of a buffer of noise and past it, and
    /// `packet` at any index: a frame read stays inside its limits.
    #[test]
    fn noise_offsets_read_a_frame_or_nothing() {
        let mut noise = Noise(0x6a09_e667_f3bc_c908);
        for round in 0..24 {
            let packets = 1 + round % 3;
            let data = noise.bytes(packets * PACKET_BYTES, [0, 0, 1, 2][round % 4]);
            let all = data.len() * 8;
            let edges = [
                0,
                1,
                HEADER_BITS - 1,
                HEADER_BITS,
                PACKET_BITS - LENGTH_BITS as usize,
                PACKET_BITS - 1,
                PACKET_BITS,
                all - 1,
                all,
                all + 1,
                usize::MAX / 2,
                usize::MAX - PACKET_BITS + 1,
                usize::MAX,
            ];
            let mut starts = edges.to_vec();
            starts.extend((0..32).map(|_| noise.below(all)));
            for start in starts {
                if let Some(frame) = read_frame(&data, start) {
                    let lengths = LENGTH_BITS as usize + 1..0x7fff;
                    assert!(lengths.contains(&frame.bits), "start {start}");
                    assert_eq!(frame.data.len(), frame.bits.div_ceil(8));
                    if let Some(next) = frame.next {
                        assert!(next > start && next / 8 < data.len(), "start {start}");
                    }
                }
            }
            let far = usize::MAX / PACKET_BYTES;
            for index in [0, packets - 1, packets, far, usize::MAX] {
                assert_eq!(packet(&data, index).is_some(), index < packets, "{index}");
            }
        }
    }

    /// Walks and decodes saved input buffers (`VICTORY_XMA_STREAMS=<dir>` of
    /// `*.xma` files with their `*.ctx` context words, made outside the
    /// repository): the frames walked from the first packet must be the
    /// frames the packet headers count, and every frame must decode.
    #[test]
    #[ignore = "needs streams outside the repository"]
    fn walks_saved_streams() {
        let dir = std::env::var("VICTORY_XMA_STREAMS").unwrap();
        let mut bad = 0;
        let mut streams = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "xma") {
                continue;
            }
            streams += 1;
            let data = std::fs::read(&path).unwrap();
            let counted: u32 = (0..data.len() / PACKET_BYTES)
                .map(|i| packet(&data, i).unwrap().frames)
                .sum();
            // Context word 1: sample rate in bits 27-28, stereo in bit 29.
            let ctx = std::fs::read(path.with_extension("ctx")).unwrap();
            let word = u32::from_le_bytes(ctx[4..8].try_into().unwrap());
            let rate = [24_000, 32_000, 44_100, 48_000][(word >> 27 & 3) as usize];
            let mut decoder = Decoder::new(1 + (word >> 29 & 1) as usize, rate);
            let (mut walked, mut errors, mut peak, mut pcm) = (0, 0, 0i16, Vec::new());
            let mut at = Some(HEADER_BITS + packet(&data, 0).unwrap().first_frame_bit as usize);
            while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                pcm.clear();
                errors += decoder.decode(&frame.data, frame.bits, &mut pcm).is_err() as u32;
                peak = pcm.iter().fold(peak, |p, s| p.max(s.saturating_abs()));
                walked += 1;
                at = frame.next;
            }
            println!(
                "{}: {} packets, {counted} frames counted, {walked} walked, {errors} bad, peak {peak}",
                path.display(),
                data.len() / PACKET_BYTES
            );
            bad += u32::from(walked != counted || errors > 0);
        }
        assert!(streams > 0, "VICTORY_XMA_STREAMS contains no .xma files");
        assert_eq!(bad, 0);
    }

    /// Decodes a stream's packets and compares with a reference decode of
    /// the same file (16-bit PCM): `VICTORY_XMA_REFERENCE=<dir>` holding
    /// `mono.xmadata`/`mono.ref` and `stereo.xmadata`/`stereo.ref` (made
    /// outside the repository).
    #[test]
    #[ignore = "needs reference files outside the repository"]
    fn matches_a_reference_decoder() {
        let dir = std::path::PathBuf::from(std::env::var("VICTORY_XMA_REFERENCE").unwrap());
        for (name, channels) in [("mono", 1), ("stereo", 2)] {
            let data = std::fs::read(dir.join(format!("{name}.xmadata"))).unwrap();
            let reference: Vec<i16> = std::fs::read(dir.join(format!("{name}.ref")))
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| i16::from_le_bytes(b))
                .collect();
            let mut decoder = Decoder::new(channels, 48_000);
            let mut pcm = Vec::new();
            let mut at = Some(HEADER_BITS + packet(&data, 0).unwrap().first_frame_bit as usize);
            let mut errors = 0;
            while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                errors += decoder.decode(&frame.data, frame.bits, &mut pcm).is_err() as usize;
                at = frame.next;
            }
            // Find the decoder delay, then measure the error.
            let best = (0..2048 / channels)
                .map(|d| {
                    let n = reference.len().min(pcm.len() - d * channels);
                    let e: f64 = (0..n)
                        .map(|i| (pcm[d * channels + i] as f64 - reference[i] as f64).powi(2))
                        .sum();
                    (e, d, n)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap();
            let signal: f64 = reference.iter().map(|&s| (s as f64).powi(2)).sum();
            let snr = 10.0 * (signal / best.0.max(1.0)).log10();
            println!(
                "{name}: {} samples, {errors} bad frames, delay {} samples, SNR {snr:.1} dB",
                pcm.len() / channels,
                best.1
            );
            assert!(errors == 0 && snr > 40.0);
        }
    }

    /// Release benchmark of VLC decoding, window overlap, and frame bit reading:
    /// `cargo test --release -p victory-formats xma_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn xma_throughput() {
        let c = codes();
        let mut noise = Noise(0x2545_f491_4f6c_dd1d);
        let buf = noise.bytes(65536, 0);
        let tables: [(&str, &Vlc); 7] = [
            ("scale", &c.scale),
            ("scale_rl", &c.scale_rl),
            ("coef0", &c.coef[0]),
            ("coef1", &c.coef[1]),
            ("vec4", &c.vec4),
            ("vec2", &c.vec2),
            ("vec1", &c.vec1),
        ];
        let mut total_syms = 0usize;
        let t0 = std::time::Instant::now();
        let mut checksum = 0i64;
        for _ in 0..20 {
            for (_, vlc) in tables {
                let mut b = Bits {
                    data: &buf,
                    pos: 0,
                    end: buf.len() * 8 - 64,
                };
                while b.pos < b.end {
                    checksum = checksum.wrapping_add(i64::from(vlc.read(&mut b)));
                    total_syms += 1;
                }
            }
        }
        let vlc_s = t0.elapsed().as_secs_f64();
        println!(
            "VLC decode: {:.1} Msyms/s ({:.2} ns/sym) checksum={checksum}",
            total_syms as f64 / vlc_s / 1e6,
            vlc_s * 1e9 / total_syms as f64
        );

        // Benchmark window_overlap (512 samples)
        let mut block = [0.25f32; 512];
        let win = &windows()[2];
        let rounds = 200_000;
        let t1 = std::time::Instant::now();
        for _ in 0..rounds {
            window_overlap(std::hint::black_box(&mut block), win);
        }
        let win_ns = t1.elapsed().as_secs_f64() * 1e9 / rounds as f64;
        println!("window_overlap(512): {win_ns:.1} ns ({:.1} GB/s)", 2048.0 / win_ns);

        // Benchmark read_frame over synthetic packet stream
        let (pkt_data, num_frames) = noise_stream(&mut noise, 32, 0);
        let rf_rounds = 500;
        let t2 = std::time::Instant::now();
        let mut read_bytes = 0usize;
        for _ in 0..rf_rounds {
            let mut at = packet(&pkt_data, 0).map(|p| HEADER_BITS + p.first_frame_bit as usize);
            while let Some(frame) = at.and_then(|bit| read_frame(std::hint::black_box(&pkt_data), bit)) {
                read_bytes += frame.data.len();
                at = frame.next;
            }
        }
        let rf_s = t2.elapsed().as_secs_f64();
        println!(
            "read_frame ({num_frames} frames/stream): {:.1} MB/s ({:.0} ns/frame)",
            read_bytes as f64 / rf_s / 1e6,
            rf_s * 1e9 / (rf_rounds * num_frames) as f64
        );

        let mut reuse_buf = Vec::with_capacity(4096);
        let t3 = std::time::Instant::now();
        let mut read_bytes_zero = 0usize;
        for _ in 0..rf_rounds {
            let mut at = packet(&pkt_data, 0).map(|p| HEADER_BITS + p.first_frame_bit as usize);
            while let Some(meta) =
                at.and_then(|bit| read_frame_into(std::hint::black_box(&pkt_data), bit, &mut reuse_buf))
            {
                read_bytes_zero += reuse_buf.len();
                at = meta.next;
            }
        }
        let rfz_s = t3.elapsed().as_secs_f64();
        println!(
            "read_frame_into ({num_frames} frames/stream): {:.1} MB/s ({:.0} ns/frame)",
            read_bytes_zero as f64 / rfz_s / 1e6,
            rfz_s * 1e9 / (rf_rounds * num_frames) as f64
        );

        // Benchmark stereo 512-sample f32 -> i16 PCM conversion (scalar vs AVX2).
        let s0: Vec<f32> = (0..FRAME_SAMPLES).map(|i| (i as f32 / 256.0) - 1.0).collect();
        let s1: Vec<f32> = (0..FRAME_SAMPLES).map(|i| 1.0 - (i as f32 / 256.0)).collect();
        let mut pcm_out = [0i16; FRAME_SAMPLES * 2];
        let pcm_rounds = 100_000usize;
        let tp_sc = std::time::Instant::now();
        for _ in 0..pcm_rounds {
            for i in 0..FRAME_SAMPLES {
                pcm_out[2 * i] = to_i16(std::hint::black_box(s0[i]));
                pcm_out[2 * i + 1] = to_i16(std::hint::black_box(s1[i]));
            }
        }
        let pcm_sc_ns = tp_sc.elapsed().as_secs_f64() * 1e9 / pcm_rounds as f64;
        let tp_av = std::time::Instant::now();
        for _ in 0..pcm_rounds {
            pcm_convert_stereo(
                std::hint::black_box(&s0),
                std::hint::black_box(&s1),
                &mut pcm_out,
            );
        }
        let pcm_av_ns = tp_av.elapsed().as_secs_f64() * 1e9 / pcm_rounds as f64;
        println!(
            "pcm_convert_stereo(512x2): scalar {pcm_sc_ns:.1} ns -> SIMD {pcm_av_ns:.1} ns ({:.1}x)",
            pcm_sc_ns / pcm_av_ns
        );

        // Benchmark shifted packet bit-unpacking (2040 bytes, shift=3): scalar vs AVX2.
        let src_shift = vec![0xA5u8; 2048];
        let mut dst_shift = vec![0u8; 2040];
        let sh_rounds = 100_000usize;
        let ts_sc = std::time::Instant::now();
        for _ in 0..sh_rounds {
            // SAFETY: `src_shift.len() == 2048 > 2040 == dst_shift.len()`.
            unsafe {
                copy_shifted_scalar(
                    std::hint::black_box(&src_shift),
                    dst_shift.as_mut_ptr(),
                    2040,
                    3,
                );
            }
        }
        let sh_sc_s = ts_sc.elapsed().as_secs_f64();
        let ts_av = std::time::Instant::now();
        for _ in 0..sh_rounds {
            // SAFETY: `src_shift.len() == 2048 > 2040 == dst_shift.len()`.
            unsafe {
                copy_shifted_bytes(
                    std::hint::black_box(&src_shift),
                    dst_shift.as_mut_ptr(),
                    2040,
                    3,
                );
            }
        }
        let sh_av_s = ts_av.elapsed().as_secs_f64();
        println!(
            "copy_shifted(2040B, shift=3): scalar {:.1} MB/s -> SIMD {:.1} MB/s ({:.1}x)",
            (sh_rounds * 2040) as f64 / sh_sc_s / 1e6,
            (sh_rounds * 2040) as f64 / sh_av_s / 1e6,
            sh_sc_s / sh_av_s,
        );
    }

    /// Exhaustively verifies the 2-level VLC lookup tables match the exact
    /// sorted binary search on every code boundary and 10,000 random inputs.
    #[test]
    fn vlc_lut_matches_binary_search_for_all_tables() {
        let c = codes();
        let tables: [(&str, &Vlc); 7] = [
            ("scale", &c.scale),
            ("scale_rl", &c.scale_rl),
            ("coef0", &c.coef[0]),
            ("coef1", &c.coef[1]),
            ("vec4", &c.vec4),
            ("vec2", &c.vec2),
            ("vec1", &c.vec1),
        ];
        let mut rng = Noise(0x1234_5678_9abc_def1);
        for (name, vlc) in tables {
            let mut probes: Vec<u32> = Vec::with_capacity(vlc.codes.len() * 3 + 10_000);
            for &(code, len, _) in &vlc.codes {
                probes.push(code);
                if code > 0 {
                    probes.push(code - 1);
                }
                let span = 1u64 << (32 - len);
                probes.push((u64::from(code) + span - 1) as u32);
            }
            probes.push(0);
            probes.push(u32::MAX);
            for _ in 0..10_000 {
                probes.push(rng.next() as u32);
            }
            for v in probes {
                let mut buf = [0u8; 8];
                buf[..4].copy_from_slice(&v.to_be_bytes());
                let mut b = Bits {
                    data: &buf,
                    pos: 0,
                    end: 64,
                };
                let got_sym = vlc.read(&mut b);
                let got_len = b.pos;
                let ref_i = vlc.codes.partition_point(|c| c.0 <= v) - 1;
                let (_, ref_len, ref_sym) = vlc.codes[ref_i];
                assert_eq!(
                    (got_sym, got_len),
                    (ref_sym, usize::from(ref_len)),
                    "{name} v={v:#010x}"
                );
            }
        }
    }

    #[test]
    fn window_overlap_avx2_matches_scalar_bits() {
        for (idx, n) in [128usize, 256, 512].into_iter().enumerate() {
            let win = &windows()[idx];
            for seed in 0..8u64 {
                let mut fast = noise(n, seed * 31337 + n as u64);
                let mut scalar = fast.clone();
                window_overlap(&mut fast, win);
                window_overlap_scalar(&mut scalar, win, n / 2);
                let fb: Vec<u32> = fast.iter().map(|v| v.to_bits()).collect();
                let sb: Vec<u32> = scalar.iter().map(|v| v.to_bits()).collect();
                assert_eq!(fb, sb, "window_overlap n={n} seed={seed}");
            }
        }
    }

    #[test]
    fn pow10_db_matches_libm_bits() {
        for exp in -200..=300 {
            assert_eq!(
                pow10_db(exp).to_bits(),
                10f32.powf(exp as f32 / 20.0).to_bits(),
                "exp={exp}"
            );
        }
    }

    #[test]
    fn read_frame_into_and_decode_into_match_allocating_apis() {
        let mut rng = Noise(0xf00d_cafe_beef_1235);
        let (data, _) = noise_stream(&mut rng, 6, 0);
        let mut at = packet(&data, 0).map(|p| HEADER_BITS + p.first_frame_bit as usize);
        let mut buf = Vec::new();
        let mut dec_alloc = Decoder::new(2, 48_000);
        let mut dec_into = Decoder::new(2, 48_000);
        let mut pcm_alloc = Vec::new();
        let mut pcm_into = [0i16; FRAME_SAMPLES * 2];
        while let Some(pos) = at {
            let frame = read_frame(&data, pos).unwrap();
            let meta = read_frame_into(&data, pos, &mut buf).unwrap();
            assert_eq!(meta.bits, frame.bits);
            assert_eq!(meta.start, frame.start);
            assert_eq!(meta.next, frame.next);
            assert_eq!(buf, frame.data);

            pcm_alloc.clear();
            let r1 = dec_alloc.decode(&frame.data, frame.bits, &mut pcm_alloc);
            let r2 = dec_into.decode_into(&buf, meta.bits, &mut pcm_into);
            assert_eq!(r1.is_ok(), r2.is_ok());
            assert_eq!(pcm_alloc.as_slice(), &pcm_into[..]);
            at = frame.next;
        }
    }

    /// Exhaustive Wave 2 bit-exact verification across:
    /// 1. `copy_shifted_avx2` vs `copy_shifted_scalar` for all 7 shifts and all lengths `0..=137`;
    /// 2. `pcm_convert_mono` / `pcm_convert_stereo` vs `to_i16` across exact half-integer ties,
    ///    adjacent ULPs, subnormals, ±0, ±inf, NaNs, and 50,000 random floats;
    /// 3. `scale_band_f32`, `scale_band_inplace`, `butterfly_channel_band` vs scalar;
    /// 4. `imdct_half_avx512` vs `imdct_half_avx2` vs `imdct_half_scalar` (`f32::to_bits()` exact);
    /// 5. `window_overlap_avx512` vs `window_overlap_avx2` vs `window_overlap_scalar` (`to_bits()`);
    /// 6. `Vlc::read_with_tail` vs `Vlc::read` + `Bits::peek32()` across all 7 VLC tables.
    #[test]
    fn wave2_simd_bit_unpack_pcm_band_and_avx512_match_scalar_bits() {
        // 1. Shifted bit-unpack across all 7 shifts and lengths 0..=137.
        let src: Vec<u8> = (0..140u8)
            .map(|i| i.wrapping_mul(0x5d) ^ 0xa7)
            .collect();
        for shift in 1..=7u32 {
            for len in 0..=137usize {
                let mut got = vec![0xeeu8; len];
                let mut expected = vec![0xeeu8; len];
                // SAFETY: `src.len() == 140 > len`.
                unsafe {
                    copy_shifted_bytes(&src[..len + 1], got.as_mut_ptr(), len, shift);
                    copy_shifted_scalar(&src[..len + 1], expected.as_mut_ptr(), len, shift);
                }
                assert_eq!(got, expected, "copy_shifted shift={shift} len={len}");
            }
        }

        // 2. Bit-exact PCM conversion (ties away from zero, NaN, ±Inf, ±0, subnormals, ULP edges).
        let mut vals = vec![
            0.0f32,
            -0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::NAN,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xffc0_5678),
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0,
            -1.0,
            1.5,
            -1.5,
            1e20,
            -1e20,
            32767.0 / 32768.0,
            -32768.0 / 32768.0,
        ];
        // Every integer tie `(k + 0.5) / 32768.0` and its immediate ULP neighbors across the full i16 range.
        for k in [-32769i32, -32768, -32767, -16385, -16384, -2, -1, 0, 1, 2, 16384, 32766, 32767, 32768] {
            for frac in [-0.5f32, 0.0, 0.5] {
                let base = (k as f32 + frac) / 32768.0;
                vals.push(base);
                vals.push(base.next_down());
                vals.push(base.next_up());
            }
        }
        let mut rng = Noise(0xdead_beef_cafe_1337);
        for _ in 0..50_000 {
            let bits = rng.next() as u32;
            let f = f32::from_bits(bits);
            vals.push(f);
            // Also dense uniform samples in [-1.2, 1.2].
            let u = ((rng.next() & 0x00ff_ffff) as f32 / (1 << 23) as f32) * 1.2 - 1.2;
            vals.push(u);
        }
        let mut mono_got = vec![0i16; vals.len()];
        pcm_convert_mono(&vals, &mut mono_got);
        for (idx, (&v, &g)) in vals.iter().zip(&mono_got).enumerate() {
            assert_eq!(g, to_i16(v), "pcm_convert_mono mismatch at {idx} v={v:?} ({:#010x})", v.to_bits());
        }

        let half = vals.len() / 2;
        let s0 = &vals[..half];
        let s1 = &vals[half..2 * half];
        let mut stereo_got = vec![0i16; 2 * half];
        pcm_convert_stereo(s0, s1, &mut stereo_got);
        for i in 0..half {
            assert_eq!(stereo_got[2 * i], to_i16(s0[i]), "stereo L mismatch at {i}");
            assert_eq!(stereo_got[2 * i + 1], to_i16(s1[i]), "stereo R mismatch at {i}");
        }

        // 3. Band scale & butterfly bit-exactness.
        let src_f = noise(131, 0x7777);
        let mut dst_f = vec![0.0f32; 131];
        scale_band_f32(&src_f, &mut dst_f, 1.375);
        for i in 0..131 {
            assert_eq!(dst_f[i].to_bits(), (src_f[i] * 1.375).to_bits());
        }
        let mut inp = src_f.clone();
        scale_band_inplace(&mut inp, 181.0 / 128.0);
        for i in 0..131 {
            assert_eq!(inp[i].to_bits(), (src_f[i] * (181.0 / 128.0)).to_bits());
        }
        let mut a = noise(131, 0x1111);
        let mut b = noise(131, 0x2222);
        let a_ref = a.clone();
        let b_ref = b.clone();
        butterfly_channel_band(&mut a, &mut b);
        for i in 0..131 {
            assert_eq!(a[i].to_bits(), (a_ref[i] - b_ref[i]).to_bits());
            assert_eq!(b[i].to_bits(), (a_ref[i] + b_ref[i]).to_bits());
        }

        // 4. IMDCT AVX-512 vs AVX2 vs scalar bit-exactness (`f32::to_bits()`).
        for n in [128usize, 256, 512] {
            let input = noise(n, 0x5120 + n as u64);
            let rot = &rotations()[log2(n) as usize - 7];
            let scale = 2.0 / n as f32 / 32768.0;
            let mut out_scalar = vec![0.0f32; n];
            imdct_half_scalar(&input, &mut out_scalar, scale, rot);
            let sb: Vec<u32> = out_scalar.iter().map(|v| v.to_bits()).collect();

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut out_avx2 = vec![0.0f32; n];
                // SAFETY: runtime check confirmed AVX2 and `n` is 128/256/512.
                unsafe { imdct_half_avx2(&input, &mut out_avx2, scale, rot) };
                let ab: Vec<u32> = out_avx2.iter().map(|v| v.to_bits()).collect();
                assert_eq!(ab, sb, "imdct_half_avx2 mismatch n={n}");
            }
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx512f") {
                let mut out_avx512 = vec![0.0f32; n];
                // SAFETY: runtime check confirmed AVX-512F and `n` is 128/256/512.
                unsafe { imdct_half_avx512(&input, &mut out_avx512, scale, rot) };
                let zb: Vec<u32> = out_avx512.iter().map(|v| v.to_bits()).collect();
                assert_eq!(zb, sb, "imdct_half_avx512 mismatch n={n}");
            }
        }

        // 5. `window_overlap` AVX-512 vs AVX2 vs scalar bit-exactness.
        for (idx, n) in [128usize, 256, 512].into_iter().enumerate() {
            let win = &windows()[idx];
            let orig = noise(n, 0x9999 + n as u64);
            let mut sc = orig.clone();
            window_overlap_scalar(&mut sc, win, n / 2);
            let sb: Vec<u32> = sc.iter().map(|v| v.to_bits()).collect();
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut av = orig.clone();
                // SAFETY: runtime check confirmed AVX2 and `n` is 128/256/512.
                unsafe { window_overlap_avx2(&mut av, win, n / 2) };
                assert_eq!(av.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), sb);
            }
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx512f") {
                let mut z = orig.clone();
                // SAFETY: runtime check confirmed AVX-512F and `n` is 128/256/512.
                unsafe { window_overlap_avx512(&mut z, win, n / 2) };
                assert_eq!(z.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), sb);
            }
        }

        // 6. `Vlc::read_with_tail` matches `Vlc::read` + trailing bits across all 7 tables.
        let c = codes();
        let tables: [&Vlc; 7] = [
            &c.scale,
            &c.scale_rl,
            &c.coef[0],
            &c.coef[1],
            &c.vec4,
            &c.vec2,
            &c.vec1,
        ];
        let mut stream = [0u8; 256];
        for b in &mut stream {
            *b = rng.next() as u8;
        }
        for vlc in tables {
            for start in 0..1024usize {
                let mut b1 = Bits { data: &stream, pos: start, end: stream.len() * 8 };
                let mut b2 = Bits { data: &stream, pos: start, end: stream.len() * 8 };
                let sym1 = vlc.read(&mut b1);
                let expected_top8 = b1.peek32() >> 24;
                let (sym2, tail) = vlc.read_with_tail(&mut b2);
                assert_eq!((sym2, b2.pos), (sym1, b1.pos));
                assert_eq!(tail >> 24, expected_top8);
            }
        }
    }
}
