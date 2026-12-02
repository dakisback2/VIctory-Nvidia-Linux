//! Texture layouts of the console GPU (RDNA2, GFX10.3): a texture's size and
//! alignment, where each mip and array slice starts, the address of each
//! element, and copies between tiled memory and linear rows.
//!
//! Units: an element is a texel, or a 4x4 block of a block-compressed
//! format. Mips of one array slice (or one depth slab of a thick 3D texture)
//! are stored together, smallest first: the mip tail (the small mips sharing
//! one block) at offset 0, mip 0 last.
//!
//! The algorithm follows AMD's address library (addrlib), as shipped in Mesa
//! under `src/amd/addrlib`: block dimensions, mip placement and mip tails
//! from `gfx10addrlib.cpp` and `addrlib2.cpp`
//! (`ComputeSurfaceInfoMacroTiled`, `ComputeThinBlockDimension`,
//! `GetMipTailDim`, `GetMaxNumMipsInTail`, `HwlComputeSurfaceInfoLinear`,
//! `ComputeSurfaceAddrFromCoordMacroTiled`), and the 256-byte micro tile
//! patterns in `MICRO` from `gfx10SwizzlePattern.h` (the RB+ tables, as on
//! RDNA2). addrlib carries this notice:
//!
//! Copyright (C) 2007-2026 Advanced Micro Devices, Inc. All rights reserved.
//! SPDX-License-Identifier: MIT
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including
//! without limitation the rights to use, copy, modify, merge, publish,
//! distribute, sublicense, and/or sell copies of the Software, and to permit
//! persons to whom the Software is furnished to do so, subject to the
//! following conditions: the above copyright notice and this permission
//! notice shall be included in all copies or substantial portions of the
//! Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! EXPRESS OR IMPLIED.

use std::cell::RefCell;
use std::sync::OnceLock;

/// A swizzle mode, by its hardware number (addrlib's `ADDR_SW_*` order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swizzle(pub u32);

impl Swizzle {
    pub const LINEAR: Swizzle = Swizzle(0);
    pub const SW_256B_S: Swizzle = Swizzle(1);
    pub const SW_256B_D: Swizzle = Swizzle(2);
    pub const SW_4KB_S: Swizzle = Swizzle(5);
    pub const SW_4KB_D: Swizzle = Swizzle(6);
    pub const SW_64KB_S: Swizzle = Swizzle(9);
    pub const SW_64KB_D: Swizzle = Swizzle(10);
    pub const SW_64KB_S_T: Swizzle = Swizzle(17);
    pub const SW_64KB_D_T: Swizzle = Swizzle(18);
    pub const SW_4KB_S_X: Swizzle = Swizzle(21);
    pub const SW_4KB_D_X: Swizzle = Swizzle(22);
    pub const SW_4KB_R_X: Swizzle = Swizzle(23);
    pub const SW_64KB_Z_X: Swizzle = Swizzle(24);
    pub const SW_64KB_S_X: Swizzle = Swizzle(25);
    pub const SW_64KB_D_X: Swizzle = Swizzle(26);
    pub const SW_64KB_R_X: Swizzle = Swizzle(27);

    /// log2 of the block size in bytes (0 for linear); `None` for modes
    /// GFX10 does not have.
    pub fn block_log2(self) -> Option<u32> {
        Some(match self.0 {
            0 => 0,
            1 | 2 => 8,
            5 | 6 | 21..=23 => 12,
            9 | 10 | 17 | 18 | 24..=27 => 16,
            _ => return None,
        })
    }

    fn standard(self) -> bool {
        matches!(self.0, 1 | 5 | 9 | 17 | 21 | 25)
    }

    fn display(self) -> bool {
        matches!(self.0, 2 | 6 | 10 | 18 | 22 | 26)
    }

    fn z_order(self) -> bool {
        self.0 == 24
    }

    /// Pipe and bank XOR modes (`_T`, `_X`): their addresses depend on the
    /// GPU's pipe configuration.
    pub fn xor(self) -> bool {
        self.0 >= 16
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    Tex1d,
    Tex2d,
    Tex3d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The description makes no texture (zero size, bad element size, a
    /// mode this dimension cannot use, too many mips).
    Invalid,
    /// A valid layout whose addressing is not implemented here.
    Unsupported,
    /// A buffer is smaller than the layout or the rows need.
    TooSmall,
}

/// One plane of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Desc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth: u32,
    pub mips: u32,
    /// 1, 2, 4, 8 or 16.
    pub element_bytes: u32,
    /// Texels per element side: 1, or 4 for block compression.
    pub block: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

/// Elements along one side of mip `mip`, as data and copies see it: texels
/// halve rounding down (to at least 1), then round up to whole elements.
fn dim(texels: u32, mip: u32, block: u32) -> u32 {
    (texels >> mip).max(1).div_ceil(block)
}

/// Elements along one side of mip `mip` for placement (padding, tail,
/// offsets): addrlib halves mip 0's elements rounding up, which can be one
/// more than [`dim`] for odd sizes.
fn padded_dim(texels: u32, mip: u32, block: u32) -> u32 {
    texels.max(1).div_ceil(block).div_ceil(1 << mip)
}

/// Where one mip lives inside a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mip {
    /// Size in elements (depth 1 unless the texture is 3D).
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Padded size in elements: whole blocks, or the tail's share of one.
    pub pitch: u32,
    pub rows: u32,
    pub depth_pitch: u32,
    /// Byte offset of its first block in the slice (0 in the tail).
    pub offset: u64,
    /// In the mip tail: byte offset inside the tail block and the element
    /// position the mip starts at.
    pub tail: Option<Tail>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tail {
    pub offset: u32,
    pub x: u32,
    pub y: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub desc: Desc,
    /// Block dimensions in elements (linear: the pitch alignment, 1, 1).
    pub block: [u32; 3],
    /// 3D blocks span `block[2]` depth slices (GFX10 3D `S` and `D` modes).
    pub thick: bool,
    /// Array slices, depth slabs of `block[2]` slices (thick), or depth
    /// slices (thin and linear 3D).
    pub slices: u32,
    /// Bytes of one slice: its whole mip chain.
    pub slice_size: u64,
    pub size: u64,
    pub alignment: u64,
    /// The first mip in the tail; `mips.len()` without one.
    pub first_tail_mip: u32,
    pub mips: Vec<Mip>,
    /// Byte offsets inside a block for each coordinate, per axis.
    /// Empty for linear and unsupported modes.
    pattern: &'static SwizzlePattern,
    /// Precomputed power-of-two shifts and masks for `block` and `alignment`
    /// so addressing never uses integer division.
    block_shift: [u8; 3],
    block_mask: [u32; 3],
    align_log2: u8,
    element_log2: u8,
    /// `0` = thin S, `1` = thin D, `2` = thick S/D, `3` = linear or unaddressable.
    micro_kind: u8,
}

#[inline(always)]
const fn align_pow2(v: u32, p: u32) -> u32 {
    (v + (p - 1)) & !(p - 1)
}

/// Precomputed `(offset, x, y)` in micro-tiles for mip-tail index `m` (`0..12`).
const TAIL_POS: [(u32, u32, u32); 12] = {
    let mut t = [(0u32, 0u32, 0u32); 12];
    let mut m = 0u32;
    while m < 12 {
        let offset = if m > 6 { 16 << m } else { m << 8 };
        let mut x = 0u32;
        let mut y = 0u32;
        let mut b = 0u32;
        while b < 6 {
            x |= ((offset >> (9 + 2 * b)) & 1) << b;
            y |= ((offset >> (8 + 2 * b)) & 1) << b;
            b += 1;
        }
        t[m as usize] = (offset, x, y);
        m += 1;
    }
    t
};

type SwizzlePattern = [Vec<u32>; 3];
static EMPTY_PATTERN: SwizzlePattern = [const { Vec::new() }; 3];

/// Micro tile (256 bytes) patterns by log2 of the element size: for each
/// address bit, the element coordinate bit it takes (`x0`, `y1`, `z0`...),
/// `--` for the bits inside an element. Thin `S`, thin `D`, thick `S`
/// (also the `D` 3D modes). From addrlib's `GFX10_SW_256_S_RBPLUS`,
/// `GFX10_SW_256_D_RBPLUS` and `GFX10_SW_4K_S3_RBPLUS` patterns; the larger
/// blocks add bits Y, X (thin) or Y, X, Z (thick) in turn.
const MICRO: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

/// For each axis, the address bit each coordinate bit lands on.
fn pattern(kind: usize, element_log2: u32, block_log2: u32) -> [Vec<u32>; 3] {
    let mut axes: [Vec<u32>; 3] = Default::default();
    let micro = MICRO[kind][element_log2 as usize];
    for bit in 0..8u32 {
        let (axis, index) = (micro[2 * bit as usize], micro[2 * bit as usize + 1]);
        let axis = match axis {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let index = usize::from(index - b'0');
        let to = &mut axes[axis];
        if to.len() <= index {
            to.resize(index + 1, 0);
        }
        to[index] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[*axis].push(bit);
    }
    axes
}

/// Byte offsets inside a block for coordinates 0..2^bits of one axis.
fn spread(bits: &[u32]) -> Vec<u32> {
    (0..1u32 << bits.len())
        .map(|c| {
            bits.iter()
                .enumerate()
                .map(|(i, &to)| ((c >> i) & 1) << to)
                .sum()
        })
        .collect()
}

/// Tables depend only on the micro-tile kind, block size and element size.
/// Texture extents, mip placement and array slices only affect the base
/// address, so layouts with the same key can share these immutable tables.
fn shared_pattern(kind: usize, element_log2: u32, block_log2: u32) -> &'static SwizzlePattern {
    // Indexed by MICRO kind, block size (256 B, 4 KiB, 64 KiB), then element size.
    static PATTERNS: [[[OnceLock<SwizzlePattern>; 5]; 3]; 3] =
        [const { [const { [const { OnceLock::new() }; 5] }; 3] }; 3];
    let block_index = ((block_log2 - 8) / 4) as usize;
    PATTERNS[kind][block_index][element_log2 as usize]
        .get_or_init(|| pattern(kind, element_log2, block_log2).map(|bits| spread(&bits)))
}

const MAX_MIPS: u32 = 16;

/// The largest width, height and depth (or array size) accepted, in texels.
/// GFX10's image descriptors hold at most 16384 texels per side, so no
/// texture the GPU can use is refused. The bound also keeps every size
/// computed below within `u64` (and its `u32` steps), which unchecked
/// values from a title would otherwise overflow.
const MAX_EXTENT: u32 = 1 << 14;

/// 256-byte micro tile dimensions by log2 element size, 2D and 3D.
const BLOCK_256_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];
const BLOCK_256_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];
const BLOCK_1K_3D: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

impl Layout {
    pub fn new(desc: &Desc) -> Result<Layout, Error> {
        let d = *desc;
        let block_log2 = d.swizzle.block_log2().ok_or(Error::Invalid)?;
        let valid = (1..=MAX_EXTENT).contains(&d.width)
            && (1..=MAX_EXTENT).contains(&d.height)
            && (1..=MAX_EXTENT).contains(&d.depth)
            && (1..=MAX_MIPS).contains(&d.mips)
            && d.element_bytes.is_power_of_two()
            && d.element_bytes <= 16
            && matches!(d.block, 1 | 4)
            && d.samples.is_power_of_two()
            && d.samples <= 8
            && (d.samples == 1
                || (d.dimension == Dimension::Tex2d && d.mips == 1 && d.swizzle != Swizzle::LINEAR))
            && (d.dimension != Dimension::Tex1d || d.height == 1)
            && (d.dimension != Dimension::Tex3d
                || matches!(d.swizzle.0, 0 | 5 | 9 | 17 | 21 | 24..=27));
        if !valid {
            return Err(Error::Invalid);
        }
        if block_log2 == 0 {
            Ok(Layout::linear(d))
        } else {
            Ok(Layout::tiled(d, block_log2))
        }
    }

    /// `HwlComputeSurfaceInfoLinear`: rows aligned to 256 bytes, mips packed
    /// smallest first, a 3D texture's depth slices each hold the chain.
    fn linear(d: Desc) -> Layout {
        let element_log2 = d.element_bytes.trailing_zeros() as u8;
        let bpe = u64::from(d.element_bytes);
        let align = 256 / d.element_bytes;
        let three_d = d.dimension == Dimension::Tex3d;
        let mut mips = Vec::with_capacity(d.mips as usize);
        let mut offset = 0;
        for i in (0..d.mips).rev() {
            let h = padded_dim(d.height, i, d.block);
            let pitch = align_pow2(padded_dim(d.width, i, d.block), align);
            mips.push(Mip {
                width: dim(d.width, i, d.block),
                height: dim(d.height, i, d.block),
                depth: if three_d { dim(d.depth, i, 1) } else { 1 },
                pitch,
                rows: h,
                depth_pitch: if three_d { d.depth } else { 1 },
                offset,
                tail: None,
            });
            offset += u64::from(pitch) * u64::from(h) * bpe;
        }
        mips.reverse();
        Layout {
            desc: d,
            block: [align, 1, 1],
            thick: false,
            slices: d.depth,
            slice_size: offset,
            size: offset * u64::from(d.depth),
            alignment: 256,
            first_tail_mip: d.mips,
            mips,
            pattern: &EMPTY_PATTERN,
            block_shift: [align.trailing_zeros() as u8, 0, 0],
            block_mask: [align - 1, 0, 0],
            align_log2: 8,
            element_log2,
            micro_kind: 3,
        }
    }

    fn tiled(d: Desc, block_log2: u32) -> Layout {
        let element_log2 = d.element_bytes.trailing_zeros();
        let bpe = u64::from(d.element_bytes);
        let block_bytes = 1u64 << block_log2;
        let thick = d.dimension == Dimension::Tex3d && (d.swizzle.standard() || d.swizzle.display());
        let block = if thick {
            // ComputeThickBlockDimension
            let amp = (block_log2 - 10) / 3;
            let rest = (block_log2 - 10) % 3;
            let b = BLOCK_1K_3D[element_log2 as usize];
            [b[0] << amp, b[1] << (amp + rest / 2), b[2] << (amp + u32::from(rest != 0))]
        } else {
            // ComputeThinBlockDimension
            let samples_log2 = d.samples.trailing_zeros();
            let elements_log2 = block_log2 - element_log2 - samples_log2;
            let wide = samples_log2 & 1 == 0 || block_log2 & 1 != 0;
            let w = (elements_log2 + u32::from(wide)) / 2;
            [1 << w, 1 << (elements_log2 - w), 1]
        };
        let block_shift = [
            block[0].trailing_zeros() as u8,
            block[1].trailing_zeros() as u8,
            block[2].trailing_zeros() as u8,
        ];
        let block_mask = [block[0] - 1, block[1] - 1, block[2] - 1];
        let slices = align_pow2(d.depth, block[2]);
        let three_d = d.dimension == Dimension::Tex3d;
        // Mip depths placed by a thick layout (thin ones store depth as
        // slices).
        let mip_depth = |i: u32| if thick { padded_dim(d.depth, i, 1) } else { 1 };
        let depth_of = |i: u32| if three_d { dim(d.depth, i, 1) } else { 1 };
        let (width, height) = (|i| dim(d.width, i, d.block), |i| dim(d.height, i, d.block));
        let padded = |i| (padded_dim(d.width, i, d.block), padded_dim(d.height, i, d.block));
        let mut mips = Vec::with_capacity(d.mips as usize);
        let mut first_tail_mip = d.mips;
        let mut slice_size = 0u64;
        if d.mips == 1 {
            let w0 = width(0);
            let h0 = height(0);
            let pitch = align_pow2(w0, block[0]);
            let rows = align_pow2(h0, block[1]);
            mips.push(Mip {
                width: w0,
                height: h0,
                depth: depth_of(0),
                pitch,
                rows,
                depth_pitch: if three_d { slices } else { 1 },
                offset: 0,
                tail: None,
            });
            slice_size = u64::from(pitch) * u64::from(rows) * bpe * u64::from(d.samples);
        } else {
            // GetMipTailDim: the largest mip the tail takes.
            let mut tail_max = block;
            if thick {
                match block_log2 % 3 {
                    0 => tail_max[1] >>= 1,
                    1 => tail_max[0] >>= 1,
                    _ => tail_max[2] >>= 1,
                }
            } else {
                tail_max[0] >>= 1;
            }
            // GetMaxNumMipsInTail; 256-byte blocks have no tail
            // (`ComputeSurfaceInfoMicroTiled`).
            let effective = if thick {
                block_log2 - (block_log2 - 8) / 3
            } else {
                block_log2
            };
            let max_in_tail = match effective {
                8 => 0,
                9..=11 => 1 + (1 << (effective - 9)),
                _ => effective - 4,
            };
            // dsMipmapHtileFix: 8- and 16-bit depth enter the tail as 32-bit.
            let mut fixed = tail_max;
            if d.swizzle.z_order() && element_log2 <= 1 {
                let b = BLOCK_256_2D[element_log2 as usize];
                fixed[0] /= b[0] / BLOCK_256_2D[2][0];
                fixed[1] /= b[1] / BLOCK_256_2D[2][1];
            }
            let mut sizes = [0u64; MAX_MIPS as usize];
            for i in 0..d.mips {
                let (w, h) = padded(i);
                if w <= fixed[0] && h <= fixed[1] && d.mips - i <= max_in_tail {
                    first_tail_mip = i;
                    slice_size += block_bytes >> block_shift[2];
                    break;
                }
                let pitch = align_pow2(w, block[0]);
                let rows = align_pow2(h, block[1]);
                let depth = align_pow2(mip_depth(i), block[2]);
                let one = u64::from(pitch) * u64::from(rows) * bpe;
                slice_size += one;
                sizes[i as usize] = one << block_shift[2];
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if three_d { depth } else { 1 },
                    offset: 0,
                    tail: None,
                });
            }
            // Standard mips from the smallest up, after the tail block.
            let mut offset = if first_tail_mip < d.mips {
                block_bytes
            } else {
                0
            };
            for i in (0..first_tail_mip as usize).rev() {
                mips[i].offset = offset;
                offset += sizes[i];
            }
            let micro = if thick {
                let b = BLOCK_256_3D[element_log2 as usize];
                [b[0], b[1]]
            } else {
                BLOCK_256_2D[element_log2 as usize]
            };
            let micro_d = BLOCK_256_3D[element_log2 as usize][2];
            let (mut pitch, mut rows) = (tail_max[0], tail_max[1]);
            for i in first_tail_mip..d.mips {
                let m = (max_in_tail - 1 - (i - first_tail_mip)) as usize;
                let (offset, mut x, mut y) = TAIL_POS[m];
                if block_log2 & 1 != 0 {
                    std::mem::swap(&mut x, &mut y);
                    if element_log2 & 1 != 0 {
                        y = (y << 1) | (x & 1);
                        x >>= 1;
                    }
                }
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if thick {
                        align_pow2(mip_depth(i), micro_d)
                    } else {
                        1
                    },
                    offset: 0,
                    tail: Some(Tail {
                        offset,
                        x: x * micro[0],
                        y: y * micro[1],
                    }),
                });
                pitch = (pitch >> 1).max(micro[0]);
                rows = (rows >> 1).max(micro[1]);
            }
        }
        // Thick layouts store each depth slab's chain together.
        let slice_size = if thick {
            slice_size << block_shift[2]
        } else {
            slice_size
        };
        let slices = slices >> block_shift[2];
        let addressable = !d.swizzle.xor() && d.samples == 1;
        let (pattern, micro_kind) = if addressable {
            let kind = if thick {
                2
            } else {
                usize::from(d.swizzle.display())
            };
            (shared_pattern(kind, element_log2, block_log2), kind as u8)
        } else {
            (&EMPTY_PATTERN, 3u8)
        };
        Layout {
            desc: d,
            block,
            thick,
            slices,
            slice_size,
            size: slice_size * u64::from(slices),
            alignment: block_bytes,
            first_tail_mip,
            mips,
            pattern,
            block_shift,
            block_mask,
            align_log2: block_log2 as u8,
            element_log2: element_log2 as u8,
            micro_kind,
        }
    }

    /// Whether [`Layout::offset`] and the copies work for this layout:
    /// linear and the modes without pipe or bank XOR, single-sampled.
    ///
    /// shortcut: no addressing for the XOR modes (`_X`, `_T`) and MSAA;
    /// they need the GPU's pipe and bank configuration (Series X and S
    /// differ). Titles use them for render targets and depth, which the
    /// host renders; add them when a title copies into or out of one.
    pub fn addressable(&self) -> bool {
        self.desc.swizzle == Swizzle::LINEAR || !self.pattern[0].is_empty()
    }

    /// The slice and the depth inside it for `z` (an array slice or a 3D
    /// depth slice).
    #[inline(always)]
    fn split(&self, z: u32) -> (u32, u32) {
        if self.thick {
            (z >> self.block_shift[2], z & self.block_mask[2])
        } else {
            (z, 0)
        }
    }

    /// Byte offset of element (`x`, `y`) of mip `mip` in array slice or
    /// depth slice `z`. Coordinates must lie inside the mip.
    pub fn offset(&self, mip: u32, x: u32, y: u32, z: u32) -> Result<u64, Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = if self.desc.dimension == Dimension::Tex3d {
            m.depth
        } else {
            self.slices
        };
        let inside = x < m.width && y < m.height && z < depth;
        if !inside || !self.addressable() {
            return Err(if inside {
                Error::Unsupported
            } else {
                Error::Invalid
            });
        }
        let (slice, z) = self.split(z);
        let base = u64::from(slice) * self.slice_size + m.offset;
        if self.desc.swizzle == Swizzle::LINEAR {
            let row = u64::from(y) * u64::from(m.pitch) + u64::from(x);
            return Ok(base + (row << self.element_log2));
        }
        Ok(base + self.row(m, y, z) + self.column(m, x))
    }

    /// The part of an address that depends on the row (and depth in a
    /// thick block).
    #[inline(always)]
    fn row(&self, m: &Mip, y: u32, z: u32) -> u64 {
        let y = y + m.tail.map_or(0, |t| t.y);
        let blocks = u64::from(y >> self.block_shift[1]) * u64::from(m.pitch >> self.block_shift[0]);
        (blocks << self.align_log2)
            + u64::from(self.pattern[1][(y & self.block_mask[1]) as usize] | self.pattern[2][z as usize])
    }

    /// The part of an address that depends on the column.
    #[inline(always)]
    fn column(&self, m: &Mip, x: u32) -> u64 {
        let x = x + m.tail.map_or(0, |t| t.x);
        (u64::from(x >> self.block_shift[0]) << self.align_log2)
            + u64::from(self.pattern[0][(x & self.block_mask[0]) as usize])
    }

    /// Depth slices a subresource of mip `mip` covers: the mip's depth for
    /// 3D textures, else 1 (one array slice).
    pub fn subresource_depth(&self, mip: u32) -> u32 {
        self.mips.get(mip as usize).map_or(0, |m| m.depth)
    }

    /// The bytes from the texture's start that mip `first` and the smaller
    /// ones take: the smaller a mip, the nearer the start it lies, so a
    /// title that streams textures has memory for the smaller mips only and
    /// another texture right behind them. All of the layout where slices
    /// follow each other (each holds its whole chain).
    pub fn bytes_from(&self, first: u32) -> u64 {
        let whole = first == 0
            || self.slices != 1
            || self.thick
            || self.desc.dimension == Dimension::Tex3d
            || self.desc.samples != 1
            || first >= self.desc.mips;
        if whole {
            return self.size;
        }
        self.mips[first as usize..]
            .iter()
            .map(|m| match m.tail {
                Some(_) => self.alignment,
                None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(self.desc.element_bytes),
            })
            .max()
            .unwrap_or(self.size)
            .min(self.size)
    }

    /// Copies one subresource out of tiled memory (the whole texture,
    /// [`Layout::size`] bytes, or the [`Layout::bytes_from`] of the mip)
    /// into linear rows: mip `mip` of array slice
    /// `slice` (3D: every depth slice of the mip, `slice` 0). Rows are
    /// `row_pitch` bytes apart, depth slices `depth_pitch`.
    pub fn detile(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<true>(tiled, linear, mip, slice, row_pitch, depth_pitch, 1)
    }

    /// The reverse of [`Layout::detile`]: linear rows into tiled memory.
    pub fn tile(
        &self,
        tiled: &mut [u8],
        mip: u32,
        slice: u32,
        linear: &[u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<false>(linear, tiled, mip, slice, row_pitch, depth_pitch, 1)
    }

    /// Parallel variant of [`Layout::detile`] that splits large subresources
    /// across up to `max_threads` worker threads along macro-tile row bands.
    /// Small subresources and `max_threads <= 1` run inline with zero thread
    /// overhead.
    #[allow(clippy::too_many_arguments)]
    pub fn detile_parallel(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
        max_threads: usize,
    ) -> Result<(), Error> {
        self.walk::<true>(
            tiled,
            linear,
            mip,
            slice,
            row_pitch,
            depth_pitch,
            max_threads.max(1),
        )
    }

    /// Parallel variant of [`Layout::tile`] that splits large subresources
    /// across up to `max_threads` worker threads along macro-tile row bands.
    /// Small subresources and `max_threads <= 1` run inline with zero thread
    /// overhead.
    #[allow(clippy::too_many_arguments)]
    pub fn tile_parallel(
        &self,
        tiled: &mut [u8],
        mip: u32,
        slice: u32,
        linear: &[u8],
        row_pitch: usize,
        depth_pitch: usize,
        max_threads: usize,
    ) -> Result<(), Error> {
        self.walk::<false>(
            linear,
            tiled,
            mip,
            slice,
            row_pitch,
            depth_pitch,
            max_threads.max(1),
        )
    }

    /// Copies contiguous runs in one direction between the two layouts.
    #[allow(clippy::too_many_arguments)]
    fn walk<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        mip: u32,
        slice: u32,
        row_pitch: usize,
        depth_pitch: usize,
        max_threads: usize,
    ) -> Result<(), Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = m.depth;
        let first = if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return Err(Error::Invalid);
            }
            0
        } else {
            slice
        };
        if first >= self.slices {
            return Err(Error::Invalid);
        }
        if !self.addressable() {
            return Err(Error::Unsupported);
        }
        let n = self.desc.element_bytes as usize;
        let bytes = m.width as usize * n;
        let slice_bytes = (m.height as usize - 1)
            .checked_mul(row_pitch)
            .and_then(|offset| offset.checked_add(bytes))
            .ok_or(Error::TooSmall)?;

        // Multiple depth slices must not overwrite each other.
        if depth > 1 && depth_pitch < slice_bytes {
            return Err(Error::TooSmall);
        }

        let need = (depth as usize - 1)
            .checked_mul(depth_pitch)
            .and_then(|offset| offset.checked_add(slice_bytes))
            .ok_or(Error::TooSmall)?;
        let (tiled_len, linear_len) = if DETILE {
            (src.len(), dst.len())
        } else {
            (dst.len(), src.len())
        };
        let tiled_need = if DETILE { self.bytes_from(mip) } else { self.size };
        if tiled_len < tiled_need as usize || linear_len < need || row_pitch < bytes {
            return Err(Error::TooSmall);
        }

        if self.desc.swizzle == Swizzle::LINEAR {
            self.walk_linear::<DETILE>(
                src,
                dst,
                m,
                first,
                depth,
                row_pitch,
                depth_pitch,
                bytes,
                max_threads,
            );
            return Ok(());
        }

        // Fast cache-blocked 256B micro-tile path for all Thin S and Thin D modes.
        if self.micro_kind <= 1 {
            let [micro_w, micro_h] = BLOCK_256_2D[self.element_log2 as usize];
            let full_w = m.width & !(micro_w - 1);
            let full_h = m.height & !(micro_h - 1);
            if full_w > 0 && full_h > 0 {
                // Parallelize across macro-tile row bands when requested on large
                // non-tail 2D surfaces (>= 12 MiB active data, >= 2 macro-tile rows,
                // where thread-scope launch amortizes well below L3-resident 8 MiB textures).
                let total_active = bytes * m.height as usize * depth as usize;
                let bh = self.block[1];
                let macro_rows = (full_h + bh - 1) >> self.block_shift[1];
                if max_threads > 1
                    && depth == 1
                    && m.tail.is_none()
                    && total_active >= (12 << 20)
                    && macro_rows >= 2
                {
                    let workers = max_threads.min(macro_rows as usize);
                    let rows_per = (macro_rows as usize).div_ceil(workers);
                    if DETILE {
                        self.detile_thin_parallel(
                            src, dst, m, first, row_pitch, full_w, full_h, rows_per,
                        );
                    } else {
                        self.tile_thin_parallel(
                            src, dst, m, first, row_pitch, full_w, full_h, rows_per,
                        );
                    }
                } else {
                    for z in 0..depth {
                        let base = (u64::from(first + z) * self.slice_size + m.offset) as usize;
                        let lin_z = z as usize * depth_pitch;
                        self.walk_thin_micro_band::<DETILE>(
                            src, dst, m, base, lin_z, row_pitch, full_w, 0, full_h,
                        );
                    }
                }
                // Copy any partial right edge (`full_w..m.width`) and bottom edge (`full_h..m.height`).
                if full_w < m.width {
                    self.walk_edge_cols::<DETILE>(
                        src, dst, m, first, 0..depth, row_pitch, depth_pitch, full_w, full_h,
                    );
                }
                if full_h < m.height {
                    if m.tail.is_none() {
                        self.walk_thin_strip::<DETILE>(
                            src,
                            dst,
                            m,
                            first,
                            0..depth,
                            row_pitch,
                            depth_pitch,
                            full_h..m.height,
                        );
                    } else {
                        self.walk_rows_range_z::<DETILE>(
                            src,
                            dst,
                            m,
                            first,
                            0..depth,
                            row_pitch,
                            depth_pitch,
                            full_h..m.height,
                        );
                    }
                }
                return Ok(());
            }
            // Fast zero-TLS-borrow path for tiny Thin mips fitting inside one 256B micro-tile
            // (all small mip-tail levels: 1x1, 2x2, 4x2, 8x4, etc.).
            if m.width <= micro_w && m.height <= micro_h {
                self.walk_thin_tiny::<DETILE>(src, dst, m, first, depth, row_pitch, depth_pitch);
                return Ok(());
            }
            // Fast macro-block-repeated strip path for 1D textures (`Tex1d`) and wide-and-short
            // Thin strips (`m.height < micro_h`, `m.width > micro_w`, `m.tail.is_none()`).
            if m.tail.is_none() && m.height < micro_h {
                self.walk_thin_strip::<DETILE>(
                    src,
                    dst,
                    m,
                    first,
                    0..depth,
                    row_pitch,
                    depth_pitch,
                    0..m.height,
                );
                return Ok(());
            }
        } else if self.micro_kind == 2 {
            // Fast cache-blocked 256B micro-tile path for all 3D Thick S/D modes.
            let [micro_w, micro_h, micro_d] = BLOCK_256_3D[self.element_log2 as usize];
            let full_w = m.width & !(micro_w - 1);
            let full_h = m.height & !(micro_h - 1);
            let full_d = depth & !(micro_d - 1);
            if full_w > 0 && full_h > 0 && full_d > 0 {
                let total_active = bytes * m.height as usize * depth as usize;
                let bd = self.block[2];
                let slabs = (full_d + bd - 1) >> self.block_shift[2];
                if max_threads > 1
                    && m.tail.is_none()
                    && total_active >= (12 << 20)
                    && slabs >= 2
                {
                    let workers = max_threads.min(slabs as usize);
                    let slabs_per = (slabs as usize).div_ceil(workers);
                    if DETILE {
                        self.detile_thick_parallel(
                            src, dst, m, row_pitch, depth_pitch, full_w, full_h, full_d, slabs_per,
                        );
                    } else {
                        self.tile_thick_parallel(
                            src, dst, m, row_pitch, depth_pitch, full_w, full_h, full_d, slabs_per,
                        );
                    }
                } else {
                    self.walk_thick_micro_band::<DETILE>(
                        src, dst, m, row_pitch, depth_pitch, full_w, full_h, 0, full_d, 0, 0,
                    );
                }
                if full_w < m.width {
                    self.walk_edge_cols::<DETILE>(
                        src, dst, m, first, 0..full_d, row_pitch, depth_pitch, full_w, full_h,
                    );
                }
                if full_h < m.height {
                    self.walk_rows_range_z::<DETILE>(
                        src,
                        dst,
                        m,
                        first,
                        0..full_d,
                        row_pitch,
                        depth_pitch,
                        full_h..m.height,
                    );
                }
                if full_d < depth {
                    self.walk_rows_range_z::<DETILE>(
                        src,
                        dst,
                        m,
                        first,
                        full_d..depth,
                        row_pitch,
                        depth_pitch,
                        0..m.height,
                    );
                }
                return Ok(());
            }
            // Fast zero-TLS-borrow path for tiny 3D Thick mips fitting inside one 256B micro-tile
            // (all small 3D mip-tail levels: 1x1x1, 2x2x2, 4x4x4, etc.).
            if m.width <= micro_w && m.height <= micro_h && depth <= micro_d {
                self.walk_thick_tiny::<DETILE>(src, dst, m, first, depth, row_pitch, depth_pitch);
                return Ok(());
            }
        }

        // General zero-alloc fallback (wide-and-short partial strips or tiny 3D thick mips).
        self.walk_rows_range_z::<DETILE>(
            src,
            dst,
            m,
            first,
            0..depth,
            row_pitch,
            depth_pitch,
            0..m.height,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_linear<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        first: u32,
        depth: u32,
        row_pitch: usize,
        depth_pitch: usize,
        bytes: usize,
        max_threads: usize,
    ) {
        let tiled_pitch = (m.pitch as usize) << self.element_log2;
        let height = m.height as usize;
        let slice_size = self.slice_size as usize;
        let mip_off = m.offset as usize;
        let contiguous = row_pitch == bytes && tiled_pitch == bytes;
        let total_active = bytes * height * depth as usize;

        if max_threads > 1 && total_active >= (12 << 20) {
            if depth >= 2 {
                let workers = max_threads.min(depth as usize);
                let slices_per = (depth as usize).div_ceil(workers);
                if DETILE {
                    std::thread::scope(|s| {
                        let mut rest = dst;
                        let mut z0 = 0usize;
                        let d_total = depth as usize;
                        while z0 < d_total {
                            let z1 = (z0 + slices_per).min(d_total);
                            let take = if z1 < d_total {
                                ((z1 - z0) * depth_pitch).min(rest.len())
                            } else {
                                rest.len()
                            };
                            let (chunk, next) = rest.split_at_mut(take);
                            rest = next;
                            let mut run_slice = move || {
                                copy_linear_slices::<true>(
                                    src,
                                    chunk,
                                    first as usize + z0,
                                    0,
                                    z1 - z0,
                                    height,
                                    slice_size,
                                    mip_off,
                                    tiled_pitch,
                                    row_pitch,
                                    depth_pitch,
                                    bytes,
                                    contiguous,
                                );
                            };
                            if z1 == d_total {
                                run_slice();
                            } else {
                                s.spawn(run_slice);
                            }
                            z0 = z1;
                        }
                    });
                } else {
                    let base_tiled = first as usize * slice_size;
                    let tiled_sub = &mut dst[base_tiled..];
                    std::thread::scope(|s| {
                        let mut rest = tiled_sub;
                        let mut z0 = 0usize;
                        let d_total = depth as usize;
                        while z0 < d_total {
                            let z1 = (z0 + slices_per).min(d_total);
                            let take = if z1 < d_total {
                                ((z1 - z0) * slice_size).min(rest.len())
                            } else {
                                rest.len()
                            };
                            let (chunk, next) = rest.split_at_mut(take);
                            rest = next;
                            let mut run_slice = move || {
                                copy_linear_slices::<false>(
                                    src,
                                    chunk,
                                    0,
                                    z0,
                                    z1 - z0,
                                    height,
                                    slice_size,
                                    mip_off,
                                    tiled_pitch,
                                    row_pitch,
                                    depth_pitch,
                                    bytes,
                                    contiguous,
                                );
                            };
                            if z1 == d_total {
                                run_slice();
                            } else {
                                s.spawn(run_slice);
                            }
                            z0 = z1;
                        }
                    });
                }
                return;
            }
            if height >= 2 {
                let workers = max_threads.min(height);
                let rows_per = height.div_ceil(workers);
                let base = first as usize * slice_size + mip_off;
                if DETILE {
                    std::thread::scope(|s| {
                        let mut rest = dst;
                        let mut y0 = 0usize;
                        while y0 < height {
                            let y1 = (y0 + rows_per).min(height);
                            let take = if y1 < height {
                                ((y1 - y0) * row_pitch).min(rest.len())
                            } else {
                                rest.len()
                            };
                            let (chunk, next) = rest.split_at_mut(take);
                            rest = next;
                            let mut run_rows = move || {
                                copy_linear_rows::<true>(
                                    src,
                                    chunk,
                                    base + y0 * tiled_pitch,
                                    0,
                                    y1 - y0,
                                    tiled_pitch,
                                    row_pitch,
                                    bytes,
                                    contiguous,
                                );
                            };
                            if y1 == height {
                                run_rows();
                            } else {
                                s.spawn(run_rows);
                            }
                            y0 = y1;
                        }
                    });
                } else {
                    let tiled_mip = &mut dst[base..];
                    std::thread::scope(|s| {
                        let mut rest = tiled_mip;
                        let mut y0 = 0usize;
                        while y0 < height {
                            let y1 = (y0 + rows_per).min(height);
                            let take = if y1 < height {
                                ((y1 - y0) * tiled_pitch).min(rest.len())
                            } else {
                                rest.len()
                            };
                            let (chunk, next) = rest.split_at_mut(take);
                            rest = next;
                            let mut run_rows = move || {
                                copy_linear_rows::<false>(
                                    src,
                                    chunk,
                                    0,
                                    y0 * row_pitch,
                                    y1 - y0,
                                    tiled_pitch,
                                    row_pitch,
                                    bytes,
                                    contiguous,
                                );
                            };
                            if y1 == height {
                                run_rows();
                            } else {
                                s.spawn(run_rows);
                            }
                            y0 = y1;
                        }
                    });
                }
                return;
            }
        }

        // Single-threaded fast path (coalesces contiguous 3D linear volumes when possible).
        if contiguous
            && depth > 1
            && slice_size == depth_pitch
            && depth_pitch == bytes * height
            && mip_off == 0
        {
            let base = first as usize * slice_size;
            let len = depth as usize * depth_pitch;
            // SAFETY: `walk` validated `src`/`dst` lengths and slice/depth bounds.
            unsafe {
                if DETILE {
                    std::ptr::copy_nonoverlapping(src.as_ptr().add(base), dst.as_mut_ptr(), len);
                } else {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().add(base), len);
                }
            }
            return;
        }
        copy_linear_slices::<DETILE>(
            src,
            dst,
            first as usize,
            0,
            depth as usize,
            height,
            slice_size,
            mip_off,
            tiled_pitch,
            row_pitch,
            depth_pitch,
            bytes,
            contiguous,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn detile_thin_parallel(
        &self,
        tiled: &[u8],
        linear: &mut [u8],
        m: &Mip,
        slice: u32,
        row_pitch: usize,
        full_w: u32,
        full_h: u32,
        macro_rows_per_worker: usize,
    ) {
        let base = (u64::from(slice) * self.slice_size + m.offset) as usize;
        let bh = self.block[1];
        let band_rows = (macro_rows_per_worker as u32) * bh;
        let band_bytes = band_rows as usize * row_pitch;
        std::thread::scope(|s| {
            let mut rest = linear;
            let mut y0 = 0u32;
            while y0 < full_h {
                let y1 = (y0 + band_rows).min(full_h);
                let take = if y1 < full_h {
                    band_bytes.min(rest.len())
                } else {
                    rest.len()
                };
                let (chunk, next) = rest.split_at_mut(take);
                rest = next;
                let y_start = y0;
                let y_end = y1;
                if y_end == full_h {
                    // Run last band inline on the calling thread.
                    self.walk_thin_micro_band_shifted::<true>(
                        tiled, chunk, m, base, 0, row_pitch, full_w, y_start, y_end, y_start,
                    );
                } else {
                    s.spawn(move || {
                        self.walk_thin_micro_band_shifted::<true>(
                            tiled, chunk, m, base, 0, row_pitch, full_w, y_start, y_end, y_start,
                        );
                    });
                }
                y0 = y1;
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn tile_thin_parallel(
        &self,
        linear: &[u8],
        tiled: &mut [u8],
        m: &Mip,
        slice: u32,
        row_pitch: usize,
        full_w: u32,
        full_h: u32,
        macro_rows_per_worker: usize,
    ) {
        let base = (u64::from(slice) * self.slice_size + m.offset) as usize;
        let bh = self.block[1];
        let blocks_x = (m.pitch >> self.block_shift[0]) as usize;
        let macro_row_bytes = blocks_x << self.align_log2;
        let band_rows = (macro_rows_per_worker as u32) * bh;
        let tiled_mip = &mut tiled[base..];
        std::thread::scope(|s| {
            let mut rest = tiled_mip;
            let mut y0 = 0u32;
            while y0 < full_h {
                let y1 = (y0 + band_rows).min(full_h);
                let by_count = ((y1 - y0) + bh - 1) >> self.block_shift[1];
                let take = (by_count as usize * macro_row_bytes).min(rest.len());
                let (chunk, next) = rest.split_at_mut(take);
                rest = next;
                let y_start = y0;
                let y_end = y1;
                if y_end == full_h {
                    self.walk_thin_micro_band_tile_chunk(
                        linear, chunk, m, row_pitch, full_w, y_start, y_end,
                    );
                } else {
                    s.spawn(move || {
                        self.walk_thin_micro_band_tile_chunk(
                            linear, chunk, m, row_pitch, full_w, y_start, y_end,
                        );
                    });
                }
                y0 = y1;
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_thin_micro_band<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        base: usize,
        lin_z: usize,
        row_pitch: usize,
        full_w: u32,
        y_start: u32,
        y_end: u32,
    ) {
        self.walk_thin_micro_band_shifted::<DETILE>(
            src, dst, m, base, lin_z, row_pitch, full_w, y_start, y_end, 0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_thin_micro_band_shifted<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        base: usize,
        lin_z: usize,
        row_pitch: usize,
        full_w: u32,
        y_start: u32,
        y_end: u32,
        lin_y_origin: u32,
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx2")
            {
                // SAFETY: runtime check confirmed AVX-512F + AVX2 support.
                unsafe {
                    self.walk_thin_micro_band_avx512::<DETILE>(
                        src,
                        dst,
                        m,
                        base,
                        lin_z,
                        row_pitch,
                        full_w,
                        y_start,
                        y_end,
                        lin_y_origin,
                    );
                }
                return;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime check confirmed AVX2 support.
                unsafe {
                    self.walk_thin_micro_band_avx2::<DETILE>(
                        src,
                        dst,
                        m,
                        base,
                        lin_z,
                        row_pitch,
                        full_w,
                        y_start,
                        y_end,
                        lin_y_origin,
                    );
                }
                return;
            }
        }
        self.walk_thin_micro_band_scalar::<DETILE>(
            src,
            dst,
            m,
            base,
            lin_z,
            row_pitch,
            full_w,
            y_start,
            y_end,
            lin_y_origin,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_thin_micro_band_tile_chunk(
        &self,
        linear: &[u8],
        tiled_chunk: &mut [u8],
        m: &Mip,
        row_pitch: usize,
        full_w: u32,
        y_start: u32,
        y_end: u32,
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx2")
            {
                // SAFETY: runtime check confirmed AVX-512F + AVX2 support.
                unsafe {
                    self.walk_thin_micro_band_tile_chunk_avx512(
                        linear,
                        tiled_chunk,
                        m,
                        row_pitch,
                        full_w,
                        y_start,
                        y_end,
                    );
                }
                return;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime check confirmed AVX2 support.
                unsafe {
                    self.walk_thin_micro_band_tile_chunk_avx2(
                        linear,
                        tiled_chunk,
                        m,
                        row_pitch,
                        full_w,
                        y_start,
                        y_end,
                    );
                }
                return;
            }
        }
        let by_origin = y_start >> self.block_shift[1];
        let blocks_x = (m.pitch >> self.block_shift[0]) as usize;
        let bw = self.block[0];
        let bh = self.block[1];
        let bw_sh = self.block_shift[0];
        let bh_sh = self.block_shift[1];
        let align_sh = self.align_log2;
        let elem_sh = self.element_log2;
        let [micro_w, micro_h] = BLOCK_256_2D[elem_sh as usize];
        let micro_w_sh = micro_w.trailing_zeros();
        let micro_h_sh = micro_h.trailing_zeros();
        let micro_row_bytes = (micro_w as usize) << elem_sh;
        let pat_x = self.pattern[0].as_slice();
        let pat_y = self.pattern[1].as_slice();
        let kernel_id = thin_kernel_id(self.micro_kind, elem_sh);

        let by_end = (y_end + bh - 1) >> bh_sh;
        let bx_end = (full_w + bw - 1) >> bw_sh;

        for by in by_origin..by_end {
            let y0 = by << bh_sh;
            let my_end = (y_end - y0).min(bh) >> micro_h_sh;
            let rel_by = (by - by_origin) as usize;
            for bx in 0..bx_end {
                let x0 = bx << bw_sh;
                let mx_end = (full_w - x0).min(bw) >> micro_w_sh;
                let macro_base = (rel_by * blocks_x + bx as usize) << align_sh;
                for my in 0..my_end {
                    let y = y0 + (my << micro_h_sh);
                    let row_off = pat_y[(my << micro_h_sh) as usize] as usize;
                    let lin_base = y as usize * row_pitch + ((x0 as usize) << elem_sh);
                    for mx in 0..mx_end {
                        let t_off =
                            macro_base + row_off + pat_x[(mx << micro_w_sh) as usize] as usize;
                        let l_off = lin_base + mx as usize * micro_row_bytes;
                        // SAFETY: caller validated bounds and `tiled_chunk` covers `by_origin..by_end`.
                        unsafe {
                            tile_micro_scalar(
                                kernel_id,
                                linear.as_ptr().add(l_off),
                                tiled_chunk.as_mut_ptr().add(t_off),
                                row_pitch,
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn walk_thin_micro_band_tile_chunk_avx512(
        &self,
        linear: &[u8],
        tiled_chunk: &mut [u8],
        m: &Mip,
        row_pitch: usize,
        full_w: u32,
        y_start: u32,
        y_end: u32,
    ) {
        let by_origin = y_start >> self.block_shift[1];
        let blocks_x = (m.pitch >> self.block_shift[0]) as usize;
        let bw = self.block[0];
        let bh = self.block[1];
        let bw_sh = self.block_shift[0];
        let bh_sh = self.block_shift[1];
        let align_sh = self.align_log2;
        let elem_sh = self.element_log2;
        let [micro_w, micro_h] = BLOCK_256_2D[elem_sh as usize];
        let micro_w_sh = micro_w.trailing_zeros();
        let micro_h_sh = micro_h.trailing_zeros();
        let micro_row_bytes = (micro_w as usize) << elem_sh;
        let pat_x = self.pattern[0].as_slice();
        let pat_y = self.pattern[1].as_slice();
        let kernel_id = thin_kernel_id(self.micro_kind, elem_sh);

        let by_end = (y_end + bh - 1) >> bh_sh;
        let bx_end = (full_w + bw - 1) >> bw_sh;

        let mut col_offs = [0usize; 16];
        let max_mx = (bw >> micro_w_sh) as usize;
        debug_assert!(max_mx <= 16);
        for mx in 0..max_mx {
            col_offs[mx] = pat_x[mx << micro_w_sh] as usize;
        }

        macro_rules! dispatch_tile512 {
            ($k:expr) => {
                for by in by_origin..by_end {
                    let y0 = by << bh_sh;
                    let my_end = ((y_end - y0).min(bh) >> micro_h_sh) as usize;
                    let rel_by = (by - by_origin) as usize;
                    for bx in 0..bx_end {
                        let x0 = bx << bw_sh;
                        let mx_end = ((full_w - x0).min(bw) >> micro_w_sh) as usize;
                        let macro_base = (rel_by * blocks_x + bx as usize) << align_sh;
                        for my in 0..my_end {
                            let y = y0 + ((my as u32) << micro_h_sh);
                            // SAFETY: `(my << micro_h_sh) < bh == pat_y.len()` and caller validated all bounds.
                            unsafe {
                                let row_off = *pat_y.get_unchecked(my << micro_h_sh) as usize;
                                let lin_base =
                                    y as usize * row_pitch + ((x0 as usize) << elem_sh);
                                tile_micro_row_avx512_const::<$k>(
                                    linear.as_ptr().add(lin_base),
                                    tiled_chunk.as_mut_ptr().add(macro_base + row_off),
                                    &col_offs,
                                    row_pitch,
                                    micro_row_bytes,
                                    mx_end,
                                );
                            }
                        }
                    }
                }
            };
        }

        match kernel_id {
            0 => dispatch_tile512!(0),
            1 => dispatch_tile512!(1),
            2 => dispatch_tile512!(2),
            3 => dispatch_tile512!(3),
            4 => dispatch_tile512!(4),
            5 => dispatch_tile512!(5),
            _ => dispatch_tile512!(6),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn walk_thin_micro_band_avx512<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        base: usize,
        lin_z: usize,
        row_pitch: usize,
        full_w: u32,
        y_start: u32,
        y_end: u32,
        lin_y_origin: u32,
    ) {
        let bw = self.block[0];
        let bh = self.block[1];
        let bw_sh = self.block_shift[0];
        let bh_sh = self.block_shift[1];
        let align_sh = self.align_log2;
        let elem_sh = self.element_log2;
        let [micro_w, micro_h] = BLOCK_256_2D[elem_sh as usize];
        let micro_w_sh = micro_w.trailing_zeros();
        let micro_h_sh = micro_h.trailing_zeros();
        let micro_row_bytes = (micro_w as usize) << elem_sh;
        let pat_x = self.pattern[0].as_slice();
        let pat_y = self.pattern[1].as_slice();
        let kernel_id = thin_kernel_id(self.micro_kind, elem_sh);

        if let Some(tail) = m.tail {
            let tx = tail.x as usize;
            let ty = tail.y as usize;
            let mx_end = (full_w >> micro_w_sh) as usize;
            let my_start = (y_start >> micro_h_sh) as usize;
            let my_end = (y_end >> micro_h_sh) as usize;
            let mut col_offs = [0usize; 16];
            debug_assert!(mx_end <= 16);
            for (mx, slot) in col_offs.iter_mut().enumerate().take(mx_end) {
                *slot = pat_x[tx + (mx << micro_w_sh)] as usize;
            }
            macro_rules! dispatch_tail512 {
                ($k:expr) => {
                    for my in my_start..my_end {
                        let y = (my << micro_h_sh) as u32;
                        let row_off = pat_y[ty + (my << micro_h_sh)] as usize;
                        let lin_base = lin_z + (y - lin_y_origin) as usize * row_pitch;
                        // SAFETY: `walk` validated tiled and linear buffer lengths for this mip,
                        // and every full micro-tile occupies 256 contiguous bytes inside the block.
                        unsafe {
                            if DETILE {
                                detile_micro_row_avx512_const::<$k>(
                                    src.as_ptr().add(base + row_off),
                                    &col_offs,
                                    dst.as_mut_ptr().add(lin_base),
                                    row_pitch,
                                    micro_row_bytes,
                                    mx_end,
                                );
                            } else {
                                tile_micro_row_avx512_const::<$k>(
                                    src.as_ptr().add(lin_base),
                                    dst.as_mut_ptr().add(base + row_off),
                                    &col_offs,
                                    row_pitch,
                                    micro_row_bytes,
                                    mx_end,
                                );
                            }
                        }
                    }
                };
            }
            match kernel_id {
                0 => dispatch_tail512!(0),
                1 => dispatch_tail512!(1),
                2 => dispatch_tail512!(2),
                3 => dispatch_tail512!(3),
                4 => dispatch_tail512!(4),
                5 => dispatch_tail512!(5),
                _ => dispatch_tail512!(6),
            }
            return;
        }

        let blocks_x = (m.pitch >> bw_sh) as usize;
        let by_start = y_start >> bh_sh;
        let by_end = (y_end + bh - 1) >> bh_sh;
        let bx_end = (full_w + bw - 1) >> bw_sh;

        let mut col_offs = [0usize; 16];
        let max_mx = (bw >> micro_w_sh) as usize;
        debug_assert!(max_mx <= 16);
        for mx in 0..max_mx {
            col_offs[mx] = pat_x[mx << micro_w_sh] as usize;
        }

        macro_rules! dispatch_kernel512 {
            ($k:expr) => {
                if DETILE {
                    // For detile, sweep `my` outside `bx` so linear output streams
                    // strictly sequentially across just `micro_h` active rows (ideal
                    // for Write-Combined D3D12 upload heaps and hardware prefetchers).
                    for by in by_start..by_end {
                        let y0 = by << bh_sh;
                        let my_end = ((y_end - y0).min(bh) >> micro_h_sh) as usize;
                        let row_macro_base = base + ((by as usize * blocks_x) << align_sh);
                        for my in 0..my_end {
                            let y = y0 + ((my as u32) << micro_h_sh);
                            // SAFETY: `(my << micro_h_sh) < bh == pat_y.len()`.
                            let row_off = unsafe { *pat_y.get_unchecked(my << micro_h_sh) } as usize;
                            let lin_row_base = lin_z + (y - lin_y_origin) as usize * row_pitch;
                            for bx in 0..bx_end {
                                let x0 = bx << bw_sh;
                                let mx_end = ((full_w - x0).min(bw) >> micro_w_sh) as usize;
                                let macro_row_off =
                                    row_macro_base + ((bx as usize) << align_sh) + row_off;
                                let lin_base = lin_row_base + ((x0 as usize) << elem_sh);
                                // SAFETY: `mx_end <= max_mx <= 16`, and all tile/linear offsets are in-bounds.
                                unsafe {
                                    detile_micro_row_avx512_const::<$k>(
                                        src.as_ptr().add(macro_row_off),
                                        &col_offs,
                                        dst.as_mut_ptr().add(lin_base),
                                        row_pitch,
                                        micro_row_bytes,
                                        mx_end,
                                    );
                                }
                            }
                        }
                    }
                } else {
                    for by in by_start..by_end {
                        let y0 = by << bh_sh;
                        let my_end = ((y_end - y0).min(bh) >> micro_h_sh) as usize;
                        for bx in 0..bx_end {
                            let x0 = bx << bw_sh;
                            let mx_end = ((full_w - x0).min(bw) >> micro_w_sh) as usize;
                            let macro_base =
                                base + ((by as usize * blocks_x + bx as usize) << align_sh);
                            for my in 0..my_end {
                                let y = y0 + ((my as u32) << micro_h_sh);
                                // SAFETY: `(my << micro_h_sh) < bh == pat_y.len()` and all offsets are in-bounds.
                                unsafe {
                                    let row_off = *pat_y.get_unchecked(my << micro_h_sh) as usize;
                                    let lin_base = lin_z
                                        + (y - lin_y_origin) as usize * row_pitch
                                        + ((x0 as usize) << elem_sh);
                                    tile_micro_row_avx512_const::<$k>(
                                        src.as_ptr().add(lin_base),
                                        dst.as_mut_ptr().add(macro_base + row_off),
                                        &col_offs,
                                        row_pitch,
                                        micro_row_bytes,
                                        mx_end,
                                    );
                                }
                            }
                        }
                    }
                }
            };
        }

        match kernel_id {
            0 => dispatch_kernel512!(0),
            1 => dispatch_kernel512!(1),
            2 => dispatch_kernel512!(2),
            3 => dispatch_kernel512!(3),
            4 => dispatch_kernel512!(4),
            5 => dispatch_kernel512!(5),
            _ => dispatch_kernel512!(6),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn walk_thin_micro_band_tile_chunk_avx2(
        &self,
        linear: &[u8],
        tiled_chunk: &mut [u8],
        m: &Mip,
        row_pitch: usize,
        full_w: u32,
        y_start: u32,
        y_end: u32,
    ) {
        let by_origin = y_start >> self.block_shift[1];
        let blocks_x = (m.pitch >> self.block_shift[0]) as usize;
        let bw = self.block[0];
        let bh = self.block[1];
        let bw_sh = self.block_shift[0];
        let bh_sh = self.block_shift[1];
        let align_sh = self.align_log2;
        let elem_sh = self.element_log2;
        let [micro_w, micro_h] = BLOCK_256_2D[elem_sh as usize];
        let micro_w_sh = micro_w.trailing_zeros();
        let micro_h_sh = micro_h.trailing_zeros();
        let micro_row_bytes = (micro_w as usize) << elem_sh;
        let pat_x = self.pattern[0].as_slice();
        let pat_y = self.pattern[1].as_slice();
        let kernel_id = thin_kernel_id(self.micro_kind, elem_sh);

        let by_end = (y_end + bh - 1) >> bh_sh;
        let bx_end = (full_w + bw - 1) >> bw_sh;

        let mut col_offs = [0usize; 16];
        let max_mx = (bw >> micro_w_sh) as usize;
        debug_assert!(max_mx <= 16);
        for mx in 0..max_mx {
            col_offs[mx] = pat_x[mx << micro_w_sh] as usize;
        }

        macro_rules! dispatch_tile {
            ($k:expr) => {
                for by in by_origin..by_end {
                    let y0 = by << bh_sh;
                    let my_end = ((y_end - y0).min(bh) >> micro_h_sh) as usize;
                    let rel_by = (by - by_origin) as usize;
                    for bx in 0..bx_end {
                        let x0 = bx << bw_sh;
                        let mx_end = ((full_w - x0).min(bw) >> micro_w_sh) as usize;
                        let macro_base = (rel_by * blocks_x + bx as usize) << align_sh;
                        for my in 0..my_end {
                            let y = y0 + ((my as u32) << micro_h_sh);
                            // SAFETY: `(my << micro_h_sh) < bh == pat_y.len()`.
                            let row_off = unsafe { *pat_y.get_unchecked(my << micro_h_sh) } as usize;
                            let lin_base = y as usize * row_pitch + ((x0 as usize) << elem_sh);
                            for mx in 0..mx_end {
                                // SAFETY: `mx < max_mx <= 32`, and caller validated all bounds.
                                unsafe {
                                    let t_off = macro_base + row_off + *col_offs.get_unchecked(mx);
                                    let l_off = lin_base + mx * micro_row_bytes;
                                    tile_micro_avx2_const::<$k>(
                                        linear.as_ptr().add(l_off),
                                        tiled_chunk.as_mut_ptr().add(t_off),
                                        row_pitch,
                                    );
                                }
                            }
                        }
                    }
                }
            };
        }

        match kernel_id {
            0 => dispatch_tile!(0),
            1 => dispatch_tile!(1),
            2 => dispatch_tile!(2),
            3 => dispatch_tile!(3),
            4 => dispatch_tile!(4),
            5 => dispatch_tile!(5),
            _ => dispatch_tile!(6),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn walk_thin_micro_band_avx2<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        base: usize,
        lin_z: usize,
        row_pitch: usize,
        full_w: u32,
        y_start: u32,
        y_end: u32,
        lin_y_origin: u32,
    ) {
        let bw = self.block[0];
        let bh = self.block[1];
        let bw_sh = self.block_shift[0];
        let bh_sh = self.block_shift[1];
        let align_sh = self.align_log2;
        let elem_sh = self.element_log2;
        let [micro_w, micro_h] = BLOCK_256_2D[elem_sh as usize];
        let micro_w_sh = micro_w.trailing_zeros();
        let micro_h_sh = micro_h.trailing_zeros();
        let micro_row_bytes = (micro_w as usize) << elem_sh;
        let pat_x = self.pattern[0].as_slice();
        let pat_y = self.pattern[1].as_slice();
        let kernel_id = thin_kernel_id(self.micro_kind, elem_sh);

        if let Some(tail) = m.tail {
            let tx = tail.x as usize;
            let ty = tail.y as usize;
            let mx_end = (full_w >> micro_w_sh) as usize;
            let my_start = (y_start >> micro_h_sh) as usize;
            let my_end = (y_end >> micro_h_sh) as usize;
            let mut col_offs = [0usize; 16];
            debug_assert!(mx_end <= 16);
            for (mx, slot) in col_offs.iter_mut().enumerate().take(mx_end) {
                *slot = pat_x[tx + (mx << micro_w_sh)] as usize;
            }
            macro_rules! dispatch_tail2 {
                ($k:expr) => {
                    for my in my_start..my_end {
                        let y = (my << micro_h_sh) as u32;
                        let row_off = pat_y[ty + (my << micro_h_sh)] as usize;
                        let lin_base = lin_z + (y - lin_y_origin) as usize * row_pitch;
                        for mx in 0..mx_end {
                            // SAFETY: `walk` validated tiled and linear buffer lengths for this mip,
                            // and every full micro-tile occupies 256 contiguous bytes inside the block.
                            unsafe {
                                let t_off = base + row_off + *col_offs.get_unchecked(mx);
                                let l_off = lin_base + mx * micro_row_bytes;
                                if DETILE {
                                    detile_micro_avx2_const::<$k>(
                                        src.as_ptr().add(t_off),
                                        dst.as_mut_ptr().add(l_off),
                                        row_pitch,
                                    );
                                } else {
                                    tile_micro_avx2_const::<$k>(
                                        src.as_ptr().add(l_off),
                                        dst.as_mut_ptr().add(t_off),
                                        row_pitch,
                                    );
                                }
                            }
                        }
                    }
                };
            }
            match kernel_id {
                0 => dispatch_tail2!(0),
                1 => dispatch_tail2!(1),
                2 => dispatch_tail2!(2),
                3 => dispatch_tail2!(3),
                4 => dispatch_tail2!(4),
                5 => dispatch_tail2!(5),
                _ => dispatch_tail2!(6),
            }
            return;
        }

        let blocks_x = (m.pitch >> bw_sh) as usize;
        let by_start = y_start >> bh_sh;
        let by_end = (y_end + bh - 1) >> bh_sh;
        let bx_end = (full_w + bw - 1) >> bw_sh;

        // Precompute micro-tile column offsets inside a macro-tile (at most 16 entries).
        let mut col_offs = [0usize; 16];
        let max_mx = (bw >> micro_w_sh) as usize;
        debug_assert!(max_mx <= 16);
        for mx in 0..max_mx {
            col_offs[mx] = pat_x[mx << micro_w_sh] as usize;
        }

        macro_rules! dispatch_kernel {
            ($k:expr) => {
                if DETILE {
                    for by in by_start..by_end {
                        let y0 = by << bh_sh;
                        let my_end = ((y_end - y0).min(bh) >> micro_h_sh) as usize;
                        let row_macro_base = base + ((by as usize * blocks_x) << align_sh);
                        for my in 0..my_end {
                            let y = y0 + ((my as u32) << micro_h_sh);
                            // SAFETY: `(my << micro_h_sh) < bh == pat_y.len()`.
                            let row_off = unsafe { *pat_y.get_unchecked(my << micro_h_sh) } as usize;
                            let lin_row_base = lin_z + (y - lin_y_origin) as usize * row_pitch;
                            for bx in 0..bx_end {
                                let x0 = bx << bw_sh;
                                let mx_end = ((full_w - x0).min(bw) >> micro_w_sh) as usize;
                                let macro_row_off =
                                    row_macro_base + ((bx as usize) << align_sh) + row_off;
                                let lin_base = lin_row_base + ((x0 as usize) << elem_sh);
                                for mx in 0..mx_end {
                                    // SAFETY: `mx < max_mx <= 16`, and all tile/linear offsets are in-bounds.
                                    unsafe {
                                        let t_off = macro_row_off + *col_offs.get_unchecked(mx);
                                        let l_off = lin_base + mx * micro_row_bytes;
                                        detile_micro_avx2_const::<$k>(
                                            src.as_ptr().add(t_off),
                                            dst.as_mut_ptr().add(l_off),
                                            row_pitch,
                                        );
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for by in by_start..by_end {
                        let y0 = by << bh_sh;
                        let my_end = ((y_end - y0).min(bh) >> micro_h_sh) as usize;
                        for bx in 0..bx_end {
                            let x0 = bx << bw_sh;
                            let mx_end = ((full_w - x0).min(bw) >> micro_w_sh) as usize;
                            let macro_base = base + ((by as usize * blocks_x + bx as usize) << align_sh);
                            for my in 0..my_end {
                                let y = y0 + ((my as u32) << micro_h_sh);
                                // SAFETY: `(my << micro_h_sh) < bh == pat_y.len()`.
                                let row_off = unsafe { *pat_y.get_unchecked(my << micro_h_sh) } as usize;
                                let lin_base = lin_z
                                    + (y - lin_y_origin) as usize * row_pitch
                                    + ((x0 as usize) << elem_sh);
                                for mx in 0..mx_end {
                                    // SAFETY: `mx < max_mx <= 16`, and all tile/linear offsets are in-bounds.
                                    unsafe {
                                        let t_off = macro_base + row_off + *col_offs.get_unchecked(mx);
                                        let l_off = lin_base + mx * micro_row_bytes;
                                        tile_micro_avx2_const::<$k>(
                                            src.as_ptr().add(l_off),
                                            dst.as_mut_ptr().add(t_off),
                                            row_pitch,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            };
        }

        match kernel_id {
            0 => dispatch_kernel!(0),
            1 => dispatch_kernel!(1),
            2 => dispatch_kernel!(2),
            3 => dispatch_kernel!(3),
            4 => dispatch_kernel!(4),
            5 => dispatch_kernel!(5),
            _ => dispatch_kernel!(6),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_thin_micro_band_scalar<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        base: usize,
        lin_z: usize,
        row_pitch: usize,
        full_w: u32,
        y_start: u32,
        y_end: u32,
        lin_y_origin: u32,
    ) {
        let bw = self.block[0];
        let bh = self.block[1];
        let bw_sh = self.block_shift[0];
        let bh_sh = self.block_shift[1];
        let align_sh = self.align_log2;
        let elem_sh = self.element_log2;
        let [micro_w, micro_h] = BLOCK_256_2D[elem_sh as usize];
        let micro_w_sh = micro_w.trailing_zeros();
        let micro_h_sh = micro_h.trailing_zeros();
        let micro_row_bytes = (micro_w as usize) << elem_sh;
        let pat_x = self.pattern[0].as_slice();
        let pat_y = self.pattern[1].as_slice();
        let kernel_id = thin_kernel_id(self.micro_kind, elem_sh);

        if let Some(tail) = m.tail {
            let tx = tail.x as usize;
            let ty = tail.y as usize;
            let mx_end = (full_w >> micro_w_sh) as usize;
            let my_start = (y_start >> micro_h_sh) as usize;
            let my_end = (y_end >> micro_h_sh) as usize;
            for my in my_start..my_end {
                let y = (my << micro_h_sh) as u32;
                let row_off = pat_y[ty + (my << micro_h_sh)] as usize;
                let lin_base = lin_z + (y - lin_y_origin) as usize * row_pitch;
                for mx in 0..mx_end {
                    let t_off = base + row_off + pat_x[tx + (mx << micro_w_sh)] as usize;
                    let l_off = lin_base + mx * micro_row_bytes;
                    // SAFETY: `walk` validated tiled and linear buffer lengths.
                    unsafe {
                        if DETILE {
                            detile_micro_scalar(
                                kernel_id,
                                src.as_ptr().add(t_off),
                                dst.as_mut_ptr().add(l_off),
                                row_pitch,
                            );
                        } else {
                            tile_micro_scalar(
                                kernel_id,
                                src.as_ptr().add(l_off),
                                dst.as_mut_ptr().add(t_off),
                                row_pitch,
                            );
                        }
                    }
                }
            }
            return;
        }

        let blocks_x = (m.pitch >> bw_sh) as usize;
        let by_start = y_start >> bh_sh;
        let by_end = (y_end + bh - 1) >> bh_sh;
        let bx_end = (full_w + bw - 1) >> bw_sh;

        for by in by_start..by_end {
            let y0 = by << bh_sh;
            let my_end = ((y_end - y0).min(bh) >> micro_h_sh) as usize;
            for bx in 0..bx_end {
                let x0 = bx << bw_sh;
                let mx_end = ((full_w - x0).min(bw) >> micro_w_sh) as usize;
                let macro_base = base + ((by as usize * blocks_x + bx as usize) << align_sh);
                for my in 0..my_end {
                    let y = y0 + ((my as u32) << micro_h_sh);
                    let row_off = pat_y[my << micro_h_sh] as usize;
                    let lin_base = lin_z
                        + (y - lin_y_origin) as usize * row_pitch
                        + ((x0 as usize) << elem_sh);
                    for mx in 0..mx_end {
                        let t_off = macro_base + row_off + pat_x[mx << micro_w_sh] as usize;
                        let l_off = lin_base + mx * micro_row_bytes;
                        // SAFETY: `walk` validated tiled and linear buffer lengths.
                        unsafe {
                            if DETILE {
                                detile_micro_scalar(
                                    kernel_id,
                                    src.as_ptr().add(t_off),
                                    dst.as_mut_ptr().add(l_off),
                                    row_pitch,
                                );
                            } else {
                                tile_micro_scalar(
                                    kernel_id,
                                    src.as_ptr().add(l_off),
                                    dst.as_mut_ptr().add(t_off),
                                    row_pitch,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Fast zero-TLS-borrow copy for tiny Thin mips fitting inside one 256B micro-tile
    /// (`m.width <= micro_w && m.height <= micro_h`, e.g. 1x1, 2x2, 4x2 mip-tail levels).
    #[allow(clippy::too_many_arguments)]
    fn walk_thin_tiny<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        first: u32,
        depth: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) {
        let n = self.desc.element_bytes as usize;
        let (tx, ty) = m.tail.map_or((0usize, 0usize), |t| (t.x as usize, t.y as usize));
        let pat_x = self.pattern[0].as_slice();
        let pat_y = self.pattern[1].as_slice();
        if m.width == 1 && m.height == 1 {
            let elem_off = (pat_y[ty] + pat_x[tx]) as usize;
            for z in 0..depth {
                let t_off = (u64::from(first + z) * self.slice_size + m.offset) as usize + elem_off;
                let l_off = z as usize * depth_pitch;
                // SAFETY: `walk` validated tiled and linear buffer lengths for this mip.
                unsafe {
                    if DETILE {
                        std::ptr::copy_nonoverlapping(src.as_ptr().add(t_off), dst.as_mut_ptr().add(l_off), n);
                    } else {
                        std::ptr::copy_nonoverlapping(src.as_ptr().add(l_off), dst.as_mut_ptr().add(t_off), n);
                    }
                }
            }
            return;
        }
        // Coalesce contiguous column runs on the stack (at most 16 elements in a micro-tile).
        let mut runs = [(0usize, 0usize, 0usize); 16];
        let mut count = 0usize;
        let mut first_lin = 0usize;
        let mut first_tiled = pat_x[tx] as usize;
        for x in 1..m.width as usize {
            let offset = pat_x[tx + x] as usize;
            let at = x * n;
            if offset != first_tiled + (at - first_lin) {
                runs[count] = (first_tiled, first_lin, at - first_lin);
                count += 1;
                first_tiled = offset;
                first_lin = at;
            }
        }
        runs[count] = (first_tiled, first_lin, m.width as usize * n - first_lin);
        count += 1;
        let active_runs = &runs[..count];
        for z in 0..depth {
            let base = (u64::from(first + z) * self.slice_size + m.offset) as usize;
            let lin_z = z as usize * depth_pitch;
            for y in 0..m.height as usize {
                let t_row = base + pat_y[ty + y] as usize;
                let l_row = lin_z + y * row_pitch;
                for &(tx_off, lx_off, len) in active_runs {
                    // SAFETY: `walk` validated tiled and linear buffer lengths for this mip.
                    unsafe {
                        if DETILE {
                            std::ptr::copy_nonoverlapping(
                                src.as_ptr().add(t_row + tx_off),
                                dst.as_mut_ptr().add(l_row + lx_off),
                                len,
                            );
                        } else {
                            std::ptr::copy_nonoverlapping(
                                src.as_ptr().add(l_row + lx_off),
                                dst.as_mut_ptr().add(t_row + tx_off),
                                len,
                            );
                        }
                    }
                }
            }
        }
    }

    /// Fast zero-TLS macro-block-repeated copy for 1D textures (`Tex1d`) and
    /// partial bottom strips (`y_range`, `m.tail.is_none()`, Thin S/D modes).
    /// Computes the intra-block x-run list once on the stack (<= 64 runs) instead
    /// of scanning all `m.width` elements into a thread-local `Vec`.
    #[allow(clippy::too_many_arguments)]
    fn walk_thin_strip<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        first: u32,
        z_range: std::ops::Range<u32>,
        row_pitch: usize,
        depth_pitch: usize,
        y_range: std::ops::Range<u32>,
    ) {
        let n = self.desc.element_bytes as usize;
        let bw = self.block[0];
        let bw_sh = self.block_shift[0];
        let bh_sh = self.block_shift[1];
        let bh_mask = self.block_mask[1];
        let align_sh = self.align_log2;
        let elem_sh = self.element_log2;
        let blocks_x = (m.pitch >> bw_sh) as usize;
        let pat_x = self.pattern[0].as_slice();
        let pat_y = self.pattern[1].as_slice();
        let full_bx = (m.width >> bw_sh) as usize;
        let rem_w = (m.width & self.block_mask[0]) as usize;

        // Helper building contiguous `(tiled_x_off, linear_x_off, len)` runs for `0..count`.
        let build_runs = |count: usize, out: &mut [(usize, usize, usize); 64]| -> usize {
            if count == 0 {
                return 0;
            }
            let mut n_runs = 0usize;
            let mut first_lin = 0usize;
            let mut first_tiled = pat_x[0] as usize;
            for (x, &px) in pat_x.iter().enumerate().take(count).skip(1) {
                let offset = px as usize;
                let at = x * n;
                if offset != first_tiled + (at - first_lin) {
                    out[n_runs] = (first_tiled, first_lin, at - first_lin);
                    n_runs += 1;
                    first_tiled = offset;
                    first_lin = at;
                }
            }
            out[n_runs] = (first_tiled, first_lin, count * n - first_lin);
            n_runs + 1
        };

        let mut full_runs_buf = [(0usize, 0usize, 0usize); 64];
        let full_count = if full_bx > 0 {
            build_runs(bw as usize, &mut full_runs_buf)
        } else {
            0
        };
        let full_runs = &full_runs_buf[..full_count];
        let uniform_len = full_runs
            .first()
            .map(|r| r.2)
            .filter(|&sz| full_runs.iter().all(|r| r.2 == sz));

        let mut tail_runs_buf = [(0usize, 0usize, 0usize); 64];
        let tail_count = build_runs(rem_w, &mut tail_runs_buf);
        let tail_runs = &tail_runs_buf[..tail_count];

        let block_lin_bytes = (bw as usize) << elem_sh;
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();

        for z in z_range {
            let base = (u64::from(first + z) * self.slice_size + m.offset) as usize;
            let lin_z = z as usize * depth_pitch;
            for y in y_range.clone() {
                let by = (y >> bh_sh) as usize;
                let row_macro_base = base + ((by * blocks_x) << align_sh) + pat_y[(y & bh_mask) as usize] as usize;
                let lin_row = lin_z + y as usize * row_pitch;
                if full_bx > 0 {
                    match uniform_len {
                        Some(8) => {
                            for bx in 0..full_bx {
                                let t_base = row_macro_base + (bx << align_sh);
                                let l_base = lin_row + bx * block_lin_bytes;
                                // SAFETY: `walk` validated tiled and linear bounds for every element.
                                unsafe { copy_runs_fixed_unchecked::<8, DETILE>(src_ptr, dst_ptr, full_runs, t_base, l_base) };
                            }
                        }
                        Some(16) => {
                            for bx in 0..full_bx {
                                let t_base = row_macro_base + (bx << align_sh);
                                let l_base = lin_row + bx * block_lin_bytes;
                                // SAFETY: `walk` validated tiled and linear bounds for every element.
                                unsafe { copy_runs_fixed_unchecked::<16, DETILE>(src_ptr, dst_ptr, full_runs, t_base, l_base) };
                            }
                        }
                        Some(32) => {
                            for bx in 0..full_bx {
                                let t_base = row_macro_base + (bx << align_sh);
                                let l_base = lin_row + bx * block_lin_bytes;
                                // SAFETY: `walk` validated tiled and linear bounds for every element.
                                unsafe { copy_runs_fixed_unchecked::<32, DETILE>(src_ptr, dst_ptr, full_runs, t_base, l_base) };
                            }
                        }
                        _ => {
                            for bx in 0..full_bx {
                                let t_base = row_macro_base + (bx << align_sh);
                                let l_base = lin_row + bx * block_lin_bytes;
                                // SAFETY: `walk` validated tiled and linear bounds for every element.
                                unsafe { copy_runs_var_unchecked::<DETILE>(src_ptr, dst_ptr, full_runs, t_base, l_base) };
                            }
                        }
                    }
                }
                if !tail_runs.is_empty() {
                    let t_base = row_macro_base + (full_bx << align_sh);
                    let l_base = lin_row + full_bx * block_lin_bytes;
                    // SAFETY: `walk` validated tiled and linear bounds for every element.
                    unsafe { copy_runs_var_unchecked::<DETILE>(src_ptr, dst_ptr, tail_runs, t_base, l_base) };
                }
            }
        }
    }

    /// Fast zero-TLS-borrow copy for tiny 3D Thick mips fitting inside one 256B micro-tile
    /// (`m.width <= micro_w && m.height <= micro_h && depth <= micro_d`, e.g. 1x1x1..4x4x4).
    #[allow(clippy::too_many_arguments)]
    fn walk_thick_tiny<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        first: u32,
        depth: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) {
        let n = self.desc.element_bytes as usize;
        let (tx, ty) = m.tail.map_or((0usize, 0usize), |t| (t.x as usize, t.y as usize));
        let pat_x = self.pattern[0].as_slice();
        let pat_y = self.pattern[1].as_slice();
        let pat_z = self.pattern[2].as_slice();
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        if m.width == 1 && m.height == 1 && depth == 1 {
            let (s, inner) = self.split(first);
            let t_off = (u64::from(s) * self.slice_size + m.offset) as usize
                + (pat_y[ty] | pat_z[inner as usize]) as usize
                + pat_x[tx] as usize;
            // SAFETY: `walk` validated tiled and linear buffer lengths for this mip.
            unsafe {
                if DETILE {
                    std::ptr::copy_nonoverlapping(src_ptr.add(t_off), dst_ptr, n);
                } else {
                    std::ptr::copy_nonoverlapping(src_ptr, dst_ptr.add(t_off), n);
                }
            }
            return;
        }
        // Thick micro-tile width is at most 8 elements, so at most 8 runs on the stack.
        let mut runs = [(0usize, 0usize, 0usize); 8];
        let mut count = 0usize;
        let mut first_lin = 0usize;
        let mut first_tiled = pat_x[tx] as usize;
        for x in 1..m.width as usize {
            let offset = pat_x[tx + x] as usize;
            let at = x * n;
            if offset != first_tiled + (at - first_lin) {
                runs[count] = (first_tiled, first_lin, at - first_lin);
                count += 1;
                first_tiled = offset;
                first_lin = at;
            }
        }
        runs[count] = (first_tiled, first_lin, m.width as usize * n - first_lin);
        count += 1;
        let active_runs = &runs[..count];
        for z in 0..depth {
            let (s, inner) = self.split(first + z);
            let base = (u64::from(s) * self.slice_size + m.offset) as usize;
            let z_bits = pat_z[inner as usize];
            let lin_z = z as usize * depth_pitch;
            for y in 0..m.height as usize {
                let t_row = base + (pat_y[ty + y] | z_bits) as usize;
                let l_row = lin_z + y * row_pitch;
                // SAFETY: `walk` validated tiled and linear buffer lengths for this mip.
                unsafe { copy_runs_var_unchecked::<DETILE>(src_ptr, dst_ptr, active_runs, t_row, l_row) };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn detile_thick_parallel(
        &self,
        tiled: &[u8],
        linear: &mut [u8],
        m: &Mip,
        row_pitch: usize,
        depth_pitch: usize,
        full_w: u32,
        full_h: u32,
        full_d: u32,
        slabs_per_worker: usize,
    ) {
        let bd = self.block[2];
        let band_slices = (slabs_per_worker as u32) * bd;
        let band_bytes = band_slices as usize * depth_pitch;
        std::thread::scope(|s| {
            let mut rest = linear;
            let mut z0 = 0u32;
            while z0 < full_d {
                let z1 = (z0 + band_slices).min(full_d);
                let take = if z1 < full_d {
                    band_bytes.min(rest.len())
                } else {
                    rest.len()
                };
                let (chunk, next) = rest.split_at_mut(take);
                rest = next;
                let z_start = z0;
                let z_end = z1;
                if z_end == full_d {
                    self.walk_thick_micro_band::<true>(
                        tiled, chunk, m, row_pitch, depth_pitch, full_w, full_h, z_start, z_end,
                        z_start, 0,
                    );
                } else {
                    s.spawn(move || {
                        self.walk_thick_micro_band::<true>(
                            tiled, chunk, m, row_pitch, depth_pitch, full_w, full_h, z_start,
                            z_end, z_start, 0,
                        );
                    });
                }
                z0 = z1;
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn tile_thick_parallel(
        &self,
        linear: &[u8],
        tiled: &mut [u8],
        m: &Mip,
        row_pitch: usize,
        depth_pitch: usize,
        full_w: u32,
        full_h: u32,
        full_d: u32,
        slabs_per_worker: usize,
    ) {
        let bd = self.block[2];
        let band_slices = (slabs_per_worker as u32) * bd;
        let band_slabs = slabs_per_worker;
        let slice_bytes = self.slice_size as usize;
        std::thread::scope(|s| {
            let mut rest = tiled;
            let mut z0 = 0u32;
            let mut bz0 = 0u32;
            while z0 < full_d {
                let z1 = (z0 + band_slices).min(full_d);
                let take = if z1 < full_d {
                    (band_slabs * slice_bytes).min(rest.len())
                } else {
                    rest.len()
                };
                let (chunk, next) = rest.split_at_mut(take);
                rest = next;
                let z_start = z0;
                let z_end = z1;
                let bz_origin = bz0;
                if z_end == full_d {
                    self.walk_thick_micro_band::<false>(
                        linear, chunk, m, row_pitch, depth_pitch, full_w, full_h, z_start, z_end,
                        0, bz_origin,
                    );
                } else {
                    s.spawn(move || {
                        self.walk_thick_micro_band::<false>(
                            linear, chunk, m, row_pitch, depth_pitch, full_w, full_h, z_start,
                            z_end, 0, bz_origin,
                        );
                    });
                }
                z0 = z1;
                bz0 += band_slabs as u32;
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_thick_micro_band<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        row_pitch: usize,
        depth_pitch: usize,
        full_w: u32,
        full_h: u32,
        z_start: u32,
        z_end: u32,
        lin_z_origin: u32,
        tiled_bz_origin: u32,
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx2")
            {
                // SAFETY: runtime check confirmed AVX-512F + AVX2 support.
                unsafe {
                    self.walk_thick_micro_band_avx512::<DETILE>(
                        src,
                        dst,
                        m,
                        row_pitch,
                        depth_pitch,
                        full_w,
                        full_h,
                        z_start,
                        z_end,
                        lin_z_origin,
                        tiled_bz_origin,
                    );
                }
                return;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime check confirmed AVX2 support.
                unsafe {
                    self.walk_thick_micro_band_avx2::<DETILE>(
                        src,
                        dst,
                        m,
                        row_pitch,
                        depth_pitch,
                        full_w,
                        full_h,
                        z_start,
                        z_end,
                        lin_z_origin,
                        tiled_bz_origin,
                    );
                }
                return;
            }
        }
        self.walk_thick_micro_band_scalar::<DETILE>(
            src,
            dst,
            m,
            row_pitch,
            depth_pitch,
            full_w,
            full_h,
            z_start,
            z_end,
            lin_z_origin,
            tiled_bz_origin,
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn walk_thick_micro_band_avx512<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        row_pitch: usize,
        depth_pitch: usize,
        full_w: u32,
        full_h: u32,
        z_start: u32,
        z_end: u32,
        lin_z_origin: u32,
        tiled_bz_origin: u32,
    ) {
        let bw = self.block[0];
        let bh = self.block[1];
        let bd = self.block[2];
        let bw_sh = self.block_shift[0];
        let bh_sh = self.block_shift[1];
        let bd_sh = self.block_shift[2];
        let align_sh = self.align_log2;
        let elem_sh = self.element_log2;
        let [micro_w, micro_h, micro_d] = BLOCK_256_3D[elem_sh as usize];
        let micro_w_sh = micro_w.trailing_zeros();
        let micro_h_sh = micro_h.trailing_zeros();
        let micro_d_sh = micro_d.trailing_zeros();
        let micro_row_bytes = (micro_w as usize) << elem_sh;
        let pat_x = self.pattern[0].as_slice();
        let pat_y = self.pattern[1].as_slice();
        let pat_z = self.pattern[2].as_slice();
        let kernel_id = thick_kernel_id(elem_sh);
        let slice_size = self.slice_size as usize;
        let mip_off = m.offset as usize;
        let bz_start = z_start >> bd_sh;
        let bz_end = (z_end + bd - 1) >> bd_sh;

        if let Some(tail) = m.tail {
            let tx = tail.x as usize;
            let ty = tail.y as usize;
            let mx_end = (full_w >> micro_w_sh) as usize;
            let my_end = (full_h >> micro_h_sh) as usize;
            let mut col_offs = [0usize; 16];
            debug_assert!(mx_end <= 16);
            for (mx, slot) in col_offs.iter_mut().enumerate().take(mx_end) {
                *slot = pat_x[tx + (mx << micro_w_sh)] as usize;
            }
            macro_rules! dispatch_thick_tail512 {
                ($k:expr) => {
                    for bz in bz_start..bz_end {
                        let z0 = bz << bd_sh;
                        let mz_end = ((z_end - z0).min(bd) >> micro_d_sh) as usize;
                        let slab_base = (bz - tiled_bz_origin) as usize * slice_size + mip_off;
                        for mz in 0..mz_end {
                            let z = z0 + ((mz as u32) << micro_d_sh);
                            // SAFETY: `(mz << micro_d_sh) < bd == pat_z.len()`.
                            let z_off = unsafe { *pat_z.get_unchecked(mz << micro_d_sh) } as usize;
                            let lin_z = (z - lin_z_origin) as usize * depth_pitch;
                            for my in 0..my_end {
                                let y = my << micro_h_sh;
                                let row_off = pat_y[ty + y] as usize;
                                let lin_base = lin_z + y * row_pitch;
                                for mx in 0..mx_end {
                                    // SAFETY: `walk` validated tiled and linear buffer bounds.
                                    unsafe {
                                        let t_off =
                                            slab_base + z_off + row_off + *col_offs.get_unchecked(mx);
                                        let l_off = lin_base + mx * micro_row_bytes;
                                        if DETILE {
                                            detile_thick_micro_avx512_const::<$k>(
                                                src.as_ptr().add(t_off),
                                                dst.as_mut_ptr().add(l_off),
                                                row_pitch,
                                                depth_pitch,
                                            );
                                        } else {
                                            tile_thick_micro_avx512_const::<$k>(
                                                src.as_ptr().add(l_off),
                                                dst.as_mut_ptr().add(t_off),
                                                row_pitch,
                                                depth_pitch,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                };
            }
            match kernel_id {
                0 => dispatch_thick_tail512!(0),
                1 => dispatch_thick_tail512!(1),
                _ => dispatch_thick_tail512!(2),
            }
            return;
        }

        let blocks_x = (m.pitch >> bw_sh) as usize;
        let by_end = (full_h + bh - 1) >> bh_sh;
        let bx_end = (full_w + bw - 1) >> bw_sh;
        let mut col_offs = [0usize; 16];
        let max_mx = (bw >> micro_w_sh) as usize;
        debug_assert!(max_mx <= 16);
        for (mx, slot) in col_offs.iter_mut().enumerate().take(max_mx) {
            *slot = pat_x[mx << micro_w_sh] as usize;
        }

        macro_rules! dispatch_thick512 {
            ($k:expr) => {
                if DETILE {
                    // For detile, sweep `mz`/`my` outside `bx` so linear output streams
                    // strictly sequentially along `x` across just `micro_d x micro_h` active
                    // rows instead of thrashing across `bd` depth slices per macro-tile.
                    for bz in bz_start..bz_end {
                        let z0 = bz << bd_sh;
                        let mz_end = ((z_end - z0).min(bd) >> micro_d_sh) as usize;
                        let slab_base = (bz - tiled_bz_origin) as usize * slice_size + mip_off;
                        for mz in 0..mz_end {
                            let z = z0 + ((mz as u32) << micro_d_sh);
                            // SAFETY: `(mz << micro_d_sh) < bd == pat_z.len()`.
                            let z_off = unsafe { *pat_z.get_unchecked(mz << micro_d_sh) } as usize;
                            let lin_z = (z - lin_z_origin) as usize * depth_pitch;
                            for by in 0..by_end {
                                let y0 = by << bh_sh;
                                let my_end = ((full_h - y0).min(bh) >> micro_h_sh) as usize;
                                let row_macro_base =
                                    slab_base + ((by as usize * blocks_x) << align_sh) + z_off;
                                for my in 0..my_end {
                                    let y = y0 + ((my as u32) << micro_h_sh);
                                    // SAFETY: `(my << micro_h_sh) < bh == pat_y.len()`.
                                    let row_off = unsafe { *pat_y.get_unchecked(my << micro_h_sh) } as usize;
                                    let lin_row_base = lin_z + y as usize * row_pitch;
                                    let macro_row_z = row_macro_base + row_off;
                                    for bx in 0..bx_end {
                                        let x0 = bx << bw_sh;
                                        let mx_end = ((full_w - x0).min(bw) >> micro_w_sh) as usize;
                                        let t_base = macro_row_z + ((bx as usize) << align_sh);
                                        let l_base = lin_row_base + ((x0 as usize) << elem_sh);
                                        // SAFETY: `mx_end <= max_mx <= 16` and caller validated all bounds.
                                        unsafe {
                                            detile_thick_micro_row_avx512_const::<$k>(
                                                src.as_ptr().add(t_base),
                                                &col_offs,
                                                dst.as_mut_ptr().add(l_base),
                                                row_pitch,
                                                depth_pitch,
                                                micro_row_bytes,
                                                mx_end,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for bz in bz_start..bz_end {
                        let z0 = bz << bd_sh;
                        let mz_end = ((z_end - z0).min(bd) >> micro_d_sh) as usize;
                        let slab_base = (bz - tiled_bz_origin) as usize * slice_size + mip_off;
                        for by in 0..by_end {
                            let y0 = by << bh_sh;
                            let my_end = ((full_h - y0).min(bh) >> micro_h_sh) as usize;
                            for bx in 0..bx_end {
                                let x0 = bx << bw_sh;
                                let mx_end = ((full_w - x0).min(bw) >> micro_w_sh) as usize;
                                let macro_base =
                                    slab_base + ((by as usize * blocks_x + bx as usize) << align_sh);
                                for mz in 0..mz_end {
                                    let z = z0 + ((mz as u32) << micro_d_sh);
                                    // SAFETY: `(mz << micro_d_sh) < bd == pat_z.len()`.
                                    let z_off = unsafe { *pat_z.get_unchecked(mz << micro_d_sh) } as usize;
                                    let lin_z = (z - lin_z_origin) as usize * depth_pitch
                                        + ((x0 as usize) << elem_sh);
                                    for my in 0..my_end {
                                        let y = y0 + ((my as u32) << micro_h_sh);
                                        // SAFETY: `(my << micro_h_sh) < bh == pat_y.len()`.
                                        let row_off = unsafe { *pat_y.get_unchecked(my << micro_h_sh) } as usize;
                                        let lin_base = lin_z + y as usize * row_pitch;
                                        // SAFETY: `mx_end <= max_mx <= 16` and caller validated all bounds.
                                        unsafe {
                                            tile_thick_micro_row_avx512_const::<$k>(
                                                src.as_ptr().add(lin_base),
                                                dst.as_mut_ptr().add(macro_base + z_off + row_off),
                                                &col_offs,
                                                row_pitch,
                                                depth_pitch,
                                                micro_row_bytes,
                                                mx_end,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            };
        }

        match kernel_id {
            0 => dispatch_thick512!(0),
            1 => dispatch_thick512!(1),
            _ => dispatch_thick512!(2),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn walk_thick_micro_band_avx2<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        row_pitch: usize,
        depth_pitch: usize,
        full_w: u32,
        full_h: u32,
        z_start: u32,
        z_end: u32,
        lin_z_origin: u32,
        tiled_bz_origin: u32,
    ) {
        let bw = self.block[0];
        let bh = self.block[1];
        let bd = self.block[2];
        let bw_sh = self.block_shift[0];
        let bh_sh = self.block_shift[1];
        let bd_sh = self.block_shift[2];
        let align_sh = self.align_log2;
        let elem_sh = self.element_log2;
        let [micro_w, micro_h, micro_d] = BLOCK_256_3D[elem_sh as usize];
        let micro_w_sh = micro_w.trailing_zeros();
        let micro_h_sh = micro_h.trailing_zeros();
        let micro_d_sh = micro_d.trailing_zeros();
        let micro_row_bytes = (micro_w as usize) << elem_sh;
        let pat_x = self.pattern[0].as_slice();
        let pat_y = self.pattern[1].as_slice();
        let pat_z = self.pattern[2].as_slice();
        let kernel_id = thick_kernel_id(elem_sh);
        let slice_size = self.slice_size as usize;
        let mip_off = m.offset as usize;
        let bz_start = z_start >> bd_sh;
        let bz_end = (z_end + bd - 1) >> bd_sh;

        if let Some(tail) = m.tail {
            let tx = tail.x as usize;
            let ty = tail.y as usize;
            let mx_end = (full_w >> micro_w_sh) as usize;
            let my_end = (full_h >> micro_h_sh) as usize;
            let mut col_offs = [0usize; 16];
            debug_assert!(mx_end <= 16);
            for (mx, slot) in col_offs.iter_mut().enumerate().take(mx_end) {
                *slot = pat_x[tx + (mx << micro_w_sh)] as usize;
            }
            macro_rules! dispatch_thick_tail {
                ($k:expr) => {
                    for bz in bz_start..bz_end {
                        let z0 = bz << bd_sh;
                        let mz_end = ((z_end - z0).min(bd) >> micro_d_sh) as usize;
                        let slab_base = (bz - tiled_bz_origin) as usize * slice_size + mip_off;
                        for mz in 0..mz_end {
                            let z = z0 + ((mz as u32) << micro_d_sh);
                            // SAFETY: `(mz << micro_d_sh) < bd == pat_z.len()`.
                            let z_off = unsafe { *pat_z.get_unchecked(mz << micro_d_sh) } as usize;
                            let lin_z = (z - lin_z_origin) as usize * depth_pitch;
                            for my in 0..my_end {
                                let y = my << micro_h_sh;
                                let row_off = pat_y[ty + y] as usize;
                                let lin_base = lin_z + y * row_pitch;
                                for mx in 0..mx_end {
                                    // SAFETY: `walk` validated tiled and linear buffer bounds.
                                    unsafe {
                                        let t_off =
                                            slab_base + z_off + row_off + *col_offs.get_unchecked(mx);
                                        let l_off = lin_base + mx * micro_row_bytes;
                                        if DETILE {
                                            detile_thick_micro_avx2_const::<$k>(
                                                src.as_ptr().add(t_off),
                                                dst.as_mut_ptr().add(l_off),
                                                row_pitch,
                                                depth_pitch,
                                            );
                                        } else {
                                            tile_thick_micro_avx2_const::<$k>(
                                                src.as_ptr().add(l_off),
                                                dst.as_mut_ptr().add(t_off),
                                                row_pitch,
                                                depth_pitch,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                };
            }
            match kernel_id {
                0 => dispatch_thick_tail!(0),
                1 => dispatch_thick_tail!(1),
                _ => dispatch_thick_tail!(2),
            }
            return;
        }

        let blocks_x = (m.pitch >> bw_sh) as usize;
        let by_end = (full_h + bh - 1) >> bh_sh;
        let bx_end = (full_w + bw - 1) >> bw_sh;
        let mut col_offs = [0usize; 16];
        let max_mx = (bw >> micro_w_sh) as usize;
        debug_assert!(max_mx <= 16);
        for (mx, slot) in col_offs.iter_mut().enumerate().take(max_mx) {
            *slot = pat_x[mx << micro_w_sh] as usize;
        }

        macro_rules! dispatch_thick {
            ($k:expr) => {
                if DETILE {
                    for bz in bz_start..bz_end {
                        let z0 = bz << bd_sh;
                        let mz_end = ((z_end - z0).min(bd) >> micro_d_sh) as usize;
                        let slab_base = (bz - tiled_bz_origin) as usize * slice_size + mip_off;
                        for mz in 0..mz_end {
                            let z = z0 + ((mz as u32) << micro_d_sh);
                            // SAFETY: `(mz << micro_d_sh) < bd == pat_z.len()`.
                            let z_off = unsafe { *pat_z.get_unchecked(mz << micro_d_sh) } as usize;
                            let lin_z = (z - lin_z_origin) as usize * depth_pitch;
                            for by in 0..by_end {
                                let y0 = by << bh_sh;
                                let my_end = ((full_h - y0).min(bh) >> micro_h_sh) as usize;
                                let row_macro_base =
                                    slab_base + ((by as usize * blocks_x) << align_sh) + z_off;
                                for my in 0..my_end {
                                    let y = y0 + ((my as u32) << micro_h_sh);
                                    // SAFETY: `(my << micro_h_sh) < bh == pat_y.len()`.
                                    let row_off = unsafe { *pat_y.get_unchecked(my << micro_h_sh) } as usize;
                                    let lin_row_base = lin_z + y as usize * row_pitch;
                                    let macro_row_z = row_macro_base + row_off;
                                    for bx in 0..bx_end {
                                        let x0 = bx << bw_sh;
                                        let mx_end = ((full_w - x0).min(bw) >> micro_w_sh) as usize;
                                        let t_base = macro_row_z + ((bx as usize) << align_sh);
                                        let l_base = lin_row_base + ((x0 as usize) << elem_sh);
                                        for mx in 0..mx_end {
                                            // SAFETY: `mx < max_mx <= 16` and caller validated all bounds.
                                            unsafe {
                                                let t_off = t_base + *col_offs.get_unchecked(mx);
                                                let l_off = l_base + mx * micro_row_bytes;
                                                detile_thick_micro_avx2_const::<$k>(
                                                    src.as_ptr().add(t_off),
                                                    dst.as_mut_ptr().add(l_off),
                                                    row_pitch,
                                                    depth_pitch,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for bz in bz_start..bz_end {
                        let z0 = bz << bd_sh;
                        let mz_end = ((z_end - z0).min(bd) >> micro_d_sh) as usize;
                        let slab_base = (bz - tiled_bz_origin) as usize * slice_size + mip_off;
                        for by in 0..by_end {
                            let y0 = by << bh_sh;
                            let my_end = ((full_h - y0).min(bh) >> micro_h_sh) as usize;
                            for bx in 0..bx_end {
                                let x0 = bx << bw_sh;
                                let mx_end = ((full_w - x0).min(bw) >> micro_w_sh) as usize;
                                let macro_base =
                                    slab_base + ((by as usize * blocks_x + bx as usize) << align_sh);
                                for mz in 0..mz_end {
                                    let z = z0 + ((mz as u32) << micro_d_sh);
                                    // SAFETY: `(mz << micro_d_sh) < bd == pat_z.len()`.
                                    let z_off = unsafe { *pat_z.get_unchecked(mz << micro_d_sh) } as usize;
                                    let lin_z = (z - lin_z_origin) as usize * depth_pitch
                                        + ((x0 as usize) << elem_sh);
                                    for my in 0..my_end {
                                        let y = y0 + ((my as u32) << micro_h_sh);
                                        // SAFETY: `(my << micro_h_sh) < bh == pat_y.len()`.
                                        let row_off = unsafe { *pat_y.get_unchecked(my << micro_h_sh) } as usize;
                                        let lin_base = lin_z + y as usize * row_pitch;
                                        for mx in 0..mx_end {
                                            // SAFETY: `mx < max_mx <= 16` and caller validated all bounds.
                                            unsafe {
                                                let t_off = macro_base
                                                    + z_off
                                                    + row_off
                                                    + *col_offs.get_unchecked(mx);
                                                let l_off = lin_base + mx * micro_row_bytes;
                                                tile_thick_micro_avx2_const::<$k>(
                                                    src.as_ptr().add(l_off),
                                                    dst.as_mut_ptr().add(t_off),
                                                    row_pitch,
                                                    depth_pitch,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            };
        }

        match kernel_id {
            0 => dispatch_thick!(0),
            1 => dispatch_thick!(1),
            _ => dispatch_thick!(2),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_thick_micro_band_scalar<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        row_pitch: usize,
        depth_pitch: usize,
        full_w: u32,
        full_h: u32,
        z_start: u32,
        z_end: u32,
        lin_z_origin: u32,
        tiled_bz_origin: u32,
    ) {
        let bw = self.block[0];
        let bh = self.block[1];
        let bd = self.block[2];
        let bw_sh = self.block_shift[0];
        let bh_sh = self.block_shift[1];
        let bd_sh = self.block_shift[2];
        let align_sh = self.align_log2;
        let elem_sh = self.element_log2;
        let [micro_w, micro_h, micro_d] = BLOCK_256_3D[elem_sh as usize];
        let micro_w_sh = micro_w.trailing_zeros();
        let micro_h_sh = micro_h.trailing_zeros();
        let micro_d_sh = micro_d.trailing_zeros();
        let micro_row_bytes = (micro_w as usize) << elem_sh;
        let pat_x = self.pattern[0].as_slice();
        let pat_y = self.pattern[1].as_slice();
        let pat_z = self.pattern[2].as_slice();
        let kernel_id = thick_kernel_id(elem_sh);
        let slice_size = self.slice_size as usize;
        let mip_off = m.offset as usize;
        let bz_start = z_start >> bd_sh;
        let bz_end = (z_end + bd - 1) >> bd_sh;

        if let Some(tail) = m.tail {
            let tx = tail.x as usize;
            let ty = tail.y as usize;
            let mx_end = (full_w >> micro_w_sh) as usize;
            let my_end = (full_h >> micro_h_sh) as usize;
            for bz in bz_start..bz_end {
                let z0 = bz << bd_sh;
                let mz_end = ((z_end - z0).min(bd) >> micro_d_sh) as usize;
                let slab_base = (bz - tiled_bz_origin) as usize * slice_size + mip_off;
                for mz in 0..mz_end {
                    let z = z0 + ((mz as u32) << micro_d_sh);
                    let z_off = pat_z[mz << micro_d_sh] as usize;
                    let lin_z = (z - lin_z_origin) as usize * depth_pitch;
                    for my in 0..my_end {
                        let y = my << micro_h_sh;
                        let row_off = pat_y[ty + y] as usize;
                        let lin_base = lin_z + y * row_pitch;
                        for mx in 0..mx_end {
                            let t_off =
                                slab_base + z_off + row_off + pat_x[tx + (mx << micro_w_sh)] as usize;
                            let l_off = lin_base + mx * micro_row_bytes;
                            // SAFETY: `walk` validated tiled and linear buffer lengths.
                            unsafe {
                                if DETILE {
                                    detile_thick_micro_scalar(
                                        kernel_id,
                                        src.as_ptr().add(t_off),
                                        dst.as_mut_ptr().add(l_off),
                                        row_pitch,
                                        depth_pitch,
                                    );
                                } else {
                                    tile_thick_micro_scalar(
                                        kernel_id,
                                        src.as_ptr().add(l_off),
                                        dst.as_mut_ptr().add(t_off),
                                        row_pitch,
                                        depth_pitch,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            return;
        }

        let blocks_x = (m.pitch >> bw_sh) as usize;
        let by_end = (full_h + bh - 1) >> bh_sh;
        let bx_end = (full_w + bw - 1) >> bw_sh;

        for bz in bz_start..bz_end {
            let z0 = bz << bd_sh;
            let mz_end = ((z_end - z0).min(bd) >> micro_d_sh) as usize;
            let slab_base = (bz - tiled_bz_origin) as usize * slice_size + mip_off;
            for by in 0..by_end {
                let y0 = by << bh_sh;
                let my_end = ((full_h - y0).min(bh) >> micro_h_sh) as usize;
                for bx in 0..bx_end {
                    let x0 = bx << bw_sh;
                    let mx_end = ((full_w - x0).min(bw) >> micro_w_sh) as usize;
                    let macro_base =
                        slab_base + ((by as usize * blocks_x + bx as usize) << align_sh);
                    for mz in 0..mz_end {
                        let z = z0 + ((mz as u32) << micro_d_sh);
                        let z_off = pat_z[mz << micro_d_sh] as usize;
                        let lin_z = (z - lin_z_origin) as usize * depth_pitch
                            + ((x0 as usize) << elem_sh);
                        for my in 0..my_end {
                            let y = y0 + ((my as u32) << micro_h_sh);
                            let row_off = pat_y[my << micro_h_sh] as usize;
                            let lin_base = lin_z + y as usize * row_pitch;
                            for mx in 0..mx_end {
                                let t_off = macro_base
                                    + z_off
                                    + row_off
                                    + pat_x[mx << micro_w_sh] as usize;
                                let l_off = lin_base + mx * micro_row_bytes;
                                // SAFETY: `walk` validated tiled and linear buffer lengths.
                                unsafe {
                                    if DETILE {
                                        detile_thick_micro_scalar(
                                            kernel_id,
                                            src.as_ptr().add(t_off),
                                            dst.as_mut_ptr().add(l_off),
                                            row_pitch,
                                            depth_pitch,
                                        );
                                    } else {
                                        tile_thick_micro_scalar(
                                            kernel_id,
                                            src.as_ptr().add(l_off),
                                            dst.as_mut_ptr().add(t_off),
                                            row_pitch,
                                            depth_pitch,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Copies partial right-edge columns `full_w..m.width` across rows `0..full_h`
    /// and slices `z_range` without allocating.
    #[allow(clippy::too_many_arguments)]
    fn walk_edge_cols<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        first: u32,
        z_range: std::ops::Range<u32>,
        row_pitch: usize,
        depth_pitch: usize,
        full_w: u32,
        full_h: u32,
    ) {
        let n = self.desc.element_bytes as usize;
        // At most `micro_w - 1 <= 15` elements per row, so <= 15 runs on the stack.
        let mut runs = [(0usize, 0usize, 0usize); 16];
        let mut count = 0usize;
        let mut first_linear = full_w as usize * n;
        let mut first_tiled = self.column(m, full_w) as usize;
        for x in (full_w + 1)..m.width {
            let offset = self.column(m, x) as usize;
            let at = x as usize * n;
            if offset != first_tiled + (at - first_linear) {
                runs[count] = (first_tiled, first_linear, at - first_linear);
                count += 1;
                first_tiled = offset;
                first_linear = at;
            }
        }
        runs[count] = (
            first_tiled,
            first_linear,
            m.width as usize * n - first_linear,
        );
        count += 1;
        let active_runs = &runs[..count];
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        for z in z_range {
            let (s, inner) = self.split(first + z);
            let base = u64::from(s) * self.slice_size + m.offset;
            for y in 0..full_h {
                let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                let tiled_row = (base + self.row(m, y, inner)) as usize;
                // SAFETY: `walk` validated tiled and linear buffer lengths for this mip.
                unsafe { copy_runs_var_unchecked::<DETILE>(src_ptr, dst_ptr, active_runs, tiled_row, linear_row) };
            }
        }
    }

    /// Zero-allocation general row-run copy for slices `z_range` and rows `y_range`
    /// (used for partial edge strips and tiny 3D thick volumes).
    #[allow(clippy::too_many_arguments)]
    fn walk_rows_range_z<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        first: u32,
        z_range: std::ops::Range<u32>,
        row_pitch: usize,
        depth_pitch: usize,
        y_range: std::ops::Range<u32>,
    ) {
        let n = self.desc.element_bytes as usize;
        let bytes = m.width as usize * n;
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        if m.width <= 16 {
            let mut runs = [(0usize, 0usize, 0usize); 16];
            let mut count = 0usize;
            let mut first_linear = 0;
            let mut first_tiled = self.column(m, 0) as usize;
            for x in 1..m.width {
                let offset = self.column(m, x) as usize;
                let at = x as usize * n;
                if offset != first_tiled + (at - first_linear) {
                    runs[count] = (first_tiled, first_linear, at - first_linear);
                    count += 1;
                    first_tiled = offset;
                    first_linear = at;
                }
            }
            runs[count] = (first_tiled, first_linear, bytes - first_linear);
            let active = &runs[..count + 1];
            for z in z_range {
                let (s, inner) = self.split(first + z);
                let base = u64::from(s) * self.slice_size + m.offset;
                for y in y_range.clone() {
                    let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                    let tiled_row = (base + self.row(m, y, inner)) as usize;
                    // SAFETY: `walk` validated tiled and linear buffer lengths for this mip.
                    unsafe { copy_runs_var_unchecked::<DETILE>(src_ptr, dst_ptr, active, tiled_row, linear_row) };
                }
            }
            return;
        }
        RUN_SCRATCH.with(|cell| {
            let mut runs = cell.borrow_mut();
            runs.clear();
            let mut first_linear = 0;
            let mut first_tiled = self.column(m, 0) as usize;
            for x in 1..m.width {
                let offset = self.column(m, x) as usize;
                let at = x as usize * n;
                if offset != first_tiled + (at - first_linear) {
                    runs.push((first_tiled, first_linear, at - first_linear));
                    first_tiled = offset;
                    first_linear = at;
                }
            }
            runs.push((first_tiled, first_linear, bytes - first_linear));

            let (body, last) = runs.split_at(runs.len().saturating_sub(1));
            let chunk_size = body
                .first()
                .map(|run| run.2)
                .filter(|&size| body.iter().all(|&(_, _, len)| len == size));
            for z in z_range {
                let (s, inner) = self.split(first + z);
                let base = u64::from(s) * self.slice_size + m.offset;
                for y in y_range.clone() {
                    let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                    let tiled_row = (base + self.row(m, y, inner)) as usize;
                    // SAFETY: `walk` validated tiled and linear buffer lengths for this mip.
                    unsafe {
                        match chunk_size {
                            Some(8) => copy_runs_fixed_unchecked::<8, DETILE>(
                                src_ptr, dst_ptr, body, tiled_row, linear_row,
                            ),
                            Some(16) => copy_runs_fixed_unchecked::<16, DETILE>(
                                src_ptr, dst_ptr, body, tiled_row, linear_row,
                            ),
                            Some(32) => copy_runs_fixed_unchecked::<32, DETILE>(
                                src_ptr, dst_ptr, body, tiled_row, linear_row,
                            ),
                            _ => copy_runs_var_unchecked::<DETILE>(
                                src_ptr, dst_ptr, body, tiled_row, linear_row,
                            ),
                        }
                        copy_runs_var_unchecked::<DETILE>(src_ptr, dst_ptr, last, tiled_row, linear_row);
                    }
                }
            }
        });
    }
}

thread_local! {
    static RUN_SCRATCH: RefCell<Vec<(usize, usize, usize)>> = const { RefCell::new(Vec::new()) };
}

/// Maps `(micro_kind: 0=S | 1=D, element_log2: 0..5)` to one of the 7 unique
/// 256-byte micro-tile kernels:
/// - `0`: D16 (4x64B, BC3/5/6/7 Display)
/// - `1`: S8_16 (4x64B, BC1/3/4/5/6/7 Standard)
/// - `2`: D8 (4x64B, BC1/4 Display)
/// - `3`: D4 (8x32B, RGBA8 Display)
/// - `4`: S4_SD2 (8x32B, RGBA8 Standard & R16/RG8 Standard/Display)
/// - `5`: S1 (16x16B, R8 Standard)
/// - `6`: D1 (16x16B, R8 Display)
#[inline(always)]
const fn thin_kernel_id(kind: u8, elem_log2: u8) -> u8 {
    match (kind, elem_log2) {
        (1, 4) => 0,
        (0, 3) | (0, 4) => 1,
        (1, 3) => 2,
        (1, 2) => 3,
        (0, 2) | (_, 1) => 4,
        (0, 0) => 5,
        _ => 6,
    }
}

/// Maps `element_log2: 0..5` for 3D Thick `S`/`D` layouts (`MICRO[2]`) to one
/// of 3 unique 256-byte micro-tile kernels:
/// - `0`: 8B & 16B elements (`4z x 2y x 32B` rows)
/// - `1`: 4B elements (`4z x 4y x 16B` rows)
/// - `2`: 1B & 2B elements (`8z x 4y x 8B` rows)
#[inline(always)]
const fn thick_kernel_id(elem_log2: u8) -> u8 {
    match elem_log2 {
        3 | 4 => 0,
        2 => 1,
        _ => 2,
    }
}

/// AVX-512F 256-byte micro-tile detilers covering all 7 Thin kernels (`K = 0..=6`):
/// full 64-byte ZMM loads across every micro-tile (and full 64B ZMM row stores for
/// 64B-wide BC1/BC3/BC4/BC5/BC6H/BC7 tiles `K = 0..=2`, 32B YMM stores for RGBA8/R16/RG8
/// `K = 3, 4`, and 16B XMM stores for R8 `K = 5, 6`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[allow(clippy::incompatible_msrv)] // AVX-512 intrinsics stabilized in 1.89; workspace toolchain is 1.98.1 with runtime CPUID dispatch.
#[inline]
unsafe fn detile_micro_avx512_const<const K: u8>(t: *const u8, l: *mut u8, pitch: usize) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `t` points to 256 readable bytes and `l` has
    // `micro_h` rows spaced by `pitch`, each with `micro_row_bytes` writable bytes.
    unsafe {
        match K {
            // D16: 4 rows x 64B (BC3/BC5/BC6H/BC7 Display).
            0 => {
                let v0 = _mm512_loadu_si512(t.cast());
                let v1 = _mm512_loadu_si512(t.add(64).cast());
                _mm512_storeu_si512(l.cast(), _mm512_shuffle_i64x2::<0x44>(v0, v1));
                _mm512_storeu_si512(l.add(pitch).cast(), _mm512_shuffle_i64x2::<0xEE>(v0, v1));

                let v2 = _mm512_loadu_si512(t.add(128).cast());
                let v3 = _mm512_loadu_si512(t.add(192).cast());
                _mm512_storeu_si512(l.add(2 * pitch).cast(), _mm512_shuffle_i64x2::<0x44>(v2, v3));
                _mm512_storeu_si512(l.add(3 * pitch).cast(), _mm512_shuffle_i64x2::<0xEE>(v2, v3));
            }
            // S8_16: 4 rows x 64B (4x4 transpose of 128-bit lanes).
            1 => {
                let v0 = _mm512_loadu_si512(t.cast());
                let v1 = _mm512_loadu_si512(t.add(64).cast());
                let v2 = _mm512_loadu_si512(t.add(128).cast());
                let v3 = _mm512_loadu_si512(t.add(192).cast());
                let t0 = _mm512_shuffle_i64x2::<0x44>(v0, v1);
                let t1 = _mm512_shuffle_i64x2::<0xEE>(v0, v1);
                let t2 = _mm512_shuffle_i64x2::<0x44>(v2, v3);
                let t3 = _mm512_shuffle_i64x2::<0xEE>(v2, v3);
                _mm512_storeu_si512(l.cast(), _mm512_shuffle_i64x2::<0x88>(t0, t2));
                _mm512_storeu_si512(l.add(pitch).cast(), _mm512_shuffle_i64x2::<0xDD>(t0, t2));
                _mm512_storeu_si512(l.add(2 * pitch).cast(), _mm512_shuffle_i64x2::<0x88>(t1, t3));
                _mm512_storeu_si512(l.add(3 * pitch).cast(), _mm512_shuffle_i64x2::<0xDD>(t1, t3));
            }
            // D8: 4 rows x 64B (BC1/BC4 Display).
            2 => {
                let v0 = _mm512_loadu_si512(t.cast());
                let v1 = _mm512_loadu_si512(t.add(64).cast());
                _mm512_storeu_si512(l.cast(), _mm512_shuffle_i64x2::<0x88>(v0, v1));
                _mm512_storeu_si512(l.add(pitch).cast(), _mm512_shuffle_i64x2::<0xDD>(v0, v1));

                let v2 = _mm512_loadu_si512(t.add(128).cast());
                let v3 = _mm512_loadu_si512(t.add(192).cast());
                _mm512_storeu_si512(l.add(2 * pitch).cast(), _mm512_shuffle_i64x2::<0x88>(v2, v3));
                _mm512_storeu_si512(l.add(3 * pitch).cast(), _mm512_shuffle_i64x2::<0xDD>(v2, v3));
            }
            // D4: 8 rows x 32B (RGBA8 Display) — 4 ZMM loads per 256B micro-tile.
            3 => {
                for &(t_base, row) in &[(0usize, 0usize), (128, 4)] {
                    let v0 = _mm512_loadu_si512(t.add(t_base).cast());
                    let v1 = _mm512_loadu_si512(t.add(t_base + 64).cast());
                    let a = _mm512_shuffle_i64x2::<0x88>(v0, v1);
                    let b = _mm512_shuffle_i64x2::<0xDD>(v0, v1);
                    let p0 = _mm512_shuffle_i64x2::<0xD8>(a, a);
                    let p1 = _mm512_shuffle_i64x2::<0xD8>(b, b);
                    _mm256_storeu_si256(l.add(row * pitch).cast(), _mm512_castsi512_si256(p0));
                    _mm256_storeu_si256(l.add((row + 1) * pitch).cast(), _mm512_castsi512_si256(p1));
                    _mm256_storeu_si256(
                        l.add((row + 2) * pitch).cast(),
                        _mm512_extracti64x4_epi64::<1>(p0),
                    );
                    _mm256_storeu_si256(
                        l.add((row + 3) * pitch).cast(),
                        _mm512_extracti64x4_epi64::<1>(p1),
                    );
                }
            }
            // S4_SD2: 8 rows x 32B (RGBA8 Standard, R16/RG8 Standard & Display).
            4 => {
                for &(t_base, row) in &[(0usize, 0usize), (64, 4)] {
                    let v0 = _mm512_loadu_si512(t.add(t_base).cast());
                    let v1 = _mm512_loadu_si512(t.add(t_base + 128).cast());
                    let a = _mm512_shuffle_i64x2::<0x88>(v0, v1);
                    let b = _mm512_shuffle_i64x2::<0xDD>(v0, v1);
                    let p0 = _mm512_shuffle_i64x2::<0xD8>(a, a);
                    let p1 = _mm512_shuffle_i64x2::<0xD8>(b, b);
                    _mm256_storeu_si256(l.add(row * pitch).cast(), _mm512_castsi512_si256(p0));
                    _mm256_storeu_si256(l.add((row + 1) * pitch).cast(), _mm512_castsi512_si256(p1));
                    _mm256_storeu_si256(
                        l.add((row + 2) * pitch).cast(),
                        _mm512_extracti64x4_epi64::<1>(p0),
                    );
                    _mm256_storeu_si256(
                        l.add((row + 3) * pitch).cast(),
                        _mm512_extracti64x4_epi64::<1>(p1),
                    );
                }
            }
            // S1 & D1 single-tile tail: delegate to AVX2 to avoid `vextracti32x4` shuffle overhead
            // (full 4-wide ZMM batches are handled in `detile_micro_row_avx512_const`).
            _ => detile_micro_avx2_const::<K>(t, l, pitch),
        }
    }
}

/// Multi-micro-tile AVX-512F horizontal row detiler: batches 2 adjacent 32B tiles
/// (`K = 3, 4`: RGBA8/R16/RG8) and 4 adjacent 16B tiles (`K = 5, 6`: R8) into full
/// 64-byte ZMM cache-line row stores, eliminating 2x–4x linear store uops.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[allow(clippy::incompatible_msrv)] // AVX-512 intrinsics stabilized in 1.89; workspace toolchain is 1.98.1 with runtime CPUID dispatch.
#[inline]
unsafe fn detile_micro_row_avx512_const<const K: u8>(
    t_row: *const u8,
    col_offs: &[usize; 16],
    l_row: *mut u8,
    pitch: usize,
    micro_row_bytes: usize,
    mx_end: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `mx_end <= 16` and all tiled/linear offsets are in-bounds.
    unsafe {
        let mut mx = 0usize;
        if K == 3 || K == 4 {
            let pairs: &[(usize, usize)] = if K == 3 {
                &[(0usize, 0usize), (128, 4)]
            } else {
                &[(0usize, 0usize), (64, 4)]
            };
            let stride = if K == 3 { 64usize } else { 128usize };
            while mx + 2 <= mx_end {
                let t0 = t_row.add(*col_offs.get_unchecked(mx));
                let t1 = t_row.add(*col_offs.get_unchecked(mx + 1));
                let l = l_row.add(mx * micro_row_bytes);
                for &(t_base, row) in pairs {
                    let a0 = _mm512_loadu_si512(t0.add(t_base).cast());
                    let a1 = _mm512_loadu_si512(t0.add(t_base + stride).cast());
                    let a_lo = _mm512_shuffle_i64x2::<0x88>(a0, a1);
                    let a_hi = _mm512_shuffle_i64x2::<0xDD>(a0, a1);
                    let p0_0 = _mm512_shuffle_i64x2::<0xD8>(a_lo, a_lo);
                    let p1_0 = _mm512_shuffle_i64x2::<0xD8>(a_hi, a_hi);
                    let b0 = _mm512_loadu_si512(t1.add(t_base).cast());
                    let b1 = _mm512_loadu_si512(t1.add(t_base + stride).cast());
                    let b_lo = _mm512_shuffle_i64x2::<0x88>(b0, b1);
                    let b_hi = _mm512_shuffle_i64x2::<0xDD>(b0, b1);
                    let p0_1 = _mm512_shuffle_i64x2::<0xD8>(b_lo, b_lo);
                    let p1_1 = _mm512_shuffle_i64x2::<0xD8>(b_hi, b_hi);
                    _mm512_storeu_si512(
                        l.add(row * pitch).cast(),
                        _mm512_shuffle_i64x2::<0x44>(p0_0, p0_1),
                    );
                    _mm512_storeu_si512(
                        l.add((row + 1) * pitch).cast(),
                        _mm512_shuffle_i64x2::<0x44>(p1_0, p1_1),
                    );
                    _mm512_storeu_si512(
                        l.add((row + 2) * pitch).cast(),
                        _mm512_shuffle_i64x2::<0xEE>(p0_0, p0_1),
                    );
                    _mm512_storeu_si512(
                        l.add((row + 3) * pitch).cast(),
                        _mm512_shuffle_i64x2::<0xEE>(p1_0, p1_1),
                    );
                }
                mx += 2;
            }
        } else if K == 5 {
            while mx + 4 <= mx_end {
                let t0 = t_row.add(*col_offs.get_unchecked(mx));
                let t1 = t_row.add(*col_offs.get_unchecked(mx + 1));
                let t2 = t_row.add(*col_offs.get_unchecked(mx + 2));
                let t3 = t_row.add(*col_offs.get_unchecked(mx + 3));
                let l = l_row.add(mx * micro_row_bytes);
                for g in 0..4usize {
                    let off = g * 64;
                    let v0 = _mm512_loadu_si512(t0.add(off).cast());
                    let v1 = _mm512_loadu_si512(t1.add(off).cast());
                    let v2 = _mm512_loadu_si512(t2.add(off).cast());
                    let v3 = _mm512_loadu_si512(t3.add(off).cast());
                    let a0 = _mm512_shuffle_i64x2::<0x44>(v0, v1);
                    let a1 = _mm512_shuffle_i64x2::<0xEE>(v0, v1);
                    let a2 = _mm512_shuffle_i64x2::<0x44>(v2, v3);
                    let a3 = _mm512_shuffle_i64x2::<0xEE>(v2, v3);
                    let base = l.add(g * 4 * pitch);
                    _mm512_storeu_si512(base.cast(), _mm512_shuffle_i64x2::<0x88>(a0, a2));
                    _mm512_storeu_si512(
                        base.add(pitch).cast(),
                        _mm512_shuffle_i64x2::<0xDD>(a0, a2),
                    );
                    _mm512_storeu_si512(
                        base.add(2 * pitch).cast(),
                        _mm512_shuffle_i64x2::<0x88>(a1, a3),
                    );
                    _mm512_storeu_si512(
                        base.add(3 * pitch).cast(),
                        _mm512_shuffle_i64x2::<0xDD>(a1, a3),
                    );
                }
                mx += 4;
            }
        } else if K == 6 {
            while mx + 4 <= mx_end {
                let t0 = t_row.add(*col_offs.get_unchecked(mx));
                let t1 = t_row.add(*col_offs.get_unchecked(mx + 1));
                let t2 = t_row.add(*col_offs.get_unchecked(mx + 2));
                let t3 = t_row.add(*col_offs.get_unchecked(mx + 3));
                let l = l_row.add(mx * micro_row_bytes);
                for &(t_base, row) in &[(0usize, 0usize), (128, 8)] {
                    let a0 = _mm512_loadu_si512(t0.add(t_base).cast());
                    let b0 = _mm512_loadu_si512(t0.add(t_base + 64).cast());
                    let a1 = _mm512_loadu_si512(t1.add(t_base).cast());
                    let b1 = _mm512_loadu_si512(t1.add(t_base + 64).cast());
                    let a2 = _mm512_loadu_si512(t2.add(t_base).cast());
                    let b2 = _mm512_loadu_si512(t2.add(t_base + 64).cast());
                    let a3 = _mm512_loadu_si512(t3.add(t_base).cast());
                    let b3 = _mm512_loadu_si512(t3.add(t_base + 64).cast());

                    let l0 = _mm512_unpacklo_epi64(a0, b0);
                    let l1 = _mm512_unpacklo_epi64(a1, b1);
                    let l2 = _mm512_unpacklo_epi64(a2, b2);
                    let l3 = _mm512_unpacklo_epi64(a3, b3);
                    let q0 = _mm512_shuffle_i64x2::<0x44>(l0, l1);
                    let q1 = _mm512_shuffle_i64x2::<0xEE>(l0, l1);
                    let q2 = _mm512_shuffle_i64x2::<0x44>(l2, l3);
                    let q3 = _mm512_shuffle_i64x2::<0xEE>(l2, l3);
                    let base = l.add(row * pitch);
                    _mm512_storeu_si512(base.cast(), _mm512_shuffle_i64x2::<0x88>(q0, q2));
                    _mm512_storeu_si512(
                        base.add(pitch).cast(),
                        _mm512_shuffle_i64x2::<0xDD>(q0, q2),
                    );
                    _mm512_storeu_si512(
                        base.add(4 * pitch).cast(),
                        _mm512_shuffle_i64x2::<0x88>(q1, q3),
                    );
                    _mm512_storeu_si512(
                        base.add(5 * pitch).cast(),
                        _mm512_shuffle_i64x2::<0xDD>(q1, q3),
                    );

                    let h0 = _mm512_unpackhi_epi64(a0, b0);
                    let h1 = _mm512_unpackhi_epi64(a1, b1);
                    let h2 = _mm512_unpackhi_epi64(a2, b2);
                    let h3 = _mm512_unpackhi_epi64(a3, b3);
                    let p0 = _mm512_shuffle_i64x2::<0x44>(h0, h1);
                    let p1 = _mm512_shuffle_i64x2::<0xEE>(h0, h1);
                    let p2 = _mm512_shuffle_i64x2::<0x44>(h2, h3);
                    let p3 = _mm512_shuffle_i64x2::<0xEE>(h2, h3);
                    _mm512_storeu_si512(
                        base.add(2 * pitch).cast(),
                        _mm512_shuffle_i64x2::<0x88>(p0, p2),
                    );
                    _mm512_storeu_si512(
                        base.add(3 * pitch).cast(),
                        _mm512_shuffle_i64x2::<0xDD>(p0, p2),
                    );
                    _mm512_storeu_si512(
                        base.add(6 * pitch).cast(),
                        _mm512_shuffle_i64x2::<0x88>(p1, p3),
                    );
                    _mm512_storeu_si512(
                        base.add(7 * pitch).cast(),
                        _mm512_shuffle_i64x2::<0xDD>(p1, p3),
                    );
                }
                mx += 4;
            }
        }
        while mx < mx_end {
            detile_micro_avx512_const::<K>(
                t_row.add(*col_offs.get_unchecked(mx)),
                l_row.add(mx * micro_row_bytes),
                pitch,
            );
            mx += 1;
        }
    }
}

/// AVX-512F 256-byte micro-tile tilers (exact inverses of `detile_micro_avx512_const`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[allow(clippy::incompatible_msrv)] // AVX-512 intrinsics stabilized in 1.89; workspace toolchain is 1.98.1 with runtime CPUID dispatch.
#[inline]
unsafe fn tile_micro_avx512_const<const K: u8>(l: *const u8, t: *mut u8, pitch: usize) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `l` has `micro_h` readable rows spaced by `pitch`
    // and `t` points to 256 writable bytes.
    unsafe {
        match K {
            0 => {
                let r0 = _mm512_loadu_si512(l.cast());
                let r1 = _mm512_loadu_si512(l.add(pitch).cast());
                _mm512_storeu_si512(t.cast(), _mm512_shuffle_i64x2::<0x44>(r0, r1));
                _mm512_storeu_si512(t.add(64).cast(), _mm512_shuffle_i64x2::<0xEE>(r0, r1));

                let r2 = _mm512_loadu_si512(l.add(2 * pitch).cast());
                let r3 = _mm512_loadu_si512(l.add(3 * pitch).cast());
                _mm512_storeu_si512(t.add(128).cast(), _mm512_shuffle_i64x2::<0x44>(r2, r3));
                _mm512_storeu_si512(t.add(192).cast(), _mm512_shuffle_i64x2::<0xEE>(r2, r3));
            }
            1 => {
                let r0 = _mm512_loadu_si512(l.cast());
                let r1 = _mm512_loadu_si512(l.add(pitch).cast());
                let r2 = _mm512_loadu_si512(l.add(2 * pitch).cast());
                let r3 = _mm512_loadu_si512(l.add(3 * pitch).cast());
                let t0 = _mm512_shuffle_i64x2::<0x44>(r0, r1);
                let t1 = _mm512_shuffle_i64x2::<0xEE>(r0, r1);
                let t2 = _mm512_shuffle_i64x2::<0x44>(r2, r3);
                let t3 = _mm512_shuffle_i64x2::<0xEE>(r2, r3);
                _mm512_storeu_si512(t.cast(), _mm512_shuffle_i64x2::<0x88>(t0, t2));
                _mm512_storeu_si512(t.add(64).cast(), _mm512_shuffle_i64x2::<0xDD>(t0, t2));
                _mm512_storeu_si512(t.add(128).cast(), _mm512_shuffle_i64x2::<0x88>(t1, t3));
                _mm512_storeu_si512(t.add(192).cast(), _mm512_shuffle_i64x2::<0xDD>(t1, t3));
            }
            2 => {
                let r0 = _mm512_loadu_si512(l.cast());
                let r1 = _mm512_loadu_si512(l.add(pitch).cast());
                let t0 = _mm512_shuffle_i64x2::<0x44>(r0, r1);
                let t1 = _mm512_shuffle_i64x2::<0xEE>(r0, r1);
                _mm512_storeu_si512(t.cast(), _mm512_shuffle_i64x2::<0xD8>(t0, t0));
                _mm512_storeu_si512(t.add(64).cast(), _mm512_shuffle_i64x2::<0xD8>(t1, t1));

                let r2 = _mm512_loadu_si512(l.add(2 * pitch).cast());
                let r3 = _mm512_loadu_si512(l.add(3 * pitch).cast());
                let t2 = _mm512_shuffle_i64x2::<0x44>(r2, r3);
                let t3 = _mm512_shuffle_i64x2::<0xEE>(r2, r3);
                _mm512_storeu_si512(t.add(128).cast(), _mm512_shuffle_i64x2::<0xD8>(t2, t2));
                _mm512_storeu_si512(t.add(192).cast(), _mm512_shuffle_i64x2::<0xD8>(t3, t3));
            }
            3 => {
                for &(t_base, row) in &[(0usize, 0usize), (128, 4)] {
                    let p0 = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_loadu_si256(l.add(row * pitch).cast())),
                        _mm256_loadu_si256(l.add((row + 2) * pitch).cast()),
                    );
                    let p1 = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_loadu_si256(l.add((row + 1) * pitch).cast())),
                        _mm256_loadu_si256(l.add((row + 3) * pitch).cast()),
                    );
                    let t0 = _mm512_shuffle_i64x2::<0x88>(p0, p1);
                    let t1 = _mm512_shuffle_i64x2::<0xDD>(p0, p1);
                    _mm512_storeu_si512(t.add(t_base).cast(), _mm512_shuffle_i64x2::<0xD8>(t0, t0));
                    _mm512_storeu_si512(
                        t.add(t_base + 64).cast(),
                        _mm512_shuffle_i64x2::<0xD8>(t1, t1),
                    );
                }
            }
            4 => {
                for &(t_base, row) in &[(0usize, 0usize), (64, 4)] {
                    let p0 = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_loadu_si256(l.add(row * pitch).cast())),
                        _mm256_loadu_si256(l.add((row + 2) * pitch).cast()),
                    );
                    let p1 = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_loadu_si256(l.add((row + 1) * pitch).cast())),
                        _mm256_loadu_si256(l.add((row + 3) * pitch).cast()),
                    );
                    let t0 = _mm512_shuffle_i64x2::<0x88>(p0, p1);
                    let t1 = _mm512_shuffle_i64x2::<0xDD>(p0, p1);
                    _mm512_storeu_si512(t.add(t_base).cast(), _mm512_shuffle_i64x2::<0xD8>(t0, t0));
                    _mm512_storeu_si512(
                        t.add(t_base + 128).cast(),
                        _mm512_shuffle_i64x2::<0xD8>(t1, t1),
                    );
                }
            }
            _ => tile_micro_avx2_const::<K>(l, t, pitch),
        }
    }
}

/// Multi-micro-tile AVX-512F horizontal row tiler (exact inverse of `detile_micro_row_avx512_const`):
/// loads full 64-byte ZMM rows across 2 adjacent 32B tiles (`K = 3, 4`) or 4 adjacent 16B tiles
/// (`K = 5, 6`) and emits full 64-byte ZMM tiled stores.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[allow(clippy::incompatible_msrv)] // AVX-512 intrinsics stabilized in 1.89; workspace toolchain is 1.98.1 with runtime CPUID dispatch.
#[inline]
unsafe fn tile_micro_row_avx512_const<const K: u8>(
    l_row: *const u8,
    t_row: *mut u8,
    col_offs: &[usize; 16],
    pitch: usize,
    micro_row_bytes: usize,
    mx_end: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `mx_end <= 16` and all linear/tiled offsets are in-bounds.
    unsafe {
        let mut mx = 0usize;
        if K == 3 || K == 4 {
            let pairs: &[(usize, usize)] = if K == 3 {
                &[(0usize, 0usize), (128, 4)]
            } else {
                &[(0usize, 0usize), (64, 4)]
            };
            let stride = if K == 3 { 64usize } else { 128usize };
            while mx + 2 <= mx_end {
                let l = l_row.add(mx * micro_row_bytes);
                let t0 = t_row.add(*col_offs.get_unchecked(mx));
                let t1 = t_row.add(*col_offs.get_unchecked(mx + 1));
                for &(t_base, row) in pairs {
                    let r0 = _mm512_loadu_si512(l.add(row * pitch).cast());
                    let r1 = _mm512_loadu_si512(l.add((row + 1) * pitch).cast());
                    let r2 = _mm512_loadu_si512(l.add((row + 2) * pitch).cast());
                    let r3 = _mm512_loadu_si512(l.add((row + 3) * pitch).cast());
                    let p0_0 = _mm512_shuffle_i64x2::<0x44>(r0, r2);
                    let p1_0 = _mm512_shuffle_i64x2::<0x44>(r1, r3);
                    let q0_0 = _mm512_shuffle_i64x2::<0x88>(p0_0, p1_0);
                    let q1_0 = _mm512_shuffle_i64x2::<0xDD>(p0_0, p1_0);
                    _mm512_storeu_si512(
                        t0.add(t_base).cast(),
                        _mm512_shuffle_i64x2::<0xD8>(q0_0, q0_0),
                    );
                    _mm512_storeu_si512(
                        t0.add(t_base + stride).cast(),
                        _mm512_shuffle_i64x2::<0xD8>(q1_0, q1_0),
                    );

                    let p0_1 = _mm512_shuffle_i64x2::<0xEE>(r0, r2);
                    let p1_1 = _mm512_shuffle_i64x2::<0xEE>(r1, r3);
                    let q0_1 = _mm512_shuffle_i64x2::<0x88>(p0_1, p1_1);
                    let q1_1 = _mm512_shuffle_i64x2::<0xDD>(p0_1, p1_1);
                    _mm512_storeu_si512(
                        t1.add(t_base).cast(),
                        _mm512_shuffle_i64x2::<0xD8>(q0_1, q0_1),
                    );
                    _mm512_storeu_si512(
                        t1.add(t_base + stride).cast(),
                        _mm512_shuffle_i64x2::<0xD8>(q1_1, q1_1),
                    );
                }
                mx += 2;
            }
        } else if K == 5 {
            while mx + 4 <= mx_end {
                let l = l_row.add(mx * micro_row_bytes);
                let t0 = t_row.add(*col_offs.get_unchecked(mx));
                let t1 = t_row.add(*col_offs.get_unchecked(mx + 1));
                let t2 = t_row.add(*col_offs.get_unchecked(mx + 2));
                let t3 = t_row.add(*col_offs.get_unchecked(mx + 3));
                for g in 0..4usize {
                    let base = l.add(g * 4 * pitch);
                    let r0 = _mm512_loadu_si512(base.cast());
                    let r1 = _mm512_loadu_si512(base.add(pitch).cast());
                    let r2 = _mm512_loadu_si512(base.add(2 * pitch).cast());
                    let r3 = _mm512_loadu_si512(base.add(3 * pitch).cast());
                    let a0 = _mm512_shuffle_i64x2::<0x44>(r0, r1);
                    let a1 = _mm512_shuffle_i64x2::<0xEE>(r0, r1);
                    let a2 = _mm512_shuffle_i64x2::<0x44>(r2, r3);
                    let a3 = _mm512_shuffle_i64x2::<0xEE>(r2, r3);
                    let off = g * 64;
                    _mm512_storeu_si512(t0.add(off).cast(), _mm512_shuffle_i64x2::<0x88>(a0, a2));
                    _mm512_storeu_si512(t1.add(off).cast(), _mm512_shuffle_i64x2::<0xDD>(a0, a2));
                    _mm512_storeu_si512(t2.add(off).cast(), _mm512_shuffle_i64x2::<0x88>(a1, a3));
                    _mm512_storeu_si512(t3.add(off).cast(), _mm512_shuffle_i64x2::<0xDD>(a1, a3));
                }
                mx += 4;
            }
        } else if K == 6 {
            while mx + 4 <= mx_end {
                let l = l_row.add(mx * micro_row_bytes);
                let t0 = t_row.add(*col_offs.get_unchecked(mx));
                let t1 = t_row.add(*col_offs.get_unchecked(mx + 1));
                let t2 = t_row.add(*col_offs.get_unchecked(mx + 2));
                let t3 = t_row.add(*col_offs.get_unchecked(mx + 3));
                for &(t_base, row) in &[(0usize, 0usize), (128, 8)] {
                    let base = l.add(row * pitch);
                    let r0 = _mm512_loadu_si512(base.cast());
                    let r1 = _mm512_loadu_si512(base.add(pitch).cast());
                    let r4 = _mm512_loadu_si512(base.add(4 * pitch).cast());
                    let r5 = _mm512_loadu_si512(base.add(5 * pitch).cast());
                    let q0 = _mm512_shuffle_i64x2::<0x44>(r0, r1);
                    let q1 = _mm512_shuffle_i64x2::<0xEE>(r0, r1);
                    let q2 = _mm512_shuffle_i64x2::<0x44>(r4, r5);
                    let q3 = _mm512_shuffle_i64x2::<0xEE>(r4, r5);
                    let p0_0 = _mm512_shuffle_i64x2::<0x88>(q0, q2);
                    let p0_1 = _mm512_shuffle_i64x2::<0xDD>(q0, q2);
                    let p0_2 = _mm512_shuffle_i64x2::<0x88>(q1, q3);
                    let p0_3 = _mm512_shuffle_i64x2::<0xDD>(q1, q3);

                    let r2 = _mm512_loadu_si512(base.add(2 * pitch).cast());
                    let r3 = _mm512_loadu_si512(base.add(3 * pitch).cast());
                    let r6 = _mm512_loadu_si512(base.add(6 * pitch).cast());
                    let r7 = _mm512_loadu_si512(base.add(7 * pitch).cast());
                    let s0 = _mm512_shuffle_i64x2::<0x44>(r2, r3);
                    let s1 = _mm512_shuffle_i64x2::<0xEE>(r2, r3);
                    let s2 = _mm512_shuffle_i64x2::<0x44>(r6, r7);
                    let s3 = _mm512_shuffle_i64x2::<0xEE>(r6, r7);
                    let p1_0 = _mm512_shuffle_i64x2::<0x88>(s0, s2);
                    let p1_1 = _mm512_shuffle_i64x2::<0xDD>(s0, s2);
                    let p1_2 = _mm512_shuffle_i64x2::<0x88>(s1, s3);
                    let p1_3 = _mm512_shuffle_i64x2::<0xDD>(s1, s3);

                    _mm512_storeu_si512(t0.add(t_base).cast(), _mm512_unpacklo_epi64(p0_0, p1_0));
                    _mm512_storeu_si512(
                        t0.add(t_base + 64).cast(),
                        _mm512_unpackhi_epi64(p0_0, p1_0),
                    );
                    _mm512_storeu_si512(t1.add(t_base).cast(), _mm512_unpacklo_epi64(p0_1, p1_1));
                    _mm512_storeu_si512(
                        t1.add(t_base + 64).cast(),
                        _mm512_unpackhi_epi64(p0_1, p1_1),
                    );
                    _mm512_storeu_si512(t2.add(t_base).cast(), _mm512_unpacklo_epi64(p0_2, p1_2));
                    _mm512_storeu_si512(
                        t2.add(t_base + 64).cast(),
                        _mm512_unpackhi_epi64(p0_2, p1_2),
                    );
                    _mm512_storeu_si512(t3.add(t_base).cast(), _mm512_unpacklo_epi64(p0_3, p1_3));
                    _mm512_storeu_si512(
                        t3.add(t_base + 64).cast(),
                        _mm512_unpackhi_epi64(p0_3, p1_3),
                    );
                }
                mx += 4;
            }
        }
        while mx < mx_end {
            tile_micro_avx512_const::<K>(
                l_row.add(mx * micro_row_bytes),
                t_row.add(*col_offs.get_unchecked(mx)),
                pitch,
            );
            mx += 1;
        }
    }
}

/// AVX-512F 3D Thick 256-byte micro-tile detilers (`MICRO[2]` for all 5 element sizes):
/// loads 128 bytes per depth pair in 2 ZMM instructions instead of 4 YMM loads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[allow(clippy::incompatible_msrv)] // AVX-512 intrinsics stabilized in 1.89; workspace toolchain is 1.98.1 with runtime CPUID dispatch.
#[inline]
unsafe fn detile_thick_micro_avx512_const<const K: u8>(
    t: *const u8,
    l: *mut u8,
    row_pitch: usize,
    depth_pitch: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `t` points to 256 readable bytes and `l` has
    // `micro_d` slices spaced by `depth_pitch` of `micro_h` rows spaced by `row_pitch`.
    unsafe {
        match K {
            // 8B & 16B: 4 slices x 2 rows x 32B.
            0 => {
                for z_hi in 0..2usize {
                    let tb = t.add(z_hi * 128);
                    let z0 = l.add((2 * z_hi) * depth_pitch);
                    let z1 = l.add((2 * z_hi + 1) * depth_pitch);
                    let v0 = _mm512_loadu_si512(tb.cast());
                    let v1 = _mm512_loadu_si512(tb.add(64).cast());
                    let a = _mm512_shuffle_i64x2::<0x88>(v0, v1);
                    let b = _mm512_shuffle_i64x2::<0xDD>(v0, v1);
                    let z0_pair = _mm512_shuffle_i64x2::<0xD8>(a, a);
                    let z1_pair = _mm512_shuffle_i64x2::<0xD8>(b, b);
                    _mm256_storeu_si256(z0.cast(), _mm512_castsi512_si256(z0_pair));
                    _mm256_storeu_si256(
                        z0.add(row_pitch).cast(),
                        _mm512_extracti64x4_epi64::<1>(z0_pair),
                    );
                    _mm256_storeu_si256(z1.cast(), _mm512_castsi512_si256(z1_pair));
                    _mm256_storeu_si256(
                        z1.add(row_pitch).cast(),
                        _mm512_extracti64x4_epi64::<1>(z1_pair),
                    );
                }
            }
            // 4B: 4 slices x 4 rows x 16B.
            1 => {
                let r1 = row_pitch;
                let r2 = 2 * row_pitch;
                let r3 = 3 * row_pitch;
                for z_hi in 0..2usize {
                    let tb = t.add(z_hi * 128);
                    let z0 = l.add((2 * z_hi) * depth_pitch);
                    let z1 = l.add((2 * z_hi + 1) * depth_pitch);
                    let v0 = _mm512_loadu_si512(tb.cast());
                    let v1 = _mm512_loadu_si512(tb.add(64).cast());
                    let lo = _mm512_unpacklo_epi64(v0, v1);
                    let hi = _mm512_unpackhi_epi64(v0, v1);
                    _mm_storeu_si128(z0.cast(), _mm512_castsi512_si128(lo));
                    _mm_storeu_si128(z1.cast(), _mm512_extracti32x4_epi32::<1>(lo));
                    _mm_storeu_si128(z0.add(r2).cast(), _mm512_extracti32x4_epi32::<2>(lo));
                    _mm_storeu_si128(z1.add(r2).cast(), _mm512_extracti32x4_epi32::<3>(lo));
                    _mm_storeu_si128(z0.add(r1).cast(), _mm512_castsi512_si128(hi));
                    _mm_storeu_si128(z1.add(r1).cast(), _mm512_extracti32x4_epi32::<1>(hi));
                    _mm_storeu_si128(z0.add(r3).cast(), _mm512_extracti32x4_epi32::<2>(hi));
                    _mm_storeu_si128(z1.add(r3).cast(), _mm512_extracti32x4_epi32::<3>(hi));
                }
            }
            // 1B & 2B: 8 slices x 4 rows x 8B.
            _ => {
                let r1 = row_pitch;
                let r2 = 2 * row_pitch;
                let r3 = 3 * row_pitch;
                for z_hi in 0..2usize {
                    let tb = t.add(z_hi * 128);
                    let zb = 4 * z_hi;
                    let z0 = l.add(zb * depth_pitch);
                    let z1 = l.add((zb + 1) * depth_pitch);
                    let z2 = l.add((zb + 2) * depth_pitch);
                    let z3 = l.add((zb + 3) * depth_pitch);
                    let v0 = _mm512_loadu_si512(tb.cast());
                    let v1 = _mm512_loadu_si512(tb.add(64).cast());
                    let lo = _mm512_unpacklo_epi32(v0, v1);
                    let hi = _mm512_unpackhi_epi32(v0, v1);

                    let l0 = _mm512_castsi512_si128(lo);
                    let l1 = _mm512_extracti32x4_epi32::<1>(lo);
                    let l2 = _mm512_extracti32x4_epi32::<2>(lo);
                    let l3 = _mm512_extracti32x4_epi32::<3>(lo);
                    _mm_storel_epi64(z0.cast(), l0);
                    (z1 as *mut i64).write_unaligned(_mm_extract_epi64::<1>(l0));
                    _mm_storel_epi64(z2.cast(), l1);
                    (z3 as *mut i64).write_unaligned(_mm_extract_epi64::<1>(l1));
                    _mm_storel_epi64(z0.add(r2).cast(), l2);
                    (z1.add(r2) as *mut i64).write_unaligned(_mm_extract_epi64::<1>(l2));
                    _mm_storel_epi64(z2.add(r2).cast(), l3);
                    (z3.add(r2) as *mut i64).write_unaligned(_mm_extract_epi64::<1>(l3));

                    let h0 = _mm512_castsi512_si128(hi);
                    let h1 = _mm512_extracti32x4_epi32::<1>(hi);
                    let h2 = _mm512_extracti32x4_epi32::<2>(hi);
                    let h3 = _mm512_extracti32x4_epi32::<3>(hi);
                    _mm_storel_epi64(z0.add(r1).cast(), h0);
                    (z1.add(r1) as *mut i64).write_unaligned(_mm_extract_epi64::<1>(h0));
                    _mm_storel_epi64(z2.add(r1).cast(), h1);
                    (z3.add(r1) as *mut i64).write_unaligned(_mm_extract_epi64::<1>(h1));
                    _mm_storel_epi64(z0.add(r3).cast(), h2);
                    (z1.add(r3) as *mut i64).write_unaligned(_mm_extract_epi64::<1>(h2));
                    _mm_storel_epi64(z2.add(r3).cast(), h3);
                    (z3.add(r3) as *mut i64).write_unaligned(_mm_extract_epi64::<1>(h3));
                }
            }
        }
    }
}

/// AVX-512F 3D Thick 256-byte micro-tile tilers (exact inverses of `detile_thick_micro_avx512_const`),
/// writing every 256-byte micro-tile as four full 64-byte ZMM stores.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[allow(clippy::incompatible_msrv)] // AVX-512 intrinsics stabilized in 1.89; workspace toolchain is 1.98.1 with runtime CPUID dispatch.
#[inline]
unsafe fn tile_thick_micro_avx512_const<const K: u8>(
    l: *const u8,
    t: *mut u8,
    row_pitch: usize,
    depth_pitch: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `l` has `micro_d` slices of `micro_h` rows and `t` has 256 bytes.
    unsafe {
        match K {
            0 => {
                for z_hi in 0..2usize {
                    let tb = t.add(z_hi * 128);
                    let z0 = l.add((2 * z_hi) * depth_pitch);
                    let z1 = l.add((2 * z_hi + 1) * depth_pitch);
                    let z0_pair = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_loadu_si256(z0.cast())),
                        _mm256_loadu_si256(z0.add(row_pitch).cast()),
                    );
                    let z1_pair = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_loadu_si256(z1.cast())),
                        _mm256_loadu_si256(z1.add(row_pitch).cast()),
                    );
                    let p0 = _mm512_shuffle_i64x2::<0x88>(z0_pair, z1_pair);
                    let p1 = _mm512_shuffle_i64x2::<0xDD>(z0_pair, z1_pair);
                    _mm512_storeu_si512(tb.cast(), _mm512_shuffle_i64x2::<0xD8>(p0, p0));
                    _mm512_storeu_si512(tb.add(64).cast(), _mm512_shuffle_i64x2::<0xD8>(p1, p1));
                }
            }
            1 => {
                let r1 = row_pitch;
                let r2 = 2 * row_pitch;
                let r3 = 3 * row_pitch;
                for z_hi in 0..2usize {
                    let tb = t.add(z_hi * 128);
                    let z0 = l.add((2 * z_hi) * depth_pitch);
                    let z1 = l.add((2 * z_hi + 1) * depth_pitch);
                    let p0_lo = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(z0.cast())),
                        _mm_loadu_si128(z1.cast()),
                    );
                    let p0_hi = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(z0.add(r2).cast())),
                        _mm_loadu_si128(z1.add(r2).cast()),
                    );
                    let p1_lo = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(z0.add(r1).cast())),
                        _mm_loadu_si128(z1.add(r1).cast()),
                    );
                    let p1_hi = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(z0.add(r3).cast())),
                        _mm_loadu_si128(z1.add(r3).cast()),
                    );
                    let p0 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(p0_lo), p0_hi);
                    let p1 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(p1_lo), p1_hi);
                    _mm512_storeu_si512(tb.cast(), _mm512_unpacklo_epi64(p0, p1));
                    _mm512_storeu_si512(tb.add(64).cast(), _mm512_unpackhi_epi64(p0, p1));
                }
            }
            _ => {
                let r1 = row_pitch;
                let r2 = 2 * row_pitch;
                let r3 = 3 * row_pitch;
                for z_hi in 0..2usize {
                    let tb = t.add(z_hi * 128);
                    let zb = 4 * z_hi;
                    let z0 = l.add(zb * depth_pitch);
                    let z1 = l.add((zb + 1) * depth_pitch);
                    let z2 = l.add((zb + 2) * depth_pitch);
                    let z3 = l.add((zb + 3) * depth_pitch);
                    let q0 = _mm512_castsi512_ps(_mm512_setr_epi64(
                        (z0 as *const i64).read_unaligned(),
                        (z1 as *const i64).read_unaligned(),
                        (z2 as *const i64).read_unaligned(),
                        (z3 as *const i64).read_unaligned(),
                        (z0.add(r2) as *const i64).read_unaligned(),
                        (z1.add(r2) as *const i64).read_unaligned(),
                        (z2.add(r2) as *const i64).read_unaligned(),
                        (z3.add(r2) as *const i64).read_unaligned(),
                    ));
                    let q1 = _mm512_castsi512_ps(_mm512_setr_epi64(
                        (z0.add(r1) as *const i64).read_unaligned(),
                        (z1.add(r1) as *const i64).read_unaligned(),
                        (z2.add(r1) as *const i64).read_unaligned(),
                        (z3.add(r1) as *const i64).read_unaligned(),
                        (z0.add(r3) as *const i64).read_unaligned(),
                        (z1.add(r3) as *const i64).read_unaligned(),
                        (z2.add(r3) as *const i64).read_unaligned(),
                        (z3.add(r3) as *const i64).read_unaligned(),
                    ));
                    _mm512_storeu_si512(
                        tb.cast(),
                        _mm512_castps_si512(_mm512_shuffle_ps::<0x88>(q0, q1)),
                    );
                    _mm512_storeu_si512(
                        tb.add(64).cast(),
                        _mm512_castps_si512(_mm512_shuffle_ps::<0xDD>(q0, q1)),
                    );
                }
            }
        }
    }
}

/// 2-wide horizontal AVX-512F 3D Thick micro-tile row detiler: pairs 2 adjacent 1B/2B
/// micro-tiles (`K = 2`) into pure 16-byte XMM stores with zero GPR domain crossings.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[allow(clippy::incompatible_msrv)] // AVX-512 intrinsics stabilized in 1.89; workspace toolchain is 1.98.1 with runtime CPUID dispatch.
#[inline]
unsafe fn detile_thick_micro_row_avx512_const<const K: u8>(
    t_row: *const u8,
    col_offs: &[usize; 16],
    l_row: *mut u8,
    row_pitch: usize,
    depth_pitch: usize,
    micro_row_bytes: usize,
    mx_end: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `mx_end <= 16` and all tiled/linear offsets are in-bounds.
    unsafe {
        let mut mx = 0usize;
        if K == 2 {
            let r1 = row_pitch;
            let r2 = 2 * row_pitch;
            let r3 = 3 * row_pitch;
            while mx + 2 <= mx_end {
                let ta = t_row.add(*col_offs.get_unchecked(mx));
                let tb = t_row.add(*col_offs.get_unchecked(mx + 1));
                let l = l_row.add(mx * micro_row_bytes);
                for z_hi in 0..2usize {
                    let off = z_hi * 128;
                    let zb = 4 * z_hi;
                    let z0 = l.add(zb * depth_pitch);
                    let z1 = l.add((zb + 1) * depth_pitch);
                    let z2 = l.add((zb + 2) * depth_pitch);
                    let z3 = l.add((zb + 3) * depth_pitch);
                    let va0 = _mm512_loadu_si512(ta.add(off).cast());
                    let va1 = _mm512_loadu_si512(ta.add(off + 64).cast());
                    let vb0 = _mm512_loadu_si512(tb.add(off).cast());
                    let vb1 = _mm512_loadu_si512(tb.add(off + 64).cast());
                    let loa = _mm512_unpacklo_epi32(va0, va1);
                    let hia = _mm512_unpackhi_epi32(va0, va1);
                    let lob = _mm512_unpacklo_epi32(vb0, vb1);
                    let hib = _mm512_unpackhi_epi32(vb0, vb1);

                    let u_lo = _mm512_unpacklo_epi64(loa, lob);
                    let u_hi = _mm512_unpackhi_epi64(loa, lob);
                    _mm_storeu_si128(z0.cast(), _mm512_castsi512_si128(u_lo));
                    _mm_storeu_si128(z2.cast(), _mm512_extracti32x4_epi32::<1>(u_lo));
                    _mm_storeu_si128(z0.add(r2).cast(), _mm512_extracti32x4_epi32::<2>(u_lo));
                    _mm_storeu_si128(z2.add(r2).cast(), _mm512_extracti32x4_epi32::<3>(u_lo));
                    _mm_storeu_si128(z1.cast(), _mm512_castsi512_si128(u_hi));
                    _mm_storeu_si128(z3.cast(), _mm512_extracti32x4_epi32::<1>(u_hi));
                    _mm_storeu_si128(z1.add(r2).cast(), _mm512_extracti32x4_epi32::<2>(u_hi));
                    _mm_storeu_si128(z3.add(r2).cast(), _mm512_extracti32x4_epi32::<3>(u_hi));

                    let v_lo = _mm512_unpacklo_epi64(hia, hib);
                    let v_hi = _mm512_unpackhi_epi64(hia, hib);
                    _mm_storeu_si128(z0.add(r1).cast(), _mm512_castsi512_si128(v_lo));
                    _mm_storeu_si128(z2.add(r1).cast(), _mm512_extracti32x4_epi32::<1>(v_lo));
                    _mm_storeu_si128(z0.add(r3).cast(), _mm512_extracti32x4_epi32::<2>(v_lo));
                    _mm_storeu_si128(z2.add(r3).cast(), _mm512_extracti32x4_epi32::<3>(v_lo));
                    _mm_storeu_si128(z1.add(r1).cast(), _mm512_castsi512_si128(v_hi));
                    _mm_storeu_si128(z3.add(r1).cast(), _mm512_extracti32x4_epi32::<1>(v_hi));
                    _mm_storeu_si128(z1.add(r3).cast(), _mm512_extracti32x4_epi32::<2>(v_hi));
                    _mm_storeu_si128(z3.add(r3).cast(), _mm512_extracti32x4_epi32::<3>(v_hi));
                }
                mx += 2;
            }
        }
        while mx < mx_end {
            detile_thick_micro_avx512_const::<K>(
                t_row.add(*col_offs.get_unchecked(mx)),
                l_row.add(mx * micro_row_bytes),
                row_pitch,
                depth_pitch,
            );
            mx += 1;
        }
    }
}

/// 2-wide horizontal AVX-512F 3D Thick micro-tile row tiler (exact inverse of
/// `detile_thick_micro_row_avx512_const`): loads 16-byte XMMs for 2 adjacent 1B/2B
/// micro-tiles (`K = 2`) with zero GPR-to-vector transfers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[allow(clippy::incompatible_msrv)] // AVX-512 intrinsics stabilized in 1.89; workspace toolchain is 1.98.1 with runtime CPUID dispatch.
#[inline]
unsafe fn tile_thick_micro_row_avx512_const<const K: u8>(
    l_row: *const u8,
    t_row: *mut u8,
    col_offs: &[usize; 16],
    row_pitch: usize,
    depth_pitch: usize,
    micro_row_bytes: usize,
    mx_end: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `mx_end <= 16` and all linear/tiled offsets are in-bounds.
    unsafe {
        let mut mx = 0usize;
        if K == 2 {
            let r1 = row_pitch;
            let r2 = 2 * row_pitch;
            let r3 = 3 * row_pitch;
            while mx + 2 <= mx_end {
                let l = l_row.add(mx * micro_row_bytes);
                let ta = t_row.add(*col_offs.get_unchecked(mx));
                let tb = t_row.add(*col_offs.get_unchecked(mx + 1));
                for z_hi in 0..2usize {
                    let off = z_hi * 128;
                    let zb = 4 * z_hi;
                    let z0 = l.add(zb * depth_pitch);
                    let z1 = l.add((zb + 1) * depth_pitch);
                    let z2 = l.add((zb + 2) * depth_pitch);
                    let z3 = l.add((zb + 3) * depth_pitch);
                    macro_rules! pack4 {
                        ($p0:expr, $p1:expr, $p2:expr, $p3:expr) => {{
                            let lo = _mm256_inserti128_si256::<1>(
                                _mm256_castsi128_si256(_mm_loadu_si128(($p0).cast())),
                                _mm_loadu_si128(($p1).cast()),
                            );
                            let hi = _mm256_inserti128_si256::<1>(
                                _mm256_castsi128_si256(_mm_loadu_si128(($p2).cast())),
                                _mm_loadu_si128(($p3).cast()),
                            );
                            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
                        }};
                    }
                    let u_lo = pack4!(z0, z2, z0.add(r2), z2.add(r2));
                    let u_hi = pack4!(z1, z3, z1.add(r2), z3.add(r2));
                    let v_lo = pack4!(z0.add(r1), z2.add(r1), z0.add(r3), z2.add(r3));
                    let v_hi = pack4!(z1.add(r1), z3.add(r1), z1.add(r3), z3.add(r3));

                    let loa = _mm512_castsi512_ps(_mm512_unpacklo_epi64(u_lo, u_hi));
                    let lob = _mm512_castsi512_ps(_mm512_unpackhi_epi64(u_lo, u_hi));
                    let hia = _mm512_castsi512_ps(_mm512_unpacklo_epi64(v_lo, v_hi));
                    let hib = _mm512_castsi512_ps(_mm512_unpackhi_epi64(v_lo, v_hi));
                    _mm512_storeu_si512(
                        ta.add(off).cast(),
                        _mm512_castps_si512(_mm512_shuffle_ps::<0x88>(loa, hia)),
                    );
                    _mm512_storeu_si512(
                        ta.add(off + 64).cast(),
                        _mm512_castps_si512(_mm512_shuffle_ps::<0xDD>(loa, hia)),
                    );
                    _mm512_storeu_si512(
                        tb.add(off).cast(),
                        _mm512_castps_si512(_mm512_shuffle_ps::<0x88>(lob, hib)),
                    );
                    _mm512_storeu_si512(
                        tb.add(off + 64).cast(),
                        _mm512_castps_si512(_mm512_shuffle_ps::<0xDD>(lob, hib)),
                    );
                }
                mx += 2;
            }
        }
        while mx < mx_end {
            tile_thick_micro_avx512_const::<K>(
                l_row.add(mx * micro_row_bytes),
                t_row.add(*col_offs.get_unchecked(mx)),
                row_pitch,
                depth_pitch,
            );
            mx += 1;
        }
    }
}

/// AVX2 3D Thick 256-byte micro-tile detilers (`MICRO[2]` for all 5 element sizes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn detile_thick_micro_avx2_const<const K: u8>(
    t: *const u8,
    l: *mut u8,
    row_pitch: usize,
    depth_pitch: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `t` points to 256 readable bytes and `l` has
    // `micro_d` slices spaced by `depth_pitch` of `micro_h` rows spaced by `row_pitch`.
    unsafe {
        match K {
            // 8B & 16B: 4 slices x 2 rows x 32B.
            0 => {
                for z_hi in 0..2usize {
                    let tb = t.add(z_hi * 128);
                    let z0 = l.add((2 * z_hi) * depth_pitch);
                    let z1 = l.add((2 * z_hi + 1) * depth_pitch);
                    let a0 = _mm256_loadu_si256(tb.cast());
                    let a1 = _mm256_loadu_si256(tb.add(64).cast());
                    _mm256_storeu_si256(z0.cast(), _mm256_permute2x128_si256::<0x20>(a0, a1));
                    _mm256_storeu_si256(z1.cast(), _mm256_permute2x128_si256::<0x31>(a0, a1));
                    let b0 = _mm256_loadu_si256(tb.add(32).cast());
                    let b1 = _mm256_loadu_si256(tb.add(96).cast());
                    _mm256_storeu_si256(
                        z0.add(row_pitch).cast(),
                        _mm256_permute2x128_si256::<0x20>(b0, b1),
                    );
                    _mm256_storeu_si256(
                        z1.add(row_pitch).cast(),
                        _mm256_permute2x128_si256::<0x31>(b0, b1),
                    );
                }
            }
            // 4B: 4 slices x 4 rows x 16B.
            1 => {
                for z_hi in 0..2usize {
                    let tb = t.add(z_hi * 128);
                    let z0 = l.add((2 * z_hi) * depth_pitch);
                    let z1 = l.add((2 * z_hi + 1) * depth_pitch);
                    for y_hi in 0..2usize {
                        let a = _mm256_loadu_si256(tb.add(y_hi * 32).cast());
                        let b = _mm256_loadu_si256(tb.add(y_hi * 32 + 64).cast());
                        let lo = _mm256_unpacklo_epi64(a, b);
                        let hi = _mm256_unpackhi_epi64(a, b);
                        let r0 = (2 * y_hi) * row_pitch;
                        let r1 = (2 * y_hi + 1) * row_pitch;
                        _mm_storeu_si128(z0.add(r0).cast(), _mm256_castsi256_si128(lo));
                        _mm_storeu_si128(z1.add(r0).cast(), _mm256_extracti128_si256::<1>(lo));
                        _mm_storeu_si128(z0.add(r1).cast(), _mm256_castsi256_si128(hi));
                        _mm_storeu_si128(z1.add(r1).cast(), _mm256_extracti128_si256::<1>(hi));
                    }
                }
            }
            // 1B & 2B: 8 slices x 4 rows x 8B.
            _ => {
                for z_hi in 0..2usize {
                    let tb = t.add(z_hi * 128);
                    let zb = 4 * z_hi;
                    let z0 = l.add(zb * depth_pitch);
                    let z1 = l.add((zb + 1) * depth_pitch);
                    let z2 = l.add((zb + 2) * depth_pitch);
                    let z3 = l.add((zb + 3) * depth_pitch);
                    for y_hi in 0..2usize {
                        let a = _mm256_loadu_si256(tb.add(y_hi * 32).cast());
                        let b = _mm256_loadu_si256(tb.add(y_hi * 32 + 64).cast());
                        let lo = _mm256_unpacklo_epi32(a, b);
                        let hi = _mm256_unpackhi_epi32(a, b);
                        let lo_0 = _mm256_castsi256_si128(lo);
                        let lo_1 = _mm256_extracti128_si256::<1>(lo);
                        let hi_0 = _mm256_castsi256_si128(hi);
                        let hi_1 = _mm256_extracti128_si256::<1>(hi);
                        let r0 = (2 * y_hi) * row_pitch;
                        let r1 = (2 * y_hi + 1) * row_pitch;
                        _mm_storel_epi64(z0.add(r0).cast(), lo_0);
                        (z1.add(r0) as *mut i64).write_unaligned(_mm_extract_epi64::<1>(lo_0));
                        _mm_storel_epi64(z2.add(r0).cast(), lo_1);
                        (z3.add(r0) as *mut i64).write_unaligned(_mm_extract_epi64::<1>(lo_1));
                        _mm_storel_epi64(z0.add(r1).cast(), hi_0);
                        (z1.add(r1) as *mut i64).write_unaligned(_mm_extract_epi64::<1>(hi_0));
                        _mm_storel_epi64(z2.add(r1).cast(), hi_1);
                        (z3.add(r1) as *mut i64).write_unaligned(_mm_extract_epi64::<1>(hi_1));
                    }
                }
            }
        }
    }
}

/// AVX2 3D Thick 256-byte micro-tile tilers (exact inverses of `detile_thick_micro_avx2_const`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn tile_thick_micro_avx2_const<const K: u8>(
    l: *const u8,
    t: *mut u8,
    row_pitch: usize,
    depth_pitch: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `l` has `micro_d` slices of `micro_h` rows and `t` has 256 bytes.
    unsafe {
        match K {
            0 => {
                for z_hi in 0..2usize {
                    let tb = t.add(z_hi * 128);
                    let z0 = l.add((2 * z_hi) * depth_pitch);
                    let z1 = l.add((2 * z_hi + 1) * depth_pitch);
                    let r00 = _mm256_loadu_si256(z0.cast());
                    let r10 = _mm256_loadu_si256(z1.cast());
                    _mm256_storeu_si256(tb.cast(), _mm256_permute2x128_si256::<0x20>(r00, r10));
                    _mm256_storeu_si256(
                        tb.add(64).cast(),
                        _mm256_permute2x128_si256::<0x31>(r00, r10),
                    );
                    let r01 = _mm256_loadu_si256(z0.add(row_pitch).cast());
                    let r11 = _mm256_loadu_si256(z1.add(row_pitch).cast());
                    _mm256_storeu_si256(
                        tb.add(32).cast(),
                        _mm256_permute2x128_si256::<0x20>(r01, r11),
                    );
                    _mm256_storeu_si256(
                        tb.add(96).cast(),
                        _mm256_permute2x128_si256::<0x31>(r01, r11),
                    );
                }
            }
            1 => {
                for z_hi in 0..2usize {
                    let tb = t.add(z_hi * 128);
                    let z0 = l.add((2 * z_hi) * depth_pitch);
                    let z1 = l.add((2 * z_hi + 1) * depth_pitch);
                    for y_hi in 0..2usize {
                        let r0 = (2 * y_hi) * row_pitch;
                        let r1 = (2 * y_hi + 1) * row_pitch;
                        let p0 = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_loadu_si128(z0.add(r0).cast())),
                            _mm_loadu_si128(z1.add(r0).cast()),
                        );
                        let p1 = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_loadu_si128(z0.add(r1).cast())),
                            _mm_loadu_si128(z1.add(r1).cast()),
                        );
                        _mm256_storeu_si256(
                            tb.add(y_hi * 32).cast(),
                            _mm256_unpacklo_epi64(p0, p1),
                        );
                        _mm256_storeu_si256(
                            tb.add(y_hi * 32 + 64).cast(),
                            _mm256_unpackhi_epi64(p0, p1),
                        );
                    }
                }
            }
            _ => {
                for z_hi in 0..2usize {
                    let tb = t.add(z_hi * 128);
                    let zb = 4 * z_hi;
                    let z0 = l.add(zb * depth_pitch);
                    let z1 = l.add((zb + 1) * depth_pitch);
                    let z2 = l.add((zb + 2) * depth_pitch);
                    let z3 = l.add((zb + 3) * depth_pitch);
                    for y_hi in 0..2usize {
                        let r0 = (2 * y_hi) * row_pitch;
                        let r1 = (2 * y_hi + 1) * row_pitch;
                        let q0 = _mm256_castsi256_ps(_mm256_setr_epi64x(
                            (z0.add(r0) as *const i64).read_unaligned(),
                            (z1.add(r0) as *const i64).read_unaligned(),
                            (z2.add(r0) as *const i64).read_unaligned(),
                            (z3.add(r0) as *const i64).read_unaligned(),
                        ));
                        let q1 = _mm256_castsi256_ps(_mm256_setr_epi64x(
                            (z0.add(r1) as *const i64).read_unaligned(),
                            (z1.add(r1) as *const i64).read_unaligned(),
                            (z2.add(r1) as *const i64).read_unaligned(),
                            (z3.add(r1) as *const i64).read_unaligned(),
                        ));
                        let a = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(q0, q1));
                        let b = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(q0, q1));
                        _mm256_storeu_si256(tb.add(y_hi * 32).cast(), a);
                        _mm256_storeu_si256(tb.add(y_hi * 32 + 64).cast(), b);
                    }
                }
            }
        }
    }
}

/// Portable scalar 3D Thick 256-byte micro-tile detiler (identical byte mapping to AVX2).
#[inline]
unsafe fn detile_thick_micro_scalar(
    kernel_id: u8,
    t: *const u8,
    l: *mut u8,
    row_pitch: usize,
    depth_pitch: usize,
) {
    // SAFETY: caller validated bounds for the 256-byte thick micro-tile.
    unsafe {
        match kernel_id {
            0 => {
                for z in 0..4usize {
                    let lz = l.add(z * depth_pitch);
                    let tz = t.add((z >> 1) * 128 + (z & 1) * 16);
                    for y in 0..2usize {
                        let r = lz.add(y * row_pitch);
                        let ty = tz.add(y * 32);
                        std::ptr::copy_nonoverlapping(ty, r, 16);
                        std::ptr::copy_nonoverlapping(ty.add(64), r.add(16), 16);
                    }
                }
            }
            1 => {
                for z in 0..4usize {
                    let lz = l.add(z * depth_pitch);
                    let tz = t.add((z >> 1) * 128 + (z & 1) * 16);
                    for y in 0..4usize {
                        let r = lz.add(y * row_pitch);
                        let ty = tz.add((y >> 1) * 32 + (y & 1) * 8);
                        std::ptr::copy_nonoverlapping(ty, r, 8);
                        std::ptr::copy_nonoverlapping(ty.add(64), r.add(8), 8);
                    }
                }
            }
            _ => {
                for z in 0..8usize {
                    let lz = l.add(z * depth_pitch);
                    let tz = t.add((z >> 2) * 128 + ((z >> 1) & 1) * 16 + (z & 1) * 4);
                    for y in 0..4usize {
                        let r = lz.add(y * row_pitch);
                        let ty = tz.add((y >> 1) * 32 + (y & 1) * 8);
                        std::ptr::copy_nonoverlapping(ty, r, 4);
                        std::ptr::copy_nonoverlapping(ty.add(64), r.add(4), 4);
                    }
                }
            }
        }
    }
}

/// Portable scalar 3D Thick 256-byte micro-tile tiler (exact inverse of `detile_thick_micro_scalar`).
#[inline]
unsafe fn tile_thick_micro_scalar(
    kernel_id: u8,
    l: *const u8,
    t: *mut u8,
    row_pitch: usize,
    depth_pitch: usize,
) {
    // SAFETY: caller validated bounds for the 256-byte thick micro-tile.
    unsafe {
        match kernel_id {
            0 => {
                for z in 0..4usize {
                    let lz = l.add(z * depth_pitch);
                    let tz = t.add((z >> 1) * 128 + (z & 1) * 16);
                    for y in 0..2usize {
                        let r = lz.add(y * row_pitch);
                        let ty = tz.add(y * 32);
                        std::ptr::copy_nonoverlapping(r, ty, 16);
                        std::ptr::copy_nonoverlapping(r.add(16), ty.add(64), 16);
                    }
                }
            }
            1 => {
                for z in 0..4usize {
                    let lz = l.add(z * depth_pitch);
                    let tz = t.add((z >> 1) * 128 + (z & 1) * 16);
                    for y in 0..4usize {
                        let r = lz.add(y * row_pitch);
                        let ty = tz.add((y >> 1) * 32 + (y & 1) * 8);
                        std::ptr::copy_nonoverlapping(r, ty, 8);
                        std::ptr::copy_nonoverlapping(r.add(8), ty.add(64), 8);
                    }
                }
            }
            _ => {
                for z in 0..8usize {
                    let lz = l.add(z * depth_pitch);
                    let tz = t.add((z >> 2) * 128 + ((z >> 1) & 1) * 16 + (z & 1) * 4);
                    for y in 0..4usize {
                        let r = lz.add(y * row_pitch);
                        let ty = tz.add((y >> 1) * 32 + (y & 1) * 8);
                        std::ptr::copy_nonoverlapping(r, ty, 4);
                        std::ptr::copy_nonoverlapping(r.add(4), ty.add(64), 4);
                    }
                }
            }
        }
    }
}

/// AVX2 256-byte micro-tile detilers. Row stores are paired back-to-back per
/// row so 64-byte Write-Combined staging lines flush in full bursts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn detile_micro_avx2_const<const K: u8>(t: *const u8, l: *mut u8, pitch: usize) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `t` points to 256 readable bytes and `l` has
    // `micro_h` rows spaced by `pitch`, each with `micro_row_bytes` writable bytes.
    unsafe {
        match K {
            // D16: 4 rows x 64B (BC3/BC5/BC6H/BC7 Display).
            0 => {
                let r0 = l;
                let r1 = l.add(pitch);
                let r2 = l.add(2 * pitch);
                let r3 = l.add(3 * pitch);
                let a0 = _mm256_loadu_si256(t.cast());
                let a1 = _mm256_loadu_si256(t.add(64).cast());
                _mm256_storeu_si256(r0.cast(), a0);
                _mm256_storeu_si256(r0.add(32).cast(), a1);

                let b0 = _mm256_loadu_si256(t.add(32).cast());
                let b1 = _mm256_loadu_si256(t.add(96).cast());
                _mm256_storeu_si256(r1.cast(), b0);
                _mm256_storeu_si256(r1.add(32).cast(), b1);

                let c0 = _mm256_loadu_si256(t.add(128).cast());
                let c1 = _mm256_loadu_si256(t.add(192).cast());
                _mm256_storeu_si256(r2.cast(), c0);
                _mm256_storeu_si256(r2.add(32).cast(), c1);

                let d0 = _mm256_loadu_si256(t.add(160).cast());
                let d1 = _mm256_loadu_si256(t.add(224).cast());
                _mm256_storeu_si256(r3.cast(), d0);
                _mm256_storeu_si256(r3.add(32).cast(), d1);
            }
            // S8_16: 4 rows x 64B (BC1/BC3/BC4/BC5/BC6H/BC7 Standard).
            1 => {
                let r0 = l;
                let r1 = l.add(pitch);
                let r2 = l.add(2 * pitch);
                let r3 = l.add(3 * pitch);
                let c0 = _mm256_loadu_si256(t.cast());
                let c1 = _mm256_loadu_si256(t.add(64).cast());
                let c2 = _mm256_loadu_si256(t.add(128).cast());
                let c3 = _mm256_loadu_si256(t.add(192).cast());
                _mm256_storeu_si256(r0.cast(), _mm256_permute2x128_si256::<0x20>(c0, c1));
                _mm256_storeu_si256(r0.add(32).cast(), _mm256_permute2x128_si256::<0x20>(c2, c3));
                _mm256_storeu_si256(r1.cast(), _mm256_permute2x128_si256::<0x31>(c0, c1));
                _mm256_storeu_si256(r1.add(32).cast(), _mm256_permute2x128_si256::<0x31>(c2, c3));

                let d0 = _mm256_loadu_si256(t.add(32).cast());
                let d1 = _mm256_loadu_si256(t.add(96).cast());
                let d2 = _mm256_loadu_si256(t.add(160).cast());
                let d3 = _mm256_loadu_si256(t.add(224).cast());
                _mm256_storeu_si256(r2.cast(), _mm256_permute2x128_si256::<0x20>(d0, d1));
                _mm256_storeu_si256(r2.add(32).cast(), _mm256_permute2x128_si256::<0x20>(d2, d3));
                _mm256_storeu_si256(r3.cast(), _mm256_permute2x128_si256::<0x31>(d0, d1));
                _mm256_storeu_si256(r3.add(32).cast(), _mm256_permute2x128_si256::<0x31>(d2, d3));
            }
            // D8: 4 rows x 64B (BC1/BC4 Display).
            2 => {
                let r0 = l;
                let r1 = l.add(pitch);
                let r2 = l.add(2 * pitch);
                let r3 = l.add(3 * pitch);
                let a0 = _mm256_loadu_si256(t.cast());
                let a1 = _mm256_loadu_si256(t.add(32).cast());
                let a2 = _mm256_loadu_si256(t.add(64).cast());
                let a3 = _mm256_loadu_si256(t.add(96).cast());
                _mm256_storeu_si256(r0.cast(), _mm256_permute2x128_si256::<0x20>(a0, a1));
                _mm256_storeu_si256(r0.add(32).cast(), _mm256_permute2x128_si256::<0x20>(a2, a3));
                _mm256_storeu_si256(r1.cast(), _mm256_permute2x128_si256::<0x31>(a0, a1));
                _mm256_storeu_si256(r1.add(32).cast(), _mm256_permute2x128_si256::<0x31>(a2, a3));

                let b0 = _mm256_loadu_si256(t.add(128).cast());
                let b1 = _mm256_loadu_si256(t.add(160).cast());
                let b2 = _mm256_loadu_si256(t.add(192).cast());
                let b3 = _mm256_loadu_si256(t.add(224).cast());
                _mm256_storeu_si256(r2.cast(), _mm256_permute2x128_si256::<0x20>(b0, b1));
                _mm256_storeu_si256(r2.add(32).cast(), _mm256_permute2x128_si256::<0x20>(b2, b3));
                _mm256_storeu_si256(r3.cast(), _mm256_permute2x128_si256::<0x31>(b0, b1));
                _mm256_storeu_si256(r3.add(32).cast(), _mm256_permute2x128_si256::<0x31>(b2, b3));
            }
            // D4: 8 rows x 32B (RGBA8 Display).
            3 => {
                for &(t_off, row) in &[(0usize, 0usize), (32, 2), (128, 4), (160, 6)] {
                    let a = _mm256_loadu_si256(t.add(t_off).cast());
                    let b = _mm256_loadu_si256(t.add(t_off + 64).cast());
                    _mm256_storeu_si256(
                        l.add(row * pitch).cast(),
                        _mm256_permute2x128_si256::<0x20>(a, b),
                    );
                    _mm256_storeu_si256(
                        l.add((row + 1) * pitch).cast(),
                        _mm256_permute2x128_si256::<0x31>(a, b),
                    );
                }
            }
            // S4_SD2: 8 rows x 32B (RGBA8 Standard, R16/RG8 Standard & Display).
            4 => {
                for pair in 0..4usize {
                    let a = _mm256_loadu_si256(t.add(pair * 32).cast());
                    let b = _mm256_loadu_si256(t.add(128 + pair * 32).cast());
                    _mm256_storeu_si256(
                        l.add((2 * pair) * pitch).cast(),
                        _mm256_permute2x128_si256::<0x20>(a, b),
                    );
                    _mm256_storeu_si256(
                        l.add((2 * pair + 1) * pitch).cast(),
                        _mm256_permute2x128_si256::<0x31>(a, b),
                    );
                }
            }
            // S1: 16 rows x 16B (R8 Standard).
            5 => {
                for row in 0..16usize {
                    let v = _mm_loadu_si128(t.add(row * 16).cast());
                    _mm_storeu_si128(l.add(row * pitch).cast(), v);
                }
            }
            // D1: 16 rows x 16B (R8 Display: x0 x1 x2 y1 y0 y2 x3 y3).
            _ => {
                for &(g_base, row) in &[(0usize, 0usize), (32, 4), (128, 8), (160, 12)] {
                    let a = _mm256_loadu_si256(t.add(g_base).cast());
                    let b = _mm256_loadu_si256(t.add(g_base + 64).cast());
                    let lo = _mm256_unpacklo_epi64(a, b);
                    let hi = _mm256_unpackhi_epi64(a, b);
                    _mm_storeu_si128(l.add(row * pitch).cast(), _mm256_castsi256_si128(lo));
                    _mm_storeu_si128(l.add((row + 1) * pitch).cast(), _mm256_extracti128_si256::<1>(lo));
                    _mm_storeu_si128(l.add((row + 2) * pitch).cast(), _mm256_castsi256_si128(hi));
                    _mm_storeu_si128(l.add((row + 3) * pitch).cast(), _mm256_extracti128_si256::<1>(hi));
                }
            }
        }
    }
}

/// AVX2 256-byte micro-tile tilers (exact inverses of `detile_micro_avx2_const`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn tile_micro_avx2_const<const K: u8>(l: *const u8, t: *mut u8, pitch: usize) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `l` has `micro_h` readable rows spaced by `pitch`
    // and `t` points to 256 writable bytes.
    unsafe {
        match K {
            0 => {
                let r0 = l;
                let r1 = l.add(pitch);
                let r2 = l.add(2 * pitch);
                let r3 = l.add(3 * pitch);
                _mm256_storeu_si256(t.cast(), _mm256_loadu_si256(r0.cast()));
                _mm256_storeu_si256(t.add(32).cast(), _mm256_loadu_si256(r1.cast()));
                _mm256_storeu_si256(t.add(64).cast(), _mm256_loadu_si256(r0.add(32).cast()));
                _mm256_storeu_si256(t.add(96).cast(), _mm256_loadu_si256(r1.add(32).cast()));
                _mm256_storeu_si256(t.add(128).cast(), _mm256_loadu_si256(r2.cast()));
                _mm256_storeu_si256(t.add(160).cast(), _mm256_loadu_si256(r3.cast()));
                _mm256_storeu_si256(t.add(192).cast(), _mm256_loadu_si256(r2.add(32).cast()));
                _mm256_storeu_si256(t.add(224).cast(), _mm256_loadu_si256(r3.add(32).cast()));
            }
            1 => {
                let r0 = l;
                let r1 = l.add(pitch);
                let r2 = l.add(2 * pitch);
                let r3 = l.add(3 * pitch);
                let p0 = _mm256_loadu_si256(r0.cast());
                let p1 = _mm256_loadu_si256(r1.cast());
                let p2 = _mm256_loadu_si256(r2.cast());
                let p3 = _mm256_loadu_si256(r3.cast());
                _mm256_storeu_si256(t.cast(), _mm256_permute2x128_si256::<0x20>(p0, p1));
                _mm256_storeu_si256(t.add(32).cast(), _mm256_permute2x128_si256::<0x20>(p2, p3));
                _mm256_storeu_si256(t.add(64).cast(), _mm256_permute2x128_si256::<0x31>(p0, p1));
                _mm256_storeu_si256(t.add(96).cast(), _mm256_permute2x128_si256::<0x31>(p2, p3));

                let q0 = _mm256_loadu_si256(r0.add(32).cast());
                let q1 = _mm256_loadu_si256(r1.add(32).cast());
                let q2 = _mm256_loadu_si256(r2.add(32).cast());
                let q3 = _mm256_loadu_si256(r3.add(32).cast());
                _mm256_storeu_si256(t.add(128).cast(), _mm256_permute2x128_si256::<0x20>(q0, q1));
                _mm256_storeu_si256(t.add(160).cast(), _mm256_permute2x128_si256::<0x20>(q2, q3));
                _mm256_storeu_si256(t.add(192).cast(), _mm256_permute2x128_si256::<0x31>(q0, q1));
                _mm256_storeu_si256(t.add(224).cast(), _mm256_permute2x128_si256::<0x31>(q2, q3));
            }
            2 => {
                let r0 = l;
                let r1 = l.add(pitch);
                let r2 = l.add(2 * pitch);
                let r3 = l.add(3 * pitch);
                let a0 = _mm256_loadu_si256(r0.cast());
                let a1 = _mm256_loadu_si256(r1.cast());
                let a2 = _mm256_loadu_si256(r0.add(32).cast());
                let a3 = _mm256_loadu_si256(r1.add(32).cast());
                _mm256_storeu_si256(t.cast(), _mm256_permute2x128_si256::<0x20>(a0, a1));
                _mm256_storeu_si256(t.add(32).cast(), _mm256_permute2x128_si256::<0x31>(a0, a1));
                _mm256_storeu_si256(t.add(64).cast(), _mm256_permute2x128_si256::<0x20>(a2, a3));
                _mm256_storeu_si256(t.add(96).cast(), _mm256_permute2x128_si256::<0x31>(a2, a3));

                let b0 = _mm256_loadu_si256(r2.cast());
                let b1 = _mm256_loadu_si256(r3.cast());
                let b2 = _mm256_loadu_si256(r2.add(32).cast());
                let b3 = _mm256_loadu_si256(r3.add(32).cast());
                _mm256_storeu_si256(t.add(128).cast(), _mm256_permute2x128_si256::<0x20>(b0, b1));
                _mm256_storeu_si256(t.add(160).cast(), _mm256_permute2x128_si256::<0x31>(b0, b1));
                _mm256_storeu_si256(t.add(192).cast(), _mm256_permute2x128_si256::<0x20>(b2, b3));
                _mm256_storeu_si256(t.add(224).cast(), _mm256_permute2x128_si256::<0x31>(b2, b3));
            }
            3 => {
                for &(t_off, row) in &[(0usize, 0usize), (32, 2), (128, 4), (160, 6)] {
                    let a = _mm256_loadu_si256(l.add(row * pitch).cast());
                    let b = _mm256_loadu_si256(l.add((row + 1) * pitch).cast());
                    _mm256_storeu_si256(
                        t.add(t_off).cast(),
                        _mm256_permute2x128_si256::<0x20>(a, b),
                    );
                    _mm256_storeu_si256(
                        t.add(t_off + 64).cast(),
                        _mm256_permute2x128_si256::<0x31>(a, b),
                    );
                }
            }
            4 => {
                for pair in 0..4usize {
                    let a = _mm256_loadu_si256(l.add((2 * pair) * pitch).cast());
                    let b = _mm256_loadu_si256(l.add((2 * pair + 1) * pitch).cast());
                    _mm256_storeu_si256(
                        t.add(pair * 32).cast(),
                        _mm256_permute2x128_si256::<0x20>(a, b),
                    );
                    _mm256_storeu_si256(
                        t.add(128 + pair * 32).cast(),
                        _mm256_permute2x128_si256::<0x31>(a, b),
                    );
                }
            }
            5 => {
                for row in 0..16usize {
                    let v = _mm_loadu_si128(l.add(row * pitch).cast());
                    _mm_storeu_si128(t.add(row * 16).cast(), v);
                }
            }
            _ => {
                for &(g_base, row) in &[(0usize, 0usize), (32, 4), (128, 8), (160, 12)] {
                    let r0 = _mm_loadu_si128(l.add(row * pitch).cast());
                    let r1 = _mm_loadu_si128(l.add((row + 1) * pitch).cast());
                    let r2 = _mm_loadu_si128(l.add((row + 2) * pitch).cast());
                    let r3 = _mm_loadu_si128(l.add((row + 3) * pitch).cast());
                    let p0 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r0), r1);
                    let p1 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r2), r3);
                    _mm256_storeu_si256(t.add(g_base).cast(), _mm256_unpacklo_epi64(p0, p1));
                    _mm256_storeu_si256(t.add(g_base + 64).cast(), _mm256_unpackhi_epi64(p0, p1));
                }
            }
        }
    }
}

/// Portable scalar 256-byte micro-tile detiler (identical byte mapping to AVX2).
#[inline]
unsafe fn detile_micro_scalar(kernel_id: u8, t: *const u8, l: *mut u8, pitch: usize) {
    // SAFETY: caller guarantees `t` has 256 readable bytes and `l` has `micro_h`
    // rows spaced by `pitch`, each with `micro_row_bytes` writable bytes.
    unsafe {
        match kernel_id {
            0 => {
                for &(row, a, b) in &[(0, 0, 64), (1, 32, 96), (2, 128, 192), (3, 160, 224)] {
                    let r = l.add(row * pitch);
                    std::ptr::copy_nonoverlapping(t.add(a), r, 32);
                    std::ptr::copy_nonoverlapping(t.add(b), r.add(32), 32);
                }
            }
            1 => {
                for row in 0..4usize {
                    let r = l.add(row * pitch);
                    for col in 0..4usize {
                        std::ptr::copy_nonoverlapping(t.add(col * 64 + row * 16), r.add(col * 16), 16);
                    }
                }
            }
            2 => {
                for &(row, base) in &[(0, 0usize), (1, 16), (2, 128), (3, 144)] {
                    let r = l.add(row * pitch);
                    for col in 0..4usize {
                        std::ptr::copy_nonoverlapping(t.add(base + col * 32), r.add(col * 16), 16);
                    }
                }
            }
            3 => {
                for row in 0..8usize {
                    let r = l.add(row * pitch);
                    let base = ((row >> 2) * 128) + ((row & 3) * 16);
                    std::ptr::copy_nonoverlapping(t.add(base), r, 16);
                    std::ptr::copy_nonoverlapping(t.add(base + 64), r.add(16), 16);
                }
            }
            4 => {
                for row in 0..8usize {
                    let r = l.add(row * pitch);
                    std::ptr::copy_nonoverlapping(t.add(row * 16), r, 16);
                    std::ptr::copy_nonoverlapping(t.add(128 + row * 16), r.add(16), 16);
                }
            }
            5 => {
                for row in 0..16usize {
                    std::ptr::copy_nonoverlapping(t.add(row * 16), l.add(row * pitch), 16);
                }
            }
            _ => {
                for &(g_base, row) in &[(0usize, 0usize), (32, 4), (128, 8), (160, 12)] {
                    for &(dy, off) in &[(0usize, 0usize), (1, 16), (2, 8), (3, 24)] {
                        let r = l.add((row + dy) * pitch);
                        std::ptr::copy_nonoverlapping(t.add(g_base + off), r, 8);
                        std::ptr::copy_nonoverlapping(t.add(g_base + off + 64), r.add(8), 8);
                    }
                }
            }
        }
    }
}

/// Portable scalar 256-byte micro-tile tiler (exact inverse of `detile_micro_scalar`).
#[inline]
unsafe fn tile_micro_scalar(kernel_id: u8, l: *const u8, t: *mut u8, pitch: usize) {
    // SAFETY: caller guarantees `l` has `micro_h` readable rows spaced by `pitch`
    // and `t` points to 256 writable bytes.
    unsafe {
        match kernel_id {
            0 => {
                for &(row, a, b) in &[(0, 0, 64), (1, 32, 96), (2, 128, 192), (3, 160, 224)] {
                    let r = l.add(row * pitch);
                    std::ptr::copy_nonoverlapping(r, t.add(a), 32);
                    std::ptr::copy_nonoverlapping(r.add(32), t.add(b), 32);
                }
            }
            1 => {
                for row in 0..4usize {
                    let r = l.add(row * pitch);
                    for col in 0..4usize {
                        std::ptr::copy_nonoverlapping(r.add(col * 16), t.add(col * 64 + row * 16), 16);
                    }
                }
            }
            2 => {
                for &(row, base) in &[(0, 0usize), (1, 16), (2, 128), (3, 144)] {
                    let r = l.add(row * pitch);
                    for col in 0..4usize {
                        std::ptr::copy_nonoverlapping(r.add(col * 16), t.add(base + col * 32), 16);
                    }
                }
            }
            3 => {
                for row in 0..8usize {
                    let r = l.add(row * pitch);
                    let base = ((row >> 2) * 128) + ((row & 3) * 16);
                    std::ptr::copy_nonoverlapping(r, t.add(base), 16);
                    std::ptr::copy_nonoverlapping(r.add(16), t.add(base + 64), 16);
                }
            }
            4 => {
                for row in 0..8usize {
                    let r = l.add(row * pitch);
                    std::ptr::copy_nonoverlapping(r, t.add(row * 16), 16);
                    std::ptr::copy_nonoverlapping(r.add(16), t.add(128 + row * 16), 16);
                }
            }
            5 => {
                for row in 0..16usize {
                    std::ptr::copy_nonoverlapping(l.add(row * pitch), t.add(row * 16), 16);
                }
            }
            _ => {
                for &(g_base, row) in &[(0usize, 0usize), (32, 4), (128, 8), (160, 12)] {
                    for &(dy, off) in &[(0usize, 0usize), (1, 16), (2, 8), (3, 24)] {
                        let r = l.add((row + dy) * pitch);
                        std::ptr::copy_nonoverlapping(r, t.add(g_base + off), 8);
                        std::ptr::copy_nonoverlapping(r.add(8), t.add(g_base + off + 64), 8);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn copy_linear_rows<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    tiled_base: usize,
    linear_base: usize,
    rows: usize,
    tiled_pitch: usize,
    row_pitch: usize,
    bytes: usize,
    contiguous: bool,
) {
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    if contiguous {
        let len = bytes * rows;
        // SAFETY: `walk` validated tiled and linear buffer lengths for this subresource.
        unsafe {
            if DETILE {
                std::ptr::copy_nonoverlapping(src_ptr.add(tiled_base), dst_ptr.add(linear_base), len);
            } else {
                std::ptr::copy_nonoverlapping(src_ptr.add(linear_base), dst_ptr.add(tiled_base), len);
            }
        }
        return;
    }
    let mut t_off = tiled_base;
    let mut l_off = linear_base;
    for _ in 0..rows {
        // SAFETY: `walk` validated tiled and linear buffer lengths for every row.
        unsafe {
            if DETILE {
                std::ptr::copy_nonoverlapping(src_ptr.add(t_off), dst_ptr.add(l_off), bytes);
            } else {
                std::ptr::copy_nonoverlapping(src_ptr.add(l_off), dst_ptr.add(t_off), bytes);
            }
        }
        t_off += tiled_pitch;
        l_off += row_pitch;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn copy_linear_slices<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    tiled_slice_start: usize,
    linear_slice_start: usize,
    slice_count: usize,
    height: usize,
    slice_size: usize,
    mip_off: usize,
    tiled_pitch: usize,
    row_pitch: usize,
    depth_pitch: usize,
    bytes: usize,
    contiguous: bool,
) {
    for z in 0..slice_count {
        let tiled_base = (tiled_slice_start + z) * slice_size + mip_off;
        let linear_base = (linear_slice_start + z) * depth_pitch;
        copy_linear_rows::<DETILE>(
            src,
            dst,
            tiled_base,
            linear_base,
            height,
            tiled_pitch,
            row_pitch,
            bytes,
            contiguous,
        );
    }
}

/// Unchecked fixed-size contiguous run copy (`N` = 8, 16, or 32 bytes).
///
/// # Safety
/// Every `(tiled_row + t_off, linear_row + l_off, N)` must lie inside `src`/`dst`.
#[inline]
unsafe fn copy_runs_fixed_unchecked<const N: usize, const DETILE: bool>(
    src: *const u8,
    dst: *mut u8,
    runs: &[(usize, usize, usize)],
    tiled_row: usize,
    linear_row: usize,
) {
    for &(tiled, linear, _) in runs {
        // SAFETY: caller validated bounds for every run.
        unsafe {
            if DETILE {
                std::ptr::copy_nonoverlapping(
                    src.add(tiled_row + tiled),
                    dst.add(linear_row + linear),
                    N,
                );
            } else {
                std::ptr::copy_nonoverlapping(
                    src.add(linear_row + linear),
                    dst.add(tiled_row + tiled),
                    N,
                );
            }
        }
    }
}

/// Unchecked variable-length contiguous run copy.
///
/// # Safety
/// Every `(tiled_row + t_off, linear_row + l_off, len)` must lie inside `src`/`dst`.
#[inline]
unsafe fn copy_runs_var_unchecked<const DETILE: bool>(
    src: *const u8,
    dst: *mut u8,
    runs: &[(usize, usize, usize)],
    tiled_row: usize,
    linear_row: usize,
) {
    for &(tiled, linear, len) in runs {
        // SAFETY: caller validated bounds for every run.
        unsafe {
            if DETILE {
                std::ptr::copy_nonoverlapping(
                    src.add(tiled_row + tiled),
                    dst.add(linear_row + linear),
                    len,
                );
            } else {
                std::ptr::copy_nonoverlapping(
                    src.add(linear_row + linear),
                    dst.add(tiled_row + tiled),
                    len,
                );
            }
        }
    }
}

/// What a DXGI format stores per element: bytes, texels per element side
/// (4 for block compression), and whether its stencil is a second plane
/// (the GPU keeps depth and stencil apart).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub bytes: u32,
    pub block: u32,
    pub stencil: bool,
}

/// By DXGI format number. `None` for 96-bit, 1-bit, packed 4:2:2 and video
/// formats.
///
/// shortcut: those formats have no layout here; add them when a title uses
/// one.
pub fn format(dxgi: u32) -> Option<Format> {
    let (bytes, block, stencil) = match dxgi {
        1..=4 => (16, 1, false),
        9..=18 => (8, 1, false),
        19..=22 | 44..=47 => (4, 1, true),
        23..=43 | 67 | 87..=93 | 116 | 117 => (4, 1, false),
        48..=59 | 85 | 86 | 115 => (2, 1, false),
        118..=120 => (2, 1, true),
        60..=65 => (1, 1, false),
        70..=72 | 79..=81 => (8, 4, false),
        73..=78 | 82..=84 | 94..=99 => (16, 4, false),
        _ => return None,
    };
    Some(Format {
        bytes,
        block,
        stencil,
    })
}

/// A texture as the console allocates it: a D3D12-style description with
/// a swizzle mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth_or_array: u32,
    /// 0: the full chain.
    pub mips: u32,
    /// DXGI format number.
    pub format: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// From the start of the texture.
    pub offset: u64,
    pub stencil: bool,
    pub layout: Layout,
}

/// Every data plane of a texture (depth, then stencil), placed one after
/// the other.
///
/// shortcut: no compression metadata planes (HTILE, CMASK, FMASK, DCC);
/// the console adds them to render targets and depth buffers unless the
/// description denies them, so those are smaller here than on the console.
/// The host GPU renders them, so nothing reads that memory; add the planes
/// if a title sizes a pool from console sizes and runs out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Texture {
    pub planes: Vec<Plane>,
    pub size: u64,
    pub alignment: u64,
}

impl Texture {
    pub fn new(desc: &TextureDesc) -> Result<Texture, Error> {
        let f = format(desc.format).ok_or(Error::Invalid)?;
        let depth3d = if desc.dimension == Dimension::Tex3d {
            desc.depth_or_array
        } else {
            1
        };
        let mips = match desc.mips {
            0 => 32 - desc.width.max(desc.height).max(depth3d).max(1).leading_zeros(),
            n => n,
        };
        let plane = |bytes| Desc {
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth: desc.depth_or_array,
            mips,
            element_bytes: bytes,
            block: f.block,
            samples: desc.samples.max(1),
            swizzle: desc.swizzle,
        };
        let mut planes = Vec::with_capacity(if f.stencil { 2 } else { 1 });
        planes.push(Plane {
            offset: 0,
            stencil: false,
            layout: Layout::new(&plane(f.bytes))?,
        });
        if f.stencil {
            let layout = Layout::new(&plane(1))?;
            let offset = planes[0].layout.size.next_multiple_of(layout.alignment);
            planes.push(Plane {
                offset,
                stencil: true,
                layout,
            });
        }
        let last = &planes[planes.len() - 1];
        let size = last.offset + last.layout.size;
        let alignment = planes.iter().map(|p| p.layout.alignment).max().unwrap_or(1);
        Ok(Texture {
            planes,
            size,
            alignment,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(w: u32, h: u32, mips: u32, bpe: u32, swizzle: Swizzle) -> Desc {
        Desc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth: 1,
            mips,
            element_bytes: bpe,
            block: 1,
            samples: 1,
            swizzle,
        }
    }

    #[test]
    fn linear_layouts_require_one_sample() {
        let linear = desc(256, 256, 1, 4, Swizzle::LINEAR);
        let single = Layout::new(&linear).unwrap();
        assert!(single.addressable());
        assert_eq!(single.size, 256 * 256 * 4);

        for samples in [2, 4, 8] {
            let multisampled = Desc { samples, ..linear };
            assert_eq!(Layout::new(&multisampled), Err(Error::Invalid));

            let tiled = Layout::new(&Desc {
                swizzle: Swizzle::SW_64KB_R_X,
                ..multisampled
            })
            .unwrap();
            assert_eq!(tiled.size, single.size * u64::from(samples));
        }
    }

    /// Sizes past the hardware's 16384 texels per side are refused instead
    /// of overflowing the size arithmetic (found by random-input testing).
    #[test]
    fn extents_past_the_hardware_limit_are_invalid() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_64KB_D_X] {
            let largest = Layout::new(&desc(MAX_EXTENT, MAX_EXTENT, 15, 16, swizzle)).unwrap();
            assert!(largest.size >= u64::from(MAX_EXTENT) * u64::from(MAX_EXTENT) * 16);
            for (w, h) in [
                (MAX_EXTENT + 1, 1),
                (1, MAX_EXTENT + 1),
                (u32::MAX, u32::MAX),
            ] {
                let result = Layout::new(&desc(w, h, 1, 16, swizzle));
                assert_eq!(result, Err(Error::Invalid), "{w}x{h}");
            }
            let mut deep = desc(1, 1, 1, 16, swizzle);
            deep.depth = u32::MAX;
            assert_eq!(Layout::new(&deep), Err(Error::Invalid));
        }
    }

    #[test]
    fn blocks_hold_their_size_in_elements() {
        for log2 in [8u32, 12, 16] {
            let swizzle = match log2 {
                8 => Swizzle::SW_256B_S,
                12 => Swizzle::SW_4KB_S,
                _ => Swizzle::SW_64KB_D,
            };
            for e in 0..5 {
                let l = Layout::new(&desc(1, 1, 1, 1 << e, swizzle)).unwrap();
                let [w, h, d] = l.block;
                assert_eq!(u64::from(w * h * d) << e, 1 << log2, "{log2} {e}");
                // The pattern covers exactly the block's coordinates.
                assert_eq!(l.pattern[0].len() as u32, w);
                assert_eq!(l.pattern[1].len() as u32, h);
            }
        }
        // 64 KiB, 16-byte elements: 64x64 (a 256x256 BC7 texture).
        let l = Layout::new(&desc(64, 64, 1, 16, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.block, [64, 64, 1]);
        assert_eq!((l.size, l.alignment), (65536, 65536));
    }

    /// Every element of every mip and slice lands on its own address, inside
    /// the texture, and tiling then detiling gives the rows back.
    #[test]
    fn addresses_are_a_bijection_and_copies_round_trip() {
        let cases = [
            desc(64, 64, 7, 16, Swizzle::SW_64KB_D),
            desc(100, 60, 7, 4, Swizzle::SW_64KB_D),
            desc(250, 175, 8, 8, Swizzle::SW_4KB_S),
            desc(33, 17, 6, 1, Swizzle::SW_4KB_D),
            desc(40, 9, 3, 2, Swizzle::SW_64KB_S),
            desc(30, 20, 5, 4, Swizzle::LINEAR),
            desc(83, 31, 6, 1, Swizzle::SW_256B_S),
            Desc {
                block: 4,
                ..desc(109, 71, 6, 16, Swizzle::SW_256B_D)
            },
            Desc {
                depth: 3,
                ..desc(70, 70, 4, 16, Swizzle::SW_4KB_S)
            },
            Desc {
                dimension: Dimension::Tex3d,
                depth: 16,
                ..desc(64, 32, 7, 4, Swizzle::SW_4KB_S)
            },
        ];
        for d in cases {
            let l = Layout::new(&d).unwrap();
            let mut seen = vec![false; l.size as usize];
            let mut tiled = vec![0u8; l.size as usize];
            let n = d.element_bytes as usize;
            let slices = if d.dimension == Dimension::Tex3d { 1 } else { d.depth };
            for slice in 0..slices {
                for mip in 0..d.mips {
                    let m = l.mips[mip as usize];
                    let active = m.width as usize * n;
                    let row = active + 13;
                    let plane = row * m.height as usize + 11;
                    let linear: Vec<u8> = (0..plane * m.depth as usize)
                        .map(|i| (i * 7 + mip as usize * 13 + slice as usize) as u8)
                        .collect();
                    l.tile(&mut tiled, mip, slice, &linear, row, plane).unwrap();
                    let mut back = vec![0xcc; linear.len()];
                    l.detile(&tiled, mip, slice, &mut back, row, plane).unwrap();
                    for z in 0..m.depth {
                        let base = z as usize * plane;
                        for y in 0..m.height {
                            let start = base + y as usize * row;
                            assert_eq!(back[start..start + active], linear[start..start + active]);
                            assert!(back[start + active..start + row].iter().all(|&b| b == 0xcc));
                            for x in 0..m.width {
                                let at = l.offset(mip, x, y, slice + z).unwrap() as usize;
                                let source = start + x as usize * n;
                                assert_eq!(tiled[at..at + n], linear[source..source + n]);
                                assert!(at + n <= seen.len(), "{d:?} mip {mip} outside");
                                assert!(at.is_multiple_of(n));
                                assert!(!seen[at], "{d:?} mip {mip} ({x},{y},{z}) twice");
                                seen[at] = true;
                            }
                        }
                        assert!(back[base + plane - 11..base + plane].iter().all(|&b| b == 0xcc));
                    }
                }
            }
        }
    }

    #[test]
    fn tiled_chunks_match_element_offsets_with_odd_row_pitches() {
        for swizzle in [
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ] {
            for n in [1, 2, 4, 8, 16] {
                let l = Layout::new(&Desc {
                    depth: 2,
                    ..desc(73, 39, 7, n, swizzle)
                })
                .unwrap();
                let n = n as usize;
                let tiled: Vec<_> = (0..l.size)
                    .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8)
                    .collect();
                let mut retiled = vec![0xbb; tiled.len()];
                let mut expected_tiled = retiled.clone();
                for slice in 0..l.slices {
                    for (mip, m) in l.mips.iter().enumerate() {
                        let mip = mip as u32;
                        let bytes = m.width as usize * n;
                        let pitch = bytes + 3;
                        // Keep padding between rows, with exactly the active
                        // bytes in the last row.
                        let len = (m.height as usize - 1) * pitch + bytes;
                        let mut linear = vec![0xcc; len];
                        let mut expected = linear.clone();
                        for y in 0..m.height {
                            for x in 0..m.width {
                                let src = l.offset(mip, x, y, slice).unwrap() as usize;
                                let dst = y as usize * pitch + x as usize * n;
                                expected[dst..][..n].copy_from_slice(&tiled[src..][..n]);
                                expected_tiled[src..][..n].copy_from_slice(&tiled[src..][..n]);
                            }
                        }
                        l.detile(&tiled, mip, slice, &mut linear, pitch, len)
                            .unwrap();
                        assert_eq!(linear, expected, "{swizzle:?} {n} mip {mip} slice {slice}");
                        l.tile(&mut retiled, mip, slice, &expected, pitch, len)
                            .unwrap();
                    }
                }
                assert_eq!(retiled, expected_tiled, "{swizzle:?} {n}");
            }
        }
    }

    /// Hand-checked: in a 64 KiB `D` block of 4-byte elements, x bits go to
    /// address bits 2, 3, 6, 9, 11, 13, 15 and y bits to 4, 5, 7, 8, 10, 12,
    /// 14; a 4 KiB `S` block of 16-byte elements is 16x16 with y first.
    #[test]
    fn hand_checked_addresses() {
        let l = Layout::new(&desc(128, 128, 1, 4, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 2));
        assert_eq!(l.offset(0, 4, 0, 0), Ok(1 << 6));
        assert_eq!(l.offset(0, 0, 4, 0), Ok(1 << 7));
        assert_eq!(l.offset(0, 0, 8, 0), Ok(1 << 8));
        assert_eq!(l.offset(0, 64, 64, 0), Ok((1 << 15) | (1 << 14)));
        let l = Layout::new(&desc(32, 32, 1, 16, Swizzle::SW_4KB_S)).unwrap();
        assert_eq!(l.block, [16, 16, 1]);
        assert_eq!(l.offset(0, 0, 1, 0), Ok(1 << 4));
        assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 6));
        // Blocks row by row: (16, 0) is the second block, (0, 16) the third.
        assert_eq!(l.offset(0, 16, 0, 0), Ok(4096));
        assert_eq!(l.offset(0, 0, 16, 0), Ok(8192));
    }

    #[test]
    fn layouts_share_identical_swizzle_tables() {
        for (swizzle, kind, dimension, block_log2) in [
            (Swizzle::SW_256B_S, 0, Dimension::Tex2d, 8),
            (Swizzle::SW_256B_D, 1, Dimension::Tex2d, 8),
            (Swizzle::SW_4KB_S, 0, Dimension::Tex2d, 12),
            (Swizzle::SW_4KB_D, 1, Dimension::Tex2d, 12),
            (Swizzle::SW_64KB_S, 0, Dimension::Tex2d, 16),
            (Swizzle::SW_64KB_D, 1, Dimension::Tex2d, 16),
            (Swizzle::SW_4KB_S, 2, Dimension::Tex3d, 12),
            (Swizzle::SW_64KB_S, 2, Dimension::Tex3d, 16),
        ] {
            for element_log2 in 0..5 {
                let d = Desc {
                    dimension,
                    depth: 8,
                    ..desc(128, 96, 7, 1 << element_log2, swizzle)
                };
                let first = Layout::new(&d).unwrap();
                let second = Layout::new(&Desc {
                    width: 32,
                    height: 24,
                    mips: 3,
                    depth: 1,
                    ..d
                })
                .unwrap();
                let expected = pattern(kind, element_log2, block_log2).map(|bits| spread(&bits));
                assert_eq!(first.pattern, &expected);
                assert!(std::ptr::eq(first.pattern, second.pattern));
                assert!(std::ptr::eq(first.pattern, first.clone().pattern));
            }
        }
    }

    /// A 256x256 BC7 chain in 64 KiB `D`: one tail block holding mips 1-8,
    /// then mip 0; mip 1 sits at x = 32 elements, 32 KiB into the tail.
    #[test]
    fn mip_tail_comes_first() {
        let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.first_tail_mip, 1);
        assert_eq!(l.size, 2 * 65536);
        assert_eq!(l.mips[0].offset, 65536);
        assert_eq!(
            l.mips[1].tail,
            Some(Tail {
                offset: 32768,
                x: 32,
                y: 0
            })
        );
        assert_eq!(l.offset(1, 0, 0, 0), Ok(32768));
        // 4 KiB blocks hold fewer tail mips: 16x16 BC7 mips stay outside.
        let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_4KB_S)).unwrap();
        assert_eq!(l.first_tail_mip, 3);
        assert_eq!(l.mips[2].offset, 4096);
        assert_eq!(l.mips[1].offset, 8192);
        assert_eq!(l.mips[0].offset, 8192 + 16384);
    }

    /// A volume deeper than its block keeps its whole chain in the tail when
    /// every mip's width and height fit it (addrlib's `mipChainInTail`): each
    /// depth slab has its own tail block, holding that slab's slices of
    /// every mip. 16x16x64 in 64 KiB `S` blocks of 32x32x16 is four slabs
    /// of one block; mip 1's 32 slices span the first two. Addresses from
    /// addrlib, as in [`layouts_match_addrlib`].
    #[test]
    fn deep_volumes_keep_their_chain_in_each_slabs_tail() {
        let l = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 64,
            ..desc(16, 16, 4, 4, Swizzle::SW_64KB_S)
        })
        .unwrap();
        assert_eq!(l.block, [32, 32, 16]);
        assert_eq!((l.first_tail_mip, l.size), (0, 4 * 65536));
        for (mip, x, y, z, address) in [
            (0, 0, 0, 0, 32768),
            (0, 0, 0, 15, 42128),
            (0, 0, 0, 16, 65536 + 32768),
            (0, 15, 15, 63, 3 * 65536 + 49148),
            (1, 0, 0, 0, 16384),
            (1, 0, 0, 16, 65536 + 16384),
            (1, 0, 0, 31, 65536 + 25744),
            (2, 0, 0, 0, 4096),
            (3, 1, 1, 7, 3740),
        ] {
            let at = l.offset(mip, x, y, z);
            assert_eq!(at, Ok(address), "mip {mip} ({x},{y},{z})");
        }
    }

    /// Layouts as AMD's addrlib computes them (Mesa `src/amd/addrlib` at ed09d38,
    /// `Addr2ComputeSurfaceInfo` and `Addr2ComputeSurfaceAddrFromCoord`,
    /// Navi 21 settings, no pipe-bank XOR): its surface size, its first mip
    /// in the tail (`mipChainInTail` is 0; linear has no tail) and an
    /// FNV-1a hash of the address of every element (mips in order, then
    /// slices, rows and columns; 8 little-endian bytes each). Element sizes
    /// 1-16 bytes, block compression, arrays, mip tails and deep volumes, in
    /// every mode [`Layout::offset`] addresses.
    #[test]
    fn layouts_match_addrlib() {
        use Dimension::{Tex1d, Tex2d, Tex3d};
        #[rustfmt::skip]
        let cases = [
            // mode, dimension, element bytes, texels per element side,
            // [width, height, depth or array], mips,
            //     (size, first tail mip, hash)
            (Swizzle::SW_256B_S, Tex2d, 1, 1, [83, 31, 1], 6,
                (5120, 6, 0x435e_9cad_96ff_dd81)),
            (Swizzle::SW_256B_D, Tex2d, 16, 4, [109, 71, 1], 6,
                (13824, 6, 0xbc2b_b84f_c528_7cb3)),
            (Swizzle::SW_4KB_S, Tex2d, 8, 1, [250, 175, 1], 8,
                (495616, 4, 0x1e87_7240_4dcd_c56e)),
            (Swizzle::SW_4KB_S, Tex2d, 16, 1, [70, 70, 3], 4,
                (479232, 4, 0xf948_6d1d_511c_d75c)),
            (Swizzle::SW_4KB_D, Tex2d, 1, 1, [33, 17, 1], 6,
                (8192, 1, 0xaae1_0e3f_15a1_892e)),
            (Swizzle::SW_64KB_S, Tex2d, 2, 1, [40, 9, 1], 3,
                (65536, 0, 0xf7a3_7fe6_41c2_d565)),
            (Swizzle::SW_64KB_S, Tex2d, 4, 1, [100, 60, 6], 7,
                (786432, 1, 0xe6b7_50a0_b65e_09a3)),
            (Swizzle::SW_64KB_S, Tex2d, 8, 1, [65, 33, 1], 7,
                (131072, 1, 0xdf0a_7ddb_9b93_41ee)),
            (Swizzle::SW_64KB_D, Tex2d, 16, 4, [256, 256, 1], 9,
                (131072, 1, 0xe569_7630_03d8_3e28)),
            (Swizzle::SW_64KB_D, Tex2d, 4, 1, [100, 60, 1], 7,
                (131072, 1, 0xb1db_1641_adaf_77a6)),
            (Swizzle::SW_64KB_D, Tex2d, 1, 1, [255, 129, 2], 8,
                (262144, 1, 0xd706_42f5_9a01_5115)),
            (Swizzle::LINEAR, Tex2d, 4, 1, [30, 20, 1], 5,
                (10240, 5, 0x819a_9c12_81e6_40f2)),
            (Swizzle::LINEAR, Tex2d, 2, 1, [17, 9, 3], 5,
                (15360, 5, 0xbf1a_74f1_7803_df62)),
            (Swizzle::LINEAR, Tex1d, 4, 1, [1000, 1, 1], 10,
                (9216, 10, 0xd37e_f9ac_a5de_cab4)),
            (Swizzle::SW_4KB_S, Tex3d, 4, 1, [64, 32, 16], 7,
                (188416, 3, 0xf06b_d42a_7183_90e6)),
            (Swizzle::SW_4KB_S, Tex3d, 4, 1, [4, 4, 16], 5,
                (8192, 0, 0xbf87_001b_ad72_d375)),
            (Swizzle::SW_4KB_S, Tex3d, 1, 1, [1, 1, 17], 2,
                (8192, 0, 0xcdf4_4ee3_33e5_e03d)),
            (Swizzle::SW_64KB_S, Tex3d, 4, 1, [16, 16, 64], 4,
                (262144, 0, 0x5d1a_a7af_c371_e8e5)),
            (Swizzle::SW_64KB_S, Tex3d, 1, 1, [8, 8, 128], 4,
                (262144, 0, 0x8fec_f010_6542_6225)),
            (Swizzle::SW_64KB_S, Tex3d, 16, 1, [33, 17, 40], 6,
                (1966080, 3, 0xec9c_fd44_b89c_2fd5)),
            (Swizzle::LINEAR, Tex3d, 4, 1, [9, 7, 5], 3,
                (16640, 3, 0x6d5b_351d_4a3d_7b5a)),
        ];
        for (swizzle, dimension, element_bytes, block, extent, mips, expected) in cases {
            let [width, height, depth] = extent;
            let d = Desc {
                dimension,
                width,
                height,
                depth,
                mips,
                element_bytes,
                block,
                samples: 1,
                swizzle,
            };
            let l = Layout::new(&d).unwrap();
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for (mip, m) in (0..).zip(&l.mips) {
                let slices = if dimension == Tex3d { m.depth } else { depth };
                for z in 0..slices {
                    for y in 0..m.height {
                        for x in 0..m.width {
                            for byte in l.offset(mip, x, y, z).unwrap().to_le_bytes() {
                                h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                            }
                        }
                    }
                }
            }
            assert_eq!((l.size, l.first_tail_mip, h), expected, "{d:?}");
        }
    }

    /// The smaller mips lie first: they are read from the memory that holds
    /// them alone, as from the whole texture's.
    #[test]
    fn smaller_mips_need_only_the_start_of_the_texture() {
        for swizzle in [Swizzle::SW_4KB_S, Swizzle(9)] {
            let l = Layout::new(&Desc { block: 4, ..desc(1024, 1024, 9, 8, swizzle) }).unwrap();
            assert_eq!(l.bytes_from(0), l.size);
            let needs: Vec<u64> = (0..9).map(|mip| l.bytes_from(mip)).collect();
            assert!(needs.windows(2).all(|w| w[0] >= w[1]), "{needs:?}");
            assert!(needs[3] * 4 < l.size, "{needs:?}");
            let tiled: Vec<u8> = (0..l.size).map(|i| ((i * 7) >> 3) as u8).collect();
            for mip in 1..9 {
                let m = l.mips[mip as usize];
                let pitch = m.width as usize * 8;
                let read = |tiled: &[u8]| {
                    let mut linear = vec![0; pitch * m.height as usize];
                    l.detile(tiled, mip, 0, &mut linear, pitch, pitch * m.height as usize).map(|()| linear)
                };
                let len = l.bytes_from(mip) as usize;
                assert_eq!(read(&tiled[..len]), read(&tiled));
                assert_eq!(read(&tiled[..len - 1]), Err(Error::TooSmall));
            }
        }
        // Slices each hold their chain: the whole texture.
        let l = Layout::new(&Desc { depth: 2, block: 4, ..desc(1024, 1024, 9, 8, Swizzle::SW_4KB_S) }).unwrap();
        assert_eq!(l.bytes_from(4), l.size);
    }

    #[test]
    fn depth_stencil_is_two_planes() {
        let t = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 1920,
            height: 1080,
            depth_or_array: 1,
            mips: 1,
            format: 20,
            samples: 1,
            swizzle: Swizzle::SW_64KB_Z_X,
        })
        .unwrap();
        assert_eq!(t.planes.len(), 2);
        // 4-byte depth in 128x128 blocks, 1-byte stencil in 256x256 blocks.
        assert_eq!(t.planes[0].layout.size, 1920 * 1152 * 4);
        assert_eq!(t.planes[1].offset, t.planes[0].layout.size);
        assert_eq!(t.planes[1].layout.size, 2048 * 1280);
        assert!(!t.planes[0].layout.addressable());
    }

    #[test]
    fn texture_copies_reject_overflowing_pitches() {
        let layout = Layout::new(&desc(4, 2, 1, 4, Swizzle::LINEAR)).unwrap();
        let mut tiled = vec![0; layout.size as usize];
        let mut linear = [0; 32];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, usize::MAX, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(
            layout.tile(&mut tiled, 0, 0, &linear, usize::MAX, 0),
            Err(Error::TooSmall)
        );
    }

    fn volume_pitch_layout(swizzle: Swizzle) -> Layout {
        Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 2,
            ..desc(4, 2, 1, 4, swizzle)
        })
        .unwrap()
    }

    #[test]
    fn depth_pitch_rejects_overlapping_detile() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);
            let tiled = vec![0x42; l.size as usize];
            let mut linear = [0xcc; 72];

            for pitch in [0, 16, 35] {
                assert_eq!(
                    l.detile(&tiled, 0, 0, &mut linear, 20, pitch),
                    Err(Error::TooSmall),
                    "{swizzle:?}, pitch {pitch}"
                );

                assert_eq!(linear, [0xcc; 72]);
            }
        }
    }

    #[test]
    fn depth_pitch_rejects_overlapping_tile() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);
            let mut tiled = vec![0xcc; l.size as usize];
            let linear = [0x42; 72];

            for pitch in [0, 16, 35] {
                assert_eq!(
                    l.tile(&mut tiled, 0, 0, &linear, 20, pitch),
                    Err(Error::TooSmall),
                    "{swizzle:?}, pitch {pitch}"
                );

                assert!(tiled.iter().all(|&b| b == 0xcc));
            }
        }
    }

    #[test]
    fn depth_pitch_accepts_exact_and_padded_slices() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);

            for pitch in [36usize, 40, 64] {
                let len = pitch + 36;
                let mut tiled = vec![0; l.size as usize];

                let linear: Vec<u8> = (0..len).map(|i| i as u8).collect();

                let mut back = vec![0xcc; len];

                l.tile(&mut tiled, 0, 0, &linear, 20, pitch).unwrap();

                l.detile(&tiled, 0, 0, &mut back, 20, pitch).unwrap();

                for z in 0..2 {
                    for y in 0..2 {
                        let start = z * pitch + y * 20;

                        assert_eq!(back[start..start + 16], linear[start..start + 16]);
                    }
                }
            }
        }
    }

    #[test]
    fn volume_copy_rejects_overflowing_depth_pitch() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 3,
            ..desc(4, 2, 1, 4, Swizzle::LINEAR)
        })
        .unwrap();
        let tiled = vec![0; layout.size as usize];
        let mut linear = [0; 96];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, 16, usize::MAX),
            Err(Error::TooSmall)
        );
    }

    #[test]
    fn bad_descriptions_and_buffers_are_refused() {
        assert_eq!(
            Layout::new(&desc(0, 4, 1, 4, Swizzle::SW_4KB_S)),
            Err(Error::Invalid)
        );
        assert_eq!(
            Layout::new(&desc(4, 4, 1, 12, Swizzle::SW_4KB_S)),
            Err(Error::Invalid)
        );
        assert_eq!(
            Layout::new(&desc(4, 4, 1, 4, Swizzle(3))),
            Err(Error::Invalid)
        );
        let l = Layout::new(&desc(64, 64, 1, 4, Swizzle::SW_4KB_S)).unwrap();
        let mut out = vec![0; 64 * 64 * 4];
        assert_eq!(
            l.detile(&[0; 100], 0, 0, &mut out, 256, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(l.offset(0, 64, 0, 0), Err(Error::Invalid));
    }

    /// Throughput benchmark of `detile` and `tile` on realistic 1K–4K textures:
    /// `cargo test --release -p victory-formats texture_detile_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_detile_throughput() {
        let cases = [
            ("4K BC7 64KB_D", 4096, 4096, 16, 4, Swizzle::SW_64KB_D, 1),
            ("4K BC7 64KB_S", 4096, 4096, 16, 4, Swizzle::SW_64KB_S, 1),
            ("4K BC1 64KB_D", 4096, 4096, 8, 4, Swizzle::SW_64KB_D, 1),
            ("4K BC1 64KB_S", 4096, 4096, 8, 4, Swizzle::SW_64KB_S, 1),
            ("2K BC7 64KB_D", 2048, 2048, 16, 4, Swizzle::SW_64KB_D, 1),
            ("1K RGBA8 64KB_D", 1024, 1024, 4, 1, Swizzle::SW_64KB_D, 1),
            ("1K RGBA8 64KB_S", 1024, 1024, 4, 1, Swizzle::SW_64KB_S, 1),
            ("1K R8 64KB_D", 1024, 1024, 1, 1, Swizzle::SW_64KB_D, 1),
            ("1K R8 64KB_S", 1024, 1024, 1, 1, Swizzle::SW_64KB_S, 1),
            ("4K BC7 chain D", 4096, 4096, 16, 4, Swizzle::SW_64KB_D, 13),
        ];
        for (name, w, h, bpe, block, swizzle, mips) in cases {
            let l = Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width: w,
                height: h,
                depth: 1,
                mips,
                element_bytes: bpe,
                block,
                samples: 1,
                swizzle,
            })
            .unwrap();
            let mut tiled: Vec<u8> = (0..l.size as usize)
                .map(|i| (i.wrapping_mul(37) >> 3) as u8)
                .collect();
            let m0 = l.mips[0];
            let pitch0 = (m0.width as usize * bpe as usize).next_multiple_of(256);
            let mut linear = vec![0u8; pitch0 * m0.height as usize];
            let total_bytes: usize = l
                .mips
                .iter()
                .map(|m| m.width as usize * m.height as usize * bpe as usize)
                .sum();
            let runs = if total_bytes >= 8 << 20 { 20 } else { 80 };

            // Warmup
            for mip in 0..mips {
                let m = l.mips[mip as usize];
                let pitch = (m.width as usize * bpe as usize).next_multiple_of(256);
                let len = pitch * m.height as usize;
                l.detile(&tiled, mip, 0, &mut linear[..len], pitch, len).unwrap();
            }

            let t0 = std::time::Instant::now();
            for _ in 0..runs {
                for mip in 0..mips {
                    let m = l.mips[mip as usize];
                    let pitch = (m.width as usize * bpe as usize).next_multiple_of(256);
                    let len = pitch * m.height as usize;
                    l.detile(
                        std::hint::black_box(&tiled),
                        mip,
                        0,
                        &mut linear[..len],
                        pitch,
                        len,
                    )
                    .unwrap();
                }
            }
            let detile_s = t0.elapsed().as_secs_f64() / runs as f64;

            let t1 = std::time::Instant::now();
            for _ in 0..runs {
                for mip in 0..mips {
                    let m = l.mips[mip as usize];
                    let pitch = (m.width as usize * bpe as usize).next_multiple_of(256);
                    let len = pitch * m.height as usize;
                    l.tile(
                        &mut tiled,
                        mip,
                        0,
                        std::hint::black_box(&linear[..len]),
                        pitch,
                        len,
                    )
                    .unwrap();
                }
            }
            let tile_s = t1.elapsed().as_secs_f64() / runs as f64;

            println!(
                "{name:18} detile: {:7.1} MB/s ({:6.2} ms) | tile: {:7.1} MB/s ({:6.2} ms)",
                total_bytes as f64 / detile_s / 1e6,
                detile_s * 1e3,
                total_bytes as f64 / tile_s / 1e6,
                tile_s * 1e3,
            );
            if mips == 1 && total_bytes >= 8 << 20 {
                let tp0 = std::time::Instant::now();
                for _ in 0..runs {
                    l.detile_parallel(
                        std::hint::black_box(&tiled),
                        0,
                        0,
                        &mut linear[..pitch0 * m0.height as usize],
                        pitch0,
                        pitch0 * m0.height as usize,
                        8,
                    )
                    .unwrap();
                }
                let p_detile_s = tp0.elapsed().as_secs_f64() / runs as f64;
                let tp1 = std::time::Instant::now();
                for _ in 0..runs {
                    l.tile_parallel(
                        &mut tiled,
                        0,
                        0,
                        std::hint::black_box(&linear[..pitch0 * m0.height as usize]),
                        pitch0,
                        pitch0 * m0.height as usize,
                        8,
                    )
                    .unwrap();
                }
                let p_tile_s = tp1.elapsed().as_secs_f64() / runs as f64;
                println!(
                    "{name:18} par(8): {:7.1} MB/s ({:6.2} ms) | tile: {:7.1} MB/s ({:6.2} ms)",
                    total_bytes as f64 / p_detile_s / 1e6,
                    p_detile_s * 1e3,
                    total_bytes as f64 / p_tile_s / 1e6,
                    p_tile_s * 1e3,
                );
            }
        }

        // 3D Thick volume benchmarks (comparing new AVX2 256B micro-tile kernels vs fallback).
        for (name, w, h, d, bpe, swizzle, runs) in [
            ("3D 128x128x64 RGBA8 S", 128u32, 128, 64, 4u32, Swizzle::SW_64KB_S, 20),
            ("3D 256x256x64 RGBA8 S", 256, 256, 64, 4, Swizzle::SW_64KB_S, 10),
            ("3D 128x128x64 R8 S", 128, 128, 64, 1, Swizzle::SW_64KB_S, 20),
            ("3D 64x64x64 BC7 16B S", 64, 64, 64, 16, Swizzle::SW_64KB_S, 20),
        ] {
            let l = Layout::new(&Desc {
                dimension: Dimension::Tex3d,
                width: w,
                height: h,
                depth: d,
                mips: 1,
                element_bytes: bpe,
                block: 1,
                samples: 1,
                swizzle,
            })
            .unwrap();
            let m = l.mips[0];
            let pitch = (m.width as usize * bpe as usize).next_multiple_of(256);
            let plane = pitch * m.height as usize;
            let total = plane * m.depth as usize;
            let active = m.width as usize * m.height as usize * m.depth as usize * bpe as usize;
            let mut tiled = vec![0x7au8; l.size as usize];
            let mut linear = vec![0x3cu8; total];

            // Warm up + measure fast AVX2 3D thick detile & tile.
            l.detile(&tiled, 0, 0, &mut linear, pitch, plane).unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..runs {
                l.detile(std::hint::black_box(&tiled), 0, 0, &mut linear, pitch, plane)
                    .unwrap();
            }
            let detile_s = t0.elapsed().as_secs_f64() / runs as f64;
            let t1 = std::time::Instant::now();
            for _ in 0..runs {
                l.tile(&mut tiled, 0, 0, std::hint::black_box(&linear), pitch, plane)
                    .unwrap();
            }
            let tile_s = t1.elapsed().as_secs_f64() / runs as f64;
            // Compare against the Wave 1 row-run fallback (`walk_rows_range_z`).
            let tf0 = std::time::Instant::now();
            for _ in 0..runs {
                l.walk_rows_range_z::<true>(
                    std::hint::black_box(&tiled),
                    &mut linear,
                    &m,
                    0,
                    0..m.depth,
                    pitch,
                    plane,
                    0..m.height,
                );
            }
            let ref_detile_s = tf0.elapsed().as_secs_f64() / runs as f64;
            println!(
                "{name:22} detile: {:7.1} MB/s (ref {:6.1}, {:4.1}x) | tile: {:7.1} MB/s",
                active as f64 / detile_s / 1e6,
                active as f64 / ref_detile_s / 1e6,
                ref_detile_s / detile_s,
                active as f64 / tile_s / 1e6,
            );
            if active >= 12 << 20 {
                let tp0 = std::time::Instant::now();
                for _ in 0..runs {
                    l.detile_parallel(std::hint::black_box(&tiled), 0, 0, &mut linear, pitch, plane, 8)
                        .unwrap();
                }
                let pd_s = tp0.elapsed().as_secs_f64() / runs as f64;
                let tp1 = std::time::Instant::now();
                for _ in 0..runs {
                    l.tile_parallel(&mut tiled, 0, 0, std::hint::black_box(&linear), pitch, plane, 8)
                        .unwrap();
                }
                let pt_s = tp1.elapsed().as_secs_f64() / runs as f64;
                println!(
                    "{name:22} par(8): {:7.1} MB/s ({:5.2} ms) | tile: {:7.1} MB/s ({:5.2} ms)",
                    active as f64 / pd_s / 1e6,
                    pd_s * 1e3,
                    active as f64 / pt_s / 1e6,
                    pt_s * 1e3,
                );
            }
        }

        // Linear, 1D, odd-edge 1080p, and 3D Thick mip-tail benchmarks.
        for (name, d, pad_pitch) in [
            (
                "4K RGBA8 LINEAR",
                Desc {
                    dimension: Dimension::Tex2d,
                    width: 4096,
                    height: 2048,
                    depth: 1,
                    mips: 1,
                    element_bytes: 4,
                    block: 1,
                    samples: 1,
                    swizzle: Swizzle::LINEAR,
                },
                0usize,
            ),
            (
                "1080p RGBA8 LINEAR pad",
                Desc {
                    dimension: Dimension::Tex2d,
                    width: 1920,
                    height: 1080,
                    depth: 1,
                    mips: 1,
                    element_bytes: 4,
                    block: 1,
                    samples: 1,
                    swizzle: Swizzle::LINEAR,
                },
                256usize,
            ),
            (
                "3D 256x256x64 LINEAR",
                Desc {
                    dimension: Dimension::Tex3d,
                    width: 256,
                    height: 256,
                    depth: 64,
                    mips: 1,
                    element_bytes: 4,
                    block: 1,
                    samples: 1,
                    swizzle: Swizzle::LINEAR,
                },
                0usize,
            ),
            (
                "1D 4096x1 RGBA8 64K_S",
                Desc {
                    dimension: Dimension::Tex1d,
                    width: 4096,
                    height: 1,
                    depth: 1,
                    mips: 1,
                    element_bytes: 4,
                    block: 1,
                    samples: 1,
                    swizzle: Swizzle::SW_64KB_S,
                },
                0usize,
            ),
            (
                "1080p RGBA8 64K_D odd",
                Desc {
                    dimension: Dimension::Tex2d,
                    width: 1925,
                    height: 1083,
                    depth: 1,
                    mips: 1,
                    element_bytes: 4,
                    block: 1,
                    samples: 1,
                    swizzle: Swizzle::SW_64KB_D,
                },
                0usize,
            ),
        ] {
            let l = Layout::new(&d).unwrap();
            let m = l.mips[0];
            let bytes = m.width as usize * d.element_bytes as usize;
            let pitch = if pad_pitch > 0 {
                (bytes + pad_pitch).next_multiple_of(256)
            } else {
                bytes.next_multiple_of(256)
            };
            let plane = pitch * m.height as usize;
            let total = plane * m.depth as usize;
            let active = bytes * m.height as usize * m.depth as usize;
            let mut tiled: Vec<u8> = (0..l.size as usize).map(|i| (i.wrapping_mul(29) ^ (i >> 5)) as u8).collect();
            let mut linear = vec![0u8; total];
            l.detile(&tiled, 0, 0, &mut linear, pitch, plane).unwrap();
            let runs = if active >= 12 << 20 { 30 } else if active >= 1 << 20 { 100 } else { 5000 };
            let t0 = std::time::Instant::now();
            for _ in 0..runs {
                l.detile(std::hint::black_box(&tiled), 0, 0, &mut linear, pitch, plane).unwrap();
            }
            let d_s = t0.elapsed().as_secs_f64() / runs as f64;
            let t1 = std::time::Instant::now();
            for _ in 0..runs {
                l.tile(&mut tiled, 0, 0, std::hint::black_box(&linear), pitch, plane).unwrap();
            }
            let ti_s = t1.elapsed().as_secs_f64() / runs as f64;
            println!(
                "{name:22} detile: {:7.1} MB/s ({:6.3} ms) | tile: {:7.1} MB/s ({:6.3} ms)",
                active as f64 / d_s / 1e6,
                d_s * 1e3,
                active as f64 / ti_s / 1e6,
                ti_s * 1e3,
            );
            if active >= 12 << 20 {
                let tp0 = std::time::Instant::now();
                for _ in 0..runs {
                    l.detile_parallel(std::hint::black_box(&tiled), 0, 0, &mut linear, pitch, plane, 8).unwrap();
                }
                let pd_s = tp0.elapsed().as_secs_f64() / runs as f64;
                let tp1 = std::time::Instant::now();
                for _ in 0..runs {
                    l.tile_parallel(&mut tiled, 0, 0, std::hint::black_box(&linear), pitch, plane, 8).unwrap();
                }
                let pt_s = tp1.elapsed().as_secs_f64() / runs as f64;
                println!(
                    "{name:22} par(8): {:7.1} MB/s ({:6.3} ms) | tile: {:7.1} MB/s ({:6.3} ms)",
                    active as f64 / pd_s / 1e6,
                    pd_s * 1e3,
                    active as f64 / pt_s / 1e6,
                    pt_s * 1e3,
                );
            }
        }
        // Tiny 3D Thick mip-tail benchmark (4x4x4 -> 1x1x1).
        {
            let l = Layout::new(&Desc {
                dimension: Dimension::Tex3d,
                width: 64,
                height: 64,
                depth: 64,
                mips: 7,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            })
            .unwrap();
            let tiled: Vec<u8> = (0..l.size as usize).map(|i| (i.wrapping_mul(17) ^ (i >> 3)) as u8).collect();
            let mut bufs: Vec<(usize, usize, Vec<u8>)> = l
                .mips
                .iter()
                .map(|m| {
                    let pitch = (m.width as usize * 4).next_multiple_of(256);
                    let plane = pitch * m.height as usize;
                    (pitch, plane, vec![0u8; plane * m.depth as usize])
                })
                .collect();
            let runs = 5000usize;
            let t0 = std::time::Instant::now();
            for _ in 0..runs {
                for mip in 4..7u32 {
                    let (pitch, plane, ref mut lin) = bufs[mip as usize];
                    l.detile(std::hint::black_box(&tiled), mip, 0, lin, pitch, plane).unwrap();
                }
            }
            let ns = t0.elapsed().as_secs_f64() * 1e9 / runs as f64;
            println!("3D Thick tiny mips 4..7: {ns:.1} ns/chain");
        }
    }

    /// Bit-exact regression test covering all 7 micro-tile kernels (Thin S/D x
    /// 1/2/4/8/16B), scalar vs AVX2 micro-tile paths, mip tails, odd dimensions,
    /// and multi-threaded `detile_parallel` / `tile_parallel` up to 4K BC7/BC1.
    #[test]
    fn micro_tile_and_parallel_match_element_offsets_up_to_4k() {
        // 1. All thin modes x all element sizes with odd + full-tile sizes and mip chains.
        for swizzle in [
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ] {
            for bpe in [1u32, 2, 4, 8, 16] {
                let l = Layout::new(&desc(133, 69, 8, bpe, swizzle)).unwrap();
                let n = bpe as usize;
                let tiled: Vec<u8> = (0..l.size as usize)
                    .map(|i| ((i as u64).wrapping_mul(0x9e37_79b9) >> 24) as u8)
                    .collect();
                for mip in 0..l.mips.len() as u32 {
                    let m = l.mips[mip as usize];
                    let bytes = m.width as usize * n;
                    let pitch = bytes + 17;
                    let len = (m.height as usize - 1) * pitch + bytes;
                    let mut fast = vec![0xaa; len];
                    let mut scalar_buf = vec![0xaa; len];
                    l.detile(&tiled, mip, 0, &mut fast, pitch, len).unwrap();
                    // Compare against the general row-run reference path.
                    l.walk_rows_range_z::<true>(&tiled, &mut scalar_buf, &m, 0, 0..1, pitch, len, 0..m.height);
                    assert_eq!(fast, scalar_buf, "detile {swizzle:?} bpe={bpe} mip={mip}");

                    let mut retiled_fast = vec![0x55; tiled.len()];
                    let mut retiled_ref = vec![0x55; tiled.len()];
                    l.tile(&mut retiled_fast, mip, 0, &fast, pitch, len).unwrap();
                    l.walk_rows_range_z::<false>(&fast, &mut retiled_ref, &m, 0, 0..1, pitch, len, 0..m.height);
                    assert_eq!(retiled_fast, retiled_ref, "tile {swizzle:?} bpe={bpe} mip={mip}");
                }
            }
        }

        // 2. Realistic 4K BC7 & BC1 (plus odd-height 4K+4) verifying `detile_parallel`
        //    and `tile_parallel` match single-threaded `detile`/`tile` bit-for-bit.
        for (w, h, bpe, block, swizzle) in [
            (4096, 4096, 16, 4, Swizzle::SW_64KB_D),
            (4096, 4096, 16, 4, Swizzle::SW_64KB_S),
            (4096, 4096, 8, 4, Swizzle::SW_64KB_D),
            (4100, 4100, 16, 4, Swizzle::SW_64KB_D),
        ] {
            let l = Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width: w,
                height: h,
                depth: 1,
                mips: 1,
                element_bytes: bpe,
                block,
                samples: 1,
                swizzle,
            })
            .unwrap();
            let m = l.mips[0];
            let bytes = m.width as usize * bpe as usize;
            let pitch = bytes.next_multiple_of(256);
            // Tightly sized linear buffer (unpadded final row).
            let len = (m.height as usize - 1) * pitch + bytes;
            let tiled: Vec<u8> = (0..l.size as usize)
                .map(|i| (i.wrapping_mul(131) ^ (i >> 7)) as u8)
                .collect();
            let mut lin_st = vec![0xdd; len];
            let mut lin_mt = vec![0xdd; len];
            l.detile(&tiled, 0, 0, &mut lin_st, pitch, len).unwrap();
            l.detile_parallel(&tiled, 0, 0, &mut lin_mt, pitch, len, 8)
                .unwrap();
            assert_eq!(lin_mt, lin_st, "detile_parallel mismatch {w}x{h} {swizzle:?}");

            let mut tiled_st = vec![0x33; tiled.len()];
            let mut tiled_mt = vec![0x33; tiled.len()];
            l.tile(&mut tiled_st, 0, 0, &lin_st, pitch, len).unwrap();
            l.tile_parallel(&mut tiled_mt, 0, 0, &lin_st, pitch, len, 8)
                .unwrap();
            assert_eq!(tiled_mt, tiled_st, "tile_parallel mismatch {w}x{h} {swizzle:?}");
        }
    }

    /// Exhaustive Wave 2 bit-exact regression test covering:
    /// 1. 3D Thick volumes (`SW_4KB_S`, `SW_64KB_S`) across all 5 element sizes
    ///    (1, 2, 4, 8, 16B), odd extents, full mip chains (including deep 3D mip tails),
    ///    and AVX2 vs scalar micro-tile vs general row-run fallback;
    /// 2. Large 3D Thick parallel slab detile/tile (`>= 12 MiB`) vs single-threaded;
    /// 3. Tiny sub-micro-tile Thin mips (`1x1`, `2x2`, `3x1`, `1x3`, `4x2`) and
    ///    AVX-512 vs AVX2 vs scalar Thin kernels across all 7 micro-tile patterns.
    #[test]
    fn thick_3d_mip_tails_tiny_mips_and_avx512_match_offsets() {
        // 1. 3D Thick volumes: all 5 element sizes x 4KB/64KB swizzles x aligned & odd sizes + mip tails.
        for swizzle in [Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
            for bpe in [1u32, 2, 4, 8, 16] {
                for (w, h, d, mips) in [(35u32, 21, 19, 6), (32, 16, 16, 5)] {
                    let l = Layout::new(&Desc {
                        dimension: Dimension::Tex3d,
                        width: w,
                        height: h,
                        depth: d,
                        mips,
                        element_bytes: bpe,
                        block: 1,
                        samples: 1,
                        swizzle,
                    })
                    .unwrap();
                    assert!(l.thick && l.micro_kind == 2);
                    let tiled: Vec<u8> = (0..l.size as usize)
                        .map(|i| ((i as u64).wrapping_mul(0x9e37_79b9) >> 24) as u8)
                        .collect();
                    let n = bpe as usize;
                    for mip in 0..l.mips.len() as u32 {
                        let m = l.mips[mip as usize];
                        let bytes = m.width as usize * n;
                        let pitch = bytes + 11;
                        let plane = pitch * m.height as usize + 13;
                        let total = (m.depth as usize - 1) * plane
                            + (m.height as usize - 1) * pitch
                            + bytes;
                        let mut fast = vec![0xaa; total];
                        let mut ref_buf = vec![0xaa; total];
                        l.detile(&tiled, mip, 0, &mut fast, pitch, plane).unwrap();
                        l.walk_rows_range_z::<true>(
                            &tiled,
                            &mut ref_buf,
                            &m,
                            0,
                            0..m.depth,
                            pitch,
                            plane,
                            0..m.height,
                        );
                        assert_eq!(
                            fast, ref_buf,
                            "3D thick detile mismatch {swizzle:?} bpe={bpe} {w}x{h}x{d} mip={mip}"
                        );

                        // Also test scalar 3D thick kernel explicitly on the interior.
                        let [mw, mh, md] = BLOCK_256_3D[l.element_log2 as usize];
                        let fw = m.width & !(mw - 1);
                        let fh = m.height & !(mh - 1);
                        let fd = m.depth & !(md - 1);
                        if fw == m.width && fh == m.height && fd == m.depth {
                            let mut scalar_buf = vec![0xaa; total];
                            l.walk_thick_micro_band_scalar::<true>(
                                &tiled,
                                &mut scalar_buf,
                                &m,
                                pitch,
                                plane,
                                fw,
                                fh,
                                0,
                                fd,
                                0,
                                0,
                            );
                            assert_eq!(
                                scalar_buf, ref_buf,
                                "3D thick scalar detile mismatch {swizzle:?} bpe={bpe} mip={mip}"
                            );
                        }

                        let mut retiled_fast = vec![0x55; tiled.len()];
                        let mut retiled_ref = vec![0x55; tiled.len()];
                        l.tile(&mut retiled_fast, mip, 0, &fast, pitch, plane).unwrap();
                        l.walk_rows_range_z::<false>(
                            &fast,
                            &mut retiled_ref,
                            &m,
                            0,
                            0..m.depth,
                            pitch,
                            plane,
                            0..m.height,
                        );
                        assert_eq!(
                            retiled_fast, retiled_ref,
                            "3D thick tile mismatch {swizzle:?} bpe={bpe} {w}x{h}x{d} mip={mip}"
                        );
                    }
                }
            }
        }

        // 2. Large 3D Thick parallel slab detile/tile (>= 12 MiB, >= 2 depth slabs).
        {
            let l = Layout::new(&Desc {
                dimension: Dimension::Tex3d,
                width: 256,
                height: 256,
                depth: 64,
                mips: 1,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            })
            .unwrap();
            let m = l.mips[0];
            let pitch = (m.width as usize * 4).next_multiple_of(256);
            let plane = pitch * m.height as usize;
            let total = plane * m.depth as usize;
            let tiled: Vec<u8> = (0..l.size as usize)
                .map(|i| (i.wrapping_mul(73) ^ (i >> 9)) as u8)
                .collect();
            let mut lin_st = vec![0xcc; total];
            let mut lin_mt = vec![0xcc; total];
            l.detile(&tiled, 0, 0, &mut lin_st, pitch, plane).unwrap();
            l.detile_parallel(&tiled, 0, 0, &mut lin_mt, pitch, plane, 8)
                .unwrap();
            assert_eq!(lin_mt, lin_st, "3D thick detile_parallel mismatch");

            let mut tiled_st = vec![0x22; tiled.len()];
            let mut tiled_mt = vec![0x22; tiled.len()];
            l.tile(&mut tiled_st, 0, 0, &lin_st, pitch, plane).unwrap();
            l.tile_parallel(&mut tiled_mt, 0, 0, &lin_st, pitch, plane, 8)
                .unwrap();
            assert_eq!(tiled_mt, tiled_st, "3D thick tile_parallel mismatch");
        }

        // 3. Explicit tiny Thin mips (1x1, 2x2, 3x1, 1x3, 4x2) + AVX-512 vs AVX2 vs scalar Thin kernels.
        for swizzle in [Swizzle::SW_64KB_S, Swizzle::SW_64KB_D] {
            for bpe in [1u32, 2, 4, 8, 16] {
                for (w, h, mips) in [(1, 1, 1), (2, 2, 2), (3, 1, 1), (1, 3, 1), (128, 128, 8)] {
                    let l = Layout::new(&desc(w, h, mips, bpe, swizzle)).unwrap();
                    let tiled: Vec<u8> = (0..l.size as usize)
                        .map(|i| (i.wrapping_mul(29) ^ (i >> 5)) as u8)
                        .collect();
                    let n = bpe as usize;
                    for mip in 0..l.mips.len() as u32 {
                        let m = l.mips[mip as usize];
                        let bytes = m.width as usize * n;
                        let pitch = bytes + 7;
                        let len = (m.height as usize - 1) * pitch + bytes;
                        let mut got = vec![0xee; len];
                        let mut expected = vec![0xee; len];
                        l.detile(&tiled, mip, 0, &mut got, pitch, len).unwrap();
                        l.walk_rows_range_z::<true>(
                            &tiled,
                            &mut expected,
                            &m,
                            0,
                            0..1,
                            pitch,
                            len,
                            0..m.height,
                        );
                        assert_eq!(got, expected, "thin detile {swizzle:?} bpe={bpe} {w}x{h} mip={mip}");

                        let mut t_got = vec![0x44; tiled.len()];
                        let mut t_exp = vec![0x44; tiled.len()];
                        l.tile(&mut t_got, mip, 0, &got, pitch, len).unwrap();
                        l.walk_rows_range_z::<false>(
                            &got,
                            &mut t_exp,
                            &m,
                            0,
                            0..1,
                            pitch,
                            len,
                            0..m.height,
                        );
                        assert_eq!(t_got, t_exp, "thin tile {swizzle:?} bpe={bpe} {w}x{h} mip={mip}");
                    }
                }
            }
        }
    }

    /// Exhaustive Wave 3 bit-exact regression test covering:
    /// 1. `Swizzle::LINEAR` 2D (aligned, odd/padded pitch, tightly-sized final row) and 3D
    ///    (contiguous + padded) `detile`/`tile`/`detile_parallel`/`tile_parallel` (>= 12 MiB!)
    ///    against element-by-element `Layout::offset`;
    /// 2. `Dimension::Tex1d` across all 6 Thin swizzles x all 5 element sizes x widths 1..=4096
    ///    (`walk_thin_strip`) against `walk_rows_range_z`;
    /// 3. Explicit AVX-512 vs AVX2 vs scalar 3D Thick micro-tile kernels (`walk_thick_micro_band_*`)
    ///    across all 5 element sizes + tiny 3D Thick volumes (`walk_thick_tiny`);
    /// 4. Explicit AVX-512 vs AVX2 vs scalar Thin micro-tile kernels (`K = 0..=6`, specifically
    ///    covering new AVX-512 `K = 3` D4 and `K = 4` S4_SD2) for both detile and tile + chunk tile.
    #[test]
    fn wave3_linear_1d_strip_thick_avx512_and_thin_avx512_match_offsets() {
        // 1. LINEAR 2D & 3D (small exact/padded/unpadded-tail + large >= 12 MiB parallel).
        for (dim, w, h, d, bpe, pad_row, pad_plane) in [
            (Dimension::Tex2d, 137u32, 73, 1, 4u32, 0usize, 0usize),
            (Dimension::Tex2d, 137, 73, 1, 4, 29, 0),
            (Dimension::Tex2d, 64, 32, 1, 16, 0, 0),
            (Dimension::Tex3d, 35, 19, 11, 4, 0, 0),
            (Dimension::Tex3d, 35, 19, 11, 4, 17, 23),
            (Dimension::Tex3d, 32, 16, 8, 2, 0, 0),
        ] {
            let l = Layout::new(&Desc {
                dimension: dim,
                width: w,
                height: h,
                depth: d,
                mips: 1,
                element_bytes: bpe,
                block: 1,
                samples: 1,
                swizzle: Swizzle::LINEAR,
            })
            .unwrap();
            let m = l.mips[0];
            let n = bpe as usize;
            let bytes = m.width as usize * n;
            let pitch = bytes + pad_row;
            let plane = pitch * m.height as usize + pad_plane;
            // Tightly sized linear buffer: final slice's final row has only `bytes` bytes.
            let total = (m.depth as usize - 1) * plane + (m.height as usize - 1) * pitch + bytes;
            let tiled: Vec<u8> = (0..l.size as usize)
                .map(|i| ((i as u64).wrapping_mul(0x9e37_79b9) >> 24) as u8)
                .collect();
            let mut got = vec![0xaa; total];
            let mut expected = vec![0xaa; total];
            l.detile(&tiled, 0, 0, &mut got, pitch, plane).unwrap();
            for z in 0..m.depth {
                for y in 0..m.height {
                    for x in 0..m.width {
                        let t_off = l.offset(0, x, y, z).unwrap() as usize;
                        let l_off = z as usize * plane + y as usize * pitch + x as usize * n;
                        expected[l_off..l_off + n].copy_from_slice(&tiled[t_off..t_off + n]);
                    }
                }
            }
            assert_eq!(got, expected, "LINEAR detile {dim:?} {w}x{h}x{d} bpe={bpe} pad=({pad_row},{pad_plane})");

            let mut retiled = vec![0x55; tiled.len()];
            let mut retiled_exp = vec![0x55; tiled.len()];
            l.tile(&mut retiled, 0, 0, &got, pitch, plane).unwrap();
            for z in 0..m.depth {
                for y in 0..m.height {
                    for x in 0..m.width {
                        let t_off = l.offset(0, x, y, z).unwrap() as usize;
                        let l_off = z as usize * plane + y as usize * pitch + x as usize * n;
                        retiled_exp[t_off..t_off + n].copy_from_slice(&got[l_off..l_off + n]);
                    }
                }
            }
            assert_eq!(retiled, retiled_exp, "LINEAR tile {dim:?} {w}x{h}x{d} bpe={bpe}");
        }

        // Large LINEAR (>= 12 MiB) 2D & 3D parallel vs single-threaded (aligned & padded).
        for (dim, w, h, d, pad_row) in [
            (Dimension::Tex2d, 4096u32, 1024, 1, 0usize),
            (Dimension::Tex2d, 4096, 1024, 1, 64),
            (Dimension::Tex3d, 256, 256, 64, 0),
            (Dimension::Tex3d, 256, 256, 64, 32),
        ] {
            let l = Layout::new(&Desc {
                dimension: dim,
                width: w,
                height: h,
                depth: d,
                mips: 1,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::LINEAR,
            })
            .unwrap();
            let m = l.mips[0];
            let bytes = m.width as usize * 4;
            let pitch = bytes + pad_row;
            let plane = pitch * m.height as usize;
            let total = (m.depth as usize - 1) * plane + (m.height as usize - 1) * pitch + bytes;
            let tiled: Vec<u8> = (0..l.size as usize)
                .map(|i| (i.wrapping_mul(43) ^ (i >> 8)) as u8)
                .collect();
            let mut lin_st = vec![0xbb; total];
            let mut lin_mt = vec![0xbb; total];
            l.detile(&tiled, 0, 0, &mut lin_st, pitch, plane).unwrap();
            l.detile_parallel(&tiled, 0, 0, &mut lin_mt, pitch, plane, 8)
                .unwrap();
            assert_eq!(lin_mt, lin_st, "LINEAR detile_parallel {dim:?} pad={pad_row}");

            let mut tiled_st = vec![0x44; tiled.len()];
            let mut tiled_mt = vec![0x44; tiled.len()];
            l.tile(&mut tiled_st, 0, 0, &lin_st, pitch, plane).unwrap();
            l.tile_parallel(&mut tiled_mt, 0, 0, &lin_st, pitch, plane, 8)
                .unwrap();
            assert_eq!(tiled_mt, tiled_st, "LINEAR tile_parallel {dim:?} pad={pad_row}");
        }

        // 2. `Tex1d` (`walk_thin_strip`) across all 6 Thin swizzles x 5 element sizes x widths 1..=4096.
        for swizzle in [
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ] {
            for bpe in [1u32, 2, 4, 8, 16] {
                for w in [1u32, 7, 16, 64, 129, 1024, 4096] {
                    let l = Layout::new(&Desc {
                        dimension: Dimension::Tex1d,
                        width: w,
                        height: 1,
                        depth: 1,
                        mips: 1,
                        element_bytes: bpe,
                        block: 1,
                        samples: 1,
                        swizzle,
                    })
                    .unwrap();
                    let m = l.mips[0];
                    let bytes = m.width as usize * bpe as usize;
                    let tiled: Vec<u8> = (0..l.size as usize)
                        .map(|i| (i.wrapping_mul(37) ^ (i >> 6)) as u8)
                        .collect();
                    let mut fast = vec![0xee; bytes];
                    let mut expected = vec![0xee; bytes];
                    l.detile(&tiled, 0, 0, &mut fast, bytes, bytes).unwrap();
                    l.walk_rows_range_z::<true>(&tiled, &mut expected, &m, 0, 0..1, bytes, bytes, 0..1);
                    assert_eq!(fast, expected, "1D detile {swizzle:?} bpe={bpe} w={w}");

                    let mut t_fast = vec![0x33; tiled.len()];
                    let mut t_exp = vec![0x33; tiled.len()];
                    l.tile(&mut t_fast, 0, 0, &fast, bytes, bytes).unwrap();
                    l.walk_rows_range_z::<false>(&fast, &mut t_exp, &m, 0, 0..1, bytes, bytes, 0..1);
                    assert_eq!(t_fast, t_exp, "1D tile {swizzle:?} bpe={bpe} w={w}");
                }
            }
        }

        // 3. Explicit AVX-512 vs AVX2 vs scalar 3D Thick micro-tile kernels + `walk_thick_tiny`.
        for bpe in [1u32, 2, 4, 8, 16] {
            let l = Layout::new(&Desc {
                dimension: Dimension::Tex3d,
                width: 32,
                height: 16,
                depth: 16,
                mips: 1,
                element_bytes: bpe,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            })
            .unwrap();
            let m = l.mips[0];
            let bytes = m.width as usize * bpe as usize;
            let pitch = bytes + 13;
            let plane = pitch * m.height as usize + 19;
            let total = (m.depth as usize - 1) * plane + (m.height as usize - 1) * pitch + bytes;
            let tiled: Vec<u8> = (0..l.size as usize)
                .map(|i| (i.wrapping_mul(59) ^ (i >> 4)) as u8)
                .collect();
            let mut lin_ref = vec![0xaa; total];
            l.walk_rows_range_z::<true>(&tiled, &mut lin_ref, &m, 0, 0..m.depth, pitch, plane, 0..m.height);
            let mut lin_sc = vec![0xaa; total];
            l.walk_thick_micro_band_scalar::<true>(
                &tiled, &mut lin_sc, &m, pitch, plane, m.width, m.height, 0, m.depth, 0, 0,
            );
            assert_eq!(lin_sc, lin_ref, "thick scalar detile bpe={bpe}");

            let mut tiled_ref = vec![0x55; tiled.len()];
            l.walk_rows_range_z::<false>(&lin_ref, &mut tiled_ref, &m, 0, 0..m.depth, pitch, plane, 0..m.height);
            let mut tiled_sc = vec![0x55; tiled.len()];
            l.walk_thick_micro_band_scalar::<false>(
                &lin_ref, &mut tiled_sc, &m, pitch, plane, m.width, m.height, 0, m.depth, 0, 0,
            );
            assert_eq!(tiled_sc, tiled_ref, "thick scalar tile bpe={bpe}");

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut lin_av = vec![0xaa; total];
                // SAFETY: runtime check confirmed AVX2.
                unsafe {
                    l.walk_thick_micro_band_avx2::<true>(
                        &tiled, &mut lin_av, &m, pitch, plane, m.width, m.height, 0, m.depth, 0, 0,
                    );
                }
                assert_eq!(lin_av, lin_ref, "thick avx2 detile bpe={bpe}");

                let mut tiled_av = vec![0x55; tiled.len()];
                // SAFETY: runtime check confirmed AVX2.
                unsafe {
                    l.walk_thick_micro_band_avx2::<false>(
                        &lin_ref, &mut tiled_av, &m, pitch, plane, m.width, m.height, 0, m.depth, 0, 0,
                    );
                }
                assert_eq!(tiled_av, tiled_ref, "thick avx2 tile bpe={bpe}");
            }
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx2")
            {
                let mut lin_z = vec![0xaa; total];
                // SAFETY: runtime check confirmed AVX-512F + AVX2.
                unsafe {
                    l.walk_thick_micro_band_avx512::<true>(
                        &tiled, &mut lin_z, &m, pitch, plane, m.width, m.height, 0, m.depth, 0, 0,
                    );
                }
                assert_eq!(lin_z, lin_ref, "thick avx512 detile bpe={bpe}");

                let mut tiled_z = vec![0x55; tiled.len()];
                // SAFETY: runtime check confirmed AVX-512F + AVX2.
                unsafe {
                    l.walk_thick_micro_band_avx512::<false>(
                        &lin_ref, &mut tiled_z, &m, pitch, plane, m.width, m.height, 0, m.depth, 0, 0,
                    );
                }
                assert_eq!(tiled_z, tiled_ref, "thick avx512 tile bpe={bpe}");
            }

            // Tiny 3D Thick volumes exercising `walk_thick_tiny` directly.
            for (tw, th, td) in [(1u32, 1, 1), (2, 2, 2), (3, 2, 3), (4, 4, 4), (8, 4, 8)] {
                let lt = Layout::new(&Desc {
                    dimension: Dimension::Tex3d,
                    width: tw,
                    height: th,
                    depth: td,
                    mips: 1,
                    element_bytes: bpe,
                    block: 1,
                    samples: 1,
                    swizzle: Swizzle::SW_64KB_S,
                })
                .unwrap();
                let mt = lt.mips[0];
                let tb = mt.width as usize * bpe as usize;
                let tp = tb + 5;
                let tpl = tp * mt.height as usize + 7;
                let ttot = (mt.depth as usize - 1) * tpl + (mt.height as usize - 1) * tp + tb;
                let tbuf: Vec<u8> = (0..lt.size as usize).map(|i| (i.wrapping_mul(71)) as u8).collect();
                let mut g = vec![0x99; ttot];
                let mut e = vec![0x99; ttot];
                lt.detile(&tbuf, 0, 0, &mut g, tp, tpl).unwrap();
                lt.walk_rows_range_z::<true>(&tbuf, &mut e, &mt, 0, 0..mt.depth, tp, tpl, 0..mt.height);
                assert_eq!(g, e, "walk_thick_tiny detile bpe={bpe} {tw}x{th}x{td}");

                let mut tg = vec![0x66; tbuf.len()];
                let mut te = vec![0x66; tbuf.len()];
                lt.tile(&mut tg, 0, 0, &g, tp, tpl).unwrap();
                lt.walk_rows_range_z::<false>(&g, &mut te, &mt, 0, 0..mt.depth, tp, tpl, 0..mt.height);
                assert_eq!(tg, te, "walk_thick_tiny tile bpe={bpe} {tw}x{th}x{td}");
            }
        }

        // 4. Explicit AVX-512 vs AVX2 vs scalar Thin kernels across ALL 7 kernel IDs (`K = 0..=6`,
        //    including new AVX-512 `K = 3` D4 and `K = 4` S4_SD2) for detile, tile, and chunk tile.
        for (swizzle, bpe, expected_k) in [
            (Swizzle::SW_64KB_D, 16u32, 0u8),
            (Swizzle::SW_64KB_S, 16, 1),
            (Swizzle::SW_64KB_D, 8, 2),
            (Swizzle::SW_64KB_D, 4, 3),
            (Swizzle::SW_64KB_S, 4, 4),
            (Swizzle::SW_64KB_S, 2, 4),
            (Swizzle::SW_64KB_S, 1, 5),
            (Swizzle::SW_64KB_D, 1, 6),
        ] {
            let l = Layout::new(&desc(256, 256, 1, bpe, swizzle)).unwrap();
            assert_eq!(thin_kernel_id(l.micro_kind, l.element_log2), expected_k);
            let m = l.mips[0];
            let bytes = m.width as usize * bpe as usize;
            let pitch = bytes + 31;
            let len = (m.height as usize - 1) * pitch + bytes;
            let tiled: Vec<u8> = (0..l.size as usize)
                .map(|i| (i.wrapping_mul(101) ^ (i >> 5)) as u8)
                .collect();
            let mut lin_sc = vec![0xcc; len];
            l.walk_thin_micro_band_scalar::<true>(&tiled, &mut lin_sc, &m, 0, 0, pitch, m.width, 0, m.height, 0);
            let mut tiled_sc = vec![0x22; tiled.len()];
            l.walk_thin_micro_band_scalar::<false>(&lin_sc, &mut tiled_sc, &m, 0, 0, pitch, m.width, 0, m.height, 0);

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut lin_av = vec![0xcc; len];
                // SAFETY: runtime check confirmed AVX2.
                unsafe {
                    l.walk_thin_micro_band_avx2::<true>(&tiled, &mut lin_av, &m, 0, 0, pitch, m.width, 0, m.height, 0);
                }
                assert_eq!(lin_av, lin_sc, "thin avx2 detile K={expected_k} bpe={bpe}");

                let mut tiled_av = vec![0x22; tiled.len()];
                // SAFETY: runtime check confirmed AVX2.
                unsafe {
                    l.walk_thin_micro_band_avx2::<false>(&lin_sc, &mut tiled_av, &m, 0, 0, pitch, m.width, 0, m.height, 0);
                }
                assert_eq!(tiled_av, tiled_sc, "thin avx2 tile K={expected_k} bpe={bpe}");

                let mut chunk_av = vec![0x22; tiled.len()];
                // SAFETY: runtime check confirmed AVX2.
                unsafe {
                    l.walk_thin_micro_band_tile_chunk_avx2(&lin_sc, &mut chunk_av, &m, pitch, m.width, 0, m.height);
                }
                assert_eq!(chunk_av, tiled_sc, "thin avx2 chunk tile K={expected_k} bpe={bpe}");
            }
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx2")
            {
                let mut lin_z = vec![0xcc; len];
                // SAFETY: runtime check confirmed AVX-512F + AVX2.
                unsafe {
                    l.walk_thin_micro_band_avx512::<true>(&tiled, &mut lin_z, &m, 0, 0, pitch, m.width, 0, m.height, 0);
                }
                assert_eq!(lin_z, lin_sc, "thin avx512 detile K={expected_k} bpe={bpe}");

                let mut tiled_z = vec![0x22; tiled.len()];
                // SAFETY: runtime check confirmed AVX-512F + AVX2.
                unsafe {
                    l.walk_thin_micro_band_avx512::<false>(&lin_sc, &mut tiled_z, &m, 0, 0, pitch, m.width, 0, m.height, 0);
                }
                assert_eq!(tiled_z, tiled_sc, "thin avx512 tile K={expected_k} bpe={bpe}");

                let mut chunk_z = vec![0x22; tiled.len()];
                // SAFETY: runtime check confirmed AVX-512F + AVX2.
                unsafe {
                    l.walk_thin_micro_band_tile_chunk_avx512(&lin_sc, &mut chunk_z, &m, pitch, m.width, 0, m.height);
                }
                assert_eq!(chunk_z, tiled_sc, "thin avx512 chunk tile K={expected_k} bpe={bpe}");
            }
        }
    }

    /// Wave 4 bit-exact regression test verifying AVX-512 horizontal row batching:
    /// 1. 4-wide horizontal pairing (`K = 5, 6`, 1B `R8` Std & Display) and 2-wide pairing
    ///    (`K = 3, 4`, 2B `R16`/`RG8` and 4B `RGBA8` Std & Display) across ALL micro-tile
    ///    row-count parities (`mx_end = 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16`), non-multiple
    ///    edge pixels, AND mip-tail sub-macroblock layouts (`m.tail.is_some()`);
    /// 2. 2-wide horizontal 3D Thick AVX-512 pairing (`K = 2`, 1B & 2B) across odd/even
    ///    `mx_end` counts and mip-tail volumes for both detile and tile.
    #[test]
    fn wave4_avx512_horizontal_row_batching_and_thick_pairs_match_reference() {
        // 1. 2D Thin 1B/2B/4B across every `mx_end` remainder mod 4 (including mip chains with tails).
        for (swizzle, bpe, micro_w) in [
            (Swizzle::SW_64KB_S, 1u32, 16u32), // K=5 (4-wide pairing)
            (Swizzle::SW_64KB_D, 1, 16),       // K=6 (4-wide pairing)
            (Swizzle::SW_64KB_S, 2, 16),       // K=4 (2-wide pairing)
            (Swizzle::SW_64KB_D, 2, 8),        // K=4 (2-wide pairing)
            (Swizzle::SW_64KB_S, 4, 8),        // K=4 (2-wide pairing)
            (Swizzle::SW_64KB_D, 4, 8),        // K=3 (2-wide pairing)
        ] {
            for &mx_tiles in &[1u32, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16] {
                for &edge_extra in &[0u32, 3] {
                    let w = mx_tiles * micro_w + edge_extra;
                    let h = 48 + edge_extra;
                    let l = Layout::new(&desc(w, h, 4, bpe, swizzle)).unwrap();
                    let tiled: Vec<u8> = (0..l.size as usize)
                        .map(|i| (i.wrapping_mul(137) ^ (i >> 3) ^ (w as usize)) as u8)
                        .collect();
                    for mip in 0..l.mips.len() {
                        let m = l.mips[mip];
                        let bytes = m.width as usize * bpe as usize;
                        let pitch = bytes + 17;
                        let len = (m.height as usize - 1) * pitch + bytes;
                        let mut lin_ref = vec![0xdd; len];
                        l.walk_rows_range_z::<true>(
                            &tiled, &mut lin_ref, &m, 0, 0..1, pitch, 0, 0..m.height,
                        );

                        let mut lin_fast = vec![0xdd; len];
                        l.detile(&tiled, mip as u32, 0, &mut lin_fast, pitch, 0).unwrap();
                        assert_eq!(
                            lin_fast, lin_ref,
                            "Wave 4 detile mismatch sw={swizzle:?} bpe={bpe} {w}x{h} mip={mip}"
                        );

                        let mut tiled_ref = vec![0x33; tiled.len()];
                        l.walk_rows_range_z::<false>(
                            &lin_ref, &mut tiled_ref, &m, 0, 0..1, pitch, 0, 0..m.height,
                        );
                        let mut tiled_fast = vec![0x33; tiled.len()];
                        l.tile(&mut tiled_fast, mip as u32, 0, &lin_ref, pitch, 0).unwrap();
                        assert_eq!(
                            tiled_fast, tiled_ref,
                            "Wave 4 tile mismatch sw={swizzle:?} bpe={bpe} {w}x{h} mip={mip}"
                        );

                        // Also test explicit AVX-512 vs scalar micro-band paths when `full_w/full_h > 0`.
                        let [mw, mh] = BLOCK_256_2D[l.element_log2 as usize];
                        let full_w = m.width & !(mw - 1);
                        let full_h = m.height & !(mh - 1);
                        #[cfg(target_arch = "x86_64")]
                        if full_w > 0
                            && full_h > 0
                            && std::arch::is_x86_feature_detected!("avx512f")
                            && std::arch::is_x86_feature_detected!("avx2")
                        {
                            let mut sc_d = vec![0xaa; len];
                            l.walk_thin_micro_band_scalar::<true>(
                                &tiled, &mut sc_d, &m, 0, 0, pitch, full_w, 0, full_h, 0,
                            );
                            let mut z_d = vec![0xaa; len];
                            // SAFETY: runtime check confirmed AVX-512F + AVX2.
                            unsafe {
                                l.walk_thin_micro_band_avx512::<true>(
                                    &tiled, &mut z_d, &m, 0, 0, pitch, full_w, 0, full_h, 0,
                                );
                            }
                            assert_eq!(
                                z_d, sc_d,
                                "Wave 4 thin avx512 detile sw={swizzle:?} bpe={bpe} {w}x{h} mip={mip}"
                            );

                            let mut sc_t = vec![0x44; tiled.len()];
                            l.walk_thin_micro_band_scalar::<false>(
                                &lin_ref, &mut sc_t, &m, 0, 0, pitch, full_w, 0, full_h, 0,
                            );
                            let mut z_t = vec![0x44; tiled.len()];
                            // SAFETY: runtime check confirmed AVX-512F + AVX2.
                            unsafe {
                                l.walk_thin_micro_band_avx512::<false>(
                                    &lin_ref, &mut z_t, &m, 0, 0, pitch, full_w, 0, full_h, 0,
                                );
                            }
                            assert_eq!(
                                z_t, sc_t,
                                "Wave 4 thin avx512 tile sw={swizzle:?} bpe={bpe} {w}x{h} mip={mip}"
                            );

                            if m.tail.is_none() {
                                let mut z_c = vec![0x44; tiled.len()];
                                // SAFETY: runtime check confirmed AVX-512F + AVX2.
                                unsafe {
                                    l.walk_thin_micro_band_tile_chunk_avx512(
                                        &lin_ref, &mut z_c, &m, pitch, full_w, 0, full_h,
                                    );
                                }
                                assert_eq!(
                                    z_c, sc_t,
                                    "Wave 4 thin avx512 chunk tile sw={swizzle:?} bpe={bpe} {w}x{h} mip={mip}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // 2. 3D Thick 1B & 2B (`K = 2`) 2-wide horizontal AVX-512 pairing across odd & even
        //    `mx_end` counts and mip-tail volumes.
        for (bpe, micro_w) in [(1u32, 8u32), (2, 4)] {
            for &mx_tiles in &[1u32, 2, 3, 4, 5, 7, 8] {
                let w = mx_tiles * micro_w;
                let h = 16;
                let d = 16;
                let l = Layout::new(&Desc {
                    dimension: Dimension::Tex3d,
                    width: w,
                    height: h,
                    depth: d,
                    mips: 3,
                    element_bytes: bpe,
                    block: 1,
                    samples: 1,
                    swizzle: Swizzle::SW_64KB_S,
                })
                .unwrap();
                let tiled: Vec<u8> = (0..l.size as usize)
                    .map(|i| (i.wrapping_mul(83) ^ (i >> 5)) as u8)
                    .collect();
                for mip in 0..l.mips.len() {
                    let m = l.mips[mip];
                    let bytes = m.width as usize * bpe as usize;
                    let pitch = bytes + 11;
                    let plane = pitch * m.height as usize + 13;
                    let total = (m.depth as usize - 1) * plane + (m.height as usize - 1) * pitch + bytes;
                    let mut lin_ref = vec![0xee; total];
                    l.walk_rows_range_z::<true>(
                        &tiled, &mut lin_ref, &m, 0, 0..m.depth, pitch, plane, 0..m.height,
                    );
                    let mut lin_fast = vec![0xee; total];
                    l.detile(&tiled, mip as u32, 0, &mut lin_fast, pitch, plane).unwrap();
                    assert_eq!(
                        lin_fast, lin_ref,
                        "Wave 4 3D thick detile bpe={bpe} {w}x{h}x{d} mip={mip}"
                    );

                    let mut tiled_ref = vec![0x11; tiled.len()];
                    l.walk_rows_range_z::<false>(
                        &lin_ref, &mut tiled_ref, &m, 0, 0..m.depth, pitch, plane, 0..m.height,
                    );
                    let mut tiled_fast = vec![0x11; tiled.len()];
                    l.tile(&mut tiled_fast, mip as u32, 0, &lin_ref, pitch, plane).unwrap();
                    assert_eq!(
                        tiled_fast, tiled_ref,
                        "Wave 4 3D thick tile bpe={bpe} {w}x{h}x{d} mip={mip}"
                    );
                }
            }
        }
    }
}
