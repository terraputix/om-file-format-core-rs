//! Map an OM array to its scratch representation and row conversions.
//! Integer and FPX data cross the row boundary as uninterpreted bytes.
use crate::array::{Axes, Region};
use crate::codec::{self, vp4::Transform};
use crate::codec_adapter::Chunk;
use crate::common::{self, conversion};
use crate::{OmCompression_t, OmDataType_t, OmError_t};
use core::mem::MaybeUninit;
use core::slice;

#[derive(Clone, Copy)]
pub(crate) enum Encoding {
    Byte(Transform),
    Short(Transform),
    Int(Transform),
    Long(Transform),
    Quantized16,
    Log16,
    Quantized32,
    Quantized64,
    Fpx32,
    Fpx64,
}

impl Encoding {
    #[inline]
    pub(crate) fn new(data: OmDataType_t, compression: OmCompression_t) -> Result<Self, OmError_t> {
        use OmCompression_t::*;
        use OmDataType_t::*;
        use Transform::{Delta, Zigzag};
        Ok(match (compression, data) {
            (COMPRESSION_PFOR_DELTA2D_INT16, DATA_TYPE_FLOAT_ARRAY) => Self::Quantized16,
            (COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC, DATA_TYPE_FLOAT_ARRAY) => Self::Log16,
            (COMPRESSION_FPX_XOR2D, DATA_TYPE_FLOAT_ARRAY) => Self::Fpx32,
            (COMPRESSION_FPX_XOR2D, DATA_TYPE_DOUBLE_ARRAY) => Self::Fpx64,
            (COMPRESSION_PFOR_DELTA2D, kind) => match kind {
                DATA_TYPE_INT8_ARRAY => Self::Byte(Zigzag),
                DATA_TYPE_UINT8_ARRAY => Self::Byte(Delta),
                DATA_TYPE_INT16_ARRAY => Self::Short(Zigzag),
                DATA_TYPE_UINT16_ARRAY => Self::Short(Delta),
                DATA_TYPE_INT32_ARRAY => Self::Int(Zigzag),
                DATA_TYPE_UINT32_ARRAY => Self::Int(Delta),
                DATA_TYPE_INT64_ARRAY => Self::Long(Zigzag),
                DATA_TYPE_UINT64_ARRAY => Self::Long(Delta),
                DATA_TYPE_FLOAT_ARRAY => Self::Quantized32,
                DATA_TYPE_DOUBLE_ARRAY => Self::Quantized64,
                _ => return Err(OmError_t::ERROR_INVALID_DATA_TYPE),
            },
            (COMPRESSION_NONE, _) => return Err(OmError_t::ERROR_INVALID_COMPRESSION_TYPE),
            _ => return Err(OmError_t::ERROR_INVALID_DATA_TYPE),
        })
    }

    #[inline]
    pub(crate) fn width(self) -> u8 {
        match self {
            Self::Byte(_) => 1,
            Self::Short(_) | Self::Quantized16 | Self::Log16 => 2,
            Self::Int(_) | Self::Quantized32 | Self::Fpx32 => 4,
            Self::Long(_) | Self::Quantized64 | Self::Fpx64 => 8,
        }
    }

    // Use the same missing-value representation as normal row conversion.
    pub(crate) fn fill_nan(self, scratch: &mut [u8]) -> Result<(), OmError_t> {
        match self {
            Self::Quantized16 | Self::Log16 => words::<u16>(scratch)?.fill(i16::MAX as u16),
            Self::Quantized32 => words::<u32>(scratch)?.fill(i32::MAX as u32),
            Self::Quantized64 => words::<u64>(scratch)?.fill(i64::MAX as u64),
            Self::Fpx32 => words::<u32>(scratch)?.fill(f32::NAN.to_bits()),
            Self::Fpx64 => words::<u64>(scratch)?.fill(f64::NAN.to_bits()),
            _ => return Err(OmError_t::ERROR_DEFLATED_SIZE_MISMATCH),
        }
        Ok(())
    }

    pub(crate) fn chunk(self, scratch: &mut [u8]) -> Result<Chunk<'_>, OmError_t> {
        use Transform::Zigzag;
        Ok(match self {
            Self::Byte(t) => Chunk::Byte(scratch, t),
            Self::Short(t) => Chunk::Short(words(scratch)?, t),
            Self::Int(t) => Chunk::Int(words(scratch)?, t),
            Self::Long(t) => Chunk::Long(words(scratch)?, t),
            Self::Quantized16 | Self::Log16 => Chunk::Short(words(scratch)?, Zigzag),
            Self::Quantized32 => Chunk::Int(words(scratch)?, Zigzag),
            Self::Quantized64 => Chunk::Long(words(scratch)?, Zigzag),
            Self::Fpx32 => Chunk::Fpx32(words(scratch)?),
            Self::Fpx64 => Chunk::Fpx64(words(scratch)?),
        })
    }

    /// Return true when the scratch already contains row differences.
    /// # Safety
    /// Provide the complete initialized source cube and disjoint initialized
    /// scratch rectangle, aligned for the selected array and word types.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn encode_runs(
        self,
        region: &Region<impl Axes + ?Sized>,
        scale: f32,
        offset: f32,
        src: *const u8,
        dst: *mut u8,
    ) -> bool {
        // SAFETY: each pair uses the source and scratch types selected above.
        unsafe {
            // Quantize directly into differences where a whole predictor row
            // fits in a fixed-size buffer. The return value skips the row filter.
            if let Some((start, stride)) = region.complete_rows() {
                macro_rules! fused {
                    ($word:ty,$convert:ident) => {{
                        let input = slice::from_raw_parts(src.cast::<f32>(), region.cube_len());
                        let output =
                            slice::from_raw_parts_mut(dst.cast::<$word>(), region.elements());
                        delta_rows(
                            &input[start..],
                            output,
                            stride,
                            |a, b| common::$convert(a, b, scale, offset),
                            <$word>::wrapping_sub,
                        );
                        return true;
                    }};
                }
                match self {
                    Self::Quantized16 => fused!(i16, copy_float_to_int16_impl),
                    Self::Quantized32 => fused!(i32, copy_float_to_int32_impl),
                    _ => {}
                }
            }
            match self {
                Self::Quantized16 => {
                    let kernel = conversion::om_common_copy_float_to_int16(scale, offset);
                    convert::<_, i16, false>(region, src, dst, 1, kernel)
                }
                Self::Log16 => convert::<_, _, false>(region, src, dst, 1, |s, d| {
                    common::om_common_copy_float_to_int16_log10(s, d, scale)
                }),
                Self::Quantized32 => {
                    let kernel = conversion::om_common_copy_float_to_int32(scale, offset);
                    convert::<_, i32, false>(region, src, dst, 1, kernel)
                }
                Self::Quantized64 => {
                    let kernel = conversion::om_common_copy_double_to_int64(scale, offset);
                    convert::<_, i64, false>(region, src, dst, 1, kernel)
                }
                _ => convert::<MaybeUninit<u8>, _, false>(
                    region,
                    src,
                    dst,
                    usize::from(self.width()),
                    |s, d| d.copy_from_slice(s),
                ),
            }
        }
        false
    }

    pub(super) fn can_reconstruct(self) -> bool {
        matches!(
            self,
            Self::Quantized16
                | Self::Quantized32
                | Self::Short(_)
                | Self::Byte(_)
                | Self::Int(_)
                | Self::Long(_)
                | Self::Fpx32
                | Self::Fpx64
        )
    }

    /// # Safety
    /// Provide the initialized scratch rectangle and a disjoint writable
    /// cube, both aligned for their respective types.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn decode_runs(
        self,
        region: &Region<impl Axes + ?Sized>,
        scale: f32,
        offset: f32,
        src: *const u8,
        dst: *mut u8,
    ) {
        // SAFETY: reverse the typed pairs, allowing uninitialized output.
        unsafe {
            if let Some((start, stride)) = region.pending_rows {
                macro_rules! restore {
                    ($word:ty,$dest:ty,$combine:expr,$convert:expr) => {{
                        let input = slice::from_raw_parts(src.cast::<$word>(), region.elements());
                        let output = slice::from_raw_parts_mut(
                            dst.cast::<MaybeUninit<$dest>>(),
                            region.cube_len(),
                        );
                        reconstruct(input, &mut output[start..], stride, $combine, $convert);
                    }};
                }
                return match self {
                    Self::Quantized16 if scale == 1.0 && offset == 0.0 => {
                        restore!(i16, f32, i16::wrapping_add, |a, b| {
                            common::copy_int16_to_float_impl(a, b, 1., 0.)
                        })
                    }
                    Self::Quantized16 => {
                        restore!(i16, f32, i16::wrapping_add, |a, b| common::scaled_int16(
                            a, b, scale, offset
                        ))
                    }
                    Self::Quantized32 => restore!(i32, f32, i32::wrapping_add, |a, b| {
                        common::copy_int32_to_float_impl(a, b, scale, offset)
                    }),
                    Self::Fpx32 => restore!(u32, u32, |a, b| a ^ b, store_row),
                    Self::Fpx64 => restore!(u64, u64, |a, b| a ^ b, store_row),
                    Self::Byte(_) => restore!(u8, u8, u8::wrapping_add, store_row),
                    Self::Short(_) => restore!(u16, u16, u16::wrapping_add, store_row),
                    Self::Int(_) => restore!(u32, u32, u32::wrapping_add, store_row),
                    Self::Long(_) => restore!(u64, u64, u64::wrapping_add, store_row),
                    _ => unreachable!(),
                };
            }
            match self {
                Self::Quantized16 => {
                    let kernel = conversion::om_common_copy_int16_to_float(scale, offset);
                    convert::<_, MaybeUninit<f32>, true>(region, src, dst, 1, kernel)
                }
                Self::Log16 => convert::<_, MaybeUninit<f32>, true>(region, src, dst, 1, |s, d| {
                    common::restore_log10(s, d, scale)
                }),
                Self::Quantized32 => {
                    let kernel = conversion::om_common_copy_int32_to_float(scale, offset);
                    convert::<_, MaybeUninit<f32>, true>(region, src, dst, 1, kernel)
                }
                Self::Quantized64 => {
                    let kernel = conversion::om_common_copy_int64_to_double(scale, offset);
                    convert::<_, MaybeUninit<f64>, true>(region, src, dst, 1, kernel)
                }
                _ => convert::<MaybeUninit<u8>, _, true>(
                    region,
                    src,
                    dst,
                    usize::from(self.width()),
                    |s, d| d.copy_from_slice(s),
                ),
            }
        }
    }
}

#[inline(always)]
fn store_row<T: Copy>(src: &[T; 32], dst: &mut [MaybeUninit<T>; 32]) {
    for (out, &v) in dst.iter_mut().zip(src) {
        out.write(v);
    }
}

// Keep the predictor in the word domain, including the missing-value sentinel.
fn reconstruct<T: Copy + Default, D>(
    src: &[T],
    dst: &mut [MaybeUninit<D>],
    stride: usize,
    combine: impl Fn(T, T) -> T,
    convert: impl Fn(&[T; 32], &mut [MaybeUninit<D>; 32]),
) {
    common::with_conversion_features(
        #[inline(always)]
        || {
            let mut prior = [T::default(); 32];
            for (row, out) in src.as_chunks::<32>().0.iter().zip(dst.chunks_mut(stride)) {
                for i in 0..32 {
                    prior[i] = combine(prior[i], row[i]);
                }
                convert(&prior, out.first_chunk_mut().unwrap());
            }
        },
    );
}

fn delta_rows<T: Copy + Default>(
    src: &[f32],
    dst: &mut [T],
    stride: usize,
    convert: impl Fn(&[f32; 32], &mut [T; 32]),
    sub: impl Fn(T, T) -> T,
) {
    common::with_conversion_features(
        #[inline(always)]
        || {
            // A zero predictor leaves the first quantized row unchanged.
            let mut previous = [T::default(); 32];
            for (row, deltas) in src.chunks(stride).zip(dst.as_chunks_mut::<32>().0) {
                let mut current = [T::default(); 32];
                convert(row.first_chunk().unwrap(), &mut current);
                for i in 0..32 {
                    deltas[i] = sub(current[i], previous[i]);
                }
                previous = current;
            }
        },
    );
}

// SAFETY: the caller supplies disjoint aligned spans for the complete
// region. D must allow uninitialized elements on decode. Each element is
// one typed value for conversions or a whole word of bytes for raw copies.
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn convert<S, D, const DECODE: bool>(
    region: &Region<impl Axes + ?Sized>,
    src: *const u8,
    dst: *mut u8,
    units: usize,
    mut f: impl FnMut(&[S], &mut [D]),
) {
    let (input, output) = if DECODE {
        (region.elements(), region.cube_len())
    } else {
        (region.cube_len(), region.elements())
    };
    // SAFETY: the encoding selects the primitive types and direction above.
    let (src, dst) = unsafe {
        (
            slice::from_raw_parts(src.cast(), input * units),
            slice::from_raw_parts_mut(dst.cast(), output * units),
        )
    };
    // Keep slicing in the strided loop even when LLVM inlines the CPU kernel.
    region.for_each_run(
        #[inline(always)]
        |chunk, cube, n| {
            let (i, j) = if DECODE { (chunk, cube) } else { (cube, chunk) };
            f(
                &src[i * units..(i + n) * units],
                &mut dst[j * units..(j + n) * units],
            )
        },
    );
}

#[allow(unsafe_code)]
fn words<T: codec::Word>(buf: &mut [u8]) -> Result<&mut [T], OmError_t> {
    let ptr = buf.as_mut_ptr().cast::<T>();
    if !ptr.is_aligned() || !buf.len().is_multiple_of(size_of::<T>()) {
        return Err(OmError_t::ERROR_INVALID_PARAMETER);
    }
    // SAFETY: Word is sealed to padding-free unsigned primitives.
    // Every bit pattern is valid in both directions. The exclusive
    // reborrow covers the same aligned span of whole words.
    Ok(unsafe { core::slice::from_raw_parts_mut(ptr, buf.len() / size_of::<T>()) })
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests;
