use super::*;
use crate::array::{Region, Scratch};

#[test]
fn quantized_rows_use_matching_types_and_initialize_output() {
    use core::mem::MaybeUninit;
    use OmCompression_t::*;
    use OmDataType_t::*;
    let axis = |n| {
        [crate::array::Axis {
            dimension: n,
            chunk: n,
            count: n,
            cube_dimension: n,
            offset: 0,
            cube_offset: 0,
        }]
    };
    let axes = axis(4);
    let region = crate::array::Region::read(&axes[..], 0, false);
    let source = [0.0f32, 9.0, 99.0, f32::NAN];
    for compression in [
        COMPRESSION_PFOR_DELTA2D_INT16,
        COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC,
        COMPRESSION_PFOR_DELTA2D,
    ] {
        let encoding = Encoding::new(DATA_TYPE_FLOAT_ARRAY, compression).unwrap();
        let mut storage = Scratch::new(16).unwrap();
        let scratch = storage.as_mut_slice();
        let mut output = [MaybeUninit::<f32>::uninit(); 4];
        // SAFETY: four f32 elements, aligned scratch for four i16 or i32
        // words and a separate output initialized by decode_runs.
        let actual = unsafe {
            encoding.encode_runs(
                region.values(),
                2.,
                3.,
                source.as_ptr().cast(),
                scratch.as_mut_ptr().cast(),
            );
            encoding.decode_runs(
                region.values(),
                2.,
                3.,
                Some(scratch),
                output.as_mut_ptr().cast(),
            );
            output.map(|v| v.assume_init())
        };
        if compression == COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC {
            assert_eq!(
                scratch[..8],
                [0i16, 2, 4, i16::MAX].map(i16::to_ne_bytes).as_flattened()[..]
            );
            // powf is platform-dependent. Miri also perturbs its last bits.
            for (&got, &input) in actual[..3].iter().zip(&source) {
                assert!((got - input).abs() <= 8. * f32::EPSILON * (input + 1.));
            }
        } else {
            if compression == COMPRESSION_PFOR_DELTA2D_INT16 {
                assert_eq!(
                    scratch[..8],
                    [6i16, 24, 204, i16::MAX]
                        .map(i16::to_ne_bytes)
                        .as_flattened()[..]
                );
            } else {
                assert_eq!(
                    scratch,
                    [6i32, 24, 204, i32::MAX]
                        .map(i32::to_ne_bytes)
                        .as_flattened()
                );
            }
            assert_eq!(actual[..3], source[..3]);
        }
        assert!(actual[3].is_nan());
    }
    let encoding = Encoding::new(DATA_TYPE_DOUBLE_ARRAY, COMPRESSION_PFOR_DELTA2D).unwrap();
    let axes = axis(3);
    let region = crate::array::Region::read(&axes[..], 0, false);
    let source = [0.5f64, -4294967296.0, f64::NAN];
    let mut storage = Scratch::new(24).unwrap();
    let scratch = storage.as_mut_slice();
    let mut output = [MaybeUninit::<f64>::uninit(); 3];
    // SAFETY: all spans have three aligned, disjoint eight-byte elements.
    let actual = unsafe {
        encoding.encode_runs(
            region.values(),
            2.,
            3.,
            source.as_ptr().cast(),
            scratch.as_mut_ptr().cast(),
        );
        encoding.decode_runs(
            region.values(),
            2.,
            3.,
            Some(scratch),
            output.as_mut_ptr().cast(),
        );
        output.map(|v| v.assume_init())
    };
    assert_eq!(
        scratch,
        [7, -8589934586, i64::MAX]
            .map(i64::to_ne_bytes)
            .as_flattened()
    );
    assert_eq!(actual[..2], source[..2]);
    assert!(actual[2].is_nan());
}

#[test]
fn quantized_deltas_match_separate_passes_in_a_padded_cube() {
    use crate::array::{element::Samples, Source};
    let source = Source {
        dimensions: &[5, 32],
        chunks: &[5, 32],
        cube: &[7, 39],
    };
    let region = Region::write(&source, Some(&[1, 3]), 0, 0, None).unwrap();
    let values = [
        f32::NAN,
        -0.0,
        0.25,
        -0.25,
        -16384.,
        16384.,
        f32::MIN,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let input: Vec<_> = (0..7 * 39).map(|i| values[i % values.len()]).collect();
    for codec in [
        OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16,
        OmCompression_t::COMPRESSION_PFOR_DELTA2D,
    ] {
        for (scale, offset) in [(2., 0.), (20., -1.5), (0., 0.)] {
            let samples =
                Samples::new(OmDataType_t::DATA_TYPE_FLOAT_ARRAY, codec, scale, offset).unwrap();
            let encoding = samples.encoding();
            let len = region.elements() * usize::from(encoding.width());
            let mut reference = Scratch::new(len).unwrap();
            let mut fused = Scratch::new(len).unwrap();
            let mut expected = [0; 1024];
            let mut actual = [0; 1024];
            let packed: Vec<_> = input
                .as_chunks::<39>()
                .0
                .iter()
                .skip(1)
                .take(5)
                .flat_map(|row| row[3..35].iter().copied())
                .collect();
            // A flat input takes the ordinary conversion path.
            let flat = Source {
                dimensions: &[160],
                chunks: &[160],
                cube: &[160],
            };
            let line = Region::write(&flat, None, 0, 0, None).unwrap();
            samples.store(line.values(), &packed, reference.as_mut_slice());
            let mut chunk = encoding.chunk(reference.as_mut_slice()).unwrap();
            chunk.filter::<false>(32, 160, 0..32);
            let n = chunk.encode(&mut expected).unwrap();
            let m = region
                .encode(encoding, fused.as_mut_slice(), &mut actual, |r, d| {
                    samples.store(r, &input, d)
                })
                .unwrap();
            assert_eq!(fused.as_mut_slice(), reference.as_mut_slice());
            assert_eq!(&actual[..m], &expected[..n]);
        }
    }
}

fn check_reconstruction<T: crate::array::Element>(codec: OmCompression_t, scale: f32, offset: f32) {
    use crate::array::{element::Samples, Axis, Boundary};
    let samples = Samples::new(T::ARRAY_TYPE, codec, scale, offset).unwrap();
    let encoding = samples.encoding();
    let len = 160 * usize::from(encoding.width());
    let mut scratch = Scratch::new(len).unwrap();
    let raw = scratch.as_mut_slice();
    for (i, v) in raw.iter_mut().enumerate() {
        *v = (i as u8).wrapping_mul(151);
    }
    // Missing integers, signed extrema and noncanonical floating NaNs.
    raw[..16].fill(0xff);
    raw[16..24].fill(0);
    for chunk in raw[24..40].chunks_mut(usize::from(encoding.width())) {
        chunk.fill(0xff);
        if cfg!(target_endian = "little") {
            *chunk.last_mut().unwrap() = 0x7f;
        } else {
            chunk[0] = 0x7f;
        }
    }
    let mut wire = [0; 2048];
    let mut chunk = encoding.chunk(raw).unwrap();
    chunk.filter::<false>(32, 160, 0..32);
    let used = chunk.encode(&mut wire).unwrap();
    let residuals = raw.to_vec();

    for (planes, rows, cols) in [(1, 5, 32), (1, 4, 32), (1, 5, 31), (5, 1, 32)] {
        let axis = |n, count| Axis {
            dimension: n,
            chunk: n,
            count,
            offset: n - count,
            cube_offset: 1,
            cube_dimension: count + 3,
        };
        let axes = [axis(planes, planes), axis(5 / planes, rows), axis(32, cols)];
        let region = || Region::read(&axes[..], 0, false);
        let mut expected = vec![0xabu8; region().cube_len() * size_of::<T>()];
        let mut dst = Scratch::new(expected.len()).unwrap();
        let mut reference = Scratch::new(len).unwrap();
        reference.as_mut_slice().copy_from_slice(&residuals);
        encoding
            .chunk(reference.as_mut_slice())
            .unwrap()
            .filter::<true>(32, 160, 0..32);
        let restore = |r: Transfer<'_, [Axis]>, src: &[u8], dst: &mut [u8]| {
            // SAFETY: disjoint aligned words and padded cube of the selected type.
            unsafe { encoding.decode_runs(r, scale, offset, Some(src), dst.as_mut_ptr()) }
        };
        dst.as_mut_slice().fill(0xab);
        restore(
            region().values(),
            reference.as_mut_slice(),
            dst.as_mut_slice(),
        );
        expected.copy_from_slice(dst.as_mut_slice());
        dst.as_mut_slice().fill(0xab);
        let n = region()
            .decode(encoding, &wire[..used], raw, Boundary::Exact, |r, src| {
                assert_eq!(r.deltas.is_some(), planes == 1 && rows == 5 && cols == 32);
                restore(r, src.unwrap(), dst.as_mut_slice());
            })
            .unwrap();
        assert_eq!(used, n);
        assert_eq!(dst.as_mut_slice(), expected);
        if planes == 1 && rows == 5 && cols == 32 {
            assert_eq!(raw, residuals);
        }
        assert!(region()
            .decode(
                encoding,
                &wire[..used + 1],
                raw,
                Boundary::Exact,
                |_, _| panic!()
            )
            .is_err());
    }
}

#[test]
fn reconstruct_and_rescale_preserves_padded_and_clipped_cubes() {
    use OmCompression_t::*;
    check_reconstruction::<f32>(COMPRESSION_PFOR_DELTA2D_INT16, 1., 0.);
    check_reconstruction::<f32>(COMPRESSION_PFOR_DELTA2D_INT16, 20., -2.);
    check_reconstruction::<f32>(COMPRESSION_PFOR_DELTA2D, 10., 0.5);
}

#[test]
fn empty_complete_rows_contain_values_even_when_fusion_is_available() {
    use crate::array::{element::Samples, Axis, Boundary};
    let axis = |n| Axis {
        dimension: n,
        chunk: n,
        count: n,
        cube_dimension: n,
        offset: 0,
        cube_offset: 0,
    };
    let axes = [axis(2), axis(32)];
    let region = Region::read(&axes[..], 0, false);
    for codec in [
        OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16,
        OmCompression_t::COMPRESSION_PFOR_DELTA2D,
    ] {
        let samples = Samples::new(OmDataType_t::DATA_TYPE_FLOAT_ARRAY, codec, 20., 0.).unwrap();
        let mut scratch = Scratch::new(64 * 4).unwrap();
        let mut output = [0.; 64];
        let consumed = region
            .decode(
                samples.encoding(),
                &[],
                scratch.as_mut_slice(),
                Boundary::Exact,
                |transfer, src| samples.restore(transfer, src, &mut output),
            )
            .unwrap();
        assert_eq!(consumed, 0);
        assert!(output.into_iter().all(f32::is_nan));
    }
}
