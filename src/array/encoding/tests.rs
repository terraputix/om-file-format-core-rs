use super::*;
use crate::array::Scratch;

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
                &region,
                2.,
                3.,
                source.as_ptr().cast(),
                scratch.as_mut_ptr().cast(),
            );
            encoding.decode_runs(
                &region,
                2.,
                3.,
                scratch.as_ptr().cast(),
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
    let mut scratch = [0i64; 3];
    let mut output = [MaybeUninit::<f64>::uninit(); 3];
    // SAFETY: all spans have three aligned, disjoint eight-byte elements.
    let actual = unsafe {
        encoding.encode_runs(
            &region,
            2.,
            3.,
            source.as_ptr().cast(),
            scratch.as_mut_ptr().cast(),
        );
        encoding.decode_runs(
            &region,
            2.,
            3.,
            scratch.as_ptr().cast(),
            output.as_mut_ptr().cast(),
        );
        output.map(|v| v.assume_init())
    };
    assert_eq!(scratch, [7, -8589934586, i64::MAX]);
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
            assert!(!samples.store(&line, &packed, reference.as_mut_slice()));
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
