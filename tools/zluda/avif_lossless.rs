// GPLv3: lossless AVIF for the experimental MangaJaNai CLI build.
// This module is inserted into the pinned upstream encode.rs by patch_cli.py.
mod avif_lossless {
    use super::{Out, to_color};
    use libavif_sys as av;
    use std::{mem::MaybeUninit, ptr, slice};

    struct Image(*mut av::avifImage);
    impl Drop for Image {
        fn drop(&mut self) { unsafe { av::avifImageDestroy(self.0) } }
    }
    struct Encoder(*mut av::avifEncoder);
    impl Drop for Encoder {
        fn drop(&mut self) { unsafe { av::avifEncoderDestroy(self.0) } }
    }
    struct Data(av::avifRWData);
    impl Drop for Data {
        fn drop(&mut self) { unsafe { av::avifRWDataFree(&mut self.0) } }
    }

    fn check(result: av::avifResult, stage: &str) -> Result<(), String> {
        if result == av::AVIF_RESULT_OK { Ok(()) }
        else { Err(format!("avif lossless: {stage} failed (libavif result {result})")) }
    }

    pub(super) fn encode(img: &Out) -> Result<Vec<u8>, String> {
        if img.w == 0 || img.h == 0 || !(1..=4).contains(&img.channels) {
            return Err("avif lossless: invalid dimensions or channels".into());
        }
        let len = (img.w as usize).checked_mul(img.h as usize)
            .and_then(|n| n.checked_mul(img.channels as usize))
            .ok_or("avif lossless: image size overflow")?;
        if img.pixels.len() != len {
            return Err("avif lossless: invalid pixel buffer length".into());
        }
        // The grayscale layouts expand to RGB/RGBA, retaining gray and alpha
        // values exactly. Identity matrix + full-range 4:4:4 avoids rounding
        // and subsampling; AOM lossless preserves all planes.
        let (ch, pixels) = to_color(img);
        let stride = img.w.checked_mul(ch as u32).ok_or("avif lossless: row overflow")?;
        unsafe {
            let raw = av::avifImageCreate(img.w, img.h, 8, av::AVIF_PIXEL_FORMAT_YUV444);
            if raw.is_null() { return Err("avif lossless: image allocation failed".into()); }
            let image = Image(raw);
            (*image.0).yuvRange = av::AVIF_RANGE_FULL;
            (*image.0).colorPrimaries = av::AVIF_COLOR_PRIMARIES_BT709 as _;
            (*image.0).transferCharacteristics = av::AVIF_TRANSFER_CHARACTERISTICS_SRGB as _;
            (*image.0).matrixCoefficients = av::AVIF_MATRIX_COEFFICIENTS_IDENTITY as _;
            (*image.0).alphaPremultiplied = av::AVIF_FALSE as _;
            let mut rgb = MaybeUninit::<av::avifRGBImage>::uninit();
            av::avifRGBImageSetDefaults(rgb.as_mut_ptr(), image.0);
            let mut rgb = rgb.assume_init();
            rgb.format = if ch == 4 { av::AVIF_RGB_FORMAT_RGBA } else { av::AVIF_RGB_FORMAT_RGB };
            rgb.alphaPremultiplied = av::AVIF_FALSE as _;
            rgb.avoidLibYUV = av::AVIF_TRUE as _;
            rgb.pixels = pixels.as_ptr() as *mut u8; // API reads pixels only
            rgb.rowBytes = stride;
            check(av::avifImageRGBToYUV(image.0, &rgb), "RGB to identity planes")?;
            let raw = av::avifEncoderCreate();
            if raw.is_null() { return Err("avif lossless: encoder allocation failed".into()); }
            let encoder = Encoder(raw);
            (*encoder.0).codecChoice = av::AVIF_CODEC_CHOICE_AOM;
            (*encoder.0).maxThreads = 1; // batch already parallelizes pages
            (*encoder.0).speed = 6;
            (*encoder.0).quality = av::AVIF_QUALITY_LOSSLESS as _;
            (*encoder.0).qualityAlpha = av::AVIF_QUALITY_LOSSLESS as _;
            let mut output = Data(av::avifRWData { data: ptr::null_mut(), size: 0 });
            check(av::avifEncoderWrite(encoder.0, image.0, &mut output.0), "AOM encode")?;
            if output.0.data.is_null() || output.0.size == 0 || output.0.size > isize::MAX as usize {
                return Err("avif lossless: invalid encoded output".into());
            }
            Ok(slice::from_raw_parts(output.0.data, output.0.size).to_vec())
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        struct Decoder(*mut av::avifDecoder);
        impl Drop for Decoder {
            fn drop(&mut self) { unsafe { av::avifDecoderDestroy(self.0) } }
        }

        #[test]
        fn exact_avif_roundtrip_all_channel_layouts() {
            // Odd dimensions, high-frequency color, arbitrary alpha (including
            // transparent pixels with nonzero RGB), black/white and midtones.
            for channels in 1..=4u8 {
                let (w, h) = (17u32, 9u32);
                let mut pixels: Vec<u8> = (0..w*h*channels as u32)
                    .map(|i| ((i * 73 + (i / 7) * 31) % 256) as u8).collect();
                if channels % 2 == 0 {
                    pixels[channels as usize - 1] = 0;
                    pixels[0] = 197;
                }
                let img = Out { w, h, channels, pixels };
                // Exercise public dispatch, not just the private encoder.
                let encoded = super::super::encode(&img, crate::settings::Format::Avif, 1, None, true).unwrap();
                assert_eq!(&encoded[4..8], b"ftyp");
                let (ch, expected) = to_color(&img);
                unsafe {
                    let raw = av::avifImageCreateEmpty();
                    assert!(!raw.is_null());
                    let decoded = Image(raw);
                    let raw = av::avifDecoderCreate();
                    assert!(!raw.is_null());
                    let decoder = Decoder(raw);
                    (*decoder.0).codecChoice = av::AVIF_CODEC_CHOICE_AOM;
                    (*decoder.0).maxThreads = 1;
                    check(av::avifDecoderReadMemory(decoder.0, decoded.0, encoded.as_ptr(), encoded.len()), "decode").unwrap();
                    assert_eq!(((*decoded.0).width, (*decoded.0).height, (*decoded.0).depth), (w,h,8));
                    assert_eq!((*decoded.0).yuvFormat, av::AVIF_PIXEL_FORMAT_YUV444);
                    assert_eq!((*decoded.0).matrixCoefficients as u32, av::AVIF_MATRIX_COEFFICIENTS_IDENTITY as u32);
                    assert_eq!((*decoded.0).yuvRange, av::AVIF_RANGE_FULL);
                    let mut got = vec![0u8; expected.len()];
                    let mut rgb = MaybeUninit::<av::avifRGBImage>::uninit();
                    av::avifRGBImageSetDefaults(rgb.as_mut_ptr(), decoded.0);
                    let mut rgb = rgb.assume_init();
                    rgb.format = if ch == 4 { av::AVIF_RGB_FORMAT_RGBA } else { av::AVIF_RGB_FORMAT_RGB };
                    rgb.alphaPremultiplied = av::AVIF_FALSE as _;
                    rgb.avoidLibYUV = av::AVIF_TRUE as _;
                    rgb.pixels = got.as_mut_ptr();
                    rgb.rowBytes = w * ch as u32;
                    check(av::avifImageYUVToRGB(decoded.0, &mut rgb), "decode RGB").unwrap();
                    assert_eq!(got.as_slice(), expected.as_ref(), "{channels} channels");
                }
            }
        }
    }
}
