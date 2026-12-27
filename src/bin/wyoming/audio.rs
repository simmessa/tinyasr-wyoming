//! Wyoming `audio-chunk` payloads (raw PCM) into the 16 kHz mono f32 in [-1, 1] the models eat.
//!
//! Samples are little-endian signed integers of `width` bytes each (unsigned when `width` is 1, as in WAV files),
//! interleaved by channel. Anything else in [`tinyasr::lid::RATES`] is resampled to 16 kHz with the library's
//! windowed-sinc resampler. Chunks are converted on their own: at other rates the first and last sample of each
//! chunk lose a little of the filter's reach, which speech recognition does not notice (16 kHz clients - the
//! common case - are not resampled at all).

use tinyasr::lid::resample;

pub struct Converter {
    rate: u32,
    width: usize,
    channels: usize,
}

impl Converter {
    pub fn new(rate: u32, width: u32, channels: u32) -> Result<Converter, String> {
        if rate < 1_000 || rate > 768_000 {
            return Err(format!("audio rate {rate} out of range (1000..=768000)"));
        }
        if !(1..=4).contains(&width) {
            return Err(format!("audio width {width} not supported (1..=4 bytes)"));
        }
        if channels == 0 || channels > 2 {
            return Err(format!("audio channels {channels} not supported (1 or 2)"));
        }
        Ok(Converter { rate, width: width as usize, channels: channels as usize })
    }

    /// Decode one chunk to 16 kHz mono f32. Trailing bytes that do not fill a whole sample frame are ignored.
    pub fn convert(&self, pcm: &[u8]) -> Vec<f32> {
        let frame = self.width * self.channels;
        let frames = pcm.len() / frame;
        let mut out = vec![0f32; frames];
        for (i, f) in out.iter_mut().enumerate().take(frames) {
            let base = i * frame;
            let mut sum = 0f32;
            for c in 0..self.channels {
                sum += sample(&pcm[base + c * self.width..base + (c + 1) * self.width], self.width);
            }
            *f = sum / self.channels as f32;
        }
        if self.rate != 16_000 {
            out = resample(&out, self.rate, 16_000);
        }
        out
    }
}

/// One sample of `width` bytes (little-endian; unsigned when width is 1) as f32 in [-1, 1).
fn sample(b: &[u8], width: usize) -> f32 {
    match width {
        1 => (b[0] as f32 - 128.0) / 128.0,
        2 => i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0,
        3 => {
            let v = (b[0] as i32) | (b[1] as i32) << 8 | (b[2] as i32) << 16;
            let v = if v & 0x80_0000 != 0 { v | !0xFFFFFF } else { v };
            v as f32 / 8388608.0
        }
        _ => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2147483648.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widths_and_channels() {
        // 8-bit unsigned: 128 is silence, 0 and 255 the extremes
        let c = Converter::new(16_000, 1, 1).unwrap();
        let x = c.convert(&[128, 0, 255]);
        assert!((x[0]).abs() < 1e-6 && (x[1] + 1.0).abs() < 1e-6 && (x[2] - 127.0 / 128.0).abs() < 1e-6);

        // 16-bit signed LE
        let c = Converter::new(16_000, 2, 1).unwrap();
        let x = c.convert(&[-128i16, 0, 127].map(|s| (s as u16).to_le_bytes()).concat());
        assert!((x[0] + 128.0 / 32768.0).abs() < 1e-6 && x[1].abs() < 1e-6 && (x[2] - 127.0 / 32768.0).abs() < 1e-6);

        // stereo averages the channels
        let c = Converter::new(16_000, 2, 2).unwrap();
        let x = c.convert(&[(1000i16).to_le_bytes(), (3000i16).to_le_bytes()].concat());
        assert!((x[0] - 2000.0 / 32768.0).abs() < 1e-6);

        // 24-bit and 32-bit
        let c = Converter::new(16_000, 3, 1).unwrap();
        let x = c.convert(&[0x00, 0x00, 0x10, 0x00, 0x00, 0x80]); // +2^20 and -2^23
        assert!((x[0] - 0.125).abs() < 1e-6 && (x[1] + 1.0).abs() < 1e-6);
        let c = Converter::new(16_000, 4, 1).unwrap();
        let x = c.convert(&(16384i32).to_le_bytes());
        assert!((x[0] - 16384.0 / 2147483648.0).abs() < 1e-6);

        // a trailing partial frame is ignored, not panicked on
        let c = Converter::new(16_000, 2, 1).unwrap();
        assert_eq!(c.convert(&[0, 1, 2]).len(), 1);
    }

    #[test]
    fn resamples_to_16k() {
        let c = Converter::new(48_000, 2, 1).unwrap();
        let pcm: Vec<u8> = (0..4800i16).map(|i| ((i % 200) as u16).to_le_bytes()).flatten().collect();
        let x = c.convert(&pcm);
        // 4800 samples at 48 kHz -> 1600 at 16 kHz (within a sample of the ratio)
        assert!((x.len() as i64 - 1600).abs() <= 2, "{}", x.len());
        assert!(x.iter().all(|v| v.abs() < 1.1));
        // 8 kHz doubles
        let c = Converter::new(8_000, 2, 1).unwrap();
        let x = c.convert(&pcm);
        assert!((x.len() as i64 - 9600).abs() <= 2, "{}", x.len());
    }

    #[test]
    fn rejects_bad_formats() {
        assert!(Converter::new(16_000, 5, 1).is_err());
        assert!(Converter::new(100, 2, 1).is_err());
        assert!(Converter::new(16_000, 2, 3).is_err());
        assert!(Converter::new(16_000, 2, 0).is_err());
    }
}
