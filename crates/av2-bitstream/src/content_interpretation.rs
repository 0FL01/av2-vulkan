//! Content interpretation OBU (`OBU_CONTENT_INTERPRETATION`), following AVM v1.0.0
//! `av2/decoder/obu_ci.c` and `av2_read_color_info()`.
use crate::{BitReader, Error, Result};

/// CICP color metadata and sample range carried by a [`ContentInterpretation`] OBU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorInfo {
    /// ISO/IEC 23091-2 (CICP) color primaries (`2` = unspecified).
    pub color_primaries: u8,
    /// CICP transfer characteristics (`2` = unspecified).
    pub transfer_characteristics: u8,
    /// CICP matrix coefficients (`2` = unspecified).
    pub matrix_coefficients: u8,
    /// `true` for full range (0..max), `false` for limited/video range.
    pub full_range: bool,
}

impl Default for ColorInfo {
    fn default() -> Self {
        Self {
            color_primaries: 2,
            transfer_characteristics: 2,
            matrix_coefficients: 2,
            full_range: false,
        }
    }
}

/// Optional timing information carried by a [`ContentInterpretation`] OBU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimingInfo {
    pub num_units_in_display_tick: u32,
    pub time_scale: u32,
    pub num_ticks_per_elemental_duration: Option<u32>,
}

impl TimingInfo {
    /// Frame rate as a rational `(numerator, denominator)`.
    pub fn fps_ratio(&self) -> Option<(u64, u64)> {
        let denom = u64::from(self.num_units_in_display_tick)
            .checked_mul(u64::from(self.num_ticks_per_elemental_duration.unwrap_or(1)))?;
        if self.time_scale > 0 && denom > 0 {
            Some((u64::from(self.time_scale), denom))
        } else {
            None
        }
    }

    /// Frame rate in frames per second.
    pub fn fps(&self) -> Option<f64> {
        let (num, den) = self.fps_ratio()?;
        Some(num as f64 / den as f64)
    }
}

/// Parsed payload of an `OBU_CONTENT_INTERPRETATION` unit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContentInterpretation {
    pub scan_type_idc: u8,
    pub color: ColorInfo,
    pub chroma_sample_position: [u32; 2],
    /// Optional sample aspect ratio `(width, height)`.
    pub sar: Option<(u32, u32)>,
    pub timing: Option<TimingInfo>,
}

const SAR_TABLE: [(u32, u32); 16] = [
    (1, 1),
    (12, 11),
    (10, 11),
    (16, 11),
    (40, 33),
    (24, 11),
    (20, 11),
    (32, 11),
    (80, 33),
    (18, 11),
    (15, 11),
    (64, 33),
    (160, 99),
    (4, 3),
    (3, 2),
    (2, 1),
];

impl ContentInterpretation {
    pub fn parse(payload: &[u8]) -> Result<Self> {
        let r = &mut BitReader::new(payload);
        let scan_type_idc = r.f(2)? as u8;
        let color_desc_present = r.flag()?;
        let csp_present = r.flag()?;
        let sar_present = r.flag()?;
        let timing_present = r.flag()?;
        let _reserved = r.f(2)?;

        let color = if color_desc_present { parse_color_info(r)? } else { ColorInfo::default() };

        let chroma_sample_position = if csp_present {
            let first = r.uvlc()?;
            let second = if scan_type_idc != 1 { r.uvlc()? } else { first };
            [first, second]
        } else {
            [0, 0]
        };

        let sar = if sar_present {
            match r.f(8)? {
                0 => None,
                idc @ 1..=16 => Some(SAR_TABLE[(idc - 1) as usize]),
                255 => Some((r.uvlc()?, r.uvlc()?)),
                _ => return Err(Error::Invalid("sar_aspect_ratio_idc")),
            }
        } else {
            None
        };

        let timing = if timing_present {
            let num_units_in_display_tick = r.f(32)?;
            let time_scale = r.f(32)?;
            if num_units_in_display_tick == 0 || time_scale == 0 {
                return Err(Error::Invalid("content interpretation timing info"));
            }
            let num_ticks_per_elemental_duration = if r.flag()? {
                let minus1 = r.uvlc()?;
                Some(minus1.checked_add(1).ok_or(Error::Invalid("num_ticks_per_elemental"))?)
            } else {
                None
            };
            Some(TimingInfo {
                num_units_in_display_tick,
                time_scale,
                num_ticks_per_elemental_duration,
            })
        } else {
            None
        };

        if !r.flag()? {
            r.trailing_bits()?;
        }

        Ok(Self { scan_type_idc, color, chroma_sample_position, sar, timing })
    }
}

fn parse_color_info(r: &mut BitReader) -> Result<ColorInfo> {
    let idc = r.rice_golomb(2)?;
    if idc > 127 {
        return Err(Error::Invalid("color_description_idc"));
    }
    let (color_primaries, transfer_characteristics, matrix_coefficients) = match idc {
        0 => (r.f(8)? as u8, r.f(8)? as u8, r.f(8)? as u8),
        1 => (1, 1, 1),  // BT.709 SDR
        2 => (9, 16, 9), // BT.2100 PQ
        3 => (9, 18, 9), // BT.2100 HLG
        4 => (1, 13, 0), // sRGB
        5 => (1, 13, 5), // sYCC
        _ => (2, 2, 2),  // reserved -> unspecified
    };
    let full_range = r.flag()?;
    Ok(ColorInfo { color_primaries, transfer_characteristics, matrix_coefficients, full_range })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Bits {
        bytes: Vec<u8>,
        used: u32,
    }

    impl Bits {
        fn flag(&mut self, value: bool) {
            if self.used == 0 {
                self.bytes.push(0);
            }
            if let Some(last) = self.bytes.last_mut() {
                *last |= u8::from(value) << (7 - self.used);
            }
            self.used = (self.used + 1) % 8;
        }

        fn f(&mut self, bits: u32, value: u32) {
            for bit in (0..bits).rev() {
                self.flag((value >> bit) & 1 != 0);
            }
        }

        fn rice2(&mut self, value: u32) {
            for _ in 0..value >> 2 {
                self.flag(true);
            }
            self.flag(false);
            self.f(2, value & 3);
        }

        fn uvlc(&mut self, value: u32) {
            let bits = (value + 1).ilog2();
            self.f(bits, 0);
            self.f(bits + 1, value + 1);
        }

        fn finish(mut self) -> Vec<u8> {
            self.flag(false); // no extension
            self.flag(true); // trailing one bit
            self.bytes
        }
    }

    fn header(bits: &mut Bits, scan: u32, color: bool, csp: bool, sar: bool, timing: bool) {
        bits.f(2, scan);
        bits.flag(color);
        bits.flag(csp);
        bits.flag(sar);
        bits.flag(timing);
        bits.f(2, 0);
    }

    #[test]
    fn parses_presets_and_explicit_color() {
        let mut b = Bits::default();
        header(&mut b, 1, true, false, false, false);
        b.rice2(1); // BT.709 SDR
        b.flag(false); // limited range
        let ci = ContentInterpretation::parse(&b.finish()).unwrap();
        assert_eq!(
            ci.color,
            ColorInfo {
                color_primaries: 1,
                transfer_characteristics: 1,
                matrix_coefficients: 1,
                full_range: false,
            }
        );

        let mut b = Bits::default();
        header(&mut b, 1, true, false, false, false);
        b.rice2(2); // BT.2100 PQ
        b.flag(true); // full range
        let ci = ContentInterpretation::parse(&b.finish()).unwrap();
        assert_eq!(
            ci.color,
            ColorInfo {
                color_primaries: 9,
                transfer_characteristics: 16,
                matrix_coefficients: 9,
                full_range: true,
            }
        );

        let mut b = Bits::default();
        header(&mut b, 1, true, false, false, false);
        b.rice2(4); // sRGB
        b.flag(true);
        let ci = ContentInterpretation::parse(&b.finish()).unwrap();
        assert_eq!(
            ci.color,
            ColorInfo {
                color_primaries: 1,
                transfer_characteristics: 13,
                matrix_coefficients: 0,
                full_range: true,
            }
        );

        let mut b = Bits::default();
        header(&mut b, 1, true, false, false, false);
        b.rice2(0); // explicit
        b.f(8, 6);
        b.f(8, 6);
        b.f(8, 6);
        b.flag(true);
        let ci = ContentInterpretation::parse(&b.finish()).unwrap();
        assert_eq!(
            ci.color,
            ColorInfo {
                color_primaries: 6,
                transfer_characteristics: 6,
                matrix_coefficients: 6,
                full_range: true,
            }
        );
    }

    #[test]
    fn parses_sar_timing_and_rejects_invalid_color_idc() {
        let mut b = Bits::default();
        header(&mut b, 1, false, true, true, true);
        b.uvlc(2); // csp[0] = csp[1] for progressive (scan == 1)
        b.f(8, 1); // SAR 1:1
        b.f(32, 1001);
        b.f(32, 30000);
        b.flag(true);
        b.uvlc(0);
        let ci = ContentInterpretation::parse(&b.finish()).unwrap();
        assert_eq!(ci.chroma_sample_position, [2, 2]);
        assert_eq!(ci.sar, Some((1, 1)));
        assert_eq!(
            ci.timing,
            Some(TimingInfo {
                num_units_in_display_tick: 1001,
                time_scale: 30000,
                num_ticks_per_elemental_duration: Some(1),
            })
        );
        let timing = ci.timing.unwrap();
        assert_eq!(timing.fps_ratio(), Some((30000, 1001)));
        assert!((timing.fps().unwrap() - 30000.0 / 1001.0).abs() < 1e-9);

        let mut b = Bits::default();
        header(&mut b, 1, true, false, false, false);
        b.rice2(128);
        b.flag(false);
        assert!(ContentInterpretation::parse(&b.finish()).is_err());
    }
}
