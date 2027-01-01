//! Reads Y4M files with 4:2:0 chroma and 8 or 10 bits.
use crate::Picture;
use av2_dsp::plane::Plane;
use std::io::{BufRead, Error, ErrorKind, Read, Result};

fn invalid(text: &str) -> Error {
    Error::new(ErrorKind::InvalidData, text)
}

/// The size and the bit depth of the pictures in a Y4M file.
pub fn read_header(input: &mut impl BufRead) -> Result<(usize, usize, u8)> {
    let number = |text: &str| text.parse().map_err(|_| invalid("not a number"));
    let mut line = String::new();
    input.take(1000).read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    if parts.next() != Some("YUV4MPEG2") {
        return Err(invalid("not a Y4M file"));
    }
    let (mut width, mut height, mut bit_depth) = (0, 0, 8);
    for part in parts {
        match part.split_at(1) {
            ("W", value) => width = number(value)?,
            ("H", value) => height = number(value)?,
            ("C", "420" | "420jpeg" | "420mpeg2" | "420paldv") => {}
            ("C", "420p10") => bit_depth = 10,
            ("C", _) => return Err(invalid("only 4:2:0 with 8 or 10 bits is supported")),
            _ => {}
        }
    }
    if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
        return Err(invalid("the picture size is not supported"));
    }
    Ok((width, height, bit_depth))
}

/// The next picture, or nothing at the end
pub fn read_picture(
    input: &mut impl BufRead,
    (width, height, bit_depth): (usize, usize, u8),
) -> Result<Option<Picture>> {
    let mut line = String::new();
    input.take(1000).read_line(&mut line)?;
    if line.is_empty() {
        return Ok(None);
    }
    let bytes = if bit_depth > 8 { 2 } else { 1 };
    let mut planes =
        [0, 1, 1].map(|ss| Plane::new(width.div_ceil(1 << ss), height.div_ceil(1 << ss)));
    for plane in &mut planes {
        let mut row = vec![0; plane.width * bytes];
        for y in 0..plane.height {
            input.read_exact(&mut row)?;
            for (sample, bytes) in plane.block_mut(0, y).iter_mut().zip(row.chunks(bytes)) {
                *sample = bytes.iter().rev().fold(0, |value, &byte| value << 8 | u16::from(byte));
            }
        }
    }
    Ok(Some(Picture { width, height, planes }))
}
