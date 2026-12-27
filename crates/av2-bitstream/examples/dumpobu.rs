//! Prints the OBU structure of a stream: `dumpobu <file.obu>`.
use av2_bitstream::*;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: dumpobu <file.obu>")?;
    let data = std::fs::read(path)?;
    for obu in ObuIter::new(&data) {
        let obu = obu?;
        println!(
            "{:?} payload {} bytes: {:02x?}",
            obu.header.obu_type,
            obu.payload.len(),
            &obu.payload[..obu.payload.len().min(40)]
        );
    }
    Ok(())
}
