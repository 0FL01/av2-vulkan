//! Prints the frame headers of a stream: `dumpheader <file.obu>`.
use av2_bitstream::*;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: dumpheader <file.obu>")?;
    let data = std::fs::read(path)?;
    let mut parser = StreamParser::default();
    for obu in ObuIter::new(&data) {
        let obu = obu?;
        for event in parser.parse(&obu)? {
            if let Event::Decode(coded) = event {
                let h = &coded.header;
                println!(
                    "{:?} {}x{} q={} deblock={:?} cdef={:?} lr={:?}",
                    h.frame_type,
                    h.width,
                    h.height,
                    h.quant.base_q_idx,
                    h.deblock,
                    h.cdef.as_ref().map(|c| (c.damping, c.strengths.len(), c.strengths[0])),
                    h.lr.iter().map(|l| l.restoration_type).collect::<Vec<_>>(),
                );
            }
        }
    }
    Ok(())
}
