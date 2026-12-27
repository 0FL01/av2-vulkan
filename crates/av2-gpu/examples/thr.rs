//! Quick throughput-only benchmark: `thr <stream.obu> [seconds]`. Prints pictures per
//! second of the whole decoder, output left on the device, and with copies to host memory.
use av2_bitstream::ObuIter;
use av2_gpu::{BlockCache, Context, Decoder, Downloader, Error};
use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

#[global_allocator]
static ALLOCATOR: BlockCache = BlockCache::new();

/// Pictures that are copied at the same time.
const COPIES_IN_FLIGHT: usize = 4;

fn throughput(context: &Arc<Context>, data: &[u8], copy: bool, seconds: u64) -> Result<f64, Error> {
    let mut decoder = Decoder::new(context)?;
    let downloader = Downloader::new(context);
    let mut copies = VecDeque::new();
    let mut measure = |decoder: &mut Decoder, time: Duration| {
        let start = Instant::now();
        let mut count = 0;
        while start.elapsed() < time {
            for obu in ObuIter::new(data) {
                for picture in decoder.decode(&obu?)? {
                    count += 1;
                    if copy {
                        copies.push_back(downloader.start(&picture)?);
                    }
                }
                while copies.len() > COPIES_IN_FLIGHT {
                    copies.pop_front().map(|copy| copy.planes().map(drop)).transpose()?;
                }
            }
        }
        Ok::<_, Error>((count, start.elapsed()))
    };
    measure(&mut decoder, Duration::from_secs(1))?;
    let before = decoder.waits();
    let (count, time) = measure(&mut decoder, Duration::from_secs(seconds))?;
    let waits = decoder.waits();
    let frames = f64::from(waits.frames - before.frames);
    let each = |wait: Duration, before: Duration| (wait - before).as_secs_f64() * 1e3 / frames;
    println!(
        "waits per frame: {:.1} ms motion, {:.1} references, {:.1} device",
        each(waits.motion, before.motion),
        each(waits.references, before.references),
        each(waits.device, before.device)
    );
    decoder.finish()?;
    Ok(count as f64 / time.as_secs_f64())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: thr <stream.obu> [seconds]")?;
    let seconds = args.next().map(|s| s.parse::<u64>()).transpose()?.unwrap_or(2).max(1);
    let data = std::fs::read(path)?;
    let context = Context::new()?;
    println!("{}", context.device_name());
    println!("on device:  {:.1} pictures per second", throughput(&context, &data, false, seconds)?);
    println!("to host:    {:.1} pictures per second", throughput(&context, &data, true, seconds)?);
    if context.validation_errors() > 0 {
        return Err("validation errors".into());
    }
    Ok(())
}
