//! Where the time goes: with `AV2_ENC_TRACE=1`, the sum of each stage over all frames.
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

static TIMES: Mutex<BTreeMap<&str, (Duration, u32)>> = Mutex::new(BTreeMap::new());

fn is_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("AV2_ENC_TRACE").is_some_and(|value| value != "0"))
}

/// Adds the time that `f` takes to a stage.
pub fn stage<T>(name: &'static str, f: impl FnOnce() -> T) -> T {
    if !is_on() {
        return f();
    }
    let start = Instant::now();
    let result = f();
    add(name, start.elapsed());
    result
}

/// Adds time to a stage.
pub fn add(name: &'static str, time: Duration) {
    if is_on() {
        let mut times = TIMES.lock().unwrap_or_else(|e| e.into_inner());
        let entry = times.entry(name).or_default();
        *entry = (entry.0 + time, entry.1 + 1);
    }
}

/// Prints the stages. Those of frames that are coded at the same time overlap.
pub fn report() {
    for (name, (time, count)) in &*TIMES.lock().unwrap_or_else(|e| e.into_inner()) {
        eprintln!("{name:<28} {:>8.2} s {count:>5} x", time.as_secs_f64());
    }
}
