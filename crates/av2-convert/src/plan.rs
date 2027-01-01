//! Divides a video into parts that are encoded on their own.
use crate::source::Packet;

/// Pictures that are encoded together, from a key frame on
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    /// Between the last picture of the part before and the first one of this, in seconds
    pub start: Option<f64>,
    pub end: Option<f64>,
    /// How many packets the source has for it, and their size
    pub pictures: usize,
    pub bytes: u64,
}

/// The longest part that [`parts`] makes, for `length` pictures
pub fn longest(length: usize) -> usize {
    length + length / 2
}

/// Parts of about `length` pictures. They begin where the source has a key frame if there is one near:
/// that is mostly a new scene, which needs one anyway.
pub fn parts(packets: &[Packet], length: usize) -> Vec<Part> {
    let mut starts = vec![0];
    let mut from = 0;
    while packets.len() - from > longest(length) {
        let near = from + length * 5 / 8..=from + length * 5 / 4;
        let distance = |at: &usize| at.abs_diff(from + length);
        // Times have to differ to divide there.
        let can_start = |at: &usize| packets[*at - 1].time < packets[*at].time;
        let key = near.clone().filter(|&at| packets[at].is_key).filter(can_start);
        let any = (from + 1..packets.len()).filter(can_start);
        let Some(at) = key.min_by_key(distance).or_else(|| any.min_by_key(distance)) else { break };
        starts.push(at);
        from = at;
    }
    let between = |at: usize| (packets[at - 1].time + packets[at].time) / 2.0;
    let part = |(i, &from): (usize, &usize)| {
        let to = starts.get(i + 1).copied();
        let packets = &packets[from..to.unwrap_or(packets.len())];
        Part {
            start: (from > 0).then(|| between(from)),
            end: to.map(between),
            pictures: packets.len(),
            bytes: packets.iter().map(|packet| packet.size).sum(),
        }
    };
    starts.iter().enumerate().map(part).collect()
}

/// The order to encode parts in: first `samples` of them from all over the video, which tell how
/// small it gets, then the others.
pub fn order(parts: usize, samples: usize) -> Vec<usize> {
    let samples = samples.min(parts);
    let mut order: Vec<usize> = (0..samples).map(|i| (2 * i + 1) * parts / (2 * samples)).collect();
    order.dedup();
    let rest: Vec<usize> = (0..parts).filter(|part| !order.contains(part)).collect();
    order.extend(rest);
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packets(count: usize, keys: &[usize]) -> Vec<Packet> {
        let packet = |i| Packet { time: i as f64 / 24.0, size: 10, is_key: keys.contains(&i) };
        (0..count).map(packet).collect()
    }

    #[test]
    fn parts_start_at_key_frames() {
        let parts = parts(&packets(1000, &[0, 30, 200, 230, 500, 900]), 240);
        let starts: Vec<_> = parts.iter().map(|part| part.start.map(|t| t * 24.0)).collect();
        // 230 is the nearest to 240, 500 to 470, and 740 has none near.
        let near = [0.0, 229.5, 499.5, 739.5];
        assert_eq!(parts.len(), near.len());
        for (start, near) in starts.iter().zip(near) {
            assert!((start.unwrap_or(0.0) - near).abs() < 1e-6, "{starts:?}");
        }
        assert_eq!(parts.iter().map(|part| part.pictures).sum::<usize>(), 1000);
        assert_eq!(parts.iter().map(|part| part.bytes).sum::<u64>(), 10000);
        assert!(parts.iter().all(|part| part.pictures <= longest(240)));
        assert!(parts.windows(2).all(|pair| pair[0].end == pair[1].start));
    }

    #[test]
    fn short_videos_have_one_part() {
        for count in [1, 2, 360] {
            let parts = parts(&packets(count, &[0]), 240);
            assert_eq!((parts.len(), parts[0].pictures), (1, count));
            assert_eq!((parts[0].start, parts[0].end), (None, None));
        }
    }

    #[test]
    fn equal_times_stay_together() {
        let mut packets = packets(1000, &[0]);
        for packet in &mut packets {
            packet.time = (packet.time / 20.0).floor();
        }
        let parts = parts(&packets, 240);
        assert_eq!(parts.iter().map(|part| part.pictures).sum::<usize>(), 1000);
        packets.iter_mut().for_each(|packet| packet.time = 1.0);
        assert_eq!(super::parts(&packets, 240).len(), 1);
    }

    #[test]
    fn samples_come_first() {
        assert_eq!(order(10, 2), [2, 7, 0, 1, 3, 4, 5, 6, 8, 9]);
        for parts in 0..20 {
            let mut all = order(parts, 5);
            all.sort_unstable();
            assert_eq!(all, (0..parts).collect::<Vec<_>>());
        }
    }
}
