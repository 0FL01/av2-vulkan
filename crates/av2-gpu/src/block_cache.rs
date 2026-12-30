//! An allocator for applications that decode.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    ptr,
    sync::{Mutex, MutexGuard},
};

/// An allocator that keeps large blocks for later use instead of returning them to the
/// system.
///
/// The decoder needs many large blocks for each picture. System allocators often map and
/// clear new memory for these each time, which takes a good part of the time for large
/// pictures. An application can avoid this:
///
/// ```ignore
/// #[global_allocator]
/// static ALLOCATOR: av2_gpu::BlockCache = av2_gpu::BlockCache::new();
/// ```
pub struct BlockCache {
    free: Mutex<Free>,
}

struct Free {
    /// For each size class the first unused block. Each of these starts with a pointer to
    /// the next one.
    lists: [*mut u8; CLASSES],
    /// Size of all unused blocks.
    size: usize,
}

// The blocks belong to the lists.
unsafe impl Send for Free {}

const MIN_LOG2: u32 = 16;
/// Smaller blocks come from the system.
const MIN_SIZE: usize = 1 << MIN_LOG2;
/// Each power of two has four classes. The last one is for 224 MiB.
const CLASSES: usize = 48;
const ALIGNMENT: usize = 64;
/// More than that goes back to the system.
const MAX_CACHED: usize = 1 << 30;

/// The size class for a block, and the size of the blocks in it.
fn class(layout: Layout) -> Option<(usize, Layout)> {
    let size = layout.size();
    if size < MIN_SIZE || layout.align() > ALIGNMENT {
        return None;
    }
    let step = size.ilog2() - 2;
    let quarters = size.div_ceil(1usize << step);
    let index = (step + 2 - MIN_LOG2) as usize * 4 + quarters - 4;
    if index >= CLASSES {
        return None;
    }
    let block_size = quarters.checked_shl(step)?;
    let layout = Layout::from_size_align(block_size, ALIGNMENT).ok()?;
    Some((index, layout))
}

fn class_layout(index: usize) -> Layout {
    let step = (index / 4) as u32 + MIN_LOG2 - 2;
    let quarters = (index % 4) + 4;
    Layout::from_size_align(quarters << step, ALIGNMENT).expect("valid class layout")
}

impl BlockCache {
    pub const fn new() -> Self {
        Self { free: Mutex::new(Free { lists: [ptr::null_mut(); CLASSES], size: 0 }) }
    }

    /// Returns all cached blocks back to the system allocator.
    pub fn clear(&self) {
        let mut free = self.lock();
        for (index, head) in free.lists.iter_mut().enumerate() {
            let layout = class_layout(index);
            let mut block = *head;
            *head = ptr::null_mut();
            while !block.is_null() {
                // SAFETY: `block` was stored by `dealloc` with `layout` and starts with next ptr.
                let next = unsafe { block.cast::<*mut u8>().read() };
                unsafe { System.dealloc(block, layout) };
                block = next;
            }
        }
        free.size = 0;
    }

    fn lock(&self) -> MutexGuard<'_, Free> {
        self.free.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn take(&self, class: usize, size: usize) -> Option<*mut u8> {
        let mut free = self.lock();
        let block = free.lists[class];
        if block.is_null() {
            return None;
        }
        // The block is unused and starts with this pointer, see dealloc().
        free.lists[class] = unsafe { block.cast::<*mut u8>().read() };
        free.size -= size;
        Some(block)
    }
}

impl Default for BlockCache {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for BlockCache {
    fn drop(&mut self) {
        self.clear();
    }
}

// Blocks of a class all have the same size and alignment. The class only depends on the
// layout, which is the same for alloc() and dealloc().
unsafe impl GlobalAlloc for BlockCache {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some((class, layout)) = class(layout) else { return unsafe { System.alloc(layout) } };
        self.take(class, layout.size()).unwrap_or_else(|| unsafe { System.alloc(layout) })
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let size = layout.size();
        let Some((class, layout)) = class(layout) else {
            return unsafe { System.alloc_zeroed(layout) };
        };
        match self.take(class, layout.size()) {
            Some(block) => {
                unsafe { block.write_bytes(0, size) };
                block
            }
            None => unsafe { System.alloc_zeroed(layout) },
        }
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        let Some((class, layout)) = class(layout) else {
            return unsafe { System.dealloc(block, layout) };
        };
        let mut free = self.lock();
        if free.size + layout.size() > MAX_CACHED {
            drop(free);
            return unsafe { System.dealloc(block, layout) };
        }
        unsafe { block.cast::<*mut u8>().write(free.lists[class]) };
        free.lists[class] = block;
        free.size += layout.size();
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // The caller promises that this is valid.
        let new = unsafe { Layout::from_size_align_unchecked(size, layout.align()) };
        match (class(layout), class(new)) {
            (None, None) => return unsafe { System.realloc(block, layout, size) },
            (Some((old, _)), Some((new, _))) if old == new => return block,
            _ => {}
        }
        let target = unsafe { self.alloc(new) };
        if !target.is_null() {
            unsafe {
                ptr::copy_nonoverlapping(block, target, layout.size().min(size));
                self.dealloc(block, layout);
            }
        }
        target
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_fit() {
        let layout = |size| Layout::from_size_align(size, 8).unwrap();
        assert_eq!(class(layout(MIN_SIZE - 1)), None);
        let mut last = 0;
        for size in (MIN_SIZE..1 << 22).step_by(1237) {
            let (index, block) = class(layout(size)).unwrap();
            assert!(block.size() >= size && block.size() <= size + size / 4 + 1, "{size}");
            assert!(index == last || index == last + 1);
            // All sizes of a class have the same block.
            assert_eq!(class(layout(block.size())), Some((index, block)));
            last = index;
        }
    }

    #[test]
    fn blocks_are_used_again() {
        let cache = BlockCache::new();
        let layout = Layout::from_size_align(100_000, 16).unwrap();
        unsafe {
            let a = cache.alloc_zeroed(layout);
            a.write_bytes(7, layout.size());
            cache.dealloc(a, layout);
            let b = cache.alloc_zeroed(Layout::from_size_align(99_000, 16).unwrap());
            assert_eq!(a, b);
            let bytes = std::slice::from_raw_parts(b, 99_000);
            assert!(bytes.iter().all(|&v| v == 0));
            b.write_bytes(5, 99_000);
            let old = Layout::from_size_align(99_000, 16).unwrap();
            let c = cache.realloc(b, old, 300_000);
            assert!(std::slice::from_raw_parts(c, 99_000).iter().all(|&v| v == 5));
            System.dealloc(c, class(Layout::from_size_align(300_000, 16).unwrap()).unwrap().1);
            System.dealloc(cache.alloc(layout), class(layout).unwrap().1);
        }
    }

    #[test]
    fn huge_layout_does_not_overflow_and_clear_frees() {
        let max_align1 = Layout::from_size_align(isize::MAX as usize, 1).unwrap();
        assert_eq!(class(max_align1), None);
        let max_align8 = Layout::from_size_align((isize::MAX as usize) & !7, 8).unwrap();
        assert_eq!(class(max_align8), None);
        let above_max_class = Layout::from_size_align(1usize << 30, 8).unwrap();
        assert_eq!(class(above_max_class), None);
        for index in 0..CLASSES {
            let layout = class_layout(index);
            assert_eq!(class(layout), Some((index, layout)));
        }
        let cache = BlockCache::new();
        let layout = Layout::from_size_align(100_000, 16).unwrap();
        unsafe {
            let p = cache.alloc(layout);
            cache.dealloc(p, layout);
        }
        assert!(cache.lock().size > 0);
        cache.clear();
        assert_eq!(cache.lock().size, 0);
    }
}
