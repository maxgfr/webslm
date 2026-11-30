//! Splitting kernel work across threads.
//!
//! On native targets the kernels hand independent output ranges (matmul
//! rows, attention heads) to a [rayon] pool. Each output element is still
//! computed by exactly one thread, with the same instructions in the same
//! order as the single-threaded path, so results are bit-identical for any
//! thread count: threads only change *who* computes an element, never *how*.
//!
//! The pool is rayon's current one: the global pool by default (sized from
//! `RAYON_NUM_THREADS`, else [`std::thread::available_parallelism`], which
//! honors cgroup CPU quotas on Linux), resized once with [`set_num_threads`],
//! or a caller's pool when kernels run inside `ThreadPool::install`.
//!
//! On `wasm32` everything runs on the calling thread, unless the crate is
//! built with the `threads` feature (a build with atomics and shared
//! memory): the embedder then creates rayon's global pool on Web Workers
//! (wasm-bindgen-rayon) and reports its size with [`set_wasm_threads`];
//! until it does, kernels stay on the calling thread.

#[cfg(all(target_arch = "wasm32", feature = "threads"))]
use std::sync::atomic::{AtomicUsize, Ordering};

/// Below this many multiply-adds per chunk, splitting costs more than it
/// saves. Waking Web Workers costs far more than waking native threads, so
/// wasm only splits large matmuls.
#[cfg(not(target_arch = "wasm32"))]
const MIN_WORK_PER_CHUNK: usize = 1 << 17;
#[cfg(target_arch = "wasm32")]
const MIN_WORK_PER_CHUNK: usize = 1 << 20;

/// Chunks handed out per thread, so uneven chunks still balance.
const CHUNKS_PER_THREAD: usize = 4;

/// Size of the rayon pool created by the embedder of a `threads` wasm
/// build; 1 until [`set_wasm_threads`] is called.
#[cfg(all(target_arch = "wasm32", feature = "threads"))]
static WASM_THREADS: AtomicUsize = AtomicUsize::new(1);

/// Number of threads the kernels split work across.
pub fn num_threads() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        rayon::current_num_threads()
    }
    #[cfg(all(target_arch = "wasm32", feature = "threads"))]
    {
        WASM_THREADS.load(Ordering::Relaxed)
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "threads")))]
    {
        1
    }
}

/// Records that rayon's global pool now runs `threads` threads (a `threads`
/// wasm build, after wasm-bindgen-rayon's `initThreadPool` resolved).
/// Kernels split work across the pool from then on.
#[cfg(all(target_arch = "wasm32", feature = "threads"))]
pub fn set_wasm_threads(threads: usize) {
    WASM_THREADS.store(threads.max(1), Ordering::Relaxed);
}

/// Sizes the global pool the kernels use. Must be called before any kernel
/// runs (the global pool is created once, on first use).
///
/// # Errors
///
/// Fails if `threads` is zero or the global pool already exists.
#[cfg(not(target_arch = "wasm32"))]
pub fn set_num_threads(threads: usize) -> Result<(), crate::CpuError> {
    if threads == 0 {
        return Err(crate::CpuError::ThreadPool(
            "the thread count must be at least 1".to_owned(),
        ));
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("webslm-cpu-{i}"))
        .build_global()
        .map_err(|e| crate::CpuError::ThreadPool(e.to_string()))
}

/// How many items each chunk holds when `items` items of `work_per_item`
/// multiply-adds each are split across the current pool. Returns `items`
/// (a single chunk) when splitting is not worth it.
fn chunk_len(items: usize, work_per_item: usize) -> usize {
    let threads = num_threads();
    if threads <= 1 || items <= 1 {
        return items.max(1);
    }
    let min_items = MIN_WORK_PER_CHUNK.div_ceil(work_per_item.max(1));
    let balanced = items.div_ceil(threads * CHUNKS_PER_THREAD);
    balanced.max(min_items).clamp(1, items)
}

/// Calls `f(first_item, chunk)` on consecutive chunks of `out`, where every
/// item owns `item_len` consecutive values of `out` and costs about
/// `work_per_item` multiply-adds. Chunks may run on different threads.
pub(crate) fn for_each_chunk<F>(out: &mut [f32], item_len: usize, work_per_item: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync + Send,
{
    if out.is_empty() || item_len == 0 {
        return;
    }
    let items = out.len() / item_len;
    let per_chunk = chunk_len(items, work_per_item);
    if per_chunk >= items {
        f(0, out);
        return;
    }
    #[cfg(any(not(target_arch = "wasm32"), feature = "threads"))]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(per_chunk * item_len)
            .enumerate()
            .for_each(|(c, chunk)| f(c * per_chunk, chunk));
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "threads")))]
    {
        for (c, chunk) in out.chunks_mut(per_chunk * item_len).enumerate() {
            f(c * per_chunk, chunk);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn small_work_stays_in_one_chunk() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| {
            assert_eq!(chunk_len(10, 8), 10);
            assert_eq!(chunk_len(1, 1 << 20), 1);
            // 4096 rows of 1024 multiply-adds: 16 chunks of 256 rows.
            assert_eq!(chunk_len(4096, 1024), 256);
            // Large rows: never fewer than one row per chunk.
            assert_eq!(chunk_len(3, 1 << 20), 1);
        });
        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        single.install(|| assert_eq!(chunk_len(4096, 1024), 4096));
    }

    #[test]
    fn chunks_cover_every_item_once() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let mut out = vec![0f32; 1001 * 2];
        pool.install(|| {
            for_each_chunk(&mut out, 2, 1 << 14, |first, chunk| {
                for (i, pair) in chunk.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    pair[0] += (first + i) as f32;
                    pair[1] += 1.0;
                }
            });
        });
        for (i, pair) in out.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(*pair, [i as f32, 1.0]);
        }
    }

    #[test]
    fn rejects_zero_threads() {
        assert!(set_num_threads(0).is_err());
    }
}
