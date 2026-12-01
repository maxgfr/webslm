//! Splitting kernel work across threads.
//!
//! Kernels hand independent output ranges (matmul rows, attention heads) to
//! a pool of threads. Each output element is still computed by exactly one
//! thread, with the same instructions in the same order as the
//! single-threaded path, so results are bit-identical for any thread count:
//! threads only change *who* computes an element, never *how*.
//!
//! On native targets the pool is this crate's own ([`pool`]): persistent
//! threads that spin for a moment after each job before parking, so the
//! many small matmuls of a decode step each start within a microsecond or
//! so instead of waking sleeping threads, and the calling thread works too.
//! Chunks are claimed from an atomic counter (dynamic balancing). The pool
//! is sized from `WEBSLM_THREADS` or `RAYON_NUM_THREADS`, else
//! [`std::thread::available_parallelism`] (which honors cgroup CPU quotas on
//! Linux), or once with [`set_num_threads`]. Kernels called inside a
//! `rayon::ThreadPool::install` run on that rayon pool instead, with its
//! thread count (tests use it to vary the split).
//!
//! On `wasm32` everything runs on the calling thread, unless the crate is
//! built with the `threads` feature (a build with atomics and shared
//! memory): the embedder then creates rayon's global pool on Web Workers
//! (wasm-bindgen-rayon) and reports its size with [`set_wasm_threads`];
//! until it does, kernels stay on the calling thread.

use std::ops::Range;
#[cfg(all(target_arch = "wasm32", feature = "threads"))]
use std::sync::atomic::{AtomicUsize, Ordering};

/// Below this many multiply-adds per chunk, splitting costs more than it
/// saves. Starting a job on spinning native threads costs about a
/// microsecond; waking Web Workers costs far more, so wasm only splits large
/// matmuls.
#[cfg(not(target_arch = "wasm32"))]
const MIN_WORK_PER_CHUNK: usize = 1 << 15;
#[cfg(target_arch = "wasm32")]
const MIN_WORK_PER_CHUNK: usize = 1 << 20;

/// Chunks handed out per thread, so uneven chunks (and threads the OS
/// preempts) still balance.
const CHUNKS_PER_THREAD: usize = 4;

/// Size of the rayon pool created by the embedder of a `threads` wasm
/// build; 1 until [`set_wasm_threads`] is called.
#[cfg(all(target_arch = "wasm32", feature = "threads"))]
static WASM_THREADS: AtomicUsize = AtomicUsize::new(1);

/// Number of threads the kernels split work across.
pub fn num_threads() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if rayon::current_thread_index().is_some() {
            rayon::current_num_threads()
        } else {
            pool::global().threads()
        }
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

/// Sizes the pool the kernels use. Must be called before any kernel runs
/// (the pool is created once, on first use).
///
/// # Errors
///
/// Fails if `threads` is zero or the pool already exists.
#[cfg(not(target_arch = "wasm32"))]
pub fn set_num_threads(threads: usize) -> Result<(), crate::CpuError> {
    if threads == 0 {
        return Err(crate::CpuError::ThreadPool(
            "the thread count must be at least 1".to_owned(),
        ));
    }
    pool::init_global(threads).map_err(crate::CpuError::ThreadPool)
}

/// How many items each chunk holds when `items` items of `work_per_item`
/// multiply-adds each are split across `threads` threads. Returns `items`
/// (a single chunk) when splitting is not worth it.
fn chunk_len(threads: usize, items: usize, work_per_item: usize) -> usize {
    if threads <= 1 || items <= 1 {
        return items.max(1);
    }
    let min_items = MIN_WORK_PER_CHUNK.div_ceil(work_per_item.max(1));
    let balanced = items.div_ceil(threads * CHUNKS_PER_THREAD);
    balanced.max(min_items).clamp(1, items)
}

/// Calls `f(range)` on consecutive ranges of `0..items`, where every item
/// costs about `work_per_item` multiply-adds. Ranges may run on different
/// threads; each item is in exactly one range.
pub(crate) fn for_each_range<F>(items: usize, work_per_item: usize, f: F)
where
    F: Fn(Range<usize>) + Sync + Send,
{
    if items == 0 {
        return;
    }
    let per_chunk = chunk_len(num_threads(), items, work_per_item);
    if per_chunk >= items {
        f(0..items);
        return;
    }
    let tasks = items.div_ceil(per_chunk);
    let task = |t: usize| f(t * per_chunk..((t + 1) * per_chunk).min(items));
    #[cfg(not(target_arch = "wasm32"))]
    {
        if rayon::current_thread_index().is_none() {
            pool::global().run(tasks, &task);
            return;
        }
    }
    #[cfg(any(not(target_arch = "wasm32"), feature = "threads"))]
    {
        use rayon::prelude::*;
        (0..tasks).into_par_iter().for_each(task);
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "threads")))]
    {
        (0..tasks).for_each(task);
    }
}

/// Calls `f(first_item, chunk)` on consecutive chunks of `out`, where every
/// item owns `item_len` consecutive values of `out` and costs about
/// `work_per_item` multiply-adds. Chunks may run on different threads.
pub(crate) fn for_each_chunk<T, F>(out: &mut [T], item_len: usize, work_per_item: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    if out.is_empty() || item_len == 0 {
        return;
    }
    let len = out.len();
    let items = len / item_len;
    let base = SendPtr::new(out.as_mut_ptr());
    for_each_range(items, work_per_item, |range| {
        let start = range.start * item_len;
        // The last chunk also takes a partial trailing item, if any.
        let end = if range.end == items {
            len
        } else {
            range.end * item_len
        };
        // SAFETY: ranges are disjoint and each runs once, so the slices
        // are; `out` outlives the loop, which returns once all are done.
        let part = unsafe { std::slice::from_raw_parts_mut(base.get().add(start), end - start) };
        f(range.start, part);
    });
}

/// A raw pointer that may cross threads, for tasks that write disjoint
/// parts of one buffer.
pub(crate) struct SendPtr<T>(*mut T);

impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SendPtr<T> {}

impl<T> SendPtr<T> {
    /// Wraps `ptr`.
    pub(crate) fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }

    /// The pointer (a method, so closures capture the whole `Sync` wrapper).
    pub(crate) fn get(self) -> *mut T {
        self.0
    }
}

// SAFETY: only used to hand disjoint parts of one buffer of `T: Send` to
// the pool's threads.
unsafe impl<T: Send> Send for SendPtr<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for SendPtr<T> {}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod pool {
    //! A small persistent thread pool for fork-join jobs of independent
    //! tasks.
    //!
    //! One job runs at a time: [`Pool::run`] publishes it under a new
    //! generation, the calling thread and the workers claim task indices
    //! from an atomic counter until none is left, and `run` returns once
    //! every worker that joined has left. Workers spin on the generation for
    //! [`SPIN`] after their last job, then park until the next one. A job
    //! submitted while another runs (another thread using the kernels, or a
    //! task starting a nested job) runs on its calling thread alone, which
    //! gives the same results.

    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::thread::{self, Thread};
    use std::time::{Duration, Instant};

    /// How long an idle worker spins before parking.
    const SPIN: Duration = Duration::from_micros(500);

    /// `state`: generation in the high 32 bits, [`OPEN`], and the number of
    /// workers inside the current job in the low bits.
    const OPEN: u64 = 1 << 31;
    const MEMBERS: u64 = OPEN - 1;
    const GENERATION: u64 = 1 << 32;

    /// The current job: tasks `0..tasks`, the next one to claim, and
    /// whether one of them panicked on a worker.
    struct Job<'a> {
        f: &'a (dyn Fn(usize) + Sync),
        tasks: usize,
        next: AtomicUsize,
        panicked: AtomicBool,
    }

    impl Job<'_> {
        /// Claims and runs tasks until none is left.
        fn work(&self) {
            loop {
                let t = self.next.fetch_add(1, Ordering::Relaxed);
                if t >= self.tasks {
                    return;
                }
                (self.f)(t);
            }
        }
    }

    struct Shared {
        state: AtomicU64,
        /// The current job, valid while [`OPEN`] or members remain.
        job: AtomicPtr<Job<'static>>,
        /// Per worker: parked (or about to park) waiting for a job.
        sleeping: Vec<AtomicBool>,
        stop: AtomicBool,
    }

    /// A pool of `threads - 1` workers plus the calling thread.
    pub(crate) struct Pool {
        shared: Arc<Shared>,
        workers: Vec<Thread>,
        /// Held while a job runs.
        submit: Mutex<()>,
    }

    impl Pool {
        /// A pool running jobs on `threads` threads (the caller included).
        pub(crate) fn new(threads: usize) -> Self {
            let n = threads.max(1) - 1;
            let shared = Arc::new(Shared {
                state: AtomicU64::new(0),
                job: AtomicPtr::new(std::ptr::null_mut()),
                sleeping: (0..n).map(|_| AtomicBool::new(false)).collect(),
                stop: AtomicBool::new(false),
            });
            let mut workers = Vec::with_capacity(n);
            for i in 0..n {
                let shared = Arc::clone(&shared);
                let spawned = thread::Builder::new()
                    .name(format!("webslm-cpu-{i}"))
                    .spawn(move || worker(&shared, i));
                match spawned {
                    Ok(handle) => workers.push(handle.thread().clone()),
                    // Fewer threads still give the same results.
                    Err(_) => break,
                }
            }
            Self {
                shared,
                workers,
                submit: Mutex::new(()),
            }
        }

        /// Number of threads jobs run on, the caller included.
        pub(crate) fn threads(&self) -> usize {
            self.workers.len() + 1
        }

        /// Runs `f(t)` for every `t` in `0..tasks`, each exactly once, on
        /// the pool and the calling thread; returns when all are done.
        ///
        /// # Panics
        ///
        /// Re-raises a panic of any task.
        pub(crate) fn run(&self, tasks: usize, f: &(dyn Fn(usize) + Sync)) {
            if tasks == 0 {
                return;
            }
            let guard = match self.submit.try_lock() {
                Ok(guard) if tasks > 1 && !self.workers.is_empty() => guard,
                _ => {
                    (0..tasks).for_each(f);
                    return;
                }
            };
            let job = Job {
                f,
                tasks,
                next: AtomicUsize::new(0),
                panicked: AtomicBool::new(false),
            };
            let shared = &*self.shared;
            // SAFETY (lifetime erasure): workers dereference the pointer only
            // after joining the job, and `Close` below waits for every member
            // to leave before `job` goes out of scope, even when a task
            // panics on this thread.
            let ptr = (&raw const job).cast_mut().cast::<Job<'static>>();
            shared.job.store(ptr, Ordering::Relaxed);
            let generation =
                (shared.state.load(Ordering::Relaxed) & !(OPEN | MEMBERS)).wrapping_add(GENERATION);
            shared.state.store(generation | OPEN, Ordering::SeqCst);
            for (i, sleeping) in shared.sleeping.iter().enumerate() {
                if sleeping.load(Ordering::SeqCst) && sleeping.swap(false, Ordering::SeqCst) {
                    self.workers[i].unpark();
                }
            }

            /// Closes the job and waits for its members, also on unwind.
            struct Close<'a>(&'a Shared);
            impl Drop for Close<'_> {
                fn drop(&mut self) {
                    self.0.state.fetch_and(!OPEN, Ordering::AcqRel);
                    while self.0.state.load(Ordering::Acquire) & MEMBERS != 0 {
                        std::hint::spin_loop();
                    }
                }
            }
            let close = Close(shared);
            job.work();
            drop(close);
            drop(guard);
            if job.panicked.load(Ordering::Relaxed) {
                resume_unwind(Box::new("a webslm-cpu task panicked on a pool thread"));
            }
        }
    }

    impl Drop for Pool {
        fn drop(&mut self) {
            self.shared.stop.store(true, Ordering::SeqCst);
            self.shared.state.fetch_add(GENERATION, Ordering::SeqCst);
            for t in &self.workers {
                t.unpark();
            }
        }
    }

    /// A worker: waits for each new generation, joins its job while it is
    /// open, and works on it.
    fn worker(shared: &Shared, index: usize) {
        let mut seen = shared.state.load(Ordering::Acquire) & !(OPEN | MEMBERS);
        loop {
            // Wait for a new generation: spin, then park.
            let mut state = shared.state.load(Ordering::Acquire);
            if state & !(OPEN | MEMBERS) == seen {
                let start = Instant::now();
                let mut spins = 0u32;
                loop {
                    std::hint::spin_loop();
                    state = shared.state.load(Ordering::Acquire);
                    if state & !(OPEN | MEMBERS) != seen {
                        break;
                    }
                    spins = spins.wrapping_add(1);
                    if spins.is_multiple_of(256) && start.elapsed() > SPIN {
                        let sleeping = &shared.sleeping[index];
                        sleeping.store(true, Ordering::SeqCst);
                        loop {
                            state = shared.state.load(Ordering::SeqCst);
                            if state & !(OPEN | MEMBERS) != seen
                                || shared.stop.load(Ordering::SeqCst)
                            {
                                break;
                            }
                            thread::park();
                        }
                        sleeping.store(false, Ordering::SeqCst);
                        break;
                    }
                }
            }
            if shared.stop.load(Ordering::SeqCst) {
                return;
            }
            seen = state & !(OPEN | MEMBERS);
            // Join while the job of this generation is still open.
            let mut current = state;
            let joined = loop {
                if current & OPEN == 0 || current & !(OPEN | MEMBERS) != seen {
                    break false;
                }
                match shared.state.compare_exchange_weak(
                    current,
                    current + 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break true,
                    Err(now) => current = now,
                }
            };
            if !joined {
                continue;
            }
            // SAFETY: a member of an open job; the submitter keeps the job
            // alive until every member left.
            let job = unsafe { &*shared.job.load(Ordering::Acquire) };
            if catch_unwind(AssertUnwindSafe(|| job.work())).is_err() {
                job.panicked.store(true, Ordering::Relaxed);
                // Let the remaining tasks run elsewhere; this one is lost,
                // and the submitter re-raises.
            }
            shared.state.fetch_sub(1, Ordering::AcqRel);
        }
    }

    static GLOBAL: OnceLock<Pool> = OnceLock::new();

    /// Threads requested by the environment, if any.
    fn env_threads() -> Option<usize> {
        ["WEBSLM_THREADS", "RAYON_NUM_THREADS"]
            .iter()
            .find_map(|name| std::env::var(name).ok()?.trim().parse().ok())
            .filter(|&n: &usize| n > 0)
    }

    /// The pool kernels use, created on first use.
    pub(crate) fn global() -> &'static Pool {
        GLOBAL.get_or_init(|| {
            let threads = env_threads().unwrap_or_else(|| {
                thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
            });
            Pool::new(threads)
        })
    }

    /// Creates the global pool with `threads` threads.
    pub(crate) fn init_global(threads: usize) -> Result<(), String> {
        let mut created = false;
        GLOBAL.get_or_init(|| {
            created = true;
            Pool::new(threads)
        });
        if created {
            Ok(())
        } else {
            Err("the thread pool already exists".to_owned())
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn runs_every_task_once() {
            for threads in [1, 2, 3, 8] {
                let pool = Pool::new(threads);
                assert_eq!(pool.threads(), threads);
                for tasks in [0, 1, 2, 7, 100] {
                    let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
                    for _ in 0..50 {
                        pool.run(tasks, &|t| {
                            hits[t].fetch_add(1, Ordering::Relaxed);
                        });
                    }
                    assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 50));
                }
            }
        }

        #[test]
        fn nested_and_concurrent_jobs_complete() {
            let pool = Arc::new(Pool::new(4));
            let total = AtomicUsize::new(0);
            pool.run(8, &|_| {
                // Nested: runs on the calling task's thread.
                pool.run(4, &|_| {
                    total.fetch_add(1, Ordering::Relaxed);
                });
            });
            assert_eq!(total.load(Ordering::Relaxed), 32);
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let pool = Arc::clone(&pool);
                    thread::spawn(move || {
                        let count = AtomicUsize::new(0);
                        for _ in 0..100 {
                            pool.run(16, &|_| {
                                count.fetch_add(1, Ordering::Relaxed);
                            });
                        }
                        count.load(Ordering::Relaxed)
                    })
                })
                .collect();
            for h in handles {
                assert_eq!(h.join().unwrap(), 1600);
            }
        }

        #[test]
        fn wakes_parked_workers() {
            let pool = Pool::new(3);
            pool.run(3, &|_| {});
            thread::sleep(SPIN * 4);
            let seen = AtomicUsize::new(0);
            pool.run(64, &|_| {
                seen.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(seen.load(Ordering::Relaxed), 64);
        }

        #[test]
        fn task_panics_reach_the_caller() {
            let pool = Pool::new(3);
            let result = catch_unwind(AssertUnwindSafe(|| {
                pool.run(32, &|t| assert!(t != 17, "task 17"));
            }));
            assert!(result.is_err());
            // The pool still works.
            let count = AtomicUsize::new(0);
            pool.run(10, &|_| {
                count.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(count.load(Ordering::Relaxed), 10);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn small_work_stays_in_one_chunk() {
        assert_eq!(chunk_len(4, 10, 8), 10);
        assert_eq!(chunk_len(4, 1, 1 << 20), 1);
        // 4096 rows of 1024 multiply-adds: 16 chunks of 256 rows.
        assert_eq!(chunk_len(4, 4096, 1024), 256);
        // Small rows: at least `MIN_WORK_PER_CHUNK` per chunk.
        assert_eq!(chunk_len(4, 4096, 64), 512);
        // Large rows: never fewer than one row per chunk.
        assert_eq!(chunk_len(4, 3, 1 << 20), 1);
        assert_eq!(chunk_len(1, 4096, 1024), 4096);
    }

    #[test]
    fn chunks_cover_every_item_once() {
        let mut out = vec![0f32; 1001 * 2];
        let check = |out: &mut Vec<f32>| {
            for_each_chunk(out, 2, 1 << 14, |first, chunk| {
                for (i, pair) in chunk.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    pair[0] += (first + i) as f32;
                    pair[1] += 1.0;
                }
            });
            for (i, pair) in out.as_chunks::<2>().0.iter().enumerate() {
                assert_eq!(*pair, [i as f32, 1.0]);
            }
            out.fill(0.0);
        };
        // The crate's pool, then a rayon pool.
        check(&mut out);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        pool.install(|| check(&mut out));
    }

    #[test]
    fn rejects_zero_threads() {
        assert!(set_num_threads(0).is_err());
    }
}
