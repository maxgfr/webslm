//! Device, lazy command recording, buffer pool, upload arena, pipeline and
//! bind group caches.
//!
//! # Execution model
//!
//! Ops never submit. Each one records a dispatch into one long-lived
//! compute pass of the current command encoder; [`Runtime::flush`] (called
//! by reads) ends the pass, writes the upload arena, submits everything at
//! once and starts a new encoder.
//!
//! # Memory
//!
//! - Activations live in pooled storage buffers keyed by a size class
//!   ([`size_class`]). A buffer returns to the pool when the last tensor
//!   handle using it is dropped, possibly while commands that use it are
//!   still being recorded: that is safe because every later user is also
//!   a recorded GPU command, ordered after them in the same encoder. While
//!   a batch is recorded every released buffer stays in the pool: one left
//!   out would stay alive until the batch is submitted anyway, so dropping
//!   them would keep every activation of a long batch (an image decoder's,
//!   512 MiB each at 1024x1024) instead of reusing a few. Each submission
//!   trims the pool back to [`POOL_LIMIT`]. Host
//!   data never goes into a pooled buffer directly (a `write_buffer` would
//!   land before the earlier commands of the batch).
//! - Small host data needed by one op (uniform parameters, token ids, RoPE
//!   tables) goes into the upload arena: host-side chunks copied to their
//!   GPU buffers with `write_buffer` right before the batch is submitted,
//!   so it is in place before any command of the batch runs. Ops bind an
//!   arena chunk with a dynamic offset (256-byte aligned).
//! - Host tensors and weights get fresh buffers, never seen by pending
//!   work. Natively they are written while mapped at creation (never
//!   staged twice). In the browser they are written with `writeBuffer`
//!   instead, which lands before any later submission: a buffer mapped at
//!   creation needs a JavaScript `ArrayBuffer` of its size, whose
//!   allocation throws (and aborts the module) when memory runs out, where
//!   `writeBuffer` reports to the error scopes.
//!
//! # Errors
//!
//! WebGPU reports most failures (out of memory, validation, a lost device)
//! asynchronously instead of from the call that caused them: an allocation
//! that does not fit hands back a buffer whose reads return zeros. Every
//! allocation, upload, submission and readback therefore runs inside
//! out-of-memory and validation error scopes ([`Runtime::scoped`]).
//! Natively a scope resolves at once and the call itself fails; in the
//! browser the scope resolves later and the next read (or
//! [`Runtime::synchronize`]) fails. Errors outside any scope reach the
//! device's uncaptured-error handler, and a lost device its lost callback;
//! both are recorded too. The first error is sticky: once the device has
//! failed, every read reports it rather than return garbage.
//!
//! # Bind groups
//!
//! Arena data is bound through dynamic offsets, so a bind group only
//! depends on the buffers (and static offsets) it binds. A decode step
//! allocates the same pooled buffers in the same order every token, so
//! bind groups are cached by their bindings and created once instead of
//! per op and token. Cached bind groups keep their buffers alive: buffers
//! leaving the pool and dropped weights are purged from the cache.

use std::cell::RefCell;
use std::collections::HashMap;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use crate::GpuError;

/// Granularity of arena allocations: the largest `min_*_buffer_offset_
/// alignment` WebGPU allows.
const ARENA_ALIGN: u64 = 256;
/// Size of one arena chunk.
const ARENA_CHUNK: u64 = 1 << 20;
/// Pooled buffers kept beyond this many bytes are released at each
/// submission.
pub const POOL_LIMIT: u64 = 512 << 20;
/// Cached bind groups beyond this count are all dropped.
const BIND_GROUP_CACHE: usize = 8192;

/// Rounds a byte size up to its pool size class: at least 256 bytes, then
/// steps of a quarter of the power of two below (at most 25% waste).
pub fn size_class(bytes: u64) -> u64 {
    let bytes = bytes.max(256);
    let step = (1u64 << (63 - bytes.leading_zeros())) / 4;
    bytes.div_ceil(step) * step
}

/// A storage buffer from the pool, returned to it on drop.
#[derive(Debug)]
pub struct PooledBuffer {
    buffer: Option<wgpu::Buffer>,
    pool: Rc<RefCell<Pool>>,
}

impl PooledBuffer {
    pub fn buffer(&self) -> &wgpu::Buffer {
        // Only `Drop` takes the buffer out.
        self.buffer
            .as_ref()
            .expect("pooled buffer used after release")
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            self.pool.borrow_mut().release(buffer);
        }
    }
}

/// Free storage buffers by size class.
#[derive(Debug, Default)]
pub struct Pool {
    free: HashMap<u64, Vec<wgpu::Buffer>>,
    bytes: u64,
    /// Buffers released beyond the limit, to purge from the bind group
    /// cache before they can be freed.
    evicted: Vec<wgpu::Buffer>,
}

impl Pool {
    fn release(&mut self, buffer: wgpu::Buffer) {
        let size = buffer.size();
        if size != size_class(size) {
            self.evicted.push(buffer);
            return;
        }
        self.bytes += size;
        self.free.entry(size).or_default().push(buffer);
    }

    /// Releases the largest buffers until at most [`POOL_LIMIT`] bytes are
    /// kept.
    fn trim(&mut self) {
        while self.bytes > POOL_LIMIT {
            let Some(&class) = self
                .free
                .iter()
                .filter(|(_, buffers)| !buffers.is_empty())
                .map(|(class, _)| class)
                .max()
            else {
                return;
            };
            if let Some(buffer) = self.free.get_mut(&class).and_then(Vec::pop) {
                self.bytes -= buffer.size();
                self.evicted.push(buffer);
            }
        }
    }

    /// Bytes held by free buffers.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    fn take(&mut self, class: u64) -> Option<wgpu::Buffer> {
        let buffer = self.free.get_mut(&class)?.pop()?;
        self.bytes -= buffer.size();
        Some(buffer)
    }
}

/// A region of the upload arena.
#[derive(Debug, Clone, Copy)]
pub struct ArenaSlice {
    chunk: usize,
    offset: u64,
    size: u64,
}

#[derive(Debug)]
struct ArenaChunk {
    buffer: wgpu::Buffer,
    data: Vec<u8>,
    /// Dedicated to one oversized upload: dropped after the next flush.
    oversized: bool,
}

/// Host-side staging for small per-op data.
#[derive(Debug, Default)]
struct Arena {
    chunks: Vec<ArenaChunk>,
    current: usize,
}

impl Arena {
    fn push(&mut self, device: &wgpu::Device, bytes: &[u8]) -> ArenaSlice {
        let size = (bytes.len() as u64).max(4).next_multiple_of(16);
        if size > ARENA_CHUNK {
            let buffer = arena_buffer(device, size);
            let mut data = bytes.to_vec();
            data.resize(size as usize, 0);
            self.chunks.push(ArenaChunk {
                buffer,
                data,
                oversized: true,
            });
            return ArenaSlice {
                chunk: self.chunks.len() - 1,
                offset: 0,
                size,
            };
        }
        loop {
            if self.current == self.chunks.len() {
                self.chunks.push(ArenaChunk {
                    buffer: arena_buffer(device, ARENA_CHUNK),
                    data: Vec::with_capacity(ARENA_CHUNK as usize),
                    oversized: false,
                });
            }
            let chunk = &mut self.chunks[self.current];
            let offset = (chunk.data.len() as u64).next_multiple_of(ARENA_ALIGN);
            if !chunk.oversized && offset + size <= ARENA_CHUNK {
                chunk.data.resize(offset as usize, 0);
                chunk.data.extend_from_slice(bytes);
                chunk.data.resize((offset + size) as usize, 0);
                return ArenaSlice {
                    chunk: self.current,
                    offset,
                    size,
                };
            }
            self.current += 1;
        }
    }

    /// Copies every used chunk to the GPU and resets the arena. Returns
    /// the buffers of the oversized chunks, now dropped.
    fn upload(&mut self, queue: &wgpu::Queue) -> Vec<wgpu::Buffer> {
        for chunk in &mut self.chunks {
            if !chunk.data.is_empty() {
                queue.write_buffer(&chunk.buffer, 0, &chunk.data);
                chunk.data.clear();
            }
        }
        let dropped = self
            .chunks
            .iter()
            .filter(|c| c.oversized)
            .map(|c| c.buffer.clone())
            .collect();
        self.chunks.retain(|c| !c.oversized);
        self.current = 0;
        dropped
    }
}

fn arena_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("webslm arena"),
        size,
        usage: wgpu::BufferUsages::UNIFORM
            | wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Commands recorded since the last submission.
struct Recorder {
    // Declared before `encoder`: a pass must end before its encoder.
    pass: Option<wgpu::ComputePass<'static>>,
    encoder: wgpu::CommandEncoder,
    arena: Arena,
    /// The kernel whose pipeline the open pass has set, if any.
    pipeline: Option<usize>,
    counters: Counters,
    /// Dispatches recorded per kernel id.
    per_kernel: Vec<u64>,
}

/// What a [`Runtime`] has recorded so far, for diagnostics (cheap
/// counters, always on): at batch 1 each dispatch costs validation and
/// encoding time on the CPU, so dispatches per decoded token is the
/// number decode speed follows on small models.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counters {
    /// Kernel dispatches.
    pub dispatches: u64,
    /// `set_pipeline` calls: dispatches whose kernel differs from the
    /// previous dispatch of the same compute pass.
    pub pipeline_switches: u64,
    /// `set_bind_group` calls (one per dispatch).
    pub bind_group_switches: u64,
    /// Bind groups created (cache misses; none once a decode step is
    /// warm).
    pub bind_groups_created: u64,
    /// Compute passes begun (a buffer copy or a submission ends one).
    pub passes: u64,
    /// Command buffers submitted.
    pub submits: u64,
}

impl std::ops::Sub for Counters {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self {
            dispatches: self.dispatches - rhs.dispatches,
            pipeline_switches: self.pipeline_switches - rhs.pipeline_switches,
            bind_group_switches: self.bind_group_switches - rhs.bind_group_switches,
            bind_groups_created: self.bind_groups_created - rhs.bind_groups_created,
            passes: self.passes - rhs.passes,
            submits: self.submits - rhs.submits,
        }
    }
}

/// How a kernel uses one binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Read-only storage buffer.
    Read,
    /// Read-write storage buffer.
    Write,
    /// Read-only storage in the upload arena (dynamic offset).
    ArenaRead,
    /// Uniform parameters in the upload arena (dynamic offset).
    Uniform,
}

/// A compiled kernel and its bind group layout.
#[derive(Debug)]
pub struct Kernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    kinds: Vec<Kind>,
    id: usize,
}

/// One binding of a dispatch, in binding order.
pub enum Bind<'a> {
    /// A whole storage buffer.
    Buffer(&'a wgpu::Buffer),
    /// `size` bytes of a storage buffer from `offset` (a multiple of the
    /// storage offset alignment).
    Slice(&'a wgpu::Buffer, u64, u64),
    /// A region of the upload arena.
    Arena(ArenaSlice),
}

/// What a cached bind group binds.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum BindKey {
    Buffer(wgpu::Buffer, u64, u64),
    Arena(wgpu::Buffer, u64),
}

/// A failure the device reported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fault {
    /// An allocation did not fit in GPU memory.
    OutOfMemory(String),
    /// A call broke a WebGPU rule (a buffer above the size limit...).
    Validation(String),
    /// Any other failure of the implementation or the driver.
    Internal(String),
    /// The device was lost (driver reset, GPU removed, `destroy`).
    Lost(String),
}

impl Fault {
    /// Classifies an error from an error scope or the uncaptured-error
    /// handler.
    pub fn from_wgpu(error: &wgpu::Error) -> Self {
        use std::error::Error as _;
        let detail = |description: &str| match error.source() {
            Some(source) if !description.contains(&source.to_string()) => {
                format!("{description}: {source}")
            }
            _ => description.to_owned(),
        };
        match error {
            wgpu::Error::OutOfMemory { .. } => Self::OutOfMemory(detail("out of memory")),
            wgpu::Error::Validation { description, .. } => Self::Validation(detail(description)),
            wgpu::Error::Internal { description, .. } => Self::Internal(detail(description)),
        }
    }
}

impl From<Fault> for GpuError {
    fn from(fault: Fault) -> Self {
        match fault {
            Fault::OutOfMemory(m) => GpuError::OutOfMemory(m),
            Fault::Validation(m) => GpuError::Validation(m),
            Fault::Internal(m) => GpuError::Internal(m),
            Fault::Lost(m) => GpuError::DeviceLost(m),
        }
    }
}

/// Errors recorded from callbacks, shared with them (they may run on
/// another thread natively).
#[derive(Debug, Default)]
struct Faults {
    /// The first error; later ones are consequences of it.
    first: Option<Fault>,
    /// Set when the device is lost, even after another error.
    lost: Option<String>,
}

type SharedFaults = Arc<Mutex<Faults>>;

fn record(faults: &SharedFaults, fault: Fault) {
    let mut f = faults.lock().unwrap_or_else(|e| e.into_inner());
    if let Fault::Lost(message) = &fault {
        f.lost.get_or_insert_with(|| message.clone());
    }
    f.first.get_or_insert(fault);
}

/// The recorded error, the lost device first.
fn recorded(faults: &SharedFaults) -> Option<Fault> {
    let f = faults.lock().unwrap_or_else(|e| e.into_inner());
    match &f.lost {
        Some(message) => Some(Fault::Lost(message.clone())),
        None => f.first.clone(),
    }
}

/// An error scope popped but not resolved yet (in the browser).
type PendingScope = Pin<Box<dyn Future<Output = Option<wgpu::Error>>>>;

/// Polls `future` once without a waker: error scopes of native devices are
/// resolved by the time they are popped.
fn poll_now<F: Future + ?Sized>(future: Pin<&mut F>) -> Poll<F::Output> {
    future.poll(&mut Context::from_waker(Waker::noop()))
}

/// Everything shared by the tensors of one device.
pub struct Runtime {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub limits: wgpu::Limits,
    pub features: wgpu::Features,
    pub info: wgpu::AdapterInfo,
    /// Largest weight chunk, in bytes (the binding and buffer limits).
    pub max_chunk_bytes: u64,
    pool: Rc<RefCell<Pool>>,
    recorder: RefCell<Recorder>,
    kernels: RefCell<HashMap<String, Rc<Kernel>>>,
    bind_groups: RefCell<HashMap<(usize, Vec<BindKey>), wgpu::BindGroup>>,
    /// Kernel names by id.
    kernel_names: RefCell<Vec<String>>,
    /// Activation buffers created (not taken from the pool).
    created_buffers: std::cell::Cell<usize>,
    /// Errors from callbacks and resolved scopes.
    faults: SharedFaults,
    /// Error scopes still resolving (browser), checked by the next read.
    pending: RefCell<Vec<PendingScope>>,
}

impl std::fmt::Debug for Runtime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Runtime")
            .field("adapter", &self.info.name)
            .field("backend", &self.info.backend)
            .field("max_chunk_bytes", &self.max_chunk_bytes)
            .finish_non_exhaustive()
    }
}

fn new_encoder(device: &wgpu::Device) -> wgpu::CommandEncoder {
    device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("webslm batch"),
    })
}

impl Runtime {
    /// Opens a device on `adapter` with the adapter's own limits (WebGPU's
    /// defaults are far below what a model needs, e.g. 128 MiB bindings)
    /// and `SHADER_F16` when available.
    pub async fn new(
        adapter: &wgpu::Adapter,
        max_chunk_bytes: Option<u64>,
    ) -> Result<Self, GpuError> {
        let limits = adapter.limits();
        let features = adapter.features() & wgpu::Features::SHADER_F16;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("webslm"),
                required_features: features,
                required_limits: limits.clone(),
                experimental_features: wgpu::ExperimentalFeatures::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await?;
        let faults = SharedFaults::default();
        // Without a handler, native wgpu panics on an error outside a scope.
        let sink = Arc::clone(&faults);
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            record(&sink, Fault::from_wgpu(&error));
        }));
        let sink = Arc::clone(&faults);
        device.set_device_lost_callback(move |reason, message| {
            let message = match (reason, message.is_empty()) {
                (wgpu::DeviceLostReason::Destroyed, true) => "the device was destroyed".to_owned(),
                (_, true) => "the device was lost".to_owned(),
                (_, false) => message,
            };
            record(&sink, Fault::Lost(message));
        });
        let binding = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        // Multiple of 256 so chunk offsets stay aligned.
        let max_chunk_bytes = max_chunk_bytes.unwrap_or(binding).min(binding) / 256 * 256;
        let encoder = new_encoder(&device);
        Ok(Self {
            info: adapter.get_info(),
            limits,
            features,
            max_chunk_bytes,
            pool: Rc::default(),
            recorder: RefCell::new(Recorder {
                pass: None,
                encoder,
                arena: Arena::default(),
                pipeline: None,
                counters: Counters::default(),
                per_kernel: Vec::new(),
            }),
            kernels: RefCell::default(),
            bind_groups: RefCell::default(),
            kernel_names: RefCell::default(),
            created_buffers: std::cell::Cell::new(0),
            faults,
            pending: RefCell::default(),
            device,
            queue,
        })
    }

    /// The first error the device reported, if any (a lost device first).
    pub fn fault(&self) -> Option<Fault> {
        recorded(&self.faults)
    }

    /// Fails with the recorded error, if any.
    pub fn check(&self) -> Result<(), GpuError> {
        match self.fault() {
            Some(fault) => Err(fault.into()),
            None => Ok(()),
        }
    }

    /// Runs `f` inside out-of-memory and validation error scopes. An error
    /// known when the scopes pop (always, natively) is recorded and
    /// returned next to `f`'s value; scopes still resolving (in the
    /// browser) are kept for the next read.
    pub fn scoped<T>(&self, f: impl FnOnce() -> T) -> (T, Result<(), GpuError>) {
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let value = f();
        // Scopes pop in reverse order.
        let scopes: [PendingScope; 2] = [Box::pin(validation.pop()), Box::pin(oom.pop())];
        let mut failed = None;
        for mut scope in scopes {
            match poll_now(scope.as_mut()) {
                Poll::Ready(Some(error)) => {
                    let fault = Fault::from_wgpu(&error);
                    record(&self.faults, fault.clone());
                    failed.get_or_insert(fault);
                }
                Poll::Ready(None) => {}
                Poll::Pending => self.pending.borrow_mut().push(scope),
            }
        }
        let status = match failed {
            Some(fault) => Err(fault.into()),
            None => Ok(()),
        };
        (value, status)
    }

    /// Destroys the device: its memory is freed at once and every later
    /// read fails with [`GpuError::DeviceLost`].
    pub fn destroy(&self) {
        self.device.destroy();
        // Natively the lost callback runs during the next poll.
        let _ = self.device.poll(wgpu::PollType::Poll);
        record(
            &self.faults,
            Fault::Lost("the device was destroyed".to_owned()),
        );
    }

    /// A storage buffer of at least `bytes` bytes for GPU-written data.
    pub fn alloc(&self, bytes: u64) -> PooledBuffer {
        let class = size_class(bytes);
        let buffer = self.pool.borrow_mut().take(class).unwrap_or_else(|| {
            self.created_buffers.set(self.created_buffers.get() + 1);
            let create = || {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("webslm activation"),
                    size: class,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            // A failure is recorded and reported by the next read: ops
            // record work without returning errors of their own.
            self.scoped(create).0
        });
        PooledBuffer {
            buffer: Some(buffer),
            pool: Rc::clone(&self.pool),
        }
    }

    /// A fresh storage buffer of `size` bytes (at least `bytes.len()`)
    /// holding `bytes`.
    fn upload_sized(&self, label: &str, bytes: &[u8], size: u64) -> Result<wgpu::Buffer, GpuError> {
        // Once the device has failed, stop allocating.
        self.check()?;
        let mapped = !cfg!(target_arch = "wasm32");
        let (buffer, status) = self.scoped(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: mapped,
            })
        });
        status?;
        let (written, status) = self.scoped(|| {
            if mapped {
                {
                    let mut view = buffer
                        .slice(..)
                        .get_mapped_range_mut()
                        .map_err(|e| GpuError::Upload(e.to_string()))?;
                    view.slice(..bytes.len()).copy_from_slice(bytes);
                }
                buffer.unmap();
            } else if bytes.len().is_multiple_of(4) {
                self.queue.write_buffer(&buffer, 0, bytes);
            } else {
                // Writes are whole 4-byte words; the buffer is padded.
                let mut padded = bytes.to_vec();
                padded.resize(bytes.len().next_multiple_of(4), 0);
                self.queue.write_buffer(&buffer, 0, &padded);
            }
            Ok::<(), GpuError>(())
        });
        written?;
        status?;
        Ok(buffer)
    }

    /// A fresh storage buffer holding `bytes` (padded to 4 bytes).
    pub fn upload(&self, label: &str, bytes: &[u8]) -> Result<wgpu::Buffer, GpuError> {
        let size = (bytes.len() as u64).max(4).next_multiple_of(4);
        self.upload_sized(label, bytes, size)
    }

    /// Like [`Runtime::upload`], in a buffer of a pool size class, which
    /// joins the pool once the tensor is dropped.
    pub fn upload_pooled(&self, bytes: &[u8]) -> Result<PooledBuffer, GpuError> {
        let buffer = self.upload_sized("webslm tensor", bytes, size_class(bytes.len() as u64))?;
        Ok(PooledBuffer {
            buffer: Some(buffer),
            pool: Rc::clone(&self.pool),
        })
    }

    /// Stages host data for the current batch.
    pub fn stage(&self, bytes: &[u8]) -> ArenaSlice {
        self.recorder.borrow_mut().arena.push(&self.device, bytes)
    }

    /// The kernel called `name`, compiled from `source` on first use, with
    /// one binding of each kind of `kinds` at bindings 0, 1, ...
    pub fn kernel(
        &self,
        name: &str,
        kinds: &[Kind],
        source: impl FnOnce() -> String,
    ) -> Rc<Kernel> {
        if let Some(k) = self.kernels.borrow().get(name) {
            return Rc::clone(k);
        }
        let entries: Vec<wgpu::BindGroupLayoutEntry> = kinds
            .iter()
            .enumerate()
            .map(|(i, kind)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: match kind {
                        Kind::Uniform => wgpu::BufferBindingType::Uniform,
                        Kind::Write => wgpu::BufferBindingType::Storage { read_only: false },
                        Kind::Read | Kind::ArenaRead => {
                            wgpu::BufferBindingType::Storage { read_only: true }
                        }
                    },
                    has_dynamic_offset: matches!(kind, Kind::Uniform | Kind::ArenaRead),
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(name),
                entries: &entries,
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        // Buffer bounds checks stay on. Loop bounding and integer-division
        // guards are dropped: naga's versions of both cost up to 5x in the
        // matmul inner loops on Metal (see `kernel_throughput`).
        let mut checks = wgpu::ShaderRuntimeChecks::checked();
        checks.force_loop_bounding = false;
        checks.int_div_checks = false;
        // SAFETY: the two dropped checks cover undefined behavior our WGSL
        // never triggers. Every loop of the kernels in `shaders/` runs over
        // a range bounded by a constant or a uniform parameter, with a
        // positive step, so it terminates. Every integer division or
        // modulo is unsigned (no `INT_MIN / -1`) and divides by a constant
        // or by a parameter the host checks is non-zero before dispatching
        // (columns, head size, channels, rotary half width, heads per KV
        // head, broadcast width). On the web this is a plain
        // `create_shader_module`: the browser applies its own checks.
        let module = unsafe {
            self.device.create_shader_module_trusted(
                wgpu::ShaderModuleDescriptor {
                    label: Some(name),
                    source: wgpu::ShaderSource::Wgsl(source().into()),
                },
                checks,
            )
        };
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                // Every kernel writes its workgroup arrays before reading
                // them: no need for the zeroing pass at each workgroup's
                // start (browsers zero them regardless).
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[],
                    zero_initialize_workgroup_memory: false,
                },
                cache: None,
            });
        let mut kernels = self.kernels.borrow_mut();
        let kernel = Rc::new(Kernel {
            pipeline,
            layout,
            kinds: kinds.to_vec(),
            id: kernels.len(),
        });
        kernels.insert(name.to_owned(), Rc::clone(&kernel));
        self.kernel_names.borrow_mut().push(name.to_owned());
        kernel
    }

    /// Drops cached bind groups that bind any of `buffers`.
    pub fn forget(&self, buffers: &[wgpu::Buffer]) {
        if buffers.is_empty() {
            return;
        }
        self.bind_groups.borrow_mut().retain(|(_, keys), _| {
            !keys.iter().any(|k| match k {
                BindKey::Buffer(b, _, _) | BindKey::Arena(b, _) => buffers.contains(b),
            })
        });
    }

    /// Records one dispatch of `kernel` with `binds` at bindings 0, 1, ...
    pub fn dispatch(&self, kernel: &Kernel, binds: &[Bind<'_>], groups: [u32; 3]) {
        if groups.contains(&0) {
            return;
        }
        debug_assert_eq!(binds.len(), kernel.kinds.len());
        let evicted = std::mem::take(&mut self.pool.borrow_mut().evicted);
        self.forget(&evicted);
        drop(evicted);

        let mut rec = self.recorder.borrow_mut();
        let mut offsets = Vec::new();
        let keys: Vec<BindKey> = binds
            .iter()
            .map(|b| match b {
                Bind::Buffer(buffer) => BindKey::Buffer((*buffer).clone(), 0, buffer.size()),
                Bind::Slice(buffer, offset, size) => {
                    BindKey::Buffer((*buffer).clone(), *offset, *size)
                }
                Bind::Arena(slice) => {
                    offsets.push(slice.offset as u32);
                    BindKey::Arena(rec.arena.chunks[slice.chunk].buffer.clone(), slice.size)
                }
            })
            .collect();
        let key = (kernel.id, keys);
        let mut cache = self.bind_groups.borrow_mut();
        if !cache.contains_key(&key) {
            rec.counters.bind_groups_created += 1;
            let entries: Vec<wgpu::BindGroupEntry<'_>> = key
                .1
                .iter()
                .enumerate()
                .map(|(i, k)| {
                    let (buffer, offset, size) = match k {
                        BindKey::Buffer(b, offset, size) => (b, *offset, *size),
                        BindKey::Arena(b, size) => (b, 0, *size),
                    };
                    wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer,
                            offset,
                            size: wgpu::BufferSize::new(size),
                        }),
                    }
                })
                .collect();
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &kernel.layout,
                entries: &entries,
            });
            if cache.len() >= BIND_GROUP_CACHE {
                cache.clear();
            }
            cache.insert(key.clone(), group);
        }
        let group = &cache[&key];
        let rec = &mut *rec;
        if rec.pass.is_none() {
            rec.pipeline = None;
            rec.counters.passes += 1;
        }
        let pass = rec.pass.get_or_insert_with(|| {
            rec.encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("webslm ops"),
                    timestamp_writes: None,
                })
                .forget_lifetime()
        });
        // A pass keeps its pipeline between dispatches: consecutive
        // dispatches of one kernel (the chunks of a split matrix) set it
        // once.
        if rec.pipeline != Some(kernel.id) {
            pass.set_pipeline(&kernel.pipeline);
            rec.pipeline = Some(kernel.id);
            rec.counters.pipeline_switches += 1;
        }
        pass.set_bind_group(0, group, &offsets);
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
        rec.counters.dispatches += 1;
        rec.counters.bind_group_switches += 1;
        if rec.per_kernel.len() <= kernel.id {
            rec.per_kernel.resize(kernel.id + 1, 0);
        }
        rec.per_kernel[kernel.id] += 1;
    }

    /// Splits `count` workgroups into a grid within the per-dimension limit.
    pub fn grid(&self, count: u64) -> [u32; 3] {
        let max = u64::from(self.limits.max_compute_workgroups_per_dimension);
        let x = count.min(max);
        let y = if x == 0 { 0 } else { count.div_ceil(x) };
        [x as u32, y as u32, 1]
    }

    /// What has been recorded so far.
    pub fn counters(&self) -> Counters {
        self.recorder.borrow().counters
    }

    /// Dispatches recorded so far per kernel, by kernel name (kernels
    /// never dispatched are left out).
    pub fn kernel_dispatches(&self) -> Vec<(String, u64)> {
        let rec = self.recorder.borrow();
        let names = self.kernel_names.borrow();
        names
            .iter()
            .zip(&rec.per_kernel)
            .filter(|(_, n)| **n > 0)
            .map(|(name, n)| (name.clone(), *n))
            .collect()
    }

    /// Records a copy of the first `bytes` bytes (a multiple of 4) of `src`
    /// into `dst`, in the command encoder, after the work recorded so far.
    /// Copies `bytes` bytes from `src` at `src_offset` to `dst` at
    /// `dst_offset` (multiples of 4).
    pub fn copy_buffer_range(
        &self,
        (src, src_offset): (&wgpu::Buffer, u64),
        (dst, dst_offset): (&wgpu::Buffer, u64),
        bytes: u64,
    ) {
        if bytes == 0 {
            return;
        }
        let mut rec = self.recorder.borrow_mut();
        rec.pass = None;
        rec.encoder
            .copy_buffer_to_buffer(src, src_offset, dst, dst_offset, Some(bytes));
    }

    pub fn copy_buffer(&self, src: &wgpu::Buffer, dst: &wgpu::Buffer, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut rec = self.recorder.borrow_mut();
        // Copies cannot be recorded inside a compute pass.
        rec.pass = None;
        rec.encoder
            .copy_buffer_to_buffer(src, 0, dst, 0, Some(bytes));
    }

    /// Submits everything recorded so far. Errors are recorded (see
    /// [`Runtime::scoped`]) and reported by the next read.
    pub fn flush(&self) {
        let _ = self.scoped(|| self.submit());
    }

    fn submit(&self) {
        let mut rec = self.recorder.borrow_mut();
        rec.pass = None;
        rec.counters.submits += 1;
        let encoder = std::mem::replace(&mut rec.encoder, new_encoder(&self.device));
        let dropped = rec.arena.upload(&self.queue);
        drop(rec);
        self.queue.submit([encoder.finish()]);
        self.forget(&dropped);
        self.pool.borrow_mut().trim();
    }

    /// Bytes of free activation buffers the pool holds.
    pub fn pooled_bytes(&self) -> u64 {
        self.pool.borrow().bytes()
    }

    /// Activation buffers created so far (allocations the pool did not
    /// serve).
    pub fn created_buffers(&self) -> usize {
        self.created_buffers.get()
    }

    /// Copies the first `bytes` bytes of `src` to a mappable buffer,
    /// submits, and resolves with the bytes once the GPU is done, or with
    /// the first error the device reported (see [`Runtime::scoped`]).
    pub fn read_bytes(&self, src: &wgpu::Buffer, offset: u64, bytes: u64) -> ReadFuture {
        let size = bytes.max(4).next_multiple_of(4);
        let state = Arc::new(Mutex::new(MapState::default()));
        let scopes = std::mem::take(&mut *self.pending.borrow_mut());
        if self.fault().is_some() {
            // The device has failed: report it without touching it again.
            return ReadFuture {
                state,
                staging: None,
                bytes: 0,
                poll: Ok(()),
                scopes,
                faults: Arc::clone(&self.faults),
            };
        }
        let (staging, _) = self.scoped(|| {
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("webslm readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            {
                let mut rec = self.recorder.borrow_mut();
                rec.pass = None;
                rec.encoder
                    .copy_buffer_to_buffer(src, offset, &staging, 0, Some(size));
            }
            self.submit();
            let callback_state = Arc::clone(&state);
            staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let mut s = callback_state.lock().unwrap_or_else(|e| e.into_inner());
                    s.result = Some(result.map_err(|e| e.to_string()));
                    if let Some(waker) = s.waker.take() {
                        waker.wake();
                    }
                });
            staging
        });
        // Natively, mapping callbacks only run inside `poll`; on the web the
        // browser resolves them from its event loop and this is a no-op. A
        // device that failed while recording may never map the buffer.
        let poll = match self.fault() {
            Some(_) => Ok(()),
            None => self
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .map(|_| ())
                .map_err(|e| e.to_string()),
        };
        let mut scopes = scopes;
        scopes.append(&mut self.pending.borrow_mut());
        ReadFuture {
            state,
            staging: Some(staging),
            bytes: bytes as usize,
            poll,
            scopes,
            faults: Arc::clone(&self.faults),
        }
    }

    /// Waits for the work submitted so far and reports the first error the
    /// device raised, including errors the browser reports
    /// asynchronously (a weight upload that did not fit in memory).
    pub fn synchronize(&self) -> ReadFuture {
        let probe = self.alloc(4);
        self.read_bytes(probe.buffer(), 0, 4)
    }
}

#[derive(Default)]
struct MapState {
    result: Option<Result<(), String>>,
    waker: Option<Waker>,
}

/// Resolves with the bytes of a buffer mapped by [`Runtime::read_bytes`].
pub struct ReadFuture {
    state: Arc<Mutex<MapState>>,
    staging: Option<wgpu::Buffer>,
    bytes: usize,
    poll: Result<(), String>,
    /// Error scopes of earlier calls still resolving (browser).
    scopes: Vec<PendingScope>,
    faults: SharedFaults,
}

impl Future for ReadFuture {
    type Output = Result<Vec<u8>, GpuError>;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Self::Output> {
        // Errors of earlier work first: they explain a failed readback.
        while let Some(scope) = self.scopes.last_mut() {
            match scope.as_mut().poll(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(error) => {
                    self.scopes.pop();
                    if let Some(error) = error {
                        record(&self.faults, Fault::from_wgpu(&error));
                    }
                }
            }
        }
        if let Some(fault) = recorded(&self.faults) {
            return Poll::Ready(Err(fault.into()));
        }
        if let Err(e) = &self.poll {
            return Poll::Ready(Err(GpuError::Readback(e.clone())));
        }
        let result = {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match s.result.take() {
                Some(r) => r,
                None => {
                    s.waker = Some(cx.waker().clone());
                    return Poll::Pending;
                }
            }
        };
        if let Err(e) = result {
            return Poll::Ready(Err(GpuError::Readback(e)));
        }
        // Errors raised while the GPU ran the batch (lost device...).
        if let Some(fault) = recorded(&self.faults) {
            return Poll::Ready(Err(fault.into()));
        }
        let Some(staging) = self.staging.take() else {
            return Poll::Ready(Err(GpuError::Readback(
                "polled after completion".to_owned(),
            )));
        };
        let bytes = match staging.slice(..).get_mapped_range() {
            Ok(view) => view[..self.bytes].to_vec(),
            Err(e) => return Poll::Ready(Err(GpuError::Readback(e.to_string()))),
        };
        staging.unmap();
        Poll::Ready(Ok(bytes))
    }
}
