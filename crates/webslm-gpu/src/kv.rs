//! KV caches: f32 pages, int8 caches (KIVI layout) and int4 caches
//! (KIVI keys, rotated values).
//!
//! - **f32**: keys and values `[rows, kv_heads * head_dim]` in pages of
//!   at most [`GpuKvCache::page_rows`] positions, the largest that one
//!   buffer the device binds can hold. The last page grows by doubling;
//!   a context that outgrows a page gets another one instead of a larger
//!   buffer, so no buffer ever exceeds `maxStorageBufferBindingSize` or
//!   `maxBufferSize`. Caches of one page run the original kernels
//!   (`attention.wgsl`, `attention_decode.wgsl`); longer ones attend page
//!   by page (`kv_attention.wgsl`, one split range per page) and merge the
//!   splits (`attention_reduce.wgsl`). Sliding-window rings are one page.
//! - **int8** ([`KvDtype::Int8`]): quantized positions in pages like f32
//!   ones (the last grows by doubling, from 64 positions, up to the
//!   largest page the device binds), each one buffer holding codes and
//!   scales (see `kv_quantize.wgsl`); the f32 residual in a ring of
//!   `residual + 32` positions. Appends quantize whole groups straight
//!   from the ring and the new rows, then write the newest rows to the
//!   ring; a decode step that quantizes nothing writes its row to the ring
//!   in the fused `attention_inputs.wgsl` like an f32 cache.
//! - **int4** ([`KvDtype::Int4`]): pages and a residual ring like int8
//!   ones, in the layout of `kv_quantize4.wgsl`. Attention sums the
//!   weighted values of a page still rotated and rotates the sum back
//!   before merging it with the other segments; gathering rotates each
//!   value back.
//!
//! Eviction ([`Backend::kv_retain`](webslm_ops::Backend::kv_retain)) and
//! KeyDiff scores gather positions into an f32 tensor first
//! (`kv_gather.wgsl`), then append them anew or score them
//! (`kv_similarity.wgsl`).

use std::future::Future;
use std::pin::Pin;

use webslm_core::size::product;
use webslm_ops::{
    AttentionParams, KV_GROUP, KvCacheOptions, KvDtype, KvInt4Snapshot, KvInt8Snapshot, KvSnapshot,
    kv_int4_channel_group, kv_rotation_block, reference,
};

use crate::runtime::Kind::{ArenaRead, Read, Uniform, Write};
use crate::runtime::{Bind, PooledBuffer, ReadFuture, size_class};
use crate::{
    GpuBackend, GpuError, GpuTensor, f32_bytes, f32_size, shape_error, to_u32, u32s, window_u32,
};

/// Positions of the first quantized page, which grows by doubling up to
/// the largest page the device binds.
const FIRST_QUANT_PAGE: usize = 64;

/// Keys and values of one attention layer (see the module docs); for a
/// ring buffer ([`Backend::kv_cache_ring`](webslm_ops::Backend::kv_cache_ring)),
/// the last `slots` positions in one page of `slots` rows (position `p` in
/// row `p % slots`).
#[derive(Debug)]
pub struct GpuKvCache {
    pub(crate) width: usize,
    pub(crate) head_dim: usize,
    pub(crate) capacity: usize,
    pub(crate) len: usize,
    /// Ring size, 0 for a cache that keeps every position.
    pub(crate) slots: usize,
    /// Positions per full f32 page.
    pub(crate) page_rows: usize,
    /// f32 pages, `page_rows` positions apart.
    pub(crate) pages: Vec<KvPage>,
    /// The quantized positions and residual ring of an int8 or int4 cache.
    pub(crate) quant: Option<QuantKv>,
}

/// Keys and values of up to `rows` positions, f32.
#[derive(Debug)]
pub(crate) struct KvPage {
    pub(crate) rows: usize,
    pub(crate) keys: PooledBuffer,
    pub(crate) values: PooledBuffer,
}

/// The quantized part of an int8 or int4 cache.
#[derive(Debug)]
pub(crate) struct QuantKv {
    /// [`KvDtype::Int8`] or [`KvDtype::Int4`].
    dtype: KvDtype,
    /// f32 positions kept behind the quantized ones (a multiple of 32).
    residual: usize,
    /// Positions quantized (a multiple of 32).
    quantized: usize,
    /// Most positions of one page.
    max_rows: usize,
    pages: Vec<QuantPage>,
    /// `residual + 32` f32 positions, position `p` in row `p % slots`.
    ring: Option<KvPage>,
}

impl QuantKv {
    fn slots(&self) -> usize {
        self.residual + KV_GROUP
    }

    /// The segment mode of its pages (see [`Segment::mode`]).
    fn mode(&self) -> u32 {
        if self.dtype == KvDtype::Int4 { 3 } else { 2 }
    }
}

/// Codes and scales of positions `start..start + rows`.
#[derive(Debug)]
struct QuantPage {
    start: usize,
    rows: usize,
    buffer: PooledBuffer,
}

/// Positions `lo..hi` of a cache held in one buffer, as `kv_attention.wgsl`
/// and `kv_gather.wgsl` read them.
struct Segment<'a> {
    lo: usize,
    hi: usize,
    keys: &'a wgpu::Buffer,
    values: &'a wgpu::Buffer,
    page_start: usize,
    slots: usize,
    page_rows: usize,
    /// 0: f32 page, 1: f32 ring, 2: int8 page, 3: int4 page.
    mode: u32,
}

impl GpuKvCache {
    /// The row holding position `pos` (in its page).
    pub(crate) fn row(&self, pos: usize) -> usize {
        if self.slots > 0 {
            pos % self.slots
        } else {
            pos % self.page_rows
        }
    }

    fn kv_heads(&self) -> usize {
        self.width / self.head_dim
    }

    /// Whether the cache stores f32 (not int8 or int4).
    pub(crate) fn is_f32(&self) -> bool {
        self.quant.is_none()
    }

    /// The one f32 page of a cache the original kernels can read.
    pub(crate) fn single_page(&self) -> Option<&KvPage> {
        match (&self.quant, &self.pages[..]) {
            (None, [page]) => Some(page),
            _ => None,
        }
    }

    /// Where the fused decode kernel writes position `len` (row, f32
    /// keys and values): its f32 page, or the residual ring of a quantized
    /// cache. Room must have been made ([`GpuBackend::kv_fused_ready`]).
    pub(crate) fn fused_target(&self) -> Option<(usize, &KvPage)> {
        match &self.quant {
            Some(q) => q.ring.as_ref().map(|ring| (self.len % q.slots(), ring)),
            None if self.slots > 0 => self.pages.first().map(|p| (self.len % self.slots, p)),
            None => self
                .pages
                .get(self.len / self.page_rows)
                .map(|p| (self.len % self.page_rows, p)),
        }
    }

    /// Where `attention_inputs_rows.wgsl` writes positions `len..`: the
    /// page holding `len` (the one page of a ring), or the residual ring
    /// of a quantized cache ([`GpuBackend::kv_rows_ready`] made room).
    pub(crate) fn rows_target(&self) -> Option<&KvPage> {
        match &self.quant {
            Some(q) => q.ring.as_ref(),
            None if self.slots > 0 => self.pages.first(),
            None => self.pages.get(self.len / self.page_rows),
        }
    }

    fn segments(&self) -> Vec<Segment<'_>> {
        let mut segments = Vec::new();
        match &self.quant {
            None if self.slots > 0 => {
                if let Some(page) = self.pages.first()
                    && self.len > 0
                {
                    segments.push(ring_segment(
                        page,
                        self.len.saturating_sub(self.slots),
                        self.len,
                        self.slots,
                    ));
                }
            }
            None => {
                for (i, page) in self.pages.iter().enumerate() {
                    let start = i * self.page_rows;
                    let hi = (start + page.rows).min(self.len);
                    if hi > start {
                        segments.push(Segment {
                            lo: start,
                            hi,
                            keys: page.keys.buffer(),
                            values: page.values.buffer(),
                            page_start: start,
                            slots: 0,
                            page_rows: page.rows,
                            mode: 0,
                        });
                    }
                }
            }
            Some(q) => {
                for page in &q.pages {
                    let hi = (page.start + page.rows).min(q.quantized).min(self.len);
                    if hi > page.start {
                        segments.push(Segment {
                            lo: page.start,
                            hi,
                            keys: page.buffer.buffer(),
                            values: page.buffer.buffer(),
                            page_start: page.start,
                            slots: 0,
                            page_rows: page.rows,
                            mode: q.mode(),
                        });
                    }
                }
                if let Some(page) = &q.ring
                    && self.len > q.quantized
                {
                    segments.push(ring_segment(page, q.quantized, self.len, q.slots()));
                }
            }
        }
        segments
    }
}

/// Positions `lo..hi` of a ring of `slots` f32 rows.
fn ring_segment(page: &KvPage, lo: usize, hi: usize, slots: usize) -> Segment<'_> {
    Segment {
        lo,
        hi,
        keys: page.keys.buffer(),
        values: page.values.buffer(),
        page_start: 0,
        slots,
        page_rows: 0,
        mode: 1,
    }
}

/// The most positions of `row_bytes` bytes (a multiple of `step`) whose
/// buffer, rounded to its pool size class, stays within `limit` bytes.
fn rows_within(row_bytes: u64, limit: u64, step: usize) -> usize {
    let mut rows = (limit / row_bytes.max(1)) as usize / step * step;
    while rows > step && size_class(rows as u64 * row_bytes) > limit {
        rows -= step;
    }
    rows.max(step)
}

/// Bytes per position of an int8 page: key and value codes, key scales
/// (a pair per channel and 32 positions), value scales (a pair per head).
fn int8_row_bytes(width: usize, kv_heads: usize) -> u64 {
    let (width, kv_heads) = (width as u64, kv_heads as u64);
    2 * width + width / 4 + 8 * kv_heads
}

/// Bytes per position of an int4 page (see `kv_quantize4.wgsl`): key and
/// value codes, key scales (a word per channel and 32 positions), value
/// scales (a word per head and group of channels).
fn int4_row_bytes(width: usize, kv_heads: usize, head_dim: usize) -> u64 {
    let groups = head_dim / kv_int4_channel_group(head_dim);
    let (width, scales) = (width as u64, product(&[kv_heads, groups]));
    width + width / 8 + 4 * scales
}

/// The byte offsets and lengths of the sections of a quantized page of
/// `rows` positions holding `held` positions, in page order.
fn page_sections(
    dtype: KvDtype,
    rows: usize,
    held: usize,
    (w, kv_heads, head_dim): (usize, usize, usize),
) -> Vec<(usize, usize)> {
    if dtype == KvDtype::Int4 {
        let scales = kv_heads * (head_dim / kv_int4_channel_group(head_dim)) * 4;
        let (values, key_scales) = (rows * w / 2, rows * w);
        let value_scales = key_scales + rows / KV_GROUP * w * 4;
        return vec![
            (0, held * w / 2),
            (values, held * w / 2),
            (key_scales, held / KV_GROUP * w * 4),
            (value_scales, held * scales),
        ];
    }
    let (codes, key_scales) = (rows * w, 2 * rows * w);
    vec![
        (0, held * w),
        (codes, held * w),
        (key_scales, held / KV_GROUP * w * 8),
        (key_scales + rows / KV_GROUP * w * 8, held * kv_heads * 8),
    ]
}

/// Bytes of a quantized page of `rows` positions.
fn page_bytes(dtype: KvDtype, rows: usize, shape: (usize, usize, usize)) -> u64 {
    page_sections(dtype, rows, rows, shape)
        .last()
        .map_or(0, |&(at, len)| (at + len) as u64)
}

impl GpuBackend {
    /// Makes room for one more position written by the fused decode
    /// kernel; `false` when the append must go through
    /// [`GpuBackend::kv_append_quantized`] (it quantizes a group).
    pub(crate) fn kv_fused_ready(&self, cache: &mut GpuKvCache) -> Result<bool, GpuError> {
        let len = cache.len;
        let Some(q) = cache.quant.as_mut() else {
            self.kv_reserve(cache, len + 1)?;
            return Ok(true);
        };
        if len + 1 >= q.quantized + q.residual + KV_GROUP {
            return Ok(false);
        }
        self.quant_ring(q, cache.width);
        Ok(true)
    }

    /// Makes room for `m` more positions written by
    /// `attention_inputs_rows.wgsl` and returns the row of the first and
    /// the ring size (0 for a page), when they all land in one f32 page or
    /// ring, or in the residual ring of an int8 or int4 cache without
    /// completing a group to quantize (`None`: a page boundary in between,
    /// or a group to quantize: the append goes through `kv_append`).
    pub(crate) fn kv_rows_ready(
        &self,
        cache: &mut GpuKvCache,
        m: usize,
    ) -> Result<Option<(usize, usize)>, GpuError> {
        let len = cache.len;
        if m == 0 {
            return Ok(None);
        }
        if let Some(q) = cache.quant.as_mut() {
            // As a decode step (`kv_fused_ready`), for every new row.
            if len + m >= q.quantized + q.residual + KV_GROUP || len + m > cache.capacity {
                return Ok(None);
            }
            self.quant_ring(q, cache.width);
            return Ok(Some((len % q.slots(), q.slots())));
        }
        self.kv_reserve(cache, len + m)?;
        if cache.slots > 0 {
            return Ok((m <= cache.slots && !cache.pages.is_empty())
                .then_some((len % cache.slots, cache.slots)));
        }
        let page = len / cache.page_rows;
        let same_page = (len + m - 1) / cache.page_rows == page;
        Ok(cache
            .pages
            .get(page)
            .filter(|p| same_page && len % cache.page_rows + m <= p.rows)
            .map(|_| (len % cache.page_rows, 0)))
    }

    /// Allocates the residual ring of `q`, once.
    fn quant_ring(&self, q: &mut QuantKv, width: usize) {
        if q.ring.is_none() {
            let bytes = f32_size(&[q.slots(), width]);
            q.ring = Some(KvPage {
                rows: q.slots(),
                keys: self.rt.alloc(bytes),
                values: self.rt.alloc(bytes),
            });
        }
    }

    /// An empty cache (see [`GpuKvCache`]); `slots > 0` makes a ring.
    pub(crate) fn new_kv_cache(
        &self,
        (kv_heads, head_dim): (usize, usize),
        capacity: usize,
        slots: usize,
        options: &KvCacheOptions,
    ) -> Result<GpuKvCache, GpuError> {
        let width = kv_heads * head_dim;
        if width == 0 {
            return Err(shape_error("kv_cache", "zero-sized heads"));
        }
        let limit = self.kv_page_bytes;
        let page_rows = if slots > 0 {
            slots
        } else {
            rows_within(f32_size(&[width]), limit, 32).min(capacity.max(1))
        };
        let quant = match options.dtype {
            KvDtype::F32 => None,
            dtype => {
                let (multiple, row_bytes) = match dtype {
                    KvDtype::Int4 => (8, int4_row_bytes(width, kv_heads, head_dim)),
                    _ => (4, int8_row_bytes(width, kv_heads)),
                };
                if !head_dim.is_multiple_of(multiple) || head_dim > 256 {
                    return Err(GpuError::Unsupported(format!(
                        "{dtype} KV caches need a head size that is a multiple of {multiple} up to 256, not {head_dim}"
                    )));
                }
                Some(QuantKv {
                    dtype,
                    residual: options.residual_positions(),
                    quantized: 0,
                    max_rows: rows_within(row_bytes, limit, KV_GROUP),
                    pages: Vec::new(),
                    ring: None,
                })
            }
        };
        Ok(GpuKvCache {
            width,
            head_dim,
            capacity,
            len: 0,
            slots,
            page_rows,
            pages: Vec::new(),
            quant,
        })
    }

    /// Makes room for `needed` positions in the f32 pages of `cache` (a
    /// ring buffer is allocated whole, once): grows the last page by
    /// doubling, up to `page_rows`, then starts another.
    pub(crate) fn kv_reserve(&self, cache: &mut GpuKvCache, needed: usize) -> Result<(), GpuError> {
        let needed = if cache.slots > 0 { cache.slots } else { needed };
        loop {
            let full = cache.pages.len().saturating_sub(1) * cache.page_rows;
            let allocated = full + cache.pages.last().map_or(0, |p| p.rows);
            if allocated >= needed && !cache.pages.is_empty() {
                return Ok(());
            }
            let grow = cache.pages.last().is_some_and(|p| p.rows < cache.page_rows);
            let start = if grow {
                full
            } else {
                cache.pages.len() * cache.page_rows
            };
            let old = if grow {
                cache.pages.last().map_or(0, |p| p.rows)
            } else {
                0
            };
            let limit = cache
                .page_rows
                .min(cache.capacity.max(needed).saturating_sub(start))
                .max(1);
            let rows = (old * 2)
                .max(needed.min(start + limit) - start)
                .max(64)
                .min(limit);
            let bytes = f32_size(&[rows, cache.width]);
            let page = KvPage {
                rows,
                keys: self.rt.alloc(bytes),
                values: self.rt.alloc(bytes),
            };
            if grow && let Some(last) = cache.pages.pop() {
                let held = cache.len.saturating_sub(start).min(last.rows);
                let n = held * cache.width;
                if n > 0 {
                    for (src, dst) in [(&last.keys, &page.keys), (&last.values, &page.values)] {
                        self.copy(
                            Bind::Buffer(src.buffer()),
                            Bind::Buffer(dst.buffer()),
                            1,
                            n,
                            (n, 0),
                            (n, 0),
                        )?;
                    }
                }
            }
            cache.pages.push(page);
        }
    }

    /// A host copy of an f32 cache or ring ([`KvSnapshot`]), read straight
    /// from its pages; `None` for an int8 cache.
    pub(crate) fn kv_export_impl(
        &self,
        cache: &GpuKvCache,
    ) -> Pin<Box<dyn Future<Output = Result<KvSnapshot, GpuError>>>> {
        if cache.quant.is_some() {
            return Box::pin(self.kv_export_quantized(cache));
        }
        Box::pin(self.kv_export_f32(cache))
    }

    /// [`GpuBackend::kv_export_impl`] of an int8 or int4 cache: the codes
    /// and scales of its quantized positions, in the per-head layout of
    /// [`KvInt8Snapshot`] and [`KvInt4Snapshot`], and the f32 positions of
    /// its residual ring.
    fn kv_export_quantized(
        &self,
        cache: &GpuKvCache,
    ) -> impl Future<Output = Result<KvSnapshot, GpuError>> + use<> {
        let (w, kv_heads, d, len) = (cache.width, cache.kv_heads(), cache.head_dim, cache.len);
        let shape = (w, kv_heads, d);
        let (dtype, residual, quantized, slots) = match &cache.quant {
            Some(q) => (q.dtype, q.residual, q.quantized.min(len), q.slots()),
            None => (KvDtype::F32, 0, 0, 0),
        };
        let mut pages: Vec<(usize, usize, ReadFuture)> = Vec::new();
        let mut ring = None;
        if let Some(q) = &cache.quant {
            for page in q.pages.iter().filter(|p| p.start < quantized) {
                let held = (quantized - page.start).min(page.rows);
                let bytes = page_bytes(dtype, page.rows, shape);
                pages.push((
                    page.rows,
                    held,
                    self.rt.read_bytes(page.buffer.buffer(), 0, bytes),
                ));
            }
            if let Some(page) = q.ring.as_ref().filter(|_| len > quantized) {
                let bytes = f32_size(&[slots, w]);
                ring = Some((
                    self.rt.read_bytes(page.keys.buffer(), 0, bytes),
                    self.rt.read_bytes(page.values.buffer(), 0, bytes),
                ));
            }
        }
        async move {
            let word = |bytes: &[u8], at: usize| -> u32 {
                bytes
                    .get(at..at + 4)
                    .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            };
            let mut int8 = (dtype == KvDtype::Int8).then(|| KvInt8Snapshot {
                key_codes: vec![Vec::new(); kv_heads],
                key_scales: vec![Vec::new(); kv_heads],
                value_codes: vec![Vec::new(); kv_heads],
                value_scales: vec![Vec::new(); kv_heads],
            });
            let mut int4 = (dtype == KvDtype::Int4).then(|| {
                Box::new(KvInt4Snapshot {
                    key_codes: vec![Vec::new(); kv_heads],
                    key_scales: vec![Vec::new(); kv_heads],
                    value_codes: vec![Vec::new(); kv_heads],
                    value_scales: vec![Vec::new(); kv_heads],
                })
            });
            for (rows, held, read) in pages {
                let bytes = read.await?;
                let sections = page_sections(dtype, rows, rows, shape);
                let [
                    (key_codes, _),
                    (value_codes, _),
                    (key_scales, _),
                    (value_scales, _),
                ] = sections[..]
                else {
                    return Err(GpuError::Internal("quantized page sections".to_owned()));
                };
                let missing = || GpuError::Readback("a short quantized KV page".to_owned());
                let slice = |at: usize, n: usize| bytes.get(at..at + n).ok_or_else(missing);
                for h in 0..kv_heads {
                    if let Some(q) = int8.as_mut() {
                        for p in 0..held {
                            q.key_codes[h].extend_from_slice(slice(key_codes + p * w + h * d, d)?);
                            q.value_codes[h]
                                .extend_from_slice(slice(value_codes + p * w + h * d, d)?);
                            let s = value_scales + (p * kv_heads + h) * 8;
                            q.value_scales[h].push(f32::from_bits(word(&bytes, s)));
                            q.value_scales[h].push(f32::from_bits(word(&bytes, s + 4)));
                        }
                        for g in 0..held / KV_GROUP {
                            for t in 0..d {
                                let s = key_scales + (g * w + h * d + t) * 8;
                                q.key_scales[h].push(f32::from_bits(word(&bytes, s)));
                                q.key_scales[h].push(f32::from_bits(word(&bytes, s + 4)));
                            }
                        }
                    }
                    if let Some(q) = int4.as_mut() {
                        let groups = d / kv_int4_channel_group(d);
                        let pair = |x: u32| [x as u16, (x >> 16) as u16];
                        for p in 0..held {
                            let at = (p * w + h * d) / 2;
                            q.key_codes[h].extend_from_slice(slice(key_codes + at, d / 2)?);
                            q.value_codes[h].extend_from_slice(slice(value_codes + at, d / 2)?);
                            for j in 0..groups {
                                let s = value_scales + ((p * kv_heads + h) * groups + j) * 4;
                                q.value_scales[h].extend(pair(word(&bytes, s)));
                            }
                        }
                        for g in 0..held / KV_GROUP {
                            for t in 0..d {
                                let s = key_scales + (g * w + h * d + t) * 4;
                                q.key_scales[h].extend(pair(word(&bytes, s)));
                            }
                        }
                    }
                }
            }
            let (mut keys, mut values) = (Vec::new(), Vec::new());
            if let Some((k, v)) = ring {
                let (k, v) = (k.await?, v.await?);
                let floats = |bytes: &[u8], p: usize| -> Vec<f32> {
                    (0..w)
                        .map(|c| f32::from_bits(word(bytes, ((p % slots) * w + c) * 4)))
                        .collect()
                };
                for p in quantized..len {
                    keys.extend(floats(&k, p));
                    values.extend(floats(&v, p));
                }
            }
            Ok(KvSnapshot {
                num_kv_heads: kv_heads,
                head_dim: d,
                len,
                slots: 0,
                options: KvCacheOptions { dtype, residual },
                first: quantized,
                keys,
                values,
                int8,
                int4,
            })
        }
    }

    /// [`GpuBackend::kv_export_impl`] of an f32 cache or ring.
    fn kv_export_f32(
        &self,
        cache: &GpuKvCache,
    ) -> impl Future<Output = Result<KvSnapshot, GpuError>> + use<> {
        let (w, len, slots) = (cache.width, cache.len, cache.slots);
        // Rows to read from each page, and the reads.
        let mut reads: Vec<(usize, ReadFuture, ReadFuture)> = Vec::new();
        if slots > 0 {
            if let Some(page) = cache.pages.first() {
                let rows = len.min(slots);
                let bytes = f32_size(&[rows.max(1), w]);
                reads.push((
                    rows,
                    self.rt.read_bytes(page.keys.buffer(), 0, bytes),
                    self.rt.read_bytes(page.values.buffer(), 0, bytes),
                ));
            }
        } else {
            let mut pos = 0;
            for page in &cache.pages {
                if pos >= len {
                    break;
                }
                let rows = (len - pos).min(cache.page_rows);
                let bytes = f32_size(&[rows, w]);
                reads.push((
                    rows,
                    self.rt.read_bytes(page.keys.buffer(), 0, bytes),
                    self.rt.read_bytes(page.values.buffer(), 0, bytes),
                ));
                pos += rows;
            }
        }
        let (kv_heads, head_dim) = (cache.kv_heads(), cache.head_dim);
        async move {
            let floats = |bytes: Vec<u8>, rows: usize| -> Vec<f32> {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .take(rows * w)
                    .map(|b| f32::from_le_bytes(*b))
                    .collect()
            };
            let (mut keys, mut values) = (Vec::new(), Vec::new());
            for (rows, k, v) in reads {
                keys.extend(floats(k.await?, rows));
                values.extend(floats(v.await?, rows));
            }
            let first = if slots > 0 { len - len.min(slots) } else { 0 };
            if slots > 0 {
                // Slot order to position order: position `p` sits in
                // slot `p % slots`.
                let rows = len - first;
                let reorder = |ring: &[f32]| -> Vec<f32> {
                    (first..len)
                        .flat_map(|p| ring[(p % slots) * w..][..w].iter().copied())
                        .collect()
                };
                debug_assert_eq!(keys.len(), rows * w);
                keys = reorder(&keys);
                values = reorder(&values);
            }
            Ok(KvSnapshot {
                num_kv_heads: kv_heads,
                head_dim,
                len,
                slots,
                options: KvCacheOptions::default(),
                first,
                keys,
                values,
                int8: None,
                int4: None,
            })
        }
    }

    /// Loads a [`KvSnapshot`] into an empty int8 or int4 cache: pages
    /// laid out as appending would have grown them, holding the snapshot's
    /// quantized positions, and the residual ring holding its f32 ones.
    fn kv_import_quantized(&self, cache: &mut GpuKvCache, s: &KvSnapshot) -> Result<(), GpuError> {
        s.validate().map_err(|e| shape_error("kv_import", e))?;
        let (w, kv_heads, d, capacity) = (
            cache.width,
            cache.kv_heads(),
            cache.head_dim,
            cache.capacity,
        );
        let shape = (w, kv_heads, d);
        let Some(q) = cache.quant.as_mut() else {
            return Err(GpuError::Unsupported("not a quantized KV cache".to_owned()));
        };
        let (n, first, len) = (s.len - s.first, s.first, s.len);
        if s.num_kv_heads != kv_heads
            || s.head_dim != d
            || s.slots != 0
            || s.options.dtype != q.dtype
            || s.options.residual_positions() != q.residual
            || len > capacity
            || n >= q.slots()
            || cache.len != 0
        {
            return Err(shape_error(
                "kv_import",
                format!(
                    "a {} snapshot of {len} positions ({first} quantized, {} heads of {}, residual {}) into an empty {} cache of {capacity} ({kv_heads} heads of {d}, residual {}), holding {}",
                    s.options.dtype,
                    s.num_kv_heads,
                    s.head_dim,
                    s.options.residual,
                    q.dtype,
                    q.residual,
                    cache.len
                ),
            ));
        }
        let put = |bytes: &mut [u8], at: usize, x: u32| {
            bytes[at..at + 4].copy_from_slice(&x.to_le_bytes());
        };
        let mut pages = Vec::new();
        let mut start = 0;
        while start < first {
            let rows = (first - start)
                .max(FIRST_QUANT_PAGE)
                .next_multiple_of(KV_GROUP)
                .min(q.max_rows)
                .min((capacity - start).next_multiple_of(KV_GROUP));
            let held = (first - start).min(rows);
            let mut bytes = vec![0u8; page_bytes(q.dtype, rows, shape) as usize];
            let sections = page_sections(q.dtype, rows, rows, shape);
            let [
                (key_codes, _),
                (value_codes, _),
                (key_scales, _),
                (value_scales, _),
            ] = sections[..]
            else {
                return Err(GpuError::Internal("quantized page sections".to_owned()));
            };
            let g0 = start / KV_GROUP;
            for h in 0..kv_heads {
                if let Some(src) = &s.int8 {
                    for p in 0..held {
                        let (at, from) = (p * w + h * d, (start + p) * d);
                        bytes[key_codes + at..][..d]
                            .copy_from_slice(&src.key_codes[h][from..][..d]);
                        bytes[value_codes + at..][..d]
                            .copy_from_slice(&src.value_codes[h][from..][..d]);
                        let at = value_scales + (p * kv_heads + h) * 8;
                        put(
                            &mut bytes,
                            at,
                            src.value_scales[h][(start + p) * 2].to_bits(),
                        );
                        put(
                            &mut bytes,
                            at + 4,
                            src.value_scales[h][(start + p) * 2 + 1].to_bits(),
                        );
                    }
                    for g in 0..held / KV_GROUP {
                        for t in 0..d {
                            let at = key_scales + (g * w + h * d + t) * 8;
                            let from = ((g0 + g) * d + t) * 2;
                            put(&mut bytes, at, src.key_scales[h][from].to_bits());
                            put(&mut bytes, at + 4, src.key_scales[h][from + 1].to_bits());
                        }
                    }
                }
                if let Some(src) = &s.int4 {
                    let groups = d / kv_int4_channel_group(d);
                    let pair = |v: &[u16], i: usize| u32::from(v[i]) | (u32::from(v[i + 1]) << 16);
                    for p in 0..held {
                        let (at, from) = ((p * w + h * d) / 2, (start + p) * d / 2);
                        bytes[key_codes + at..][..d / 2]
                            .copy_from_slice(&src.key_codes[h][from..][..d / 2]);
                        bytes[value_codes + at..][..d / 2]
                            .copy_from_slice(&src.value_codes[h][from..][..d / 2]);
                        for j in 0..groups {
                            let at = value_scales + ((p * kv_heads + h) * groups + j) * 4;
                            let from = ((start + p) * groups + j) * 2;
                            put(&mut bytes, at, pair(&src.value_scales[h], from));
                        }
                    }
                    for g in 0..held / KV_GROUP {
                        for t in 0..d {
                            let at = key_scales + (g * w + h * d + t) * 4;
                            put(
                                &mut bytes,
                                at,
                                pair(&src.key_scales[h], ((g0 + g) * d + t) * 2),
                            );
                        }
                    }
                }
            }
            pages.push(QuantPage {
                start,
                rows,
                buffer: self.rt.upload_pooled(&bytes)?,
            });
            start += held;
        }
        // The f32 positions, position `p` in ring row `p % slots`.
        let slots = q.slots();
        let (mut keys, mut values) = (vec![0f32; slots * w], vec![0f32; slots * w]);
        for p in first..len {
            let (row, from) = ((p % slots) * w, (p - first) * w);
            keys[row..row + w].copy_from_slice(&s.keys[from..from + w]);
            values[row..row + w].copy_from_slice(&s.values[from..from + w]);
        }
        q.ring = Some(KvPage {
            rows: slots,
            keys: self.rt.upload_pooled(&f32_bytes(&keys))?,
            values: self.rt.upload_pooled(&f32_bytes(&values))?,
        });
        q.pages = pages;
        q.quantized = first;
        cache.len = len;
        Ok(())
    }

    /// Loads a [`KvSnapshot`] into an empty cache or ring.
    pub(crate) fn kv_import_impl(
        &self,
        cache: &mut GpuKvCache,
        s: &KvSnapshot,
    ) -> Option<Result<(), GpuError>> {
        if !cache.is_f32() {
            return Some(self.kv_import_quantized(cache, s));
        }
        Some((|| {
            s.validate().map_err(|e| shape_error("kv_import", e))?;
            if s.num_kv_heads != cache.kv_heads()
                || s.head_dim != cache.head_dim
                || s.slots != cache.slots
                || s.options.dtype != KvDtype::F32
                || s.len > cache.capacity
                || cache.len != 0
            {
                return Err(shape_error(
                    "kv_import",
                    format!(
                        "a snapshot of {} positions ({} heads of {}, {} slots, {}) into an empty f32 cache of {} ({} heads of {}, {} slots), holding {}",
                        s.len,
                        s.num_kv_heads,
                        s.head_dim,
                        s.slots,
                        s.options.dtype,
                        cache.capacity,
                        cache.kv_heads(),
                        cache.head_dim,
                        cache.slots,
                        cache.len
                    ),
                ));
            }
            let rows = s.len - s.first;
            if rows > 0 {
                let w = cache.width;
                let k = webslm_ops::Backend::tensor(self, &s.keys, [rows, w])?;
                let v = webslm_ops::Backend::tensor(self, &s.values, [rows, w])?;
                // A ring writes position `first + i` to its slot.
                cache.len = s.first;
                self.kv_append_f32(cache, &k, &v)?;
            }
            cache.len = s.len;
            Ok(())
        })())
    }

    /// Appends `m` positions to an f32 cache (any number of pages) or a
    /// ring.
    pub(crate) fn kv_append_f32(
        &self,
        cache: &mut GpuKvCache,
        k: &GpuTensor,
        v: &GpuTensor,
    ) -> Result<(), GpuError> {
        let (w, m) = (cache.width, k.rows());
        let end = cache.len + m;
        self.kv_reserve(cache, end)?;
        if cache.slots > 0 {
            // Only the last `slots` rows survive; write them in at most two
            // runs of consecutive rows (before and after the wrap).
            let skip = m.saturating_sub(cache.slots);
            let mut src_row = skip;
            while src_row < m {
                let slot = cache.row(cache.len + src_row);
                let run = (cache.slots - slot).min(m - src_row);
                if let Some(page) = cache.pages.first() {
                    for (src, dst) in [(k, &page.keys), (v, &page.values)] {
                        self.copy(
                            src.bind(),
                            Bind::Buffer(dst.buffer()),
                            1,
                            run * w,
                            (run * w, src_row * w),
                            (run * w, slot * w),
                        )?;
                    }
                }
                src_row += run;
            }
            cache.len = end;
            return Ok(());
        }
        // One run per page touched.
        let mut pos = cache.len;
        while pos < end {
            let index = pos / cache.page_rows;
            let page_end = ((index + 1) * cache.page_rows).min(end);
            let n = (page_end - pos) * w;
            if let Some(page) = cache.pages.get(index) {
                let (src_off, dst_off) = ((pos - cache.len) * w, cache.row(pos) * w);
                for (src, dst) in [(k, &page.keys), (v, &page.values)] {
                    self.copy(
                        src.bind(),
                        Bind::Buffer(dst.buffer()),
                        1,
                        n,
                        (n, src_off),
                        (n, dst_off),
                    )?;
                }
            }
            pos = page_end;
        }
        cache.len = end;
        Ok(())
    }

    /// Appends `m` positions to an int8 or int4 cache: quantizes the groups that
    /// now have `residual` positions after them (reading the ring and the
    /// new rows), then writes the newest rows to the ring.
    pub(crate) fn kv_append_quantized(
        &self,
        cache: &mut GpuKvCache,
        k: &GpuTensor,
        v: &GpuTensor,
    ) -> Result<(), GpuError> {
        let (w, kv_heads, d) = (cache.width, cache.kv_heads(), cache.head_dim);
        let (old, m, capacity) = (cache.len, k.rows(), cache.capacity);
        let end = old + m;
        let Some(q) = cache.quant.as_mut() else {
            return Err(GpuError::Unsupported("not a quantized KV cache".to_owned()));
        };
        let slots = q.slots();
        self.quant_ring(q, w);
        let mut quantized = q.quantized;
        while end >= quantized + q.residual + KV_GROUP {
            quantized += KV_GROUP;
        }
        // Room for the new quantized positions: the last page grows by
        // doubling (what it holds is copied), up to `max_rows`, then
        // another starts.
        while q.pages.last().map_or(0, |p| p.start + p.rows) < quantized {
            let grow = q.pages.last().filter(|p| p.rows < q.max_rows);
            let (start, old_rows) = match (grow, q.pages.last()) {
                (Some(p), _) => (p.start, p.rows),
                (None, Some(p)) => (p.start + p.rows, 0),
                (None, None) => (0, 0),
            };
            let rows = (old_rows * 2)
                .max(FIRST_QUANT_PAGE)
                .max((quantized - start).next_multiple_of(KV_GROUP))
                .min(q.max_rows)
                .min((capacity - start).next_multiple_of(KV_GROUP));
            let buffer = self.rt.alloc(page_bytes(q.dtype, rows, (w, kv_heads, d)));
            if old_rows > 0
                && let Some(old) = q.pages.pop()
            {
                let held = q.quantized.saturating_sub(start).min(old.rows);
                self.copy_quant_page(q.dtype, &old, &buffer, rows, held, (w, kv_heads, d));
            }
            q.pages.push(QuantPage {
                start,
                rows,
                buffer,
            });
        }
        let Some(ring) = &q.ring else {
            return Err(GpuError::Unsupported("unallocated KV ring".to_owned()));
        };
        if quantized > q.quantized {
            let kernel = if q.dtype == KvDtype::Int4 {
                self.kernel(
                    "kv_quantize4",
                    concat!(
                        include_str!("shaders/kv_rotate.wgsl"),
                        include_str!("shaders/kv_quantize4.wgsl")
                    ),
                    &[Read, Read, Read, Read, Write, Uniform],
                    &[],
                )
            } else {
                self.kernel(
                    "kv_quantize",
                    include_str!("shaders/kv_quantize.wgsl"),
                    &[Read, Read, Read, Read, Write, Uniform],
                    &[],
                )
            };
            for page in &q.pages {
                let first = q.quantized.max(page.start);
                let last = quantized.min(page.start + page.rows);
                if first >= last {
                    continue;
                }
                let p = self.params(&[
                    to_u32("kv_append", w)?,
                    to_u32("kv_append", kv_heads)?,
                    to_u32("kv_append", d)?,
                    to_u32("kv_append", slots)?,
                    to_u32("kv_append", old)?,
                    to_u32("kv_append", first)?,
                    to_u32("kv_append", page.start)?,
                    to_u32("kv_append", page.rows)?,
                    to_u32("kv_append", kv_int4_channel_group(d))?,
                    to_u32("kv_append", kv_rotation_block(d))?,
                    reference::kv_rotation_scale(d).to_bits(),
                    0,
                ]);
                self.rt.dispatch(
                    &kernel,
                    &[
                        Bind::Buffer(ring.keys.buffer()),
                        Bind::Buffer(ring.values.buffer()),
                        k.bind(),
                        v.bind(),
                        Bind::Buffer(page.buffer.buffer()),
                        Bind::Arena(p),
                    ],
                    [
                        to_u32("kv_append", (last - first) / KV_GROUP)?,
                        to_u32("kv_append", kv_heads)?,
                        1,
                    ],
                );
            }
            q.quantized = quantized;
        }
        // The new positions still in f32 go to the ring (at most two runs).
        let mut pos = quantized.max(old);
        while pos < end {
            let slot = pos % slots;
            let run = (slots - slot).min(end - pos);
            for (src, dst) in [(k, &ring.keys), (v, &ring.values)] {
                self.copy(
                    src.bind(),
                    Bind::Buffer(dst.buffer()),
                    1,
                    run * w,
                    (run * w, (pos - old) * w),
                    (run * w, slot * w),
                )?;
            }
            pos += run;
        }
        cache.len = end;
        Ok(())
    }

    /// Copies the first `held` positions of `old` into `new`, a page of
    /// `rows` positions: each section ([`page_sections`]: codes and
    /// scales) sits at an offset that depends on the page size.
    fn copy_quant_page(
        &self,
        dtype: KvDtype,
        old: &QuantPage,
        new: &PooledBuffer,
        rows: usize,
        held: usize,
        shape: (usize, usize, usize),
    ) {
        let sections = |r: usize| page_sections(dtype, r, held, shape);
        for ((from, bytes), (to, _)) in sections(old.rows).into_iter().zip(sections(rows)) {
            self.rt.copy_buffer_range(
                (old.buffer.buffer(), from as u64),
                (new.buffer(), to as u64),
                bytes as u64,
            );
        }
    }

    /// Forgets positions from `len` on. A quantized cache rewound into its
    /// quantized part moves the positions of the last partial group back
    /// to its ring, as stored.
    pub(crate) fn kv_truncate_impl(&self, cache: &mut GpuKvCache, len: usize) {
        if len >= cache.len {
            return;
        }
        let quantized = cache.quant.as_ref().map_or(0, |q| q.quantized);
        if len < quantized {
            let first = len / KV_GROUP * KV_GROUP;
            if len > first {
                let rows: Vec<u32> = (0..cache.kv_heads())
                    .flat_map(|_| first as u32..len as u32)
                    .collect();
                // Failures are recorded by the runtime and reported by the
                // next read.
                if let (Ok(keys), Ok(values)) = (
                    self.kv_gather(cache, &rows, false),
                    self.kv_gather(cache, &rows, true),
                ) && let Some(q) = &cache.quant
                    && let Some(ring) = &q.ring
                {
                    let (w, slots) = (cache.width, q.slots());
                    let mut pos = first;
                    while pos < len {
                        let slot = pos % slots;
                        let run = (slots - slot).min(len - pos);
                        for (src, dst) in [(&keys, &ring.keys), (&values, &ring.values)] {
                            let _ = self.copy(
                                src.bind(),
                                Bind::Buffer(dst.buffer()),
                                1,
                                run * w,
                                (run * w, (pos - first) * w),
                                (run * w, slot * w),
                            );
                        }
                        pos += run;
                    }
                }
            }
            if let Some(q) = cache.quant.as_mut() {
                q.quantized = first;
            }
        }
        cache.len = len;
    }

    /// An independent copy of `cache`.
    pub(crate) fn kv_copy_impl(&self, cache: &GpuKvCache) -> GpuKvCache {
        let copy_page = |page: &KvPage| {
            let bytes = page.keys.buffer().size();
            let copy = KvPage {
                rows: page.rows,
                keys: self.rt.alloc(bytes),
                values: self.rt.alloc(bytes),
            };
            self.rt
                .copy_buffer(page.keys.buffer(), copy.keys.buffer(), bytes);
            self.rt
                .copy_buffer(page.values.buffer(), copy.values.buffer(), bytes);
            copy
        };
        let quant = cache.quant.as_ref().map(|q| QuantKv {
            dtype: q.dtype,
            residual: q.residual,
            quantized: q.quantized,
            max_rows: q.max_rows,
            pages: q
                .pages
                .iter()
                .map(|page| {
                    let bytes = page.buffer.buffer().size();
                    let buffer = self.rt.alloc(bytes);
                    self.rt
                        .copy_buffer(page.buffer.buffer(), buffer.buffer(), bytes);
                    QuantPage {
                        start: page.start,
                        rows: page.rows,
                        buffer,
                    }
                })
                .collect(),
            ring: q.ring.as_ref().map(copy_page),
        });
        GpuKvCache {
            width: cache.width,
            head_dim: cache.head_dim,
            capacity: cache.capacity,
            len: cache.len,
            slots: cache.slots,
            page_rows: cache.page_rows,
            pages: cache.pages.iter().map(copy_page).collect(),
            quant,
        }
    }

    /// Bytes of every buffer of `cache`.
    pub(crate) fn kv_bytes_impl(&self, cache: &GpuKvCache) -> u64 {
        let page = |p: &KvPage| p.keys.buffer().size() + p.values.buffer().size();
        let mut bytes: u64 = cache.pages.iter().map(page).sum();
        if let Some(q) = &cache.quant {
            bytes += q
                .pages
                .iter()
                .map(|p| p.buffer.buffer().size())
                .sum::<u64>();
            bytes += q.ring.as_ref().map_or(0, page);
        }
        bytes
    }

    /// Attention over a cache the single-buffer kernels cannot read (more
    /// than one page, or quantized): one dispatch of `kv_attention.wgsl` per
    /// segment, then the merge of every split.
    pub(crate) fn paged_attention(
        &self,
        q: &GpuTensor,
        cache: &GpuKvCache,
        p: &AttentionParams,
    ) -> Result<GpuTensor, GpuError> {
        let (h, kvh, d) = (p.num_heads, p.num_kv_heads, p.head_dim);
        let m = q.rows();
        let y = self.output(q.shape);
        let segments = cache.segments();
        // Decode spreads the keys over about 256 workgroups; prefill has
        // one split per segment.
        let target = 256usize.div_ceil(h).max(1);
        let plan: Vec<(&Segment<'_>, usize)> = segments
            .iter()
            .map(|s| {
                let n = s.hi - s.lo;
                let per_split = if m == 1 && n > 64 {
                    (cache.len.div_ceil(target).next_multiple_of(64)).max(64)
                } else {
                    n
                };
                (s, per_split)
            })
            .collect();
        let splits: usize = plan.iter().map(|(s, k)| (s.hi - s.lo).div_ceil(*k)).sum();
        if splits == 0 {
            return Ok(y);
        }
        let partial = self.rt.alloc(f32_size(&[m, h, splits, d + 2]));
        let kernel = self.kernel(
            "kv_attention",
            concat!(
                include_str!("shaders/kv_rotate.wgsl"),
                include_str!("shaders/kv_attention.wgsl")
            ),
            &[Read, Read, Read, Write, Uniform],
            &[],
        );
        let mut base = 0;
        for (s, per_split) in plan {
            let count = (s.hi - s.lo).div_ceil(per_split);
            let params = self.params(&[
                h as u32,
                kvh as u32,
                d as u32,
                to_u32("attention", p.start_pos)?,
                window_u32(p.sliding_window),
                splits as u32,
                to_u32("attention", per_split)?,
                p.scale.to_bits(),
                base as u32,
                to_u32("attention", s.lo)?,
                to_u32("attention", s.hi)?,
                to_u32("attention", s.page_start)?,
                to_u32("attention", s.slots)?,
                to_u32("attention", s.page_rows)?,
                s.mode,
                to_u32("attention", kv_int4_channel_group(d))?,
                to_u32("attention", kv_rotation_block(d))?,
                reference::kv_rotation_scale(d).to_bits(),
                0,
                0,
            ]);
            self.rt.dispatch(
                &kernel,
                &[
                    q.bind(),
                    Bind::Buffer(s.keys),
                    Bind::Buffer(s.values),
                    Bind::Buffer(partial.buffer()),
                    Bind::Arena(params),
                ],
                [count as u32, h as u32, m as u32],
            );
            base += count;
        }
        let reduce = self.kernel(
            "attention_reduce",
            include_str!("shaders/attention_reduce.wgsl"),
            &[Read, Write, Uniform],
            &[],
        );
        let params = self.params(&[h as u32, d as u32, splits as u32, 0]);
        self.rt.dispatch(
            &reduce,
            &[
                Bind::Buffer(partial.buffer()),
                y.bind(),
                Bind::Arena(params),
            ],
            [h as u32, m as u32, 1],
        );
        Ok(y)
    }

    /// Keys (or values) of chosen positions, as attention reads them:
    /// `rows` holds `n` positions per KV head, head 0 first; the result is
    /// `[n, width]`, row `i` holding each head's `i`-th position.
    pub(crate) fn kv_gather(
        &self,
        cache: &GpuKvCache,
        rows: &[u32],
        values: bool,
    ) -> Result<GpuTensor, GpuError> {
        let (w, kvh, d) = (cache.width, cache.kv_heads(), cache.head_dim);
        let n = rows.len() / kvh;
        let out = self.output([n, w]);
        if n == 0 {
            return Ok(out);
        }
        if n > self.rt.limits.max_compute_workgroups_per_dimension as usize {
            return Err(GpuError::Unsupported(format!(
                "gathering {n} KV positions at once"
            )));
        }
        let kernel = self.kernel(
            "kv_gather",
            concat!(
                include_str!("shaders/kv_rotate.wgsl"),
                include_str!("shaders/kv_gather.wgsl")
            ),
            &[ArenaRead, Read, Write, Uniform],
            &[],
        );
        let positions = self.rt.stage(&u32s(rows));
        for s in cache.segments() {
            let params = self.params(&[
                kvh as u32,
                d as u32,
                n as u32,
                to_u32("kv_gather", s.lo)?,
                to_u32("kv_gather", s.hi)?,
                to_u32("kv_gather", s.page_start)?,
                to_u32("kv_gather", s.slots)?,
                to_u32("kv_gather", s.page_rows)?,
                s.mode,
                u32::from(values),
                to_u32("kv_gather", kv_int4_channel_group(d))?,
                to_u32("kv_gather", kv_rotation_block(d))?,
                reference::kv_rotation_scale(d).to_bits(),
                0,
                0,
                0,
            ]);
            self.rt.dispatch(
                &kernel,
                &[
                    Bind::Arena(positions),
                    Bind::Buffer(if values { s.values } else { s.keys }),
                    out.bind(),
                    Bind::Arena(params),
                ],
                [n as u32, kvh as u32, 1],
            );
        }
        Ok(out)
    }

    /// KeyDiff scores of every position held, `[kv_heads, len]`.
    pub(crate) fn kv_similarity(&self, cache: &GpuKvCache) -> Result<GpuTensor, GpuError> {
        let (kvh, d, len) = (cache.kv_heads(), cache.head_dim, cache.len);
        let rows: Vec<u32> = (0..kvh).flat_map(|_| 0..len as u32).collect();
        let keys = self.kv_gather(cache, &rows, false)?;
        let out = self.output([kvh, len]);
        if len == 0 {
            return Ok(out);
        }
        if d > 256 {
            return Err(GpuError::Unsupported(format!("head_dim {d} > 256")));
        }
        let kernel = self.kernel(
            "kv_similarity",
            include_str!("shaders/kv_similarity.wgsl"),
            &[Read, Write, Uniform],
            &[],
        );
        let params = self.params(&[kvh as u32, d as u32, to_u32("kv_similarity", len)?, 0]);
        self.rt.dispatch(
            &kernel,
            &[keys.bind(), out.bind(), Bind::Arena(params)],
            [kvh as u32, 1, 1],
        );
        Ok(out)
    }

    /// Keeps the positions `rows` lists per head (see
    /// [`Backend::kv_retain`](webslm_ops::Backend::kv_retain)): gathers
    /// them, empties the cache and appends them back.
    pub(crate) fn kv_retain_impl(
        &self,
        cache: &mut GpuKvCache,
        rows: &[u32],
    ) -> Result<(), GpuError> {
        let (kvh, len) = (cache.kv_heads(), cache.len);
        let keep = rows.len() / kvh;
        let valid = rows.len() == keep * kvh
            && rows.chunks(keep.max(1)).all(|run| {
                run.windows(2).all(|p| p[0] < p[1])
                    && run.last().is_none_or(|&r| (r as usize) < len)
            });
        if !valid {
            return Err(shape_error(
                "kv_retain",
                format!(
                    "{} rows for {kvh} heads: each head needs increasing rows below {len}",
                    rows.len()
                ),
            ));
        }
        let keys = self.kv_gather(cache, rows, false)?;
        let values = self.kv_gather(cache, rows, true)?;
        cache.len = 0;
        if let Some(q) = cache.quant.as_mut() {
            q.quantized = 0;
        }
        if keep == 0 {
            return Ok(());
        }
        if cache.quant.is_some() {
            self.kv_append_quantized(cache, &keys, &values)
        } else {
            self.kv_append_f32(cache, &keys, &values)
        }
    }
}
