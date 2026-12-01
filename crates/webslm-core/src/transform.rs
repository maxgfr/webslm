//! Load-time edits of weight matrices.
//!
//! Every weight matrix goes through the same per-tensor pipeline:
//!
//! ```text
//! fetch bytes -> f32 (or keep as stored) -> transform? -> convert/quantize -> upload
//! ```
//!
//! A [`TensorTransform`] sees the f32 values of the matrices it claims,
//! before quantization, which is where a LoRA delta `W + s·B·A` must be
//! merged. Matrices no transform claims skip the f32 step (a BF16 weight
//! kept as BF16 is never expanded).

use crate::error::Result;

/// An edit applied to weight matrices at load time.
pub trait TensorTransform {
    /// Whether the matrix `name` (e.g.
    /// `"model.layers.3.mlp.down_proj.weight"`) must go through
    /// [`TensorTransform::apply`].
    fn applies_to(&self, name: &str) -> bool;

    /// Edits the row-major `[rows, cols]` f32 values of `name` in place.
    fn apply(&self, name: &str, rows: usize, cols: usize, values: &mut [f32]) -> Result<()>;

    /// Called once every weight was loaded, so a transform can fail on
    /// targets it never saw (an adapter that matches nothing).
    fn finish(&self) -> Result<()> {
        Ok(())
    }
}

/// A store of converted weight matrices, so that a later load skips the
/// conversion (quantization). Keys are the tensor name and the format it
/// was asked in; the stored weight may be in another format when its rows
/// are not a whole number of blocks ([`crate::WeightFormat::for_cols`]).
///
/// Loaders only use it for matrices no [`TensorTransform`] claims: an
/// edited matrix depends on more than the checkpoint.
///
/// Loaders call [`WeightCache::get_async`] and [`WeightCache::put_async`],
/// which default to the synchronous methods; a cache whose storage is
/// asynchronous (the browser's) implements those instead and leaves `get`
/// and `put` empty.
pub trait WeightCache {
    /// The weight `name` converted to `format`, if the cache has it.
    fn get(&self, name: &str, format: crate::WeightFormat) -> Option<crate::HostWeight>;

    /// Offers a weight just converted to `format` from the checkpoint.
    fn put(&self, name: &str, format: crate::WeightFormat, weight: &crate::HostWeight);

    /// [`WeightCache::get`], for storage that answers asynchronously.
    fn get_async<'a>(
        &'a self,
        name: &'a str,
        format: crate::WeightFormat,
    ) -> LocalFuture<'a, Option<crate::HostWeight>> {
        Box::pin(std::future::ready(self.get(name, format)))
    }

    /// [`WeightCache::put`], for storage that answers asynchronously.
    fn put_async<'a>(
        &'a self,
        name: &'a str,
        format: crate::WeightFormat,
        weight: &'a crate::HostWeight,
    ) -> LocalFuture<'a, ()> {
        self.put(name, format, weight);
        Box::pin(std::future::ready(()))
    }
}

/// A boxed future that need not be `Send` (wasm32 is single-threaded and
/// JavaScript promises are not `Send`).
pub type LocalFuture<'a, T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + 'a>>;

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::checkpoint::Checkpoint;
    use crate::checkpoint::tests::safetensors_file;
    use crate::source::FilesSource;
    use crate::{Error, WeightFormat};

    /// Adds `delta` to every value of the matrices whose name contains
    /// `target`, and fails in `finish` if none matched.
    struct AddDelta {
        target: &'static str,
        delta: f32,
        seen: RefCell<Vec<String>>,
    }

    impl TensorTransform for AddDelta {
        fn applies_to(&self, name: &str) -> bool {
            name.contains(self.target)
        }

        fn apply(&self, name: &str, _rows: usize, _cols: usize, values: &mut [f32]) -> Result<()> {
            self.seen.borrow_mut().push(name.to_owned());
            values.iter_mut().for_each(|v| *v += self.delta);
            Ok(())
        }

        fn finish(&self) -> Result<()> {
            if self.seen.borrow().is_empty() {
                return Err(Error::Unsupported(format!(
                    "no tensor matches `{}`",
                    self.target
                )));
            }
            Ok(())
        }
    }

    #[test]
    fn transforms_run_before_quantization() {
        let mut source = FilesSource::new();
        source.insert(
            "model.safetensors",
            safetensors_file(&[
                ("a.weight", &[1, 32], &[1.0; 32]),
                ("b.weight", &[1, 32], &[1.0; 32]),
            ]),
        );
        let ckpt = pollster::block_on(Checkpoint::open(source)).unwrap();
        let add = AddDelta {
            target: "a.",
            delta: 0.5,
            seen: RefCell::new(Vec::new()),
        };
        let a =
            pollster::block_on(ckpt.read_weight_with("a.weight", WeightFormat::Q8_0, Some(&add)))
                .unwrap();
        let b =
            pollster::block_on(ckpt.read_weight_with("b.weight", WeightFormat::Q8_0, Some(&add)))
                .unwrap();
        assert!(a.dequantize().iter().all(|&v| (v - 1.5).abs() < 1e-2));
        assert!(b.dequantize().iter().all(|&v| (v - 1.0).abs() < 1e-2));
        assert_eq!(*add.seen.borrow(), ["a.weight"]);
        assert!(add.finish().is_ok());

        let unmatched = AddDelta {
            target: "zzz",
            delta: 1.0,
            seen: RefCell::new(Vec::new()),
        };
        assert!(unmatched.finish().is_err());
    }
}
