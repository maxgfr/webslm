//! JavaScript bindings for webslm.
//!
//! Built with `cargo xtask build-wasm`, which runs `wasm-bindgen --target web`
//! into `packages/webslm/wasm/simd/`. The exports below are deliberately tiny
//! for now: they let the JS packages smoke-test the build end to end.

use serde::Serialize;
use wasm_bindgen::prelude::*;
use webslm_core::SafetensorsHeader;

/// Version of the Rust engine, as declared in `Cargo.toml`.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}

/// Parses the header of a safetensors file.
///
/// `bytes` must hold at least the 8-byte length prefix and the whole JSON
/// header. Returns a plain object
/// `{ headerLen, dataStart, tensors: { [name]: { name, dtype, shape, dataOffsets } } }`
/// and throws an `Error` if the header is malformed.
#[wasm_bindgen(js_name = parseSafetensorsHeader)]
pub fn parse_safetensors_header(bytes: &[u8]) -> Result<JsValue, JsError> {
    let header = SafetensorsHeader::parse(bytes)?;
    // `json_compatible` maps Rust maps to plain JS objects and u64 to numbers.
    Ok(header.serialize(&serde_wasm_bindgen::Serializer::json_compatible())?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_matches_manifest() {
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
    }
}
