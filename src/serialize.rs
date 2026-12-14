//! Model weight (de)serialisation: a tiny versioned little-endian binary format.
//!
//! Layout: magic `SCRB`, u32 version, u32 block count, then per block a u32
//! length followed by that many f64 values. Weights are stored bit-exactly.

use crate::layers::Layer;

const MAGIC: &[u8; 4] = b"SCRB";
const VERSION: u32 = 1;

/// Serialise every parameter block of `model`.
pub fn save(model: &mut dyn Layer) -> Vec<u8> {
    let params = model.params();
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(params.len() as u32).to_le_bytes());
    for p in &params {
        out.extend_from_slice(&(p.value.len() as u32).to_le_bytes());
        for v in p.value.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn take<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
    if bytes.len() < n {
        return Err("unexpected end of data".into());
    }
    let (head, tail) = bytes.split_at(n);
    *bytes = tail;
    Ok(head)
}

fn take_u32(bytes: &mut &[u8]) -> Result<u32, String> {
    Ok(u32::from_le_bytes(take(bytes, 4)?.try_into().unwrap()))
}

/// Load weights into a model of identical architecture. The model is left
/// untouched if the data is malformed or shapes differ.
pub fn load(model: &mut dyn Layer, mut bytes: &[u8]) -> Result<(), String> {
    if take(&mut bytes, 4)? != MAGIC {
        return Err("bad magic".into());
    }
    let version = take_u32(&mut bytes)?;
    if version != VERSION {
        return Err(format!("unsupported version {version}"));
    }
    let count = take_u32(&mut bytes)? as usize;
    let mut params = model.params();
    if count != params.len() {
        return Err(format!("expected {} blocks, found {count}", params.len()));
    }
    let mut staged = Vec::with_capacity(count);
    for p in &params {
        let len = take_u32(&mut bytes)? as usize;
        if len != p.value.len() {
            return Err(format!("block length {len} != {}", p.value.len()));
        }
        let raw = take(&mut bytes, len * 8)?;
        staged.push(
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect::<Vec<_>>(),
        );
    }
    if !bytes.is_empty() {
        return Err("trailing bytes".into());
    }
    for (p, s) in params.iter_mut().zip(staged) {
        p.value.copy_from_slice(&s);
    }
    Ok(())
}
