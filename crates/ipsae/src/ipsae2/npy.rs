//! Pure-Rust reader for NumPy `.npy` (v1/v2/v3) and `.npz` (ZIP of `.npy`) files.
//!
//! Supports C-order and Fortran-order numeric, boolean, and string arrays across
//! little- and big-endian encodings, including IEEE-754 `float16` (`f2`).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Cursor, Read};
use std::path::Path;

use zip::ZipArchive;

/// Decoded contents of a single `.npy` array, normalized to C (row-major) order.
#[derive(Debug, Clone)]
pub enum NpyData {
    Float(Vec<f64>),
    Bool(Vec<bool>),
    Strings(Vec<String>),
}

/// A parsed NumPy array with its shape and C-order data.
#[derive(Debug, Clone)]
pub struct NpyArray {
    pub shape: Vec<usize>,
    pub data: NpyData,
}

impl NpyArray {
    /// Total number of elements (`shape.iter().product()`).
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Whether the array has zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Extract elements as `f64`, converting booleans to `0.0`/`1.0`.
    pub fn as_f64_vec(&self) -> Result<Vec<f64>, String> {
        match &self.data {
            NpyData::Float(v) => Ok(v.clone()),
            NpyData::Bool(v) => Ok(v.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect()),
            NpyData::Strings(_) => Err("Expected numeric NPY array, got string array".to_string()),
        }
    }

    /// Consume this array and extract elements as `f64` without cloning `NpyData::Float`.
    pub fn into_f64_vec(self) -> Result<Vec<f64>, String> {
        match self.data {
            NpyData::Float(v) => Ok(v),
            NpyData::Bool(v) => Ok(v.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect()),
            NpyData::Strings(_) => Err("Expected numeric NPY array, got string array".to_string()),
        }
    }

    /// Extract elements as `bool` (nonzero numbers become `true`).
    pub fn as_bool_vec(&self) -> Result<Vec<bool>, String> {
        match &self.data {
            NpyData::Bool(v) => Ok(v.clone()),
            NpyData::Float(v) => Ok(v.iter().map(|&x| x != 0.0 && !x.is_nan()).collect()),
            NpyData::Strings(_) => {
                Err("Expected boolean/numeric NPY array, got string array".to_string())
            }
        }
    }

    /// Extract elements as `String`s (numbers formatted as integers when exact).
    pub fn as_string_vec(&self) -> Vec<String> {
        match &self.data {
            NpyData::Strings(v) => v.clone(),
            NpyData::Float(v) => v
                .iter()
                .map(|&x| {
                    if x.is_finite() && x.fract() == 0.0 && x.abs() < (i64::MAX as f64) {
                        format!("{}", x as i64)
                    } else {
                        format!("{}", x)
                    }
                })
                .collect(),
            NpyData::Bool(v) => v
                .iter()
                .map(|&b| if b { "True" } else { "False" }.to_string())
                .collect(),
        }
    }
}

/// Read a single `.npy` file from disk.
pub fn read_npy_file(path: &Path) -> Result<NpyArray, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Failed to read NPY file '{}': {}", path.display(), e))?;
    parse_npy(&bytes)
}

/// Read all `.npy` entries from a `.npz` archive (keys have trailing `.npy` stripped).
pub fn read_npz_file(path: &Path) -> Result<HashMap<String, NpyArray>, String> {
    let file = File::open(path)
        .map_err(|e| format!("Failed to open NPZ file '{}': {}", path.display(), e))?;
    let mut archive = ZipArchive::new(BufReader::new(file))
        .map_err(|e| format!("Invalid NPZ (ZIP) archive '{}': {}", path.display(), e))?;
    let (arrays, _) = read_npz_archive(&mut archive, None)?;
    Ok(arrays)
}

/// Read only `.npy` entries whose stripped key is in `wanted` (also returning all archive keys).
pub(crate) fn read_npz_selected(
    path: &Path,
    wanted: &[&str],
) -> Result<(HashMap<String, NpyArray>, Vec<String>), String> {
    let file = File::open(path)
        .map_err(|e| format!("Failed to open NPZ file '{}': {}", path.display(), e))?;
    let mut archive = ZipArchive::new(BufReader::new(file))
        .map_err(|e| format!("Invalid NPZ (ZIP) archive '{}': {}", path.display(), e))?;
    read_npz_archive(&mut archive, Some(wanted))
}

fn read_npz_archive<R: Read + std::io::Seek>(
    archive: &mut ZipArchive<R>,
    filter: Option<&[&str]>,
) -> Result<(HashMap<String, NpyArray>, Vec<String>), String> {
    let mut all_keys = Vec::with_capacity(archive.len());
    let mut arrays = HashMap::new();
    let mut buf = Vec::new();
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Failed to read NPZ entry {}: {}", i, e))?;
        let name = entry
            .name()
            .map_err(|e| format!("Failed to read NPZ entry {} name: {}", i, e))?
            .into_owned();
        let Some(key) = name.strip_suffix(".npy") else {
            continue;
        };
        all_keys.push(key.to_string());
        if let Some(wanted) = filter {
            if !wanted.contains(&key) {
                continue;
            }
        }
        buf.clear();
        buf.reserve(entry.size() as usize);
        entry
            .read_to_end(&mut buf)
            .map_err(|e| format!("Failed to decompress NPZ entry '{}': {}", name, e))?;
        let arr = parse_npy(&buf).map_err(|e| format!("In NPZ entry '{}': {}", name, e))?;
        arrays.insert(key.to_string(), arr);
    }
    Ok((arrays, all_keys))
}

/// Parse a `.npz` archive from raw bytes.
pub fn parse_npz(bytes: &[u8]) -> Result<HashMap<String, NpyArray>, String> {
    let cursor = Cursor::new(bytes);
    let mut archive =
        ZipArchive::new(cursor).map_err(|e| format!("Invalid NPZ (ZIP) archive: {}", e))?;
    let (arrays, _) = read_npz_archive(&mut archive, None)?;
    Ok(arrays)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Endian {
    Little,
    Big,
}

#[derive(Debug, Clone, Copy)]
enum DType {
    Bool,
    Float(Endian, usize),   // 2, 4, 8
    Int(Endian, usize),     // 1, 2, 4, 8
    Uint(Endian, usize),    // 1, 2, 4, 8
    Bytes(usize),           // |S<n>
    Unicode(Endian, usize), // <U<n> / >U<n> (n codepoints of 4 bytes each)
}

impl DType {
    fn item_size(self) -> usize {
        match self {
            DType::Bool => 1,
            DType::Float(_, w) | DType::Int(_, w) | DType::Uint(_, w) | DType::Bytes(w) => w,
            DType::Unicode(_, n) => n * 4,
        }
    }
}

/// Parse a single `.npy` buffer.
pub fn parse_npy(bytes: &[u8]) -> Result<NpyArray, String> {
    const MAGIC: &[u8; 6] = b"\x93NUMPY";
    if bytes.len() < 10 || &bytes[0..6] != MAGIC {
        return Err("Invalid NPY file: missing \\x93NUMPY magic header".to_string());
    }
    let major = bytes[6];
    let _minor = bytes[7];
    let (header_len, data_offset) = match major {
        1 => {
            let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (len, 10 + len)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                return Err("Truncated NPY v2/v3 header".to_string());
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (len, 12 + len)
        }
        _ => return Err(format!("Unsupported NPY format version {}", major)),
    };
    if bytes.len() < data_offset {
        return Err("Truncated NPY header".to_string());
    }
    let header_start = data_offset - header_len;
    let header = std::str::from_utf8(&bytes[header_start..data_offset])
        .map_err(|_| "NPY header is not valid UTF-8".to_string())?;

    let (descr, fortran_order, shape) = parse_header_dict(header)?;
    let dtype = parse_dtype(&descr)?;
    let n_elem: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| "NPY array shape overflows usize".to_string())?;

    let expected_bytes = n_elem
        .checked_mul(dtype.item_size())
        .ok_or_else(|| "NPY byte size overflows usize".to_string())?;
    let payload = &bytes[data_offset..];
    if payload.len() < expected_bytes {
        return Err(format!(
            "Truncated NPY payload: expected {} bytes, got {}",
            expected_bytes,
            payload.len()
        ));
    }
    let payload = &payload[..expected_bytes];

    let mut data = decode_elements(payload, dtype, n_elem)?;
    if fortran_order && shape.len() > 1 && n_elem > 0 {
        data = transpose_fortran_to_c(data, &shape);
    }

    Ok(NpyArray { shape, data })
}

fn parse_header_dict(header: &str) -> Result<(String, bool, Vec<usize>), String> {
    let descr = extract_quoted_field(header, "descr")?;
    let fortran_order = extract_bool_field(header, "fortran_order")?;
    let shape = extract_shape_field(header)?;
    Ok((descr, fortran_order, shape))
}

fn find_key_value<'a>(header: &'a str, key: &str) -> Result<&'a str, String> {
    let single = format!("'{}'", key);
    let double = format!("\"{}\"", key);
    let pos = header
        .find(&single)
        .or_else(|| header.find(&double))
        .ok_or_else(|| format!("NPY header missing '{}' field", key))?;
    let rest = &header[pos + key.len() + 2..];
    let colon = rest
        .find(':')
        .ok_or_else(|| format!("Malformed NPY header near '{}'", key))?;
    Ok(rest[colon + 1..].trim_start())
}

fn extract_quoted_field(header: &str, key: &str) -> Result<String, String> {
    let rest = find_key_value(header, key)?;
    let quote = rest
        .chars()
        .next()
        .filter(|&c| c == '\'' || c == '"')
        .ok_or_else(|| format!("Expected quoted string for '{}'", key))?;
    let inner = &rest[1..];
    let end = inner
        .find(quote)
        .ok_or_else(|| format!("Unterminated string for '{}'", key))?;
    Ok(inner[..end].to_string())
}

fn extract_bool_field(header: &str, key: &str) -> Result<bool, String> {
    let rest = find_key_value(header, key)?;
    if rest.starts_with("True") {
        Ok(true)
    } else if rest.starts_with("False") {
        Ok(false)
    } else {
        Err(format!("Invalid boolean for '{}' in NPY header", key))
    }
}

fn extract_shape_field(header: &str) -> Result<Vec<usize>, String> {
    let rest = find_key_value(header, "shape")?;
    if !rest.starts_with('(') {
        return Err("Expected tuple for 'shape' in NPY header".to_string());
    }
    let end = rest
        .find(')')
        .ok_or_else(|| "Unterminated 'shape' tuple in NPY header".to_string())?;
    let inner = rest[1..end].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let dim = trimmed
            .parse::<usize>()
            .map_err(|_| format!("Invalid shape dimension '{}' in NPY header", trimmed))?;
        dims.push(dim);
    }
    Ok(dims)
}

fn parse_dtype(descr: &str) -> Result<DType, String> {
    if descr.len() < 2 {
        return Err(format!("Unsupported NPY dtype '{}'", descr));
    }
    let mut chars = descr.chars();
    let order = chars.next().unwrap();
    let kind = chars.next().unwrap();
    let width_str: String = chars.collect();
    let width: usize = width_str
        .parse()
        .map_err(|_| format!("Invalid width in NPY dtype '{}'", descr))?;

    let endian = match order {
        '<' | '|' => Endian::Little,
        '>' => Endian::Big,
        '=' => {
            if cfg!(target_endian = "big") {
                Endian::Big
            } else {
                Endian::Little
            }
        }
        _ => return Err(format!("Unsupported byte order in NPY dtype '{}'", descr)),
    };

    match (kind, width) {
        ('b', 1) => Ok(DType::Bool),
        ('f', 2 | 4 | 8) => Ok(DType::Float(endian, width)),
        ('i', 1 | 2 | 4 | 8) => Ok(DType::Int(endian, width)),
        ('u', 1 | 2 | 4 | 8) => Ok(DType::Uint(endian, width)),
        ('S', w) if w > 0 => Ok(DType::Bytes(w)),
        ('U', w) if w > 0 => Ok(DType::Unicode(endian, w)),
        _ => Err(format!("Unsupported NPY dtype '{}'", descr)),
    }
}

fn decode_elements(payload: &[u8], dtype: DType, n_elem: usize) -> Result<NpyData, String> {
    match dtype {
        DType::Bool => Ok(NpyData::Bool(payload.iter().map(|&b| b != 0).collect())),
        DType::Float(endian, width) => {
            let mut out = Vec::with_capacity(n_elem);
            match (endian, width) {
                (Endian::Little, 8) => {
                    for &c in payload.as_chunks::<8>().0 {
                        out.push(f64::from_le_bytes(c));
                    }
                }
                (Endian::Big, 8) => {
                    for &c in payload.as_chunks::<8>().0 {
                        out.push(f64::from_be_bytes(c));
                    }
                }
                (Endian::Little, 4) => {
                    for &c in payload.as_chunks::<4>().0 {
                        out.push(f32::from_le_bytes(c) as f64);
                    }
                }
                (Endian::Big, 4) => {
                    for &c in payload.as_chunks::<4>().0 {
                        out.push(f32::from_be_bytes(c) as f64);
                    }
                }
                (Endian::Little, 2) => {
                    for &c in payload.as_chunks::<2>().0 {
                        out.push(f16_to_f64(u16::from_le_bytes(c)));
                    }
                }
                (Endian::Big, 2) => {
                    for &c in payload.as_chunks::<2>().0 {
                        out.push(f16_to_f64(u16::from_be_bytes(c)));
                    }
                }
                _ => unreachable!(),
            }
            Ok(NpyData::Float(out))
        }
        DType::Int(endian, width) => {
            let mut out = Vec::with_capacity(n_elem);
            match (endian, width) {
                (_, 1) => {
                    for &b in payload {
                        out.push((b as i8) as f64);
                    }
                }
                (Endian::Little, 2) => {
                    for &c in payload.as_chunks::<2>().0 {
                        out.push(i16::from_le_bytes(c) as f64);
                    }
                }
                (Endian::Big, 2) => {
                    for &c in payload.as_chunks::<2>().0 {
                        out.push(i16::from_be_bytes(c) as f64);
                    }
                }
                (Endian::Little, 4) => {
                    for &c in payload.as_chunks::<4>().0 {
                        out.push(i32::from_le_bytes(c) as f64);
                    }
                }
                (Endian::Big, 4) => {
                    for &c in payload.as_chunks::<4>().0 {
                        out.push(i32::from_be_bytes(c) as f64);
                    }
                }
                (Endian::Little, 8) => {
                    for &c in payload.as_chunks::<8>().0 {
                        out.push(i64::from_le_bytes(c) as f64);
                    }
                }
                (Endian::Big, 8) => {
                    for &c in payload.as_chunks::<8>().0 {
                        out.push(i64::from_be_bytes(c) as f64);
                    }
                }
                _ => unreachable!(),
            }
            Ok(NpyData::Float(out))
        }
        DType::Uint(endian, width) => {
            let mut out = Vec::with_capacity(n_elem);
            match (endian, width) {
                (_, 1) => {
                    for &b in payload {
                        out.push(b as f64);
                    }
                }
                (Endian::Little, 2) => {
                    for &c in payload.as_chunks::<2>().0 {
                        out.push(u16::from_le_bytes(c) as f64);
                    }
                }
                (Endian::Big, 2) => {
                    for &c in payload.as_chunks::<2>().0 {
                        out.push(u16::from_be_bytes(c) as f64);
                    }
                }
                (Endian::Little, 4) => {
                    for &c in payload.as_chunks::<4>().0 {
                        out.push(u32::from_le_bytes(c) as f64);
                    }
                }
                (Endian::Big, 4) => {
                    for &c in payload.as_chunks::<4>().0 {
                        out.push(u32::from_be_bytes(c) as f64);
                    }
                }
                (Endian::Little, 8) => {
                    for &c in payload.as_chunks::<8>().0 {
                        out.push(u64::from_le_bytes(c) as f64);
                    }
                }
                (Endian::Big, 8) => {
                    for &c in payload.as_chunks::<8>().0 {
                        out.push(u64::from_be_bytes(c) as f64);
                    }
                }
                _ => unreachable!(),
            }
            Ok(NpyData::Float(out))
        }
        DType::Bytes(width) => {
            let mut out = Vec::with_capacity(n_elem);
            for chunk in payload.chunks_exact(width) {
                let trimmed = match chunk.iter().position(|&b| b == 0) {
                    Some(end) => &chunk[..end],
                    None => chunk,
                };
                out.push(String::from_utf8_lossy(trimmed).into_owned());
            }
            Ok(NpyData::Strings(out))
        }
        DType::Unicode(endian, n_chars) => {
            let mut out = Vec::with_capacity(n_elem);
            let stride = n_chars * 4;
            match endian {
                Endian::Little => {
                    for chunk in payload.chunks_exact(stride) {
                        let mut s = String::new();
                        for &cp in chunk.as_chunks::<4>().0 {
                            let code = u32::from_le_bytes(cp);
                            if code == 0 {
                                break;
                            }
                            if let Some(ch) = char::from_u32(code) {
                                s.push(ch);
                            }
                        }
                        out.push(s);
                    }
                }
                Endian::Big => {
                    for chunk in payload.chunks_exact(stride) {
                        let mut s = String::new();
                        for &cp in chunk.as_chunks::<4>().0 {
                            let code = u32::from_be_bytes(cp);
                            if code == 0 {
                                break;
                            }
                            if let Some(ch) = char::from_u32(code) {
                                s.push(ch);
                            }
                        }
                        out.push(s);
                    }
                }
            }
            Ok(NpyData::Strings(out))
        }
    }
}

/// Decode IEEE-754 binary16 (`float16`) bits into `f64`.
#[inline]
fn f16_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    match exp {
        0 => {
            if frac == 0 {
                sign * 0.0
            } else {
                sign * (frac as f64) * 2.0_f64.powi(-24)
            }
        }
        31 => {
            if frac == 0 {
                sign * f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => sign * (1.0 + (frac as f64) / 1024.0) * 2.0_f64.powi(exp - 15),
    }
}

fn transpose_fortran_to_c(data: NpyData, shape: &[usize]) -> NpyData {
    let ndim = shape.len();
    let total: usize = shape.iter().product();
    let mut f_strides = vec![1usize; ndim];
    for k in 1..ndim {
        f_strides[k] = f_strides[k - 1] * shape[k - 1];
    }
    let mut c_strides = vec![1usize; ndim];
    for k in (0..ndim - 1).rev() {
        c_strides[k] = c_strides[k + 1] * shape[k + 1];
    }

    let map_idx = |c_flat: usize| -> usize {
        let mut rem = c_flat;
        let mut f_flat = 0;
        for k in 0..ndim {
            let coord = rem / c_strides[k];
            rem %= c_strides[k];
            f_flat += coord * f_strides[k];
        }
        f_flat
    };

    match data {
        NpyData::Float(v) => NpyData::Float((0..total).map(|i| v[map_idx(i)]).collect()),
        NpyData::Bool(v) => NpyData::Bool((0..total).map(|i| v[map_idx(i)]).collect()),
        NpyData::Strings(v) => {
            NpyData::Strings((0..total).map(|i| v[map_idx(i)].clone()).collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_npy(descr: &str, fortran: bool, shape: &str, payload: &[u8]) -> Vec<u8> {
        let f_str = if fortran { "True" } else { "False" };
        let mut header = format!(
            "{{'descr': '{}', 'fortran_order': {}, 'shape': {}, }}",
            descr, f_str, shape
        );
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = Vec::new();
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn test_parse_f64_2d() {
        let vals = [1.0_f64, 2.0, 3.0, 4.0];
        let payload: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let raw = make_npy("<f8", false, "(2, 2)", &payload);
        let arr = parse_npy(&raw).unwrap();
        assert_eq!(arr.shape, vec![2, 2]);
        assert_eq!(arr.as_f64_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_parse_f32_fortran_order() {
        // Fortran order for [[1, 2], [3, 4]] stores column-major: [1, 3, 2, 4]
        let vals = [1.0_f32, 3.0, 2.0, 4.0];
        let payload: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let raw = make_npy("<f4", true, "(2, 2)", &payload);
        let arr = parse_npy(&raw).unwrap();
        assert_eq!(arr.as_f64_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_parse_f16() {
        // 0x3C00 = 1.0, 0x4000 = 2.0, 0xC200 = -3.0, 0x0000 = 0.0
        let bits = [0x3C00_u16, 0x4000, 0xC200, 0x0000];
        let payload: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let raw = make_npy("<f2", false, "(4,)", &payload);
        let arr = parse_npy(&raw).unwrap();
        assert_eq!(arr.as_f64_vec().unwrap(), vec![1.0, 2.0, -3.0, 0.0]);
    }

    #[test]
    fn test_parse_unicode_strings() {
        let mut payload = Vec::new();
        for ch in ['A', 'B'] {
            payload.extend_from_slice(&(ch as u32).to_le_bytes());
        }
        let raw = make_npy("<U1", false, "(2,)", &payload);
        let arr = parse_npy(&raw).unwrap();
        assert_eq!(arr.as_string_vec(), vec!["A", "B"]);
    }

    fn make_npz(entries: &[(&str, &[u8])]) -> Vec<u8> {
        use std::io::Write;
        use zip::write::SimpleFileOptions;
        use zip::ZipWriter;

        let mut buf = Cursor::new(Vec::new());
        {
            let mut zw = ZipWriter::new(&mut buf);
            let opts = SimpleFileOptions::default();
            for &(name, data) in entries {
                zw.start_file(name, opts).unwrap();
                zw.write_all(data).unwrap();
            }
            zw.finish().unwrap();
        }
        buf.into_inner()
    }

    #[test]
    fn test_parse_npz_valid_and_skips_non_npy() {
        let payload: Vec<u8> = [1.0_f64, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let npy = make_npy("<f8", false, "(2,)", &payload);
        let npz = make_npz(&[("arr.npy", &npy), ("README.txt", b"ignore me")]);
        let arrays = parse_npz(&npz).unwrap();
        assert_eq!(arrays.len(), 1);
        assert_eq!(arrays["arr"].as_f64_vec().unwrap(), vec![1.0, 2.0]);
    }

    #[test]
    fn test_parse_npz_invalid_archive_returns_error() {
        let err = parse_npz(b"not a zip archive").unwrap_err();
        assert!(err.contains("Invalid NPZ"), "unexpected error: {err}");
    }

    #[test]
    fn test_parse_npz_corrupt_npy_entry_returns_error() {
        let npz = make_npz(&[("bad.npy", b"corrupt")]);
        let err = parse_npz(&npz).unwrap_err();
        assert!(err.contains("bad.npy"), "unexpected error: {err}");
    }
}
