//! Fixed-width atom-type fields shared by parm `.dat` and frcmod parsers.
//!
//! AMBER writes type names as 2-character columns separated by `-`
//! (`XX-YY-ZZ-WW`), so names such as `2C` or `C*` must be read by column,
//! not by scanning for digits or dashes.

/// Width of the type field for 2-, 3- and 4-type lines.
pub(crate) const TWO_TYPES_WIDTH: usize = 5;
pub(crate) const THREE_TYPES_WIDTH: usize = 8;
pub(crate) const FOUR_TYPES_WIDTH: usize = 11;

/// Parse `N` dash-separated atom types from the beginning of a line, returning
/// both the types and the remainder of the line.
///
/// Tries AMBER's fixed-width 2-char-per-type column layout first (`XX-YY-...`),
/// falling back to splitting the first whitespace token on `-` for compact
/// frcmod lines such as `C-OR-P-OQ  1 0.0 0 -1` (as in `frcmod.phosaa19SB`).
fn split_compact_types<const N: usize>(line: &str) -> Option<([String; N], &str)> {
    let trimmed_start = line.trim_start();
    let token_end = trimmed_start
        .find(char::is_whitespace)
        .unwrap_or(trimmed_start.len());
    let token = &trimmed_start[..token_end];
    let rest = &trimmed_start[token_end..];
    let parts: Vec<&str> = token.split('-').collect();
    if parts.len() != N || parts.iter().any(|p| p.is_empty()) {
        return None;
    }
    let arr: [String; N] = parts
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>()
        .try_into()
        .ok()?;
    Some((arr, rest))
}

/// Parse two atom types separated by `-` and return `(t1, t2, rest)`.
pub(crate) fn parse_two_types_with_rest(line: &str) -> Option<(String, String, &str)> {
    let b = line.as_bytes();
    if b.len() >= TWO_TYPES_WIDTH && b[2] == b'-' {
        let t1 = line.get(..2)?.trim().to_string();
        let t2 = line.get(3..5)?.trim().to_string();
        if !t1.is_empty() && !t2.is_empty() {
            return Some((t1, t2, line.get(TWO_TYPES_WIDTH..).unwrap_or("")));
        }
    }
    let ([t1, t2], rest) = split_compact_types::<2>(line)?;
    Some((t1, t2, rest))
}

/// Parse three atom types separated by `-` and return `(t1, t2, t3, rest)`.
pub(crate) fn parse_three_types_with_rest(line: &str) -> Option<(String, String, String, &str)> {
    let b = line.as_bytes();
    if b.len() >= THREE_TYPES_WIDTH && b[2] == b'-' && b[5] == b'-' {
        let t1 = line.get(..2)?.trim().to_string();
        let t2 = line.get(3..5)?.trim().to_string();
        let t3 = line.get(6..8)?.trim().to_string();
        if !t1.is_empty() && !t2.is_empty() && !t3.is_empty() {
            return Some((t1, t2, t3, line.get(THREE_TYPES_WIDTH..).unwrap_or("")));
        }
    }
    let ([t1, t2, t3], rest) = split_compact_types::<3>(line)?;
    Some((t1, t2, t3, rest))
}

/// Parse four atom types separated by `-` and return `(t1, t2, t3, t4, rest)`.
pub(crate) fn parse_four_types_with_rest(
    line: &str,
) -> Option<(String, String, String, String, &str)> {
    let b = line.as_bytes();
    if b.len() >= FOUR_TYPES_WIDTH && b[2] == b'-' && b[5] == b'-' && b[8] == b'-' {
        let t1 = line.get(..2)?.trim().to_string();
        let t2 = line.get(3..5)?.trim().to_string();
        let t3 = line.get(6..8)?.trim().to_string();
        let t4 = line.get(9..11)?.trim().to_string();
        if !t1.is_empty() && !t2.is_empty() && !t3.is_empty() && !t4.is_empty() {
            return Some((t1, t2, t3, t4, line.get(FOUR_TYPES_WIDTH..).unwrap_or("")));
        }
    }
    let ([t1, t2, t3, t4], rest) = split_compact_types::<4>(line)?;
    Some((t1, t2, t3, t4, rest))
}

/// Parse two atom types separated by `-` from the first 5 characters.
pub(crate) fn parse_two_types(line: &str) -> Option<(String, String)> {
    let (t1, t2, _) = parse_two_types_with_rest(line)?;
    Some((t1, t2))
}

/// Parse three atom types separated by `-` from the first 8 characters.
pub(crate) fn parse_three_types(line: &str) -> Option<(String, String, String)> {
    let (t1, t2, t3, _) = parse_three_types_with_rest(line)?;
    Some((t1, t2, t3))
}

/// Parse four atom types separated by `-` from the first 11 characters.
pub(crate) fn parse_four_types(line: &str) -> Option<(String, String, String, String)> {
    let (t1, t2, t3, t4, _) = parse_four_types_with_rest(line)?;
    Some((t1, t2, t3, t4))
}

/// Extract optional `SCEE=<f64>` and `SCNB=<f64>` tokens from trailing fields
/// of a dihedral or improper parameter line, falling back to the provided defaults.
pub(crate) fn parse_scaling_factors(
    tokens: &[&str],
    default_scee: f64,
    default_scnb: f64,
) -> (f64, f64) {
    let mut scee = default_scee;
    let mut scnb = default_scnb;
    let mut iter = tokens.iter().copied();
    while let Some(tok) = iter.next() {
        let Some((key, val)) = tok.split_once('=') else {
            continue;
        };
        let raw = if val.is_empty() {
            match iter.next() {
                Some(next) => next,
                None => continue,
            }
        } else {
            val
        };
        if key.eq_ignore_ascii_case("SCEE") {
            if let Ok(v) = raw.parse::<f64>() {
                scee = v;
            }
        } else if key.eq_ignore_ascii_case("SCNB") {
            if let Ok(v) = raw.parse::<f64>() {
                scnb = v;
            }
        }
    }
    (scee, scnb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_types_by_column() {
        assert_eq!(
            parse_three_types("N -C -2C    70.0      116.60"),
            Some(("N".into(), "C".into(), "2C".into()))
        );
        assert_eq!(
            parse_four_types("N -C -2C-HC   1    0.000"),
            Some(("N".into(), "C".into(), "2C".into(), "HC".into()))
        );
        assert_eq!(
            parse_four_types("X -C*-CW-X    4   14.50"),
            Some(("X".into(), "C*".into(), "CW".into(), "X".into()))
        );
        assert_eq!(
            parse_two_types("3C-H1  340.0  1.09"),
            Some(("3C".into(), "H1".into()))
        );
    }
}
