//! Fixed-width atom-type fields shared by parm `.dat` and frcmod parsers.
//!
//! AMBER writes type names as 2-character columns separated by `-`
//! (`XX-YY-ZZ-WW`), so names such as `2C` or `C*` must be read by column,
//! not by scanning for digits or dashes.

/// Width of the type field for 2-, 3- and 4-type lines.
pub(crate) const TWO_TYPES_WIDTH: usize = 5;
pub(crate) const THREE_TYPES_WIDTH: usize = 8;
pub(crate) const FOUR_TYPES_WIDTH: usize = 11;

/// Parse two atom types separated by `-` from the first 5 characters.
///
/// The format is `XX-YY` where each type is 2 characters wide and the
/// separator `-` sits at position 2.
pub(crate) fn parse_two_types(line: &str) -> Option<(String, String)> {
    if line.len() < 5 {
        return None;
    }
    let t1 = line.get(..2)?.trim().to_string();
    let t2 = line.get(3..5)?.trim().to_string();
    if t1.is_empty() || t2.is_empty() {
        return None;
    }
    Some((t1, t2))
}

/// Parse three atom types separated by `-` from the first 8 characters.
///
/// Format: `XX-YY-ZZ`
pub(crate) fn parse_three_types(line: &str) -> Option<(String, String, String)> {
    if line.len() < 8 {
        return None;
    }
    let t1 = line.get(..2)?.trim().to_string();
    let t2 = line.get(3..5)?.trim().to_string();
    let t3 = line.get(6..8)?.trim().to_string();
    if t1.is_empty() || t2.is_empty() || t3.is_empty() {
        return None;
    }
    Some((t1, t2, t3))
}

/// Parse four atom types separated by `-` from the first 11 characters.
///
/// Format: `XX-YY-ZZ-WW`
pub(crate) fn parse_four_types(line: &str) -> Option<(String, String, String, String)> {
    if line.len() < 11 {
        return None;
    }
    let t1 = line.get(..2)?.trim().to_string();
    let t2 = line.get(3..5)?.trim().to_string();
    let t3 = line.get(6..8)?.trim().to_string();
    let t4 = line.get(9..11)?.trim().to_string();
    if t1.is_empty() || t2.is_empty() || t3.is_empty() || t4.is_empty() {
        return None;
    }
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
