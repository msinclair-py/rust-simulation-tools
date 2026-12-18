//! AST node types for the atom selection language.

/// Top-level expression node.
#[derive(Debug, Clone)]
pub enum Expr {
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
    NameMatch {
        field: StringField,
        pattern: StringPattern,
    },
    NumericCmp {
        field: NumericField,
        op: CmpOp,
        value: f64,
    },
    RangeSelect {
        field: RangeField,
        ranges: Vec<RangeSpec>,
    },
    Within {
        distance: f64,
        inner: Box<Expr>,
    },
    Convenience(ConvenienceKeyword),
}

/// Fields that match against string values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringField {
    Name,
    Resname,
    Type,
}

/// Compiled atom inside a glob pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobAtom {
    Star,
    Question,
    Literal(char),
}

/// String matching pattern (supports `*`, `?`, and `\`-escaped literals).
#[derive(Debug, Clone)]
pub enum StringPattern {
    Exact(String),
    Glob(Vec<GlobAtom>),
}

fn parse_unquoted_atoms(raw: &str) -> Vec<GlobAtom> {
    let mut out = Vec::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                if let Some(escaped) = chars.next() {
                    out.push(GlobAtom::Literal(escaped));
                }
            }
            '*' => out.push(GlobAtom::Star),
            '?' => out.push(GlobAtom::Question),
            c => out.push(GlobAtom::Literal(c)),
        }
    }
    out
}

impl StringPattern {
    pub fn from_unquoted(raw: &str) -> Self {
        let atoms = parse_unquoted_atoms(raw);
        if atoms
            .iter()
            .any(|a| matches!(a, GlobAtom::Star | GlobAtom::Question))
        {
            StringPattern::Glob(atoms)
        } else {
            let exact: String = atoms
                .into_iter()
                .filter_map(|a| match a {
                    GlobAtom::Literal(c) => Some(c),
                    GlobAtom::Star | GlobAtom::Question => None,
                })
                .collect();
            StringPattern::Exact(exact)
        }
    }

    pub fn matches(&self, s: &str) -> bool {
        match self {
            StringPattern::Exact(pat) => s == pat,
            StringPattern::Glob(pat) => glob_match(pat, s),
        }
    }
}

/// Simple glob matcher over pre-compiled [`GlobAtom`] tokens.
/// Uses a zero-allocation ASCII byte fast path for the common case.
fn glob_match(pat: &[GlobAtom], text: &str) -> bool {
    if text.is_ascii() {
        let bytes = text.as_bytes();
        let (mut pi, mut ti) = (0, 0);
        let (mut star_pi, mut star_ti) = (usize::MAX, 0);

        while ti < bytes.len() {
            if pi < pat.len()
                && (pat[pi] == GlobAtom::Question
                    || pat[pi] == GlobAtom::Literal(bytes[ti] as char))
            {
                pi += 1;
                ti += 1;
            } else if pi < pat.len() && pat[pi] == GlobAtom::Star {
                star_pi = pi;
                star_ti = ti;
                pi += 1;
            } else if star_pi != usize::MAX {
                pi = star_pi + 1;
                star_ti += 1;
                ti = star_ti;
            } else {
                return false;
            }
        }
        while pi < pat.len() && pat[pi] == GlobAtom::Star {
            pi += 1;
        }
        return pi == pat.len();
    }

    let txt: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0, 0);
    let (mut star_pi, mut star_ti) = (usize::MAX, 0);

    while ti < txt.len() {
        if pi < pat.len()
            && (pat[pi] == GlobAtom::Question || pat[pi] == GlobAtom::Literal(txt[ti]))
        {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == GlobAtom::Star {
            star_pi = pi;
            star_ti = ti;
            pi += 1;
        } else if star_pi != usize::MAX {
            pi = star_pi + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == GlobAtom::Star {
        pi += 1;
    }
    pi == pat.len()
}

/// Fields that use numeric comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumericField {
    Mass,
    Charge,
    Radius,
    /// LJ σ in Å.
    Sigma,
    /// LJ ε in kcal/mol.
    Epsilon,
}

/// Comparison operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Gt,
    Lt,
    Ge,
    Le,
    Eq,
    Ne,
}

impl CmpOp {
    pub fn compare(&self, lhs: f64, rhs: f64) -> bool {
        match self {
            CmpOp::Gt => lhs > rhs,
            CmpOp::Lt => lhs < rhs,
            CmpOp::Ge => lhs >= rhs,
            CmpOp::Le => lhs <= rhs,
            CmpOp::Eq => (lhs - rhs).abs() < 1e-9,
            CmpOp::Ne => (lhs - rhs).abs() >= 1e-9,
        }
    }
}

/// Fields for range-based integer selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RangeField {
    /// 1-based residue ID (AMBER/PDB convention)
    Resid,
    /// 0-based residue index (MDAnalysis convention)
    Resindex,
    /// 0-based atom index
    Index,
}

/// A single range specification.
#[derive(Debug, Clone)]
pub enum RangeSpec {
    Single(i64),
    /// Inclusive range [lo, hi] created by dash syntax (e.g., `1-10`)
    Range(i64, i64),
    /// Half-open range [lo, hi) created by colon/slice syntax (e.g., `0:100`)
    HalfOpen(i64, i64),
}

impl RangeSpec {
    pub fn contains(&self, value: i64) -> bool {
        match self {
            RangeSpec::Single(v) => *v == value,
            RangeSpec::Range(lo, hi) => value >= *lo && value <= *hi,
            RangeSpec::HalfOpen(lo, hi) => value >= *lo && value < *hi,
        }
    }
}

/// Convenience keyword selectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvenienceKeyword {
    Protein,
    Water,
    Backbone,
    Sidechain,
    Hydrogen,
    All,
    None,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_glob_exact() {
        let pat = StringPattern::from_unquoted("CA");
        assert!(pat.matches("CA"));
        assert!(!pat.matches("CB"));
    }

    #[test]
    fn test_glob_star() {
        let pat = StringPattern::from_unquoted("C*");
        assert!(pat.matches("CA"));
        assert!(pat.matches("CB"));
        assert!(pat.matches("C"));
        assert!(!pat.matches("NA"));
    }

    #[test]
    fn test_glob_question() {
        let pat = StringPattern::from_unquoted("C?");
        assert!(pat.matches("CA"));
        assert!(!pat.matches("C"));
        assert!(!pat.matches("CAB"));
    }

    #[test]
    fn test_range_spec() {
        assert!(RangeSpec::Single(5).contains(5));
        assert!(!RangeSpec::Single(5).contains(6));
        assert!(RangeSpec::Range(1, 10).contains(5));
        assert!(!RangeSpec::Range(1, 10).contains(11));
    }

    #[test]
    fn test_range_spec_inclusive() {
        // Dash syntax: inclusive [1, 10]
        let range = RangeSpec::Range(1, 10);
        assert!(range.contains(1)); // lower bound included
        assert!(range.contains(10)); // upper bound included
        assert!(!range.contains(0));
        assert!(!range.contains(11));
    }

    #[test]
    fn test_range_spec_half_open() {
        // Colon/slice syntax: half-open [0, 100)
        let range = RangeSpec::HalfOpen(0, 100);
        assert!(range.contains(0)); // lower bound included
        assert!(range.contains(99)); // one before upper bound included
        assert!(!range.contains(100)); // upper bound excluded
        assert!(!range.contains(-1));
    }
}
