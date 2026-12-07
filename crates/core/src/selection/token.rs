//! Lexer for the atom selection language.

use crate::selection::error::SelectionError;

/// A token with its byte span in the input string.
#[derive(Debug, Clone)]
pub struct SpannedToken {
    pub token: Token,
    pub span: (usize, usize),
}

/// Token types for the selection language.
#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    // String keywords
    Name,
    Resname,
    Type,
    // Range keywords
    Resid,
    Resindex,
    Index,
    // Numeric keywords
    Mass,
    Charge,
    Radius,
    Sigma,
    Epsilon,
    // Boolean operators
    And,
    Or,
    Not,
    Within,
    Of,
    // Convenience keywords
    Protein,
    Water,
    Backbone,
    Sidechain,
    Hydrogen,
    All,
    None_,
    // Literals
    Ident(String),
    QuotedIdent(String),
    Integer(i64),
    Float(f64),
    // Punctuation / operators
    LParen,
    RParen,
    Gt,
    Lt,
    Ge,
    Le,
    Eq,
    Ne,
    Comma,
    Dash,
    Colon,
    To,
    // End
    Eof,
}

/// Lexer that tokenizes a selection expression string.
pub struct Lexer<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Lexer<'a> {
    pub fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_whitespace(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn err(&self, msg: impl Into<String>, start: usize) -> SelectionError {
        SelectionError::new(msg)
            .with_span(start, self.pos)
            .with_input(self.input.to_string())
    }

    pub fn tokenize(&mut self) -> Result<Vec<SpannedToken>, SelectionError> {
        let mut tokens = Vec::new();
        loop {
            self.skip_whitespace();
            let start = self.pos;
            if self.pos >= self.bytes.len() {
                tokens.push(SpannedToken {
                    token: Token::Eof,
                    span: (start, start),
                });
                break;
            }
            let ch = self.bytes[self.pos];
            let token = match ch {
                b'(' => {
                    self.pos += 1;
                    Token::LParen
                }
                b')' => {
                    self.pos += 1;
                    Token::RParen
                }
                b',' => {
                    self.pos += 1;
                    Token::Comma
                }
                b':' => {
                    self.pos += 1;
                    Token::Colon
                }
                b'>' => {
                    self.pos += 1;
                    if self.pos < self.bytes.len() && self.bytes[self.pos] == b'=' {
                        self.pos += 1;
                        Token::Ge
                    } else {
                        Token::Gt
                    }
                }
                b'<' => {
                    self.pos += 1;
                    if self.pos < self.bytes.len() && self.bytes[self.pos] == b'=' {
                        self.pos += 1;
                        Token::Le
                    } else {
                        Token::Lt
                    }
                }
                b'=' => {
                    self.pos += 1;
                    if self.pos < self.bytes.len() && self.bytes[self.pos] == b'=' {
                        self.pos += 1;
                        Token::Eq
                    } else {
                        return Err(self.err("Expected '==' operator", start));
                    }
                }
                b'!' => {
                    self.pos += 1;
                    if self.pos < self.bytes.len() && self.bytes[self.pos] == b'=' {
                        self.pos += 1;
                        Token::Ne
                    } else {
                        return Err(self.err("Expected '!=' operator", start));
                    }
                }
                b'-' => {
                    self.pos += 1;
                    Token::Dash
                }
                b'\'' | b'"' => self.lex_quoted(ch)?,
                b'0'..=b'9' => self.lex_number()?,
                b'a'..=b'z' | b'A'..=b'Z' | b'_' | b'*' | b'?' | b'\\' => {
                    self.finish_word(start)?
                }
                _ => {
                    let bad = self.input[self.pos..].chars().next().unwrap();
                    self.pos += bad.len_utf8();
                    return Err(self.err(format!("Unexpected character '{bad}'"), start));
                }
            };
            tokens.push(SpannedToken {
                token,
                span: (start, self.pos),
            });
        }
        Ok(tokens)
    }

    fn lex_quoted(&mut self, quote: u8) -> Result<Token, SelectionError> {
        let start = self.pos;
        self.pos += 1; // consume opening quote
        let mut out = String::new();
        while self.pos < self.bytes.len() && self.bytes[self.pos] != quote {
            if self.bytes[self.pos] == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err(self.err(
                        format!("Unterminated quoted string ({})", quote as char),
                        start,
                    ));
                }
            }
            let ch = self.input[self.pos..].chars().next().unwrap();
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        if self.pos >= self.bytes.len() {
            return Err(self.err(
                format!("Unterminated quoted string ({})", quote as char),
                start,
            ));
        }
        self.pos += 1; // consume closing quote
        Ok(Token::QuotedIdent(out))
    }

    fn lex_number(&mut self) -> Result<Token, SelectionError> {
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos < self.bytes.len() && Self::is_word_start_after_digits(self.bytes[self.pos]) {
            return self.finish_word(start);
        }
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            let s = &self.input[start..self.pos];
            let val: f64 = s
                .parse()
                .map_err(|_| self.err(format!("Invalid float '{}'", s), start))?;
            Ok(Token::Float(val))
        } else {
            let s = &self.input[start..self.pos];
            let val: i64 = s
                .parse()
                .map_err(|_| self.err(format!("Invalid integer '{}'", s), start))?;
            Ok(Token::Integer(val))
        }
    }

    fn is_word_start_after_digits(b: u8) -> bool {
        b.is_ascii_alphabetic() || b == b'_' || b == b'*' || b == b'?' || b == b'\'' || b == b'\\'
    }

    fn is_word_cont(b: u8) -> bool {
        b.is_ascii_alphanumeric()
            || b == b'_'
            || b == b'*'
            || b == b'?'
            || b == b'\''
            || b == b'+'
            || b == b'-'
    }

    fn finish_word(&mut self, start: usize) -> Result<Token, SelectionError> {
        while self.pos < self.bytes.len() {
            if self.bytes[self.pos] == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err(self.err("Trailing backslash escape", start));
                }
                let ch = self.input[self.pos..].chars().next().unwrap();
                self.pos += ch.len_utf8();
            } else if Self::is_word_cont(self.bytes[self.pos]) {
                self.pos += 1;
            } else {
                break;
            }
        }
        let word = &self.input[start..self.pos];
        let token = match word.to_lowercase().as_str() {
            "name" => Token::Name,
            "resname" => Token::Resname,
            "type" => Token::Type,
            "resid" => Token::Resid,
            "resindex" => Token::Resindex,
            "index" => Token::Index,
            "mass" => Token::Mass,
            "charge" => Token::Charge,
            "radius" => Token::Radius,
            "sigma" => Token::Sigma,
            "epsilon" => Token::Epsilon,
            "and" => Token::And,
            "or" => Token::Or,
            "not" => Token::Not,
            "within" => Token::Within,
            "of" => Token::Of,
            "to" => Token::To,
            "protein" => Token::Protein,
            "water" => Token::Water,
            "backbone" => Token::Backbone,
            "sidechain" => Token::Sidechain,
            "hydrogen" => Token::Hydrogen,
            "all" => Token::All,
            "none" => Token::None_,
            _ => Token::Ident(word.to_string()),
        };
        Ok(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_tokenize() {
        let mut lexer = Lexer::new("name CA");
        let tokens = lexer.tokenize().unwrap();
        assert_eq!(tokens.len(), 3); // Name, Ident("CA"), Eof
        assert_eq!(tokens[0].token, Token::Name);
        assert!(matches!(&tokens[1].token, Token::Ident(s) if s == "CA"));
        assert_eq!(tokens[2].token, Token::Eof);
    }

    #[test]
    fn test_numeric_tokens() {
        let mut lexer = Lexer::new("mass > 12.0");
        let tokens = lexer.tokenize().unwrap();
        assert_eq!(tokens[0].token, Token::Mass);
        assert_eq!(tokens[1].token, Token::Gt);
        assert_eq!(tokens[2].token, Token::Float(12.0));
    }

    #[test]
    fn test_range_tokens() {
        let mut lexer = Lexer::new("resid 1-10");
        let tokens = lexer.tokenize().unwrap();
        assert_eq!(tokens[0].token, Token::Resid);
        assert_eq!(tokens[1].token, Token::Integer(1));
        assert_eq!(tokens[2].token, Token::Dash);
        assert_eq!(tokens[3].token, Token::Integer(10));
    }

    #[test]
    fn test_comparison_ops() {
        let mut lexer = Lexer::new(">= <= == !=");
        let tokens = lexer.tokenize().unwrap();
        assert_eq!(tokens[0].token, Token::Ge);
        assert_eq!(tokens[1].token, Token::Le);
        assert_eq!(tokens[2].token, Token::Eq);
        assert_eq!(tokens[3].token, Token::Ne);
    }
}
