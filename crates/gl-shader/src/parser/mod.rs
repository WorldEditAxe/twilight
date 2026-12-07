//! Recursive-descent parser for GLSL 4.60. Port of `src/glsl/parser.ts` (the public interface) and of the
//! `parse()` entry of `src/glsl/parser/expressions.ts`; the implementation lives in the submodules, as `impl Parser`
//! blocks of the one `Parser` struct (TS: partial classes chained by inheritance):
//!   keywords.rs      keyword, qualifier and operator tables.
//!   base.rs          ParseOptions, Parser: token stream, scopes, identifier checks.
//!   declarations.rs  translation unit, external declarations, qualifiers, types, structs.
//!   statements.rs    statements, conditions, local variable declarations.
//!   expressions.rs   expressions.

mod base;
mod declarations;
mod expressions;
pub mod keywords;
mod statements;

pub use base::{ParseOptions, Parser};

use crate::ast::TranslationUnit;
use crate::lexer::tokenize;

pub fn parse(source: &str, opts: &ParseOptions) -> crate::Result<TranslationUnit> {
    Parser::new(tokenize(source)?, opts).parse_unit()
}
