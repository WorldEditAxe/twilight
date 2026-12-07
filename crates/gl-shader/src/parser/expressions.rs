//! Parser: expressions (assignment through primary and call arguments). Port of `src/glsl/parser/expressions.ts`
//! (the `parse()` entry lives in `mod.rs`).

use super::base::Parser;
use super::keywords::{binary_prec, ASSIGN_OPS};
use crate::ast::*;
use crate::lexer::TokenKind;

impl Parser {
    pub(crate) fn expression(&mut self) -> crate::Result<Expr> {
        let first = self.assignment()?;
        if !self.is(",", 0) {
            return Ok(first);
        }
        let line = first.line;
        let mut exprs = vec![first];
        while self.accept(",") {
            exprs.push(self.assignment()?);
        }
        self.bound(Expr::new(line, ExprKind::Sequence(exprs)))
    }

    pub(crate) fn assignment(&mut self) -> crate::Result<Expr> {
        self.enter()?;
        let r = self.assignment_inner();
        self.depth -= 1;
        r
    }

    fn assignment_inner(&mut self) -> crate::Result<Expr> {
        let lhs = self.conditional()?;
        let t = self.peek_ref(0);
        if t.kind == TokenKind::Punct && ASSIGN_OPS.contains(&t.text) {
            let t = self.next();
            let value = self.assignment()?;
            return self.bound(Expr::new(t.line, ExprKind::Assign { op: t.text, target: Box::new(lhs), value: Box::new(value) }));
        }
        Ok(lhs)
    }

    pub(crate) fn conditional(&mut self) -> crate::Result<Expr> {
        let cond = self.binary(1)?;
        if self.is("?", 0) {
            let line = self.skip();
            let then = self.expression()?;
            self.expect(":")?;
            let els = self.assignment()?;
            return self.bound(Expr::new(line, ExprKind::Ternary { cond: Box::new(cond), then: Box::new(then), else_: Box::new(els) }));
        }
        Ok(cond)
    }

    pub(crate) fn binary(&mut self, min_prec: u8) -> crate::Result<Expr> {
        let mut left = self.unary()?;
        let mut chain = 0;
        loop {
            let t = self.peek_ref(0);
            let prec = if t.kind == TokenKind::Punct { binary_prec(&t.text) } else { None };
            let prec = match prec {
                Some(p) if p >= min_prec => p,
                _ => return Ok(left),
            };
            let t = self.next();
            chain += 1;
            self.check_depth(chain)?;
            let right = self.binary(prec + 1)?;
            left = self.bound(Expr::new(t.line, ExprKind::Binary { op: t.text, left: Box::new(left), right: Box::new(right) }))?;
        }
    }

    pub(crate) fn unary(&mut self) -> crate::Result<Expr> {
        let t = self.peek_ref(0);
        if t.kind == TokenKind::Punct && ["-", "+", "!", "~", "++", "--"].contains(&t.text.as_str()) {
            let t = self.next();
            self.enter()?;
            let operand = self.unary();
            self.depth -= 1;
            let operand = operand?;
            return self.bound(Expr::new(t.line, ExprKind::Unary { op: t.text, operand: Box::new(operand) }));
        }
        let p = self.primary()?;
        self.postfix(p)
    }

    pub(crate) fn postfix(&mut self, mut e: Expr) -> crate::Result<Expr> {
        let mut chain = 0;
        loop {
            chain += 1;
            self.check_depth(chain)?;
            let t = self.peek_ref(0);
            if t.kind != TokenKind::Punct {
                return Ok(e);
            }
            let line = t.line;
            if t.text == "[" {
                self.skip();
                let index = self.expression()?;
                self.expect("]")?;
                e = self.bound(Expr::new(line, ExprKind::Index { base: Box::new(e), index: Box::new(index) }))?;
            } else if t.text == "." {
                self.skip();
                let name = self.ident()?;
                if name == "length" && self.is("(", 0) {
                    self.skip();
                    self.expect(")")?;
                    e = self.bound(Expr::new(line, ExprKind::Length(Box::new(e))))?;
                } else {
                    e = self.bound(Expr::new(line, ExprKind::Member { base: Box::new(e), name }))?;
                }
            } else if t.text == "++" || t.text == "--" {
                let op = self.next().text;
                e = self.bound(Expr::new(line, ExprKind::Postfix { op, operand: Box::new(e) }))?;
            } else if t.text == "(" && matches!(e.kind, ExprKind::Index { .. }) {
                // `fns[i](args)` / `fns[i][j](args)`: call through a subroutine uniform array element.
                let mut b = &e;
                while let ExprKind::Index { base, .. } = &b.kind {
                    b = base;
                }
                if !matches!(b.kind, ExprKind::Ident(_)) {
                    return Ok(e);
                }
                let args = self.call_args()?;
                let mut indices: Vec<Expr> = Vec::new();
                let mut name = String::new();
                let mut cur = e;
                loop {
                    match cur.kind {
                        ExprKind::Index { base, index } => {
                            indices.insert(0, *index);
                            cur = *base;
                        }
                        ExprKind::Ident(n) => {
                            name = n;
                            break;
                        }
                        _ => break,
                    }
                }
                // The TS shares the index nodes between `subroutineIndex(es)`; clones keep the node ids.
                let subroutine_index = indices.first().cloned().map(Box::new);
                let subroutine_indices = if indices.len() > 1 { Some(indices) } else { None };
                e = self.bound(Expr::new(
                    line,
                    ExprKind::Call { name, ctor: None, args, subroutine_index, subroutine_indices },
                ))?;
            } else {
                return Ok(e);
            }
        }
    }

    pub(crate) fn primary(&mut self) -> crate::Result<Expr> {
        let t = self.peek(0);
        let line = t.line;
        if t.kind == TokenKind::Int {
            self.skip();
            let big = if t.long { t.big } else { None };
            return Ok(Expr::new(line, ExprKind::IntLit { value: t.value as i64, unsigned: t.unsigned, big }));
        }
        if t.kind == TokenKind::Float {
            // ESSL: `1f` is not a floating-point constant (a digit sequence needs a fraction or an exponent).
            if t.bare_suffix && self.es() {
                return self.fail(format!("invalid floating-point literal '{}f'", t.text));
            }
            self.skip();
            let (double, half) = if t.half { (false, true) } else { (t.double, false) };
            return Ok(Expr::new(line, ExprKind::FloatLit { value: t.value, text: t.text, double, half }));
        }
        if t.kind == TokenKind::Punct && t.text == "(" {
            self.skip();
            let e = self.expression()?;
            self.expect(")")?;
            return Ok(e);
        }
        if t.kind == TokenKind::Id {
            if t.text == "true" || t.text == "false" {
                self.skip();
                return Ok(Expr::new(line, ExprKind::BoolLit(t.text == "true")));
            }
            if self.is_type_name(&t.text)? || t.text == "struct" {
                // Constructor: Type(...) or Type[N](...)
                let ctor = self.type_spec()?;
                if !self.is("(", 0) {
                    return self.fail(format!("unexpected type name '{}' in expression", t.text));
                }
                let args = self.call_args()?;
                let name = ctor.name.clone();
                return self.bound(Expr::new(
                    line,
                    ExprKind::Call { name, ctor: Some(ctor), args, subroutine_index: None, subroutine_indices: None },
                ));
            }
            let name = self.ident()?;
            if self.is("(", 0) {
                let args = self.call_args()?;
                return self.bound(Expr::new(line, ExprKind::Call { name, ctor: None, args, subroutine_index: None, subroutine_indices: None }));
            }
            return Ok(Expr::new(line, ExprKind::Ident(name)));
        }
        self.fail(format!("unexpected '{}'", t.text))
    }

    pub(crate) fn call_args(&mut self) -> crate::Result<Vec<Expr>> {
        self.expect("(")?;
        let mut args: Vec<Expr> = Vec::new();
        if self.is("void", 0) && self.is(")", 1) {
            self.skip();
        }
        if !self.accept(")") {
            loop {
                args.push(self.assignment()?);
                if !self.accept(",") {
                    break;
                }
            }
            self.expect(")")?;
        }
        Ok(args)
    }
}
