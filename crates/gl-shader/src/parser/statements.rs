//! Parser: statements, conditions and local variable declarations. Port of `src/glsl/parser/statements.ts`.

use super::base::Parser;
use crate::ast::*;
use crate::lexer::TokenKind;

impl Parser {
    pub(crate) fn statement(&mut self) -> crate::Result<Stmt> {
        // A statement level costs two (its frames are the largest ones: ~8 KB per nested `for`).
        self.enter()?;
        self.depth += 1;
        let r = self.check_depth(0).and_then(|_| self.statement_inner());
        self.depth -= 2;
        r
    }

    fn statement_inner(&mut self) -> crate::Result<Stmt> {
        let t = self.peek(0);
        let line = t.line;
        if t.kind == TokenKind::Punct {
            if t.text == "{" {
                let b = self.block(true)?;
                return Ok(Stmt { line: b.line, kind: StmtKind::Block(b) });
            }
            if t.text == ";" {
                self.skip();
                return Ok(Stmt { line, kind: StmtKind::Empty { precision: None } });
            }
        }
        // A precision statement in a block (ESSL 1.00 section 4.5.3; applied from there on: precisions do not change the
        // translation, they only satisfy the fragment shader's float precision requirement).
        if t.kind == TokenKind::Id && t.text == "precision" && !self.opts.desktop_version.is_some_and(|v| v < 130) {
            self.skip();
            let precision = self.next().text;
            let ty = self.type_spec()?;
            self.expect(";")?;
            return Ok(Stmt { line, kind: StmtKind::Empty { precision: Some(PrecisionDecl { line, precision, ty }) } });
        }
        // ESSL 1.00: `case` is no keyword (switch and default are reserved words).
        if t.kind == TokenKind::Id && !(t.text == "case" && self.opts.es_version == Some(100)) {
            match t.text.as_str() {
                "if" => {
                    self.skip();
                    self.expect("(")?;
                    let cond = self.expression()?;
                    self.expect(")")?;
                    let then = self.scoped_statement()?;
                    let mut els: Option<Box<Stmt>> = None;
                    if self.accept("else") {
                        els = Some(Box::new(self.scoped_statement()?));
                    }
                    return Ok(Stmt { line, kind: StmtKind::If { cond, then: Box::new(then), else_: els } });
                }
                "for" => {
                    self.skip();
                    self.expect("(")?;
                    self.push_scope();
                    let mut init: Option<Box<Stmt>> = None;
                    if !self.accept(";") {
                        if self.at_declaration()? {
                            let decl = self.local_var_decl()?;
                            init = Some(Box::new(Stmt { line, kind: StmtKind::Decl(decl) }));
                        } else {
                            let expr = self.expression()?;
                            init = Some(Box::new(Stmt { line, kind: StmtKind::Expr(expr) }));
                            self.expect(";")?;
                        }
                    }
                    let mut cond: Option<Cond> = None;
                    if !self.is(";", 0) {
                        cond = Some(self.condition()?);
                    }
                    self.expect(";")?;
                    let mut update: Option<Expr> = None;
                    if !self.is(")", 0) {
                        update = Some(self.expression()?);
                    }
                    self.expect(")")?;
                    let body = self.scoped_statement()?;
                    self.pop_scope();
                    return Ok(Stmt { line, kind: StmtKind::For { init, cond, update, body: Box::new(body) } });
                }
                "while" => {
                    self.skip();
                    self.expect("(")?;
                    self.push_scope();
                    let cond = self.condition()?;
                    self.expect(")")?;
                    let body = self.scoped_statement()?;
                    self.pop_scope();
                    return Ok(Stmt { line, kind: StmtKind::While { cond, body: Box::new(body) } });
                }
                "do" => {
                    self.skip();
                    let body = self.scoped_statement()?;
                    self.expect("while")?;
                    self.expect("(")?;
                    let cond = self.expression()?;
                    self.expect(")")?;
                    self.expect(";")?;
                    return Ok(Stmt { line, kind: StmtKind::DoWhile { body: Box::new(body), cond } });
                }
                "switch" => {
                    self.skip();
                    self.expect("(")?;
                    let expr = self.expression()?;
                    self.expect(")")?;
                    self.expect("{")?;
                    self.push_scope();
                    let mut body: Vec<Stmt> = Vec::new();
                    while !self.accept("}") {
                        body.push(self.statement()?);
                    }
                    self.pop_scope();
                    // ESSL 3.00 section 6.2: a case / default label must be followed by a statement before the end of the switch.
                    if self.es() && body.last().is_some_and(|s| matches!(s.kind, StmtKind::Case(_))) {
                        return self.fail("a label must be followed by a statement in a switch body");
                    }
                    return Ok(Stmt { line, kind: StmtKind::Switch { expr, body } });
                }
                "case" => {
                    self.skip();
                    let expr = self.expression()?;
                    self.expect(":")?;
                    return Ok(Stmt { line, kind: StmtKind::Case(Some(expr)) });
                }
                "default" => {
                    self.skip();
                    self.expect(":")?;
                    return Ok(Stmt { line, kind: StmtKind::Case(None) });
                }
                "break" | "continue" | "discard" => {
                    self.skip();
                    self.expect(";")?;
                    let kind = match t.text.as_str() {
                        "break" => StmtKind::Break,
                        "continue" => StmtKind::Continue,
                        _ => StmtKind::Discard,
                    };
                    return Ok(Stmt { line, kind });
                }
                "return" => {
                    self.skip();
                    let mut expr: Option<Expr> = None;
                    if !self.is(";", 0) {
                        expr = Some(self.expression()?);
                    }
                    self.expect(";")?;
                    return Ok(Stmt { line, kind: StmtKind::Return(expr) });
                }
                _ => {}
            }
        }
        // `precise x, y;` re-qualifies local variables (GLSL 4.00 section 4.7): no effect here.
        if self.is("precise", 0)
            && self.peek_ref(1).kind == TokenKind::Id
            && !self.is_type_name(&self.peek_ref(1).text.clone())?
            && (self.is(";", 2) || self.is(",", 2))
        {
            self.skip();
            let mut precise = vec![self.ident()?];
            while self.accept(",") {
                precise.push(self.ident()?);
            }
            self.expect(";")?;
            return Ok(Stmt { line, kind: StmtKind::Block(Block { line, stmts: Vec::new(), scoped: false, precise: Some(precise) }) });
        }
        if self.at_declaration()? {
            let decl = self.local_var_decl()?;
            return Ok(Stmt { line, kind: StmtKind::Decl(decl) });
        }
        let expr = self.expression()?;
        self.expect(";")?;
        Ok(Stmt { line, kind: StmtKind::Expr(expr) })
    }

    /// A sub-statement of if/for/while that is not a compound statement still gets its own scope.
    pub(crate) fn scoped_statement(&mut self) -> crate::Result<Stmt> {
        if self.is("{", 0) {
            let b = self.block(true)?;
            return Ok(Stmt { line: b.line, kind: StmtKind::Block(b) });
        }
        self.push_scope();
        let s = self.statement()?;
        self.pop_scope();
        Ok(s)
    }

    pub(crate) fn condition(&mut self) -> crate::Result<Cond> {
        if self.at_declaration()? {
            let line = self.peek_ref(0).line;
            let ty = self.type_spec()?;
            let name = self.ident()?;
            self.expect("=")?;
            let init = self.initializer()?;
            return Ok(Cond::Decl(CondDecl { line, ty, name, init }));
        }
        Ok(Cond::Expr(self.expression()?))
    }

    pub(crate) fn local_var_decl(&mut self) -> crate::Result<VarDecl> {
        let line = self.peek_ref(0).line;
        let quals = self.qualifiers()?;
        let ty = self.type_spec()?;
        if self.is(";", 0) && !ty.array_dims.is_empty() {
            return self.fail("an array declaration requires a variable name");
        }
        if self.accept(";") {
            return Ok(VarDecl { line, quals, ty, declarators: Vec::new() });
        }
        // `Type , a, b;`: the leading declaration declares nothing.
        self.accept(",");
        let nl = self.peek_ref(0).line;
        let name = self.ident()?;
        // GLSL 1.10: a function prototype may be declared in a function body (removed in 1.20).
        if self.is("(", 0) && self.opts.desktop_version.is_some_and(|v| v < 120) {
            let fun = self.function_rest(quals, ty.clone(), name, nl)?;
            if fun.body.is_some() {
                return self.fail("a function cannot be defined inside another function");
            }
            self.local_prototypes.push(fun);
            return Ok(VarDecl { line, quals: Qualifiers::default(), ty, declarators: Vec::new() });
        }
        self.var_decl_rest(quals, ty, name, nl)
    }
}
