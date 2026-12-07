//! Parser: translation unit, external declarations, qualifiers, types and structs. Port of
//! `src/glsl/parser/declarations.ts`.

use super::base::Parser;
use super::keywords::{AUX, INTERP, MEMORY, PRECISION, STORAGE, VALUED_LAYOUTS};
use crate::ast::*;
use crate::lexer::TokenKind;
use std::collections::HashSet;
use std::rc::Rc;

impl Parser {
    // -- top level -------------------------------------------------------------
    pub fn parse_unit(&mut self) -> crate::Result<TranslationUnit> {
        let mut decls: Vec<ExternalDecl> = Vec::new();
        while self.peek_ref(0).kind != TokenKind::Eof {
            if self.accept(";") {
                continue;
            }
            let ext = self.external_decl()?;
            // Function prototypes declared inside a function body (GLSL 1.10) precede that function.
            for p in std::mem::take(&mut self.local_prototypes) {
                decls.push(ExternalDecl::Function(Rc::new(p)));
            }
            decls.extend(ext);
        }
        Ok(TranslationUnit { decls })
    }

    pub(crate) fn external_decl(&mut self) -> crate::Result<Vec<ExternalDecl>> {
        let line = self.peek_ref(0).line;
        if self.is("precision", 0) {
            if self.opts.desktop_version.is_some_and(|v| v < 130) {
                return self.fail("precision statements require GLSL 1.30");
            }
            self.skip();
            let precision = self.next().text;
            let ty = self.type_spec()?;
            self.expect(";")?;
            return Ok(vec![ExternalDecl::Precision(PrecisionDecl { line, precision, ty })]);
        }
        let quals = self.qualifiers()?;
        // ESSL 1.00 section 4.3: in / out / inout qualify function parameters only.
        if self.opts.es_version == Some(100)
            && matches!(quals.storage, Some(StorageQualifier::In | StorageQualifier::Out | StorageQualifier::Inout))
        {
            return self.fail(format!(
                "'{}' cannot qualify a global variable in ESSL 1.00",
                quals.storage.map_or("", |s| s.as_str())
            ));
        }
        // `layout(...) in;` / `invariant gl_Position;` / `precise x, y;`
        if self.is(";", 0) {
            self.skip();
            return Ok(vec![ExternalDecl::Qualifier(QualifierDecl { line, quals, names: Vec::new() })]);
        }
        if quals.any
            && self.peek_ref(0).kind == TokenKind::Id
            && !self.is_type_name(&self.peek_ref(0).text.clone())?
            && (self.is(";", 1) || self.is(",", 1))
        {
            // Interface block requires '{' after the name; here it's a qualifier redeclaration of variables.
            let mut names = vec![self.ident()?];
            while self.accept(",") {
                names.push(self.ident()?);
            }
            self.expect(";")?;
            return Ok(vec![ExternalDecl::Qualifier(QualifierDecl { line, quals, names })]);
        }
        // Interface block: qualifiers BlockName { ... }
        if matches!(
            quals.storage,
            Some(StorageQualifier::In | StorageQualifier::Out | StorageQualifier::Uniform | StorageQualifier::Buffer)
        ) && self.peek_ref(0).kind == TokenKind::Id
            && self.peek_ref(0).text != "struct"
            && self.is("{", 1)
        {
            return Ok(vec![ExternalDecl::Block(self.block_decl(quals)?)]);
        }
        let ty = self.type_spec()?;
        if self.is(";", 0) {
            self.skip();
            return Ok(vec![ExternalDecl::Var(VarDecl { line, quals, ty, declarators: Vec::new() })]);
        }
        // ESSL grammar (init_declarator_list): an empty first declarator, `struct S { ... }, a;`.
        if self.es() && self.is(",", 0) && ty.struct_def.is_some() {
            self.skip();
        }
        let name_tok = self.peek(0);
        let name = self.ident()?;
        if self.is("(", 0) {
            // `subroutine vec4 ColorFn(vec3 n);` declares a subroutine type usable in `subroutine uniform ColorFn u;`.
            let is_subroutine_type = quals.subroutine.as_ref().is_some_and(|s| s.is_empty());
            let fun = self.function_rest(quals, ty, name.clone(), name_tok.line)?;
            if is_subroutine_type && fun.body.is_none() {
                self.type_scopes[0].insert(name);
            }
            return Ok(vec![ExternalDecl::Function(Rc::new(fun))]);
        }
        Ok(vec![ExternalDecl::Var(self.var_decl_rest(quals, ty, name, name_tok.line)?)])
    }

    pub(crate) fn block_decl(&mut self, quals: Qualifiers) -> crate::Result<BlockDecl> {
        let line = self.peek_ref(0).line;
        let block_name = self.ident()?;
        self.expect("{")?;
        let mut members: Vec<MemberDecl> = Vec::new();
        while !self.accept("}") {
            members.push(self.member_decl()?);
        }
        let mut instance_name: Option<String> = None;
        let mut instance_dims: Vec<Option<Expr>> = Vec::new();
        if self.peek_ref(0).kind == TokenKind::Id {
            instance_name = Some(self.ident()?);
            while self.is("[", 0) {
                instance_dims.push(self.array_dim()?);
            }
        }
        self.expect(";")?;
        Ok(BlockDecl { line, quals, block_name, members, instance_name, instance_dims })
    }

    pub(crate) fn member_decl(&mut self) -> crate::Result<MemberDecl> {
        let line = self.peek_ref(0).line;
        let quals = self.qualifiers()?;
        let ty = self.type_spec()?;
        let mut declarators: Vec<MemberDeclarator> = Vec::new();
        loop {
            let dl = self.peek_ref(0).line;
            let name = self.ident()?;
            let mut array_dims: Vec<Option<Expr>> = Vec::new();
            while self.is("[", 0) {
                array_dims.push(self.array_dim()?);
            }
            declarators.push(MemberDeclarator { name, array_dims, line: dl });
            if !self.accept(",") {
                break;
            }
        }
        self.expect(";")?;
        Ok(MemberDecl { line, quals, ty, declarators })
    }

    pub(crate) fn function_rest(&mut self, quals: Qualifiers, return_type: TypeSpec, name: String, line: i64) -> crate::Result<FunctionDecl> {
        self.expect("(")?;
        let mut params: Vec<ParamDecl> = Vec::new();
        if self.is("void", 0) && self.is(")", 1) {
            self.skip();
        }
        if !self.is(")", 0) {
            loop {
                let pl = self.peek_ref(0).line;
                let pq = self.qualifiers()?;
                let ty = self.type_spec()?;
                let mut pname: Option<String> = None;
                let mut array_dims: Vec<Option<Expr>> = Vec::new();
                if self.peek_ref(0).kind == TokenKind::Id {
                    pname = Some(self.ident()?);
                    while self.is("[", 0) {
                        array_dims.push(self.array_dim()?);
                    }
                }
                params.push(ParamDecl { quals: pq, ty, name: pname, array_dims, line: pl });
                if !self.accept(",") {
                    break;
                }
            }
        }
        self.expect(")")?;
        let fq = if quals.any { Some(quals) } else { None };
        if self.accept(";") {
            return Ok(FunctionDecl { line, return_type, name, params, body: None, quals: fq });
        }
        self.push_scope();
        // A parameter hides a type name of an enclosing scope in the function body (ESSL 1.00 section 4.2.2).
        for p in &params {
            if let Some(pn) = &p.name {
                if self.is_type_name(pn)? {
                    if let Some(s) = self.type_scopes.last_mut() {
                        s.insert(format!("!{}", pn));
                    }
                }
            }
        }
        let body = self.block(false)?;
        self.pop_scope();
        Ok(FunctionDecl { line, return_type, name, params, body: Some(body), quals: fq })
    }

    pub(crate) fn var_decl_rest(&mut self, quals: Qualifiers, ty: TypeSpec, first_name: String, line: i64) -> crate::Result<VarDecl> {
        let mut declarators: Vec<Declarator> = Vec::new();
        let mut name = first_name;
        let mut dline = line;
        loop {
            let mut array_dims: Vec<Option<Expr>> = Vec::new();
            while self.is("[", 0) {
                array_dims.push(self.array_dim()?);
            }
            let mut init: Option<Expr> = None;
            if self.accept("=") {
                init = Some(self.initializer()?);
            }
            // A variable hides a type name of an enclosing scope (GLSL 1.20 section 4.2).
            let hide = self.type_scopes.len() > 1 && self.is_type_name(&name)?;
            declarators.push(Declarator { name: name.clone(), array_dims, init, line: dline });
            if hide {
                if let Some(s) = self.type_scopes.last_mut() {
                    s.insert(format!("!{}", name));
                }
            }
            if !self.accept(",") {
                break;
            }
            dline = self.peek_ref(0).line;
            name = self.ident()?;
        }
        self.expect(";")?;
        Ok(VarDecl { line, quals, ty, declarators })
    }

    pub(crate) fn initializer(&mut self) -> crate::Result<Expr> {
        self.enter()?;
        let r = self.initializer_inner();
        self.depth -= 1;
        r
    }

    fn initializer_inner(&mut self) -> crate::Result<Expr> {
        // Initializer lists ({ ... }) are GLSL 4.20 (ARB_shading_language_420pack); ESSL has none.
        if self.is("{", 0) && self.es() {
            return self.fail("initializer lists are not allowed in ESSL");
        }
        if self.is("{", 0) {
            let line = self.skip();
            let mut elements: Vec<Expr> = Vec::new();
            while !self.is("}", 0) {
                elements.push(self.initializer()?);
                if !self.accept(",") {
                    break;
                }
            }
            self.expect("}")?;
            return self.bound(Expr::new(line, ExprKind::InitList(elements)));
        }
        self.assignment()
    }

    pub(crate) fn array_dim(&mut self) -> crate::Result<Option<Expr>> {
        self.expect("[")?;
        if self.accept("]") {
            return Ok(None);
        }
        let e = self.expression()?;
        self.expect("]")?;
        Ok(Some(e))
    }

    // -- qualifiers & types ----------------------------------------------------
    pub(crate) fn qualifiers(&mut self) -> crate::Result<Qualifiers> {
        let mut q = Qualifiers::default();
        // Desktop GLSL before 4.20 (without ARB_shading_language_420pack): invariant, interpolation, storage, precision
        // in that order; in any version each kind appears at most once (GLSL 4.60 section 4.7).
        // ESSL 1.00 / 3.00 too (ESSL 3.00 section 4.7); ESSL 3.10 allows any order.
        let desktop = self.opts.desktop_version;
        let es = self.opts.es_version.filter(|v| *v != 0);
        let strict = (desktop.is_some() && !self.opts.any_qualifier_order) || es.is_some_and(|v| v < 310);
        let mut seen: HashSet<String> = HashSet::new();
        // Ranks are doubled (the TS uses 3.5 for storage).
        let mut last_rank: i32 = -2;
        loop {
            let t = self.peek(0);
            if !self.is_qualifier_start(&t) {
                break;
            }
            q.any = true;
            let s = t.text.as_str();
            if desktop.is_some_and(|v| v < 130) && PRECISION.contains(s) {
                return self.fail_at("precision qualifiers require GLSL 1.30", t.line);
            }
            if desktop.is_some() || es.is_some() {
                let kind: String = if s == "layout" {
                    "layout".into()
                } else if s == "invariant" {
                    "invariant".into()
                } else if s == "precise" {
                    "precise".into()
                } else if INTERP.contains(s) {
                    "interp".into()
                } else if AUX.contains(s) {
                    format!("aux:{}", s)
                } else if s == "const" {
                    "const".into()
                } else if STORAGE.contains(s) {
                    "storage".into()
                } else if PRECISION.contains(s) {
                    "precision".into()
                } else if MEMORY.contains(s) {
                    format!("memory:{}", s)
                } else {
                    s.to_string()
                };
                // Memory, precise and subroutine qualifiers are not ordered.
                let rank: Option<i32> = if s == "layout" {
                    Some(0)
                } else if s == "invariant" {
                    Some(2)
                } else if INTERP.contains(s) {
                    Some(4)
                } else if AUX.contains(s) {
                    Some(if self.opts.gpu_shader4 && s == "centroid" { 4 } else { 6 })
                } else if STORAGE.contains(s) {
                    Some(7)
                } else if PRECISION.contains(s) {
                    Some(8)
                } else {
                    None
                };
                // EXT_gpu_shader4 / ARB_geometry_shader4: `varying out` / `varying in`.
                if self.opts.varying_in_out && (s == "out" || s == "in") && q.storage == Some(StorageQualifier::Varying) {
                    self.skip();
                    q.storage = StorageQualifier::from_name(s);
                    continue;
                }
                if seen.contains(&kind) && kind != "layout" {
                    let k = kind.split(':').next().unwrap_or("");
                    return self.fail_at(format!("duplicate {} qualifier '{}'", k, s), t.line);
                }
                if kind == "layout" && seen.contains("layout") && strict {
                    return self.fail_at("multiple layout qualifiers require GLSL 4.20 or GL_ARB_shading_language_420pack", t.line);
                }
                if strict && rank.is_some_and(|r| r < last_rank) {
                    return self.fail_at(format!("qualifier '{}' is out of order", s), t.line);
                }
                seen.insert(kind);
                if let Some(r) = rank {
                    last_rank = last_rank.max(r);
                }
            }
            self.skip();
            if s == "layout" {
                self.expect("(")?;
                loop {
                    let name_tok = self.next();
                    if name_tok.kind != TokenKind::Id {
                        return self.fail(format!("bad layout qualifier '{}'", name_tok.text));
                    }
                    let mut value: Option<Expr> = None;
                    if self.accept("=") {
                        value = Some(self.conditional()?);
                    } else if VALUED_LAYOUTS.contains(&name_tok.text.to_lowercase()) {
                        return self.fail_at(format!("layout qualifier '{}' requires a value", name_tok.text), name_tok.line);
                    }
                    // Layout qualifier names are case-insensitive before GLSL 4.30 (desktop).
                    let lname = if desktop.is_some_and(|v| v < 430) { name_tok.text.to_lowercase() } else { name_tok.text.clone() };
                    q.layout.push(LayoutQualifier { name: lname, value });
                    if !self.accept(",") {
                        break;
                    }
                }
                self.expect(")")?;
            } else if STORAGE.contains(s) {
                let cur = q.storage;
                if cur == Some(StorageQualifier::In) && s == "out" && desktop.is_none() {
                    q.storage = Some(StorageQualifier::Inout);
                } else if cur == Some(StorageQualifier::In) && s == "const" && self.opts.any_qualifier_order {
                    q.const_in = true; // `in const` parameter (GLSL 4.20)
                } else if cur == Some(StorageQualifier::Const) && s != "in" {
                    return self.fail_at(format!("'const' cannot be combined with '{}'", s), t.line);
                } else if cur.is_some() && cur != Some(StorageQualifier::Const) {
                    return self.fail_at(
                        format!("multiple storage qualifiers ('{}' and '{}')", cur.map_or("", |c| c.as_str()), s),
                        t.line,
                    );
                } else if cur == Some(StorageQualifier::Const) && s == "in" {
                    q.storage = Some(StorageQualifier::In);
                    q.const_in = true; // `const in` parameter
                } else {
                    q.storage = StorageQualifier::from_name(s);
                }
            } else if s == "centroid" {
                q.centroid = true;
            } else if s == "sample" {
                q.sample = true;
            } else if s == "patch" {
                q.patch = true;
            } else if INTERP.contains(s) {
                q.interpolation = Interpolation::from_name(s);
            } else if MEMORY.contains(s) {
                q.memory.insert(s.to_string());
            } else if PRECISION.contains(s) {
                q.precision = Some(s.to_string());
            } else if s == "invariant" {
                q.invariant = true;
            } else if s == "precise" {
                q.precise = true;
            } else if s == "subroutine" {
                if q.subroutine.is_some() {
                    return self.fail_at("'subroutine' is specified more than once", t.line);
                }
                let mut list: Vec<String> = Vec::new();
                if self.accept("(") {
                    loop {
                        list.push(self.ident()?);
                        if !self.accept(",") {
                            break;
                        }
                    }
                    self.expect(")")?;
                }
                q.subroutine = Some(list);
            }
        }
        Ok(q)
    }

    pub(crate) fn type_spec(&mut self) -> crate::Result<TypeSpec> {
        let line = self.peek_ref(0).line;
        let mut precision: Option<String> = None;
        if self.peek_ref(0).kind == TokenKind::Id && PRECISION.contains(self.peek_ref(0).text.as_str()) {
            precision = Some(self.next().text);
        }
        if self.is("struct", 0) {
            // GLSL 1.20 section 4.1.8 (and later): no embedded structure definitions (GLSL 1.10 and ESSL 1.00 allow them).
            if self.struct_depth > 0 && self.opts.desktop_version.is_some_and(|v| v >= 120) {
                return self.fail("embedded structure definitions are not allowed");
            }
            let st = self.struct_def()?;
            let mut array_dims: Vec<Option<Expr>> = Vec::new();
            while self.is("[", 0) {
                array_dims.push(self.array_dim()?);
            }
            let name = st.name.clone();
            return Ok(TypeSpec { name, struct_def: Some(Rc::new(st)), array_dims, line, precision });
        }
        let t = self.peek(0);
        if t.kind != TokenKind::Id || !self.is_type_name(&t.text)? {
            return self.fail(format!("expected a type but found '{}'", t.text));
        }
        self.skip();
        let mut array_dims: Vec<Option<Expr>> = Vec::new();
        while self.is("[", 0) {
            array_dims.push(self.array_dim()?);
        }
        Ok(TypeSpec { name: t.text, struct_def: None, array_dims, line, precision })
    }

    pub(crate) fn struct_def(&mut self) -> crate::Result<StructDef> {
        let line = self.expect("struct")?;
        let name = if self.peek_ref(0).kind == TokenKind::Id {
            self.ident()?
        } else {
            let n = format!("_anon_struct{}", self.anon_struct);
            self.anon_struct += 1;
            n
        };
        if let Some(s) = self.type_scopes.last_mut() {
            s.insert(name.clone());
        }
        self.expect("{")?;
        let mut members: Vec<MemberDecl> = Vec::new();
        self.struct_depth += 1;
        let r = (|| -> crate::Result<()> {
            self.enter()?;
            let r = (|| -> crate::Result<()> {
                while !self.accept("}") {
                    members.push(self.member_decl()?);
                }
                Ok(())
            })();
            self.depth -= 1;
            r
        })();
        self.struct_depth -= 1;
        r?;
        Ok(StructDef { line, name, members })
    }

    // -- statements --------------------------------------------------------------
    pub(crate) fn block(&mut self, scoped: bool) -> crate::Result<Block> {
        let line = self.expect("{")?;
        let mut stmts: Vec<Stmt> = Vec::new();
        if scoped {
            self.push_scope();
        }
        while !self.accept("}") {
            if self.peek_ref(0).kind == TokenKind::Eof {
                return self.fail("unexpected end of file, missing }");
            }
            stmts.push(self.statement()?);
        }
        if scoped {
            self.pop_scope();
        }
        Ok(Block { line, stmts, scoped: true, precise: None })
    }

    /// Is the upcoming statement a declaration?
    pub(crate) fn at_declaration(&mut self) -> crate::Result<bool> {
        let t = self.peek(0);
        if t.kind != TokenKind::Id {
            return Ok(false);
        }
        if t.text == "struct" {
            return Ok(true);
        }
        if self.is_qualifier_start(&t) {
            return Ok(true);
        }
        if !self.is_type_name(&t.text)? {
            return Ok(false);
        }
        // `Type ident`, `Type[..] ident`; but `Type(` and `Type[..](` are constructor expressions.
        let mut o = 1;
        while self.is("[", o) {
            let mut depth = 0;
            loop {
                let tk = self.peek_ref(o);
                if tk.kind == TokenKind::Eof {
                    return Ok(false);
                }
                if tk.text == "[" {
                    depth += 1;
                } else if tk.text == "]" {
                    depth -= 1;
                    if depth == 0 {
                        o += 1;
                        break;
                    }
                }
                o += 1;
            }
        }
        // `Type ident`, the empty declaration `Type;` and `Type , ident`.
        let n = self.peek_ref(o);
        Ok(n.kind == TokenKind::Id || n.text == ";" || n.text == ",")
    }
}
