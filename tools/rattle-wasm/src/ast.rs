//! AST outline for the Lab's AST stage.
//!
//! This module walks the *real* `wgsl_parser` AST (`Module`, declarations,
//! statements, expressions) and turns it into a generic tree of
//! [`Node`]s. Every node here is a parsed AST node or a parsed expression —
//! nothing is reconstructed from the source text (only labels are slices of
//! the source span of that node, for display).

use wgpu_rattle::wgsl_parser::{
    AliasDecl, Attribute, BinaryOp, Block, ConstAssert, ConstDecl, Continuing, Expr, ExprKind,
    FunctionDecl, Literal, Module, ModuleDirective, ModuleDirectiveKind, ModuleItem, OverrideDecl,
    Statement, StatementKind, StructDecl, StructMember, SwitchCase, TemplateArg, Type, TypeKind,
    UnaryOp, VarDecl,
};
use wgpu_rattle::wgsl_lexer::Span;

use crate::json::J;

/// One visible node of the AST outline.
#[derive(Clone, Debug)]
pub struct Node {
    /// Machine category used by the page for colour-coding (`module`,
    /// `function`, `stmt.if`, `expr.binary`, ...).
    pub kind: &'static str,
    /// Short human tag shown in the badge (`Module`, `FunctionDecl`, `If`,
    /// `Binary`, ...).
    pub tag: &'static str,
    /// Primary label (usually the declared name or a short source slice).
    pub label: String,
    /// Secondary muted text (types, attributes, operators, source slices).
    pub detail: String,
    /// Child nodes in source order.
    pub children: Vec<Node>,
}

impl Node {
    fn leaf(kind: &'static str, tag: &'static str, label: &str) -> Node {
        Node {
            kind,
            tag,
            label: label.to_string(),
            detail: String::new(),
            children: Vec::new(),
        }
    }

    fn with_detail(mut self, detail: &str) -> Node {
        self.detail = detail.to_string();
        self
    }

    fn branch(
        kind: &'static str,
        tag: &'static str,
        label: &str,
        detail: &str,
        children: Vec<Node>,
    ) -> Node {
        Node {
            kind,
            tag,
            label: label.to_string(),
            detail: detail.to_string(),
            children,
        }
    }

    /// Total number of nodes in this subtree (including `self`).
    pub fn node_count(&self) -> usize {
        let mut total = 1;
        let mut i = 0;
        while i < self.children.len() {
            total += self.children[i].node_count();
            i += 1;
        }
        total
    }

    /// Serialize as `{kind, tag, label, detail, children}` (empty optional
    /// fields are omitted to keep the raw report compact).
    pub fn to_json(&self) -> J {
        let mut pairs: Vec<(String, J)> = Vec::new();
        pairs.push(("kind".to_string(), J::s(self.kind)));
        pairs.push(("tag".to_string(), J::s(self.tag)));
        if !self.label.is_empty() {
            pairs.push(("label".to_string(), J::s(self.label.as_str())));
        }
        if !self.detail.is_empty() {
            pairs.push(("detail".to_string(), J::s(self.detail.as_str())));
        }
        if !self.children.is_empty() {
            let mut kids: Vec<J> = Vec::with_capacity(self.children.len());
            let mut i = 0;
            while i < self.children.len() {
                kids.push(self.children[i].to_json());
                i += 1;
            }
            pairs.push(("children".to_string(), J::Arr(kids)));
        }
        J::Obj(pairs)
    }
}

// ===========================================================================
// Source text helpers (labels are slices of the original source)
// ===========================================================================

fn collapse(text: &str) -> String {
    let mut out = String::new();
    let mut pending_space = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            pending_space = !out.is_empty();
        } else {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            out.push(ch);
        }
    }
    out
}

fn clipped(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut count = 0;
    for ch in text.chars() {
        if count >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
        count += 1;
    }
    out
}

/// Collapsed source text covered by `span`, clipped to `max_chars`.
fn span_text(source: &str, span: Span, max_chars: usize) -> String {
    clipped(&collapse(span.text(source)), max_chars)
}

fn expr_text(expr: &Expr, source: &str) -> String {
    span_text(source, expr.span, 72)
}

fn attr_text(attributes: &[Attribute], source: &str) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < attributes.len() {
        if i > 0 {
            out.push(' ');
        }
        out.push('@');
        out.push_str(attributes[i].name.as_str());
        if !attributes[i].args.is_empty() {
            out.push('(');
            let mut k = 0;
            while k < attributes[i].args.len() {
                if k > 0 {
                    out.push_str(", ");
                }
                out.push_str(&span_text(source, attributes[i].args[k].span, 48));
                k += 1;
            }
            out.push(')');
        }
        i += 1;
    }
    out
}

fn join_nonempty(parts: Vec<String>) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < parts.len() {
        if parts[i].is_empty() {
            i += 1;
            continue;
        }
        if !out.is_empty() {
            out.push_str(" · ");
        }
        out.push_str(parts[i].as_str());
        i += 1;
    }
    out
}

// ===========================================================================
// Type spelling from the AST (source-faithful, resolved later by semantics)
// ===========================================================================

/// Render an AST [`Type`] back to WGSL-like spelling (used in node labels and
/// details; no name resolution happens here).
pub fn type_text(ty: &Type, source: &str) -> String {
    match &ty.kind {
        TypeKind::Scalar(scalar) => scalar.as_str().to_string(),
        TypeKind::Vector { size, element } => {
            format!("vec{}<{}>", size, type_text(element, source))
        }
        TypeKind::Matrix {
            columns,
            rows,
            element,
        } => format!("mat{}x{}<{}>", columns, rows, type_text(element, source)),
        TypeKind::Array { element, count } => match count {
            Some(expr) => format!("array<{}, {}>", type_text(element, source), expr_text(expr, source)),
            None => format!("array<{}>", type_text(element, source)),
        },
        TypeKind::Atomic { element } => format!("atomic<{}>", type_text(element, source)),
        TypeKind::Pointer {
            address_space,
            target,
            access_mode,
            ..
        } => match access_mode {
            Some(mode) => format!("ptr<{}, {}, {}>", address_space, type_text(target, source), mode),
            None => format!("ptr<{}, {}>", address_space, type_text(target, source)),
        },
        TypeKind::Named { name, .. } => name.clone(),
        TypeKind::Generic { name, args, .. } => {
            let mut out = String::new();
            out.push_str(name.as_str());
            out.push('<');
            let mut i = 0;
            while i < args.len() {
                if i > 0 {
                    out.push_str(", ");
                }
                match &args[i] {
                    TemplateArg::Type(t) => out.push_str(&type_text(t, source)),
                    TemplateArg::Expr(e) => out.push_str(&expr_text(e, source)),
                }
                i += 1;
            }
            out.push('>');
            out
        }
    }
}

// ===========================================================================
// Module / declarations
// ===========================================================================

/// Build the root `Module` node for a parsed AST.
pub fn module_node(module: &Module, source: &str) -> Node {
    let mut children: Vec<Node> = Vec::new();
    // Module directives (`enable` / `requires` / `diagnostic`, v0.8.0) come
    // first in the grammar and therefore first in the tree.
    let mut i = 0;
    while i < module.directives.len() {
        children.push(directive_node(&module.directives[i], source));
        i += 1;
    }
    i = 0;
    while i < module.items.len() {
        children.push(item_node(&module.items[i], source));
        i += 1;
    }
    let item_text = if module.items.len() == 1 {
        "1 item".to_string()
    } else {
        format!("{} items", module.items.len())
    };
    let detail = if module.directives.is_empty() {
        item_text
    } else {
        format!("{} directives · {}", module.directives.len(), item_text)
    };
    Node::branch(
        "module",
        "Module",
        "Module",
        &detail,
        children,
    )
}

/// One parsed module directive (`enable`, `requires` or `diagnostic`).
///
/// The parser flattens a comma-separated extension list into one
/// [`ModuleDirective`] per name; each keeps the span of the whole directive,
/// which is what the detail shows.
fn directive_node(directive: &ModuleDirective, source: &str) -> Node {
    let (kind, tag) = match directive.kind {
        ModuleDirectiveKind::Enable => ("directive.enable", "Enable"),
        ModuleDirectiveKind::Requires => ("directive.requires", "Requires"),
        ModuleDirectiveKind::Diagnostic => ("directive.diagnostic", "Diagnostic"),
    };
    let text = span_text(source, directive.span, 72);
    let detail = if directive.kind == ModuleDirectiveKind::Diagnostic {
        let severity = match directive.severity {
            Some(value) => value.as_str(),
            None => "?",
        };
        format!("severity {} · {}", severity, text)
    } else {
        text
    };
    Node::branch(kind, tag, directive.name.as_str(), &detail, Vec::new())
}

fn item_node(item: &ModuleItem, source: &str) -> Node {
    match item {
        ModuleItem::Struct(decl) => struct_node(decl, source),
        ModuleItem::Alias(decl) => alias_node(decl, source),
        ModuleItem::GlobalVar(decl) => global_var_node(decl, source),
        ModuleItem::Const(decl) => const_node(decl, source),
        ModuleItem::Override(decl) => override_node(decl, source),
        ModuleItem::Function(decl) => function_node(decl, source),
        ModuleItem::ConstAssert(decl) => const_assert_node(decl, source),
    }
}

fn struct_node(decl: &StructDecl, source: &str) -> Node {
    let mut children: Vec<Node> = Vec::new();
    let mut i = 0;
    while i < decl.members.len() {
        children.push(struct_member_node(&decl.members[i], source));
        i += 1;
    }
    let detail = join_nonempty(vec![
        format!("{} members", decl.members.len()),
        attr_text(&decl.attributes, source),
    ]);
    Node::branch("decl.struct", "StructDecl", decl.name.as_str(), &detail, children)
}

fn struct_member_node(member: &StructMember, source: &str) -> Node {
    let detail = join_nonempty(vec![
        type_text(&member.ty, source),
        attr_text(&member.attributes, source),
    ]);
    Node::branch(
        "decl.member",
        "Member",
        member.name.as_str(),
        &detail,
        Vec::new(),
    )
}

fn alias_node(decl: &AliasDecl, source: &str) -> Node {
    let detail = join_nonempty(vec![
        format!("= {}", type_text(&decl.ty, source)),
        attr_text(&decl.attributes, source),
    ]);
    Node::branch("decl.alias", "AliasDecl", decl.name.as_str(), &detail, Vec::new())
}

fn var_template_text(decl: &VarDecl) -> String {
    match (&decl.address_space, &decl.access_mode) {
        (Some(space), Some(mode)) => format!("var<{}, {}>", space, mode),
        (Some(space), None) => format!("var<{}>", space),
        (None, _) => String::new(),
    }
}

fn var_children(decl: &VarDecl, source: &str) -> Vec<Node> {
    match &decl.init {
        Some(expr) => vec![expr_node(expr, source)],
        None => Vec::new(),
    }
}

fn var_detail(decl: &VarDecl, source: &str, include_template: bool) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(ty) = &decl.ty {
        parts.push(type_text(ty, source));
    }
    if include_template {
        let template = var_template_text(decl);
        if !template.is_empty() {
            parts.push(template);
        }
    }
    let attrs = attr_text(&decl.attributes, source);
    if !attrs.is_empty() {
        parts.push(attrs);
    }
    join_nonempty(parts)
}

fn global_var_node(decl: &VarDecl, source: &str) -> Node {
    let detail = var_detail(decl, source, true);
    Node::branch(
        "decl.global",
        "GlobalVar",
        decl.name.as_str(),
        &detail,
        var_children(decl, source),
    )
}

fn const_node(decl: &ConstDecl, source: &str) -> Node {
    let mut parts: Vec<String> = Vec::new();
    if let Some(ty) = &decl.ty {
        parts.push(format!(": {}", type_text(ty, source)));
    }
    let attrs = attr_text(&decl.attributes, source);
    if !attrs.is_empty() {
        parts.push(attrs);
    }
    let detail = parts.join(" ");
    Node::branch(
        "decl.const",
        "ConstDecl",
        decl.name.as_str(),
        &detail,
        vec![expr_node(&decl.init, source)],
    )
}

fn override_node(decl: &OverrideDecl, source: &str) -> Node {
    let mut parts: Vec<String> = Vec::new();
    if let Some(ty) = &decl.ty {
        parts.push(format!(": {}", type_text(ty, source)));
    }
    let attrs = attr_text(&decl.attributes, source);
    if !attrs.is_empty() {
        parts.push(attrs);
    }
    let mut children: Vec<Node> = Vec::new();
    if let Some(init) = &decl.init {
        children.push(expr_node(init, source));
    }
    Node::branch(
        "decl.override",
        "OverrideDecl",
        decl.name.as_str(),
        &parts.join(" "),
        children,
    )
}

fn const_assert_node(decl: &ConstAssert, source: &str) -> Node {
    Node::branch(
        "decl.const_assert",
        "ConstAssert",
        "const_assert",
        "",
        vec![expr_node(&decl.expr, source)],
    )
}

fn function_node(decl: &FunctionDecl, source: &str) -> Node {
    let mut detail_parts: Vec<String> = Vec::new();
    let attrs = attr_text(&decl.attributes, source);
    if !attrs.is_empty() {
        detail_parts.push(attrs);
    }
    if let Some(result) = &decl.result {
        let result_attrs = attr_text(&result.attributes, source);
        if result_attrs.is_empty() {
            detail_parts.push(format!("-> {}", type_text(&result.ty, source)));
        } else {
            detail_parts.push(format!("-> {} {}", result_attrs, type_text(&result.ty, source)));
        }
    }
    let mut children: Vec<Node> = Vec::new();
    let mut i = 0;
    while i < decl.params.len() {
        let param = &decl.params[i];
        let p_detail = join_nonempty(vec![
            type_text(&param.ty, source),
            attr_text(&param.attributes, source),
        ]);
        children.push(Node::branch(
            "decl.param",
            "Param",
            param.name.as_str(),
            &p_detail,
            Vec::new(),
        ));
        i += 1;
    }
    if let Some(result) = &decl.result {
        let r_detail = join_nonempty(vec![
            type_text(&result.ty, source),
            attr_text(&result.attributes, source),
        ]);
        children.push(Node::branch(
            "decl.result",
            "Result",
            "",
            &r_detail,
            Vec::new(),
        ));
    }
    children.push(block_node(&decl.body, source));
    Node::branch(
        "decl.function",
        "FunctionDecl",
        decl.name.as_str(),
        &detail_parts.join(" "),
        children,
    )
}

// ===========================================================================
// Statements
// ===========================================================================

fn block_node(block: &Block, source: &str) -> Node {
    let mut children: Vec<Node> = Vec::new();
    let mut i = 0;
    while i < block.statements.len() {
        children.push(stmt_node(&block.statements[i], source));
        i += 1;
    }
    Node::branch(
        "stmt.block",
        "Block",
        "",
        &format!("{} statements", block.statements.len()),
        children,
    )
}

fn labelled_block(block: &Block, source: &str, tag: &'static str) -> Node {
    let mut children: Vec<Node> = Vec::new();
    let mut i = 0;
    while i < block.statements.len() {
        children.push(stmt_node(&block.statements[i], source));
        i += 1;
    }
    Node::branch(
        "stmt.block",
        tag,
        "",
        &format!("{} statements", block.statements.len()),
        children,
    )
}

fn continuing_node(cont: &Continuing, source: &str) -> Node {
    let mut children: Vec<Node> = Vec::new();
    children.push(block_node(&cont.block, source));
    if let Some(expr) = &cont.break_if {
        children.push(Node::branch(
            "stmt.continuing.break_if",
            "BreakIf",
            "break if",
            "",
            vec![expr_node(expr, source)],
        ));
    }
    Node::branch("stmt.continuing", "Continuing", "continuing", "", children)
}

fn switch_case_node(case: &SwitchCase, source: &str) -> Node {
    let mut labels: Vec<String> = Vec::new();
    let mut i = 0;
    while i < case.selectors.len() {
        match &case.selectors[i] {
            wgpu_rattle::wgsl_parser::SwitchSelector::Expr(expr) => {
                labels.push(expr_text(expr, source));
            }
            wgpu_rattle::wgsl_parser::SwitchSelector::Default(_) => {
                labels.push("default".to_string());
            }
        }
        i += 1;
    }
    let mut children: Vec<Node> = Vec::new();
    let mut k = 0;
    while k < case.body.statements.len() {
        children.push(stmt_node(&case.body.statements[k], source));
        k += 1;
    }
    Node::branch(
        "stmt.case",
        "Case",
        &labels.join(", "),
        &format!("{} statements", case.body.statements.len()),
        children,
    )
}

fn var_stmt_node(decl: &VarDecl, source: &str) -> Node {
    let detail = var_detail(decl, source, false);
    Node::branch(
        "stmt.var",
        "Var",
        decl.name.as_str(),
        &detail,
        var_children(decl, source),
    )
}

fn opt_stmt_vec(stmt: &Option<Box<Statement>>, source: &str) -> Vec<Node> {
    match stmt {
        Some(inner) => vec![stmt_node(inner, source)],
        None => Vec::new(),
    }
}

fn stmt_node(stmt: &Statement, source: &str) -> Node {
    match &stmt.kind {
        StatementKind::Empty => Node::leaf("stmt.empty", "Empty", ";"),
        StatementKind::Block(block) => block_node(block, source),
        StatementKind::Var(decl) => var_stmt_node(decl, source),
        StatementKind::Let(decl) => {
            let detail = match &decl.ty {
                Some(ty) => format!(": {}", type_text(ty, source)),
                None => String::new(),
            };
            Node::branch(
                "stmt.let",
                "Let",
                decl.name.as_str(),
                &detail,
                vec![expr_node(&decl.init, source)],
            )
        }
        StatementKind::Const(decl) => {
            let detail = match &decl.ty {
                Some(ty) => format!(": {}", type_text(ty, source)),
                None => String::new(),
            };
            Node::branch(
                "stmt.const",
                "Const",
                decl.name.as_str(),
                &detail,
                vec![expr_node(&decl.init, source)],
            )
        }
        StatementKind::Return(expr) => {
            let mut children: Vec<Node> = Vec::new();
            if let Some(value) = expr {
                children.push(expr_node(value, source));
            }
            Node::branch("stmt.return", "Return", "return", "", children)
        }
        StatementKind::If {
            condition,
            then_block,
            else_block,
        } => {
            let mut children: Vec<Node> = Vec::new();
            children.push(expr_node(condition, source));
            children.push(labelled_block(then_block, source, "Then"));
            if let Some(otherwise) = else_block {
                children.push(labelled_block(otherwise, source, "Else"));
            }
            Node::branch("stmt.if", "If", "if", "", children)
        }
        StatementKind::For {
            init,
            condition,
            update,
            body,
        } => {
            let mut children: Vec<Node> = Vec::new();
            if init.is_some() {
                children.push(Node::branch(
                    "stmt.for.init",
                    "ForInit",
                    "",
                    "",
                    opt_stmt_vec(init, source),
                ));
            }
            if let Some(cond) = condition {
                children.push(expr_node(cond, source));
            }
            if update.is_some() {
                children.push(Node::branch(
                    "stmt.for.update",
                    "ForUpdate",
                    "",
                    "",
                    opt_stmt_vec(update, source),
                ));
            }
            children.push(block_node(body, source));
            Node::branch("stmt.for", "For", "for", "", children)
        }
        StatementKind::While { condition, body } => Node::branch(
            "stmt.while",
            "While",
            "while",
            "",
            vec![expr_node(condition, source), block_node(body, source)],
        ),
        StatementKind::Loop { body, continuing } => {
            let mut children: Vec<Node> = Vec::new();
            children.push(block_node(body, source));
            if let Some(cont) = continuing {
                children.push(continuing_node(cont, source));
            }
            Node::branch("stmt.loop", "Loop", "loop", "", children)
        }
        StatementKind::Switch { selector, cases } => {
            let mut children: Vec<Node> = Vec::new();
            children.push(expr_node(selector, source));
            let mut i = 0;
            while i < cases.len() {
                children.push(switch_case_node(&cases[i], source));
                i += 1;
            }
            Node::branch("stmt.switch", "Switch", "switch", "", children)
        }
        StatementKind::Break => Node::leaf("stmt.break", "Break", "break"),
        StatementKind::Continue => Node::leaf("stmt.continue", "Continue", "continue"),
        StatementKind::Discard => Node::leaf("stmt.discard", "Discard", "discard"),
        StatementKind::ConstAssert(expr) => Node::branch(
            "stmt.const_assert",
            "ConstAssert",
            "const_assert",
            "",
            vec![expr_node(expr, source)],
        ),
        StatementKind::Phony(expr) => Node::branch(
            "stmt.phony",
            "Phony",
            "_ =",
            "",
            vec![expr_node(expr, source)],
        ),
        StatementKind::Assign { target, op, value } => {
            let op_text = match op {
                Some(binary) => binary.as_str(),
                None => "=",
            };
            Node::branch(
                "stmt.assign",
                "Assign",
                op_text,
                "",
                vec![expr_node(target, source), expr_node(value, source)],
            )
        }
        StatementKind::Increment(expr) => Node::branch(
            "stmt.increment",
            "Increment",
            "++",
            "",
            vec![expr_node(expr, source)],
        ),
        StatementKind::Decrement(expr) => Node::branch(
            "stmt.decrement",
            "Decrement",
            "--",
            "",
            vec![expr_node(expr, source)],
        ),
        StatementKind::Expr(expr) => Node::branch(
            "stmt.expr",
            "ExprStmt",
            "",
            "",
            vec![expr_node(expr, source)],
        ),
    }
}

// ===========================================================================
// Expressions
// ===========================================================================

fn expr_node(expr: &Expr, source: &str) -> Node {
    let text = expr_text(expr, source);
    match &expr.kind {
        ExprKind::Literal(literal) => {
            let detail = match literal {
                Literal::Bool(_) => "bool",
                Literal::Number(_) => "number",
                Literal::String(_) => "string",
            };
            Node::leaf("expr.literal", "Literal", &text).with_detail(detail)
        }
        ExprKind::Ident { name, template_args, .. } => {
            let mut detail = String::new();
            if !template_args.is_empty() {
                detail.push_str("<");
                let mut i = 0;
                while i < template_args.len() {
                    if i > 0 {
                        detail.push_str(", ");
                    }
                    match &template_args[i] {
                        TemplateArg::Type(ty) => detail.push_str(&type_text(ty, source)),
                        TemplateArg::Expr(arg) => detail.push_str(&expr_text(arg, source)),
                    }
                    i += 1;
                }
                detail.push('>');
            }
            Node::leaf("expr.ident", "Ident", name.as_str()).with_detail(&detail)
        }
        ExprKind::Unary { op, operand } => Node::branch(
            "expr.unary",
            "Unary",
            unary_op_text(*op),
            &text,
            vec![expr_node(operand, source)],
        ),
        ExprKind::Binary { op, left, right } => Node::branch(
            "expr.binary",
            "Binary",
            binary_op_text(*op),
            &text,
            vec![expr_node(left, source), expr_node(right, source)],
        ),
        ExprKind::Call { callee, args } => {
            let mut children: Vec<Node> = Vec::new();
            children.push(expr_node(callee, source));
            let mut i = 0;
            while i < args.len() {
                children.push(expr_node(&args[i], source));
                i += 1;
            }
            Node::branch("expr.call", "Call", &text, "", children)
        }
        ExprKind::Index { base, index } => Node::branch(
            "expr.index",
            "Index",
            "[]",
            &text,
            vec![expr_node(base, source), expr_node(index, source)],
        ),
        ExprKind::Member { base, field, .. } => Node::branch(
            "expr.member",
            "Member",
            &format!(".{}", field.as_str()),
            &text,
            vec![expr_node(base, source)],
        ),
        ExprKind::Paren { inner } => Node::branch(
            "expr.paren",
            "Paren",
            "()",
            &text,
            vec![expr_node(inner, source)],
        ),
    }
}

fn unary_op_text(op: UnaryOp) -> &'static str {
    match op {
        UnaryOp::Negate => "-",
        UnaryOp::Not => "!",
        UnaryOp::BitNot => "~",
        UnaryOp::Deref => "*",
        UnaryOp::AddrOf => "&",
    }
}

fn binary_op_text(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "+",
        BinaryOp::Subtract => "-",
        BinaryOp::Multiply => "*",
        BinaryOp::Divide => "/",
        BinaryOp::Remainder => "%",
        BinaryOp::ShiftLeft => "<<",
        BinaryOp::ShiftRight => ">>",
        BinaryOp::LessThan => "<",
        BinaryOp::GreaterThan => ">",
        BinaryOp::LessThanEqual => "<=",
        BinaryOp::GreaterThanEqual => ">=",
        BinaryOp::Equal => "==",
        BinaryOp::NotEqual => "!=",
        BinaryOp::BitAnd => "&",
        BinaryOp::BitXor => "^",
        BinaryOp::BitOr => "|",
        BinaryOp::And => "&&",
        BinaryOp::Or => "||",
    }
}
