use std::borrow::Cow;

use rustpython_parser::ast;

use crate::error::{AstError, AstResult};
use crate::node::{CanonicalTree, NodeId};

enum PendingNode<'a> {
    Stmt(&'a ast::Stmt),
    Expr(&'a ast::Expr),
    Pattern(&'a ast::Pattern),
    TypeParam(&'a ast::TypeParam),
    ExceptHandler(&'a ast::ExceptHandler),
    Arguments(&'a ast::Arguments),
    ArgWithDefault(&'a ast::ArgWithDefault),
    Arg(&'a ast::Arg),
    Keyword(&'a ast::Keyword),
    Alias(&'a ast::Alias),
    WithItem(&'a ast::WithItem),
    MatchCase(&'a ast::MatchCase),
    Comprehension(&'a ast::Comprehension),
    Operator(&'a ast::Operator),
    BoolOp(&'a ast::BoolOp),
    UnaryOp(&'a ast::UnaryOp),
    CmpOp(&'a ast::CmpOp),
    Leaf(Cow<'static, str>),
}

struct Pending<'a> {
    parent: NodeId,
    field: &'static str,
    node: PendingNode<'a>,
}

fn push<'a>(
    stack: &mut Vec<Pending<'a>>,
    parent: NodeId,
    field: &'static str,
    node: PendingNode<'a>,
) -> AstResult<()> {
    stack.try_reserve(1)?;
    stack.push(Pending {
        parent,
        field,
        node,
    });
    Ok(())
}

fn constant_label(value: &ast::Constant) -> &'static str {
    match value {
        ast::Constant::None => "Constant:None",
        ast::Constant::Bool(_) => "Constant:Bool",
        ast::Constant::Str(_) => "Constant:Str",
        ast::Constant::Bytes(_) => "Constant:Bytes",
        ast::Constant::Int(_) => "Constant:Int",
        ast::Constant::Tuple(_) => "Constant:Tuple",
        ast::Constant::Float(_) => "Constant:Float",
        ast::Constant::Complex { .. } => "Constant:Complex",
        ast::Constant::Ellipsis => "Constant:Ellipsis",
    }
}

fn visit<'a>(
    tree: &mut CanonicalTree,
    stack: &mut Vec<Pending<'a>>,
    item: Pending<'a>,
) -> AstResult<()> {
    let Pending {
        parent,
        field,
        node,
    } = item;
    match node {
        PendingNode::Stmt(node) => match node {
            ast::Stmt::FunctionDef(node) => {
                let parent = tree.add_child(parent, field, "FunctionDef")?;
                for value in node.type_params.iter().rev() {
                    push(
                        stack,
                        parent,
                        "type_params",
                        PendingNode::TypeParam(value),
                    )?;
                }
                if let Some(value) = node.returns.as_deref() {
                    push(stack, parent, "returns", PendingNode::Expr(value))?;
                }
                for value in node.decorator_list.iter().rev() {
                    push(
                        stack,
                        parent,
                        "decorator_list",
                        PendingNode::Expr(value),
                    )?;
                }
                for value in node.body.iter().rev() {
                    push(stack, parent, "body", PendingNode::Stmt(value))?;
                }
                push(
                    stack,
                    parent,
                    "args",
                    PendingNode::Arguments(node.args.as_ref()),
                )?;
            }
            ast::Stmt::AsyncFunctionDef(node) => {
                let parent =
                    tree.add_child(parent, field, "AsyncFunctionDef")?;
                for value in node.type_params.iter().rev() {
                    push(
                        stack,
                        parent,
                        "type_params",
                        PendingNode::TypeParam(value),
                    )?;
                }
                if let Some(value) = node.returns.as_deref() {
                    push(stack, parent, "returns", PendingNode::Expr(value))?;
                }
                for value in node.decorator_list.iter().rev() {
                    push(
                        stack,
                        parent,
                        "decorator_list",
                        PendingNode::Expr(value),
                    )?;
                }
                for value in node.body.iter().rev() {
                    push(stack, parent, "body", PendingNode::Stmt(value))?;
                }
                push(
                    stack,
                    parent,
                    "args",
                    PendingNode::Arguments(node.args.as_ref()),
                )?;
            }
            ast::Stmt::ClassDef(node) => {
                let parent = tree.add_child(parent, field, "ClassDef")?;
                for value in node.type_params.iter().rev() {
                    push(
                        stack,
                        parent,
                        "type_params",
                        PendingNode::TypeParam(value),
                    )?;
                }
                for value in node.decorator_list.iter().rev() {
                    push(
                        stack,
                        parent,
                        "decorator_list",
                        PendingNode::Expr(value),
                    )?;
                }
                for value in node.body.iter().rev() {
                    push(stack, parent, "body", PendingNode::Stmt(value))?;
                }
                for value in node.keywords.iter().rev() {
                    push(
                        stack,
                        parent,
                        "keywords",
                        PendingNode::Keyword(value),
                    )?;
                }
                for value in node.bases.iter().rev() {
                    push(stack, parent, "bases", PendingNode::Expr(value))?;
                }
            }
            ast::Stmt::Return(node) => {
                let parent = tree.add_child(parent, field, "Return")?;
                if let Some(value) = node.value.as_deref() {
                    push(stack, parent, "value", PendingNode::Expr(value))?;
                }
            }
            ast::Stmt::Delete(node) => {
                let parent = tree.add_child(parent, field, "Delete")?;
                for value in node.targets.iter().rev() {
                    push(stack, parent, "targets", PendingNode::Expr(value))?;
                }
            }
            ast::Stmt::Assign(node) => {
                let parent = tree.add_child(parent, field, "Assign")?;
                push(
                    stack,
                    parent,
                    "value",
                    PendingNode::Expr(node.value.as_ref()),
                )?;
                for value in node.targets.iter().rev() {
                    push(stack, parent, "targets", PendingNode::Expr(value))?;
                }
            }
            ast::Stmt::TypeAlias(node) => {
                let parent = tree.add_child(parent, field, "TypeAlias")?;
                push(
                    stack,
                    parent,
                    "value",
                    PendingNode::Expr(node.value.as_ref()),
                )?;
                for value in node.type_params.iter().rev() {
                    push(
                        stack,
                        parent,
                        "type_params",
                        PendingNode::TypeParam(value),
                    )?;
                }
                push(
                    stack,
                    parent,
                    "name",
                    PendingNode::Expr(node.name.as_ref()),
                )?;
            }
            ast::Stmt::AugAssign(node) => {
                let parent = tree.add_child(parent, field, "AugAssign")?;
                push(
                    stack,
                    parent,
                    "value",
                    PendingNode::Expr(node.value.as_ref()),
                )?;
                push(stack, parent, "op", PendingNode::Operator(&node.op))?;
                push(
                    stack,
                    parent,
                    "target",
                    PendingNode::Expr(node.target.as_ref()),
                )?;
            }
            ast::Stmt::AnnAssign(node) => {
                let parent = tree.add_child(parent, field, "AnnAssign")?;
                let label = if node.simple { "Simple" } else { "NonSimple" };
                push(
                    stack,
                    parent,
                    "simple",
                    PendingNode::Leaf(Cow::Borrowed(label)),
                )?;
                if let Some(value) = node.value.as_deref() {
                    push(stack, parent, "value", PendingNode::Expr(value))?;
                }
                push(
                    stack,
                    parent,
                    "annotation",
                    PendingNode::Expr(node.annotation.as_ref()),
                )?;
                push(
                    stack,
                    parent,
                    "target",
                    PendingNode::Expr(node.target.as_ref()),
                )?;
            }
            ast::Stmt::For(node) => {
                let parent = tree.add_child(parent, field, "For")?;
                for value in node.orelse.iter().rev() {
                    push(stack, parent, "orelse", PendingNode::Stmt(value))?;
                }
                for value in node.body.iter().rev() {
                    push(stack, parent, "body", PendingNode::Stmt(value))?;
                }
                push(
                    stack,
                    parent,
                    "iter",
                    PendingNode::Expr(node.iter.as_ref()),
                )?;
                push(
                    stack,
                    parent,
                    "target",
                    PendingNode::Expr(node.target.as_ref()),
                )?;
            }
            ast::Stmt::AsyncFor(node) => {
                let parent = tree.add_child(parent, field, "AsyncFor")?;
                for value in node.orelse.iter().rev() {
                    push(stack, parent, "orelse", PendingNode::Stmt(value))?;
                }
                for value in node.body.iter().rev() {
                    push(stack, parent, "body", PendingNode::Stmt(value))?;
                }
                push(
                    stack,
                    parent,
                    "iter",
                    PendingNode::Expr(node.iter.as_ref()),
                )?;
                push(
                    stack,
                    parent,
                    "target",
                    PendingNode::Expr(node.target.as_ref()),
                )?;
            }
            ast::Stmt::While(node) => {
                let parent = tree.add_child(parent, field, "While")?;
                for value in node.orelse.iter().rev() {
                    push(stack, parent, "orelse", PendingNode::Stmt(value))?;
                }
                for value in node.body.iter().rev() {
                    push(stack, parent, "body", PendingNode::Stmt(value))?;
                }
                push(
                    stack,
                    parent,
                    "test",
                    PendingNode::Expr(node.test.as_ref()),
                )?;
            }
            ast::Stmt::If(node) => {
                let parent = tree.add_child(parent, field, "If")?;
                for value in node.orelse.iter().rev() {
                    push(stack, parent, "orelse", PendingNode::Stmt(value))?;
                }
                for value in node.body.iter().rev() {
                    push(stack, parent, "body", PendingNode::Stmt(value))?;
                }
                push(
                    stack,
                    parent,
                    "test",
                    PendingNode::Expr(node.test.as_ref()),
                )?;
            }
            ast::Stmt::With(node) => {
                let parent = tree.add_child(parent, field, "With")?;
                for value in node.body.iter().rev() {
                    push(stack, parent, "body", PendingNode::Stmt(value))?;
                }
                for value in node.items.iter().rev() {
                    push(stack, parent, "items", PendingNode::WithItem(value))?;
                }
            }
            ast::Stmt::AsyncWith(node) => {
                let parent = tree.add_child(parent, field, "AsyncWith")?;
                for value in node.body.iter().rev() {
                    push(stack, parent, "body", PendingNode::Stmt(value))?;
                }
                for value in node.items.iter().rev() {
                    push(stack, parent, "items", PendingNode::WithItem(value))?;
                }
            }
            ast::Stmt::Match(node) => {
                let parent = tree.add_child(parent, field, "Match")?;
                for value in node.cases.iter().rev() {
                    push(
                        stack,
                        parent,
                        "cases",
                        PendingNode::MatchCase(value),
                    )?;
                }
                push(
                    stack,
                    parent,
                    "subject",
                    PendingNode::Expr(node.subject.as_ref()),
                )?;
            }
            ast::Stmt::Raise(node) => {
                let parent = tree.add_child(parent, field, "Raise")?;
                if let Some(value) = node.cause.as_deref() {
                    push(stack, parent, "cause", PendingNode::Expr(value))?;
                }
                if let Some(value) = node.exc.as_deref() {
                    push(stack, parent, "exc", PendingNode::Expr(value))?;
                }
            }
            ast::Stmt::Try(node) => {
                let parent = tree.add_child(parent, field, "Try")?;
                for value in node.finalbody.iter().rev() {
                    push(stack, parent, "finalbody", PendingNode::Stmt(value))?;
                }
                for value in node.orelse.iter().rev() {
                    push(stack, parent, "orelse", PendingNode::Stmt(value))?;
                }
                for value in node.handlers.iter().rev() {
                    push(
                        stack,
                        parent,
                        "handlers",
                        PendingNode::ExceptHandler(value),
                    )?;
                }
                for value in node.body.iter().rev() {
                    push(stack, parent, "body", PendingNode::Stmt(value))?;
                }
            }
            ast::Stmt::TryStar(node) => {
                let parent = tree.add_child(parent, field, "TryStar")?;
                for value in node.finalbody.iter().rev() {
                    push(stack, parent, "finalbody", PendingNode::Stmt(value))?;
                }
                for value in node.orelse.iter().rev() {
                    push(stack, parent, "orelse", PendingNode::Stmt(value))?;
                }
                for value in node.handlers.iter().rev() {
                    push(
                        stack,
                        parent,
                        "handlers",
                        PendingNode::ExceptHandler(value),
                    )?;
                }
                for value in node.body.iter().rev() {
                    push(stack, parent, "body", PendingNode::Stmt(value))?;
                }
            }
            ast::Stmt::Assert(node) => {
                let parent = tree.add_child(parent, field, "Assert")?;
                if let Some(value) = node.msg.as_deref() {
                    push(stack, parent, "msg", PendingNode::Expr(value))?;
                }
                push(
                    stack,
                    parent,
                    "test",
                    PendingNode::Expr(node.test.as_ref()),
                )?;
            }
            ast::Stmt::Import(node) => {
                let parent = tree.add_child(parent, field, "Import")?;
                for value in node.names.iter().rev() {
                    push(stack, parent, "names", PendingNode::Alias(value))?;
                }
            }
            ast::Stmt::ImportFrom(node) => {
                let parent = tree.add_child(parent, field, "ImportFrom")?;
                let label = match node.level.as_ref() {
                    Some(level) => {
                        Cow::Owned(format!("ImportLevel:{}", level.to_u32()))
                    }
                    None => Cow::Borrowed("ImportLevel:Absent"),
                };
                push(stack, parent, "level", PendingNode::Leaf(label))?;
                for value in node.names.iter().rev() {
                    push(stack, parent, "names", PendingNode::Alias(value))?;
                }
                if node.module.is_some() {
                    push(
                        stack,
                        parent,
                        "module",
                        PendingNode::Leaf(Cow::Borrowed("Identifier")),
                    )?;
                }
            }
            ast::Stmt::Global(node) => {
                let parent = tree.add_child(parent, field, "Global")?;
                for _ in &node.names {
                    push(
                        stack,
                        parent,
                        "names",
                        PendingNode::Leaf(Cow::Borrowed("Identifier")),
                    )?;
                }
            }
            ast::Stmt::Nonlocal(node) => {
                let parent = tree.add_child(parent, field, "Nonlocal")?;
                for _ in &node.names {
                    push(
                        stack,
                        parent,
                        "names",
                        PendingNode::Leaf(Cow::Borrowed("Identifier")),
                    )?;
                }
            }
            ast::Stmt::Expr(node) => {
                let parent = tree.add_child(parent, field, "Expr")?;
                push(
                    stack,
                    parent,
                    "value",
                    PendingNode::Expr(node.value.as_ref()),
                )?;
            }
            ast::Stmt::Pass(_) => {
                tree.add_child(parent, field, "Pass")?;
            }
            ast::Stmt::Break(_) => {
                tree.add_child(parent, field, "Break")?;
            }
            ast::Stmt::Continue(_) => {
                tree.add_child(parent, field, "Continue")?;
            }
        },
        PendingNode::Expr(node) => match node {
            ast::Expr::BoolOp(node) => {
                let parent = tree.add_child(parent, field, "BoolOp")?;
                for value in node.values.iter().rev() {
                    push(stack, parent, "values", PendingNode::Expr(value))?;
                }
                push(stack, parent, "op", PendingNode::BoolOp(&node.op))?;
            }
            ast::Expr::NamedExpr(node) => {
                let parent = tree.add_child(parent, field, "NamedExpr")?;
                push(
                    stack,
                    parent,
                    "value",
                    PendingNode::Expr(node.value.as_ref()),
                )?;
                push(
                    stack,
                    parent,
                    "target",
                    PendingNode::Expr(node.target.as_ref()),
                )?;
            }
            ast::Expr::BinOp(node) => {
                let parent = tree.add_child(parent, field, "BinOp")?;
                push(
                    stack,
                    parent,
                    "right",
                    PendingNode::Expr(node.right.as_ref()),
                )?;
                push(stack, parent, "op", PendingNode::Operator(&node.op))?;
                push(
                    stack,
                    parent,
                    "left",
                    PendingNode::Expr(node.left.as_ref()),
                )?;
            }
            ast::Expr::UnaryOp(node) => {
                let parent = tree.add_child(parent, field, "UnaryOp")?;
                push(
                    stack,
                    parent,
                    "operand",
                    PendingNode::Expr(node.operand.as_ref()),
                )?;
                push(stack, parent, "op", PendingNode::UnaryOp(&node.op))?;
            }
            ast::Expr::Lambda(node) => {
                let parent = tree.add_child(parent, field, "Lambda")?;
                push(
                    stack,
                    parent,
                    "body",
                    PendingNode::Expr(node.body.as_ref()),
                )?;
                push(
                    stack,
                    parent,
                    "args",
                    PendingNode::Arguments(node.args.as_ref()),
                )?;
            }
            ast::Expr::IfExp(node) => {
                let parent = tree.add_child(parent, field, "IfExp")?;
                push(
                    stack,
                    parent,
                    "orelse",
                    PendingNode::Expr(node.orelse.as_ref()),
                )?;
                push(
                    stack,
                    parent,
                    "body",
                    PendingNode::Expr(node.body.as_ref()),
                )?;
                push(
                    stack,
                    parent,
                    "test",
                    PendingNode::Expr(node.test.as_ref()),
                )?;
            }
            ast::Expr::Dict(node) => {
                if node.keys.len() != node.values.len() {
                    return Err(AstError::InvalidTree);
                }
                let parent = tree.add_child(parent, field, "Dict")?;
                for value in node.values.iter().rev() {
                    push(stack, parent, "values", PendingNode::Expr(value))?;
                }
                for value in node.keys.iter().rev() {
                    let pending = match value {
                        Some(expr) => PendingNode::Expr(expr),
                        None => PendingNode::Leaf(Cow::Borrowed("MissingKey")),
                    };
                    push(stack, parent, "keys", pending)?;
                }
            }
            ast::Expr::Set(node) => {
                let parent = tree.add_child(parent, field, "Set")?;
                for value in node.elts.iter().rev() {
                    push(stack, parent, "elts", PendingNode::Expr(value))?;
                }
            }
            ast::Expr::ListComp(node) => {
                let parent = tree.add_child(parent, field, "ListComp")?;
                for value in node.generators.iter().rev() {
                    push(
                        stack,
                        parent,
                        "generators",
                        PendingNode::Comprehension(value),
                    )?;
                }
                push(
                    stack,
                    parent,
                    "elt",
                    PendingNode::Expr(node.elt.as_ref()),
                )?;
            }
            ast::Expr::SetComp(node) => {
                let parent = tree.add_child(parent, field, "SetComp")?;
                for value in node.generators.iter().rev() {
                    push(
                        stack,
                        parent,
                        "generators",
                        PendingNode::Comprehension(value),
                    )?;
                }
                push(
                    stack,
                    parent,
                    "elt",
                    PendingNode::Expr(node.elt.as_ref()),
                )?;
            }
            ast::Expr::DictComp(node) => {
                let parent = tree.add_child(parent, field, "DictComp")?;
                for value in node.generators.iter().rev() {
                    push(
                        stack,
                        parent,
                        "generators",
                        PendingNode::Comprehension(value),
                    )?;
                }
                push(
                    stack,
                    parent,
                    "value",
                    PendingNode::Expr(node.value.as_ref()),
                )?;
                push(
                    stack,
                    parent,
                    "key",
                    PendingNode::Expr(node.key.as_ref()),
                )?;
            }
            ast::Expr::GeneratorExp(node) => {
                let parent = tree.add_child(parent, field, "GeneratorExp")?;
                for value in node.generators.iter().rev() {
                    push(
                        stack,
                        parent,
                        "generators",
                        PendingNode::Comprehension(value),
                    )?;
                }
                push(
                    stack,
                    parent,
                    "elt",
                    PendingNode::Expr(node.elt.as_ref()),
                )?;
            }
            ast::Expr::Await(node) => {
                let parent = tree.add_child(parent, field, "Await")?;
                push(
                    stack,
                    parent,
                    "value",
                    PendingNode::Expr(node.value.as_ref()),
                )?;
            }
            ast::Expr::Yield(node) => {
                let parent = tree.add_child(parent, field, "Yield")?;
                if let Some(value) = node.value.as_deref() {
                    push(stack, parent, "value", PendingNode::Expr(value))?;
                }
            }
            ast::Expr::YieldFrom(node) => {
                let parent = tree.add_child(parent, field, "YieldFrom")?;
                push(
                    stack,
                    parent,
                    "value",
                    PendingNode::Expr(node.value.as_ref()),
                )?;
            }
            ast::Expr::Compare(node) => {
                if node.ops.len() != node.comparators.len() {
                    return Err(AstError::InvalidTree);
                }
                let parent = tree.add_child(parent, field, "Compare")?;
                for value in node.comparators.iter().rev() {
                    push(
                        stack,
                        parent,
                        "comparators",
                        PendingNode::Expr(value),
                    )?;
                }
                for value in node.ops.iter().rev() {
                    push(stack, parent, "ops", PendingNode::CmpOp(value))?;
                }
                push(
                    stack,
                    parent,
                    "left",
                    PendingNode::Expr(node.left.as_ref()),
                )?;
            }
            ast::Expr::Call(node) => {
                let parent = tree.add_child(parent, field, "Call")?;
                for value in node.keywords.iter().rev() {
                    push(
                        stack,
                        parent,
                        "keywords",
                        PendingNode::Keyword(value),
                    )?;
                }
                for value in node.args.iter().rev() {
                    push(stack, parent, "args", PendingNode::Expr(value))?;
                }
                push(
                    stack,
                    parent,
                    "func",
                    PendingNode::Expr(node.func.as_ref()),
                )?;
            }
            ast::Expr::FormattedValue(node) => {
                let parent = tree.add_child(parent, field, "FormattedValue")?;
                if let Some(value) = node.format_spec.as_deref() {
                    push(
                        stack,
                        parent,
                        "format_spec",
                        PendingNode::Expr(value),
                    )?;
                }
                let label = match node.conversion {
                    ast::ConversionFlag::None => "Conversion:None",
                    ast::ConversionFlag::Str => "Conversion:Str",
                    ast::ConversionFlag::Ascii => "Conversion:Ascii",
                    ast::ConversionFlag::Repr => "Conversion:Repr",
                };
                push(
                    stack,
                    parent,
                    "conversion",
                    PendingNode::Leaf(Cow::Borrowed(label)),
                )?;
                push(
                    stack,
                    parent,
                    "value",
                    PendingNode::Expr(node.value.as_ref()),
                )?;
            }
            ast::Expr::JoinedStr(node) => {
                let parent = tree.add_child(parent, field, "JoinedStr")?;
                for value in node.values.iter().rev() {
                    push(stack, parent, "values", PendingNode::Expr(value))?;
                }
            }
            ast::Expr::Constant(node) => {
                tree.add_child(parent, field, constant_label(&node.value))?;
            }
            ast::Expr::Attribute(node) => {
                let parent = tree.add_child(parent, field, "Attribute")?;
                push(
                    stack,
                    parent,
                    "value",
                    PendingNode::Expr(node.value.as_ref()),
                )?;
            }
            ast::Expr::Subscript(node) => {
                let parent = tree.add_child(parent, field, "Subscript")?;
                push(
                    stack,
                    parent,
                    "slice",
                    PendingNode::Expr(node.slice.as_ref()),
                )?;
                push(
                    stack,
                    parent,
                    "value",
                    PendingNode::Expr(node.value.as_ref()),
                )?;
            }
            ast::Expr::Starred(node) => {
                let parent = tree.add_child(parent, field, "Starred")?;
                push(
                    stack,
                    parent,
                    "value",
                    PendingNode::Expr(node.value.as_ref()),
                )?;
            }
            ast::Expr::Name(_) => {
                tree.add_child(parent, field, "Name")?;
            }
            ast::Expr::List(node) => {
                let parent = tree.add_child(parent, field, "List")?;
                for value in node.elts.iter().rev() {
                    push(stack, parent, "elts", PendingNode::Expr(value))?;
                }
            }
            ast::Expr::Tuple(node) => {
                let parent = tree.add_child(parent, field, "Tuple")?;
                for value in node.elts.iter().rev() {
                    push(stack, parent, "elts", PendingNode::Expr(value))?;
                }
            }
            ast::Expr::Slice(node) => {
                let parent = tree.add_child(parent, field, "Slice")?;
                if let Some(value) = node.step.as_deref() {
                    push(stack, parent, "step", PendingNode::Expr(value))?;
                }
                if let Some(value) = node.upper.as_deref() {
                    push(stack, parent, "upper", PendingNode::Expr(value))?;
                }
                if let Some(value) = node.lower.as_deref() {
                    push(stack, parent, "lower", PendingNode::Expr(value))?;
                }
            }
        },
        PendingNode::Pattern(node) => match node {
            ast::Pattern::MatchValue(node) => {
                let parent = tree.add_child(parent, field, "MatchValue")?;
                push(
                    stack,
                    parent,
                    "value",
                    PendingNode::Expr(node.value.as_ref()),
                )?;
            }
            ast::Pattern::MatchSingleton(node) => {
                let parent = tree.add_child(parent, field, "MatchSingleton")?;
                push(
                    stack,
                    parent,
                    "value",
                    PendingNode::Leaf(Cow::Borrowed(constant_label(
                        &node.value,
                    ))),
                )?;
            }
            ast::Pattern::MatchSequence(node) => {
                let parent = tree.add_child(parent, field, "MatchSequence")?;
                for value in node.patterns.iter().rev() {
                    push(
                        stack,
                        parent,
                        "patterns",
                        PendingNode::Pattern(value),
                    )?;
                }
            }
            ast::Pattern::MatchMapping(node) => {
                if node.keys.len() != node.patterns.len() {
                    return Err(AstError::InvalidTree);
                }
                let parent = tree.add_child(parent, field, "MatchMapping")?;
                if node.rest.is_some() {
                    push(
                        stack,
                        parent,
                        "rest",
                        PendingNode::Leaf(Cow::Borrowed("Identifier")),
                    )?;
                }
                for value in node.patterns.iter().rev() {
                    push(
                        stack,
                        parent,
                        "patterns",
                        PendingNode::Pattern(value),
                    )?;
                }
                for value in node.keys.iter().rev() {
                    push(stack, parent, "keys", PendingNode::Expr(value))?;
                }
            }
            ast::Pattern::MatchClass(node) => {
                if node.kwd_attrs.len() != node.kwd_patterns.len() {
                    return Err(AstError::InvalidTree);
                }
                let parent = tree.add_child(parent, field, "MatchClass")?;
                for value in node.kwd_patterns.iter().rev() {
                    push(
                        stack,
                        parent,
                        "kwd_patterns",
                        PendingNode::Pattern(value),
                    )?;
                }
                for _ in &node.kwd_attrs {
                    push(
                        stack,
                        parent,
                        "kwd_attrs",
                        PendingNode::Leaf(Cow::Borrowed("Identifier")),
                    )?;
                }
                for value in node.patterns.iter().rev() {
                    push(
                        stack,
                        parent,
                        "patterns",
                        PendingNode::Pattern(value),
                    )?;
                }
                push(
                    stack,
                    parent,
                    "cls",
                    PendingNode::Expr(node.cls.as_ref()),
                )?;
            }
            ast::Pattern::MatchStar(node) => {
                let parent = tree.add_child(parent, field, "MatchStar")?;
                if node.name.is_some() {
                    push(
                        stack,
                        parent,
                        "name",
                        PendingNode::Leaf(Cow::Borrowed("Identifier")),
                    )?;
                }
            }
            ast::Pattern::MatchAs(node) => {
                let parent = tree.add_child(parent, field, "MatchAs")?;
                if node.name.is_some() {
                    push(
                        stack,
                        parent,
                        "name",
                        PendingNode::Leaf(Cow::Borrowed("Identifier")),
                    )?;
                }
                if let Some(value) = node.pattern.as_deref() {
                    push(
                        stack,
                        parent,
                        "pattern",
                        PendingNode::Pattern(value),
                    )?;
                }
            }
            ast::Pattern::MatchOr(node) => {
                let parent = tree.add_child(parent, field, "MatchOr")?;
                for value in node.patterns.iter().rev() {
                    push(
                        stack,
                        parent,
                        "patterns",
                        PendingNode::Pattern(value),
                    )?;
                }
            }
        },
        PendingNode::TypeParam(node) => match node {
            ast::TypeParam::TypeVar(node) => {
                let parent = tree.add_child(parent, field, "TypeVar")?;
                if let Some(value) = node.bound.as_deref() {
                    push(stack, parent, "bound", PendingNode::Expr(value))?;
                }
            }
            ast::TypeParam::ParamSpec(_) => {
                tree.add_child(parent, field, "ParamSpec")?;
            }
            ast::TypeParam::TypeVarTuple(_) => {
                tree.add_child(parent, field, "TypeVarTuple")?;
            }
        },
        PendingNode::ExceptHandler(node) => match node {
            ast::ExceptHandler::ExceptHandler(node) => {
                let parent = tree.add_child(parent, field, "ExceptHandler")?;
                for value in node.body.iter().rev() {
                    push(stack, parent, "body", PendingNode::Stmt(value))?;
                }
                if node.name.is_some() {
                    push(
                        stack,
                        parent,
                        "name",
                        PendingNode::Leaf(Cow::Borrowed("Identifier")),
                    )?;
                }
                if let Some(value) = node.type_.as_deref() {
                    push(stack, parent, "type", PendingNode::Expr(value))?;
                }
            }
        },
        PendingNode::Arguments(node) => {
            let parent = tree.add_child(parent, field, "Arguments")?;
            if let Some(value) = node.kwarg.as_deref() {
                push(stack, parent, "kwarg", PendingNode::Arg(value))?;
            }
            for value in node.kwonlyargs.iter().rev() {
                push(
                    stack,
                    parent,
                    "kwonlyargs",
                    PendingNode::ArgWithDefault(value),
                )?;
            }
            if let Some(value) = node.vararg.as_deref() {
                push(stack, parent, "vararg", PendingNode::Arg(value))?;
            }
            for value in node.args.iter().rev() {
                push(
                    stack,
                    parent,
                    "args",
                    PendingNode::ArgWithDefault(value),
                )?;
            }
            for value in node.posonlyargs.iter().rev() {
                push(
                    stack,
                    parent,
                    "posonlyargs",
                    PendingNode::ArgWithDefault(value),
                )?;
            }
        }
        PendingNode::ArgWithDefault(node) => {
            let parent = tree.add_child(parent, field, "ArgWithDefault")?;
            if let Some(value) = node.default.as_deref() {
                push(stack, parent, "default", PendingNode::Expr(value))?;
            }
            push(stack, parent, "def", PendingNode::Arg(&node.def))?;
        }
        PendingNode::Arg(node) => {
            let parent = tree.add_child(parent, field, "Arg")?;
            if let Some(value) = node.annotation.as_deref() {
                push(stack, parent, "annotation", PendingNode::Expr(value))?;
            }
        }
        PendingNode::Keyword(node) => {
            let parent = tree.add_child(parent, field, "Keyword")?;
            push(stack, parent, "value", PendingNode::Expr(&node.value))?;
            if node.arg.is_some() {
                push(
                    stack,
                    parent,
                    "arg",
                    PendingNode::Leaf(Cow::Borrowed("Identifier")),
                )?;
            }
        }
        PendingNode::Alias(node) => {
            let parent = tree.add_child(parent, field, "Alias")?;
            if node.asname.is_some() {
                push(
                    stack,
                    parent,
                    "asname",
                    PendingNode::Leaf(Cow::Borrowed("Identifier")),
                )?;
            }
        }
        PendingNode::WithItem(node) => {
            let parent = tree.add_child(parent, field, "WithItem")?;
            if let Some(value) = node.optional_vars.as_deref() {
                push(stack, parent, "optional_vars", PendingNode::Expr(value))?;
            }
            push(
                stack,
                parent,
                "context_expr",
                PendingNode::Expr(&node.context_expr),
            )?;
        }
        PendingNode::MatchCase(node) => {
            let parent = tree.add_child(parent, field, "MatchCase")?;
            for value in node.body.iter().rev() {
                push(stack, parent, "body", PendingNode::Stmt(value))?;
            }
            if let Some(value) = node.guard.as_deref() {
                push(stack, parent, "guard", PendingNode::Expr(value))?;
            }
            push(
                stack,
                parent,
                "pattern",
                PendingNode::Pattern(&node.pattern),
            )?;
        }
        PendingNode::Comprehension(node) => {
            let parent = tree.add_child(parent, field, "Comprehension")?;
            let label = if node.is_async { "Async" } else { "Sync" };
            push(
                stack,
                parent,
                "is_async",
                PendingNode::Leaf(Cow::Borrowed(label)),
            )?;
            for value in node.ifs.iter().rev() {
                push(stack, parent, "ifs", PendingNode::Expr(value))?;
            }
            push(stack, parent, "iter", PendingNode::Expr(&node.iter))?;
            push(stack, parent, "target", PendingNode::Expr(&node.target))?;
        }
        PendingNode::Operator(node) => {
            let label = match node {
                ast::Operator::Add => "Add",
                ast::Operator::Sub => "Sub",
                ast::Operator::Mult => "Mult",
                ast::Operator::MatMult => "MatMult",
                ast::Operator::Div => "Div",
                ast::Operator::Mod => "Mod",
                ast::Operator::Pow => "Pow",
                ast::Operator::LShift => "LShift",
                ast::Operator::RShift => "RShift",
                ast::Operator::BitOr => "BitOr",
                ast::Operator::BitXor => "BitXor",
                ast::Operator::BitAnd => "BitAnd",
                ast::Operator::FloorDiv => "FloorDiv",
            };
            tree.add_child(parent, field, label)?;
        }
        PendingNode::BoolOp(node) => {
            let label = match node {
                ast::BoolOp::And => "And",
                ast::BoolOp::Or => "Or",
            };
            tree.add_child(parent, field, label)?;
        }
        PendingNode::UnaryOp(node) => {
            let label = match node {
                ast::UnaryOp::Invert => "Invert",
                ast::UnaryOp::Not => "Not",
                ast::UnaryOp::UAdd => "UAdd",
                ast::UnaryOp::USub => "USub",
            };
            tree.add_child(parent, field, label)?;
        }
        PendingNode::CmpOp(node) => {
            let label = match node {
                ast::CmpOp::Eq => "Eq",
                ast::CmpOp::NotEq => "NotEq",
                ast::CmpOp::Lt => "Lt",
                ast::CmpOp::LtE => "LtE",
                ast::CmpOp::Gt => "Gt",
                ast::CmpOp::GtE => "GtE",
                ast::CmpOp::Is => "Is",
                ast::CmpOp::IsNot => "IsNot",
                ast::CmpOp::In => "In",
                ast::CmpOp::NotIn => "NotIn",
            };
            tree.add_child(parent, field, label)?;
        }
        PendingNode::Leaf(label) => {
            tree.add_child(parent, field, label)?;
        }
    }
    Ok(())
}

#[doc = "Projects a nonempty RustPython module into its AST-01 canonical tree."]
pub fn project_suite(suite: &ast::Suite) -> AstResult<CanonicalTree> {
    if suite.is_empty() {
        return Err(AstError::EmptyModule);
    }

    let mut tree = CanonicalTree::try_new()?;
    let mut stack = Vec::new();

    for statement in suite.iter().rev() {
        push(
            &mut stack,
            tree.root(),
            "body",
            PendingNode::Stmt(statement),
        )?;
    }

    while let Some(item) = stack.pop() {
        visit(&mut tree, &mut stack, item)?;
    }

    Ok(tree)
}
