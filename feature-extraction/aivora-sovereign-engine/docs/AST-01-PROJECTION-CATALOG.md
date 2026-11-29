# AST-01 — Canonical Projection Catalog

Parser: rustpython-parser 0.4.0.

AST definitions: rustpython-ast 0.4.0.

Upstream source SHA-256: `4fba18cd0c58cf765cd5d8df754add33c317c029855586dbcc6a2ff749bcae7a`

Fields are evaluated in upstream declaration order.
Ignored fields do not generate canonical nodes.

## ModModule

Canonical label: `Module`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `OptionalRange<R>` | `ignore` |
| `body` | `Vec<Stmt<R>>` | `child_list` |
| `type_ignores` | `Vec<TypeIgnore<R>>` | `ignore` |

## StmtFunctionDef

Canonical label: `FunctionDef`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `name` | `Identifier` | `ignore_identifier` |
| `args` | `Box<Arguments<R>>` | `child` |
| `body` | `Vec<Stmt<R>>` | `child_list` |
| `decorator_list` | `Vec<Expr<R>>` | `child_list` |
| `returns` | `Option<Box<Expr<R>>>` | `optional_child` |
| `type_comment` | `Option<String>` | `ignore` |
| `type_params` | `Vec<TypeParam<R>>` | `child_list` |

## StmtAsyncFunctionDef

Canonical label: `AsyncFunctionDef`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `name` | `Identifier` | `ignore_identifier` |
| `args` | `Box<Arguments<R>>` | `child` |
| `body` | `Vec<Stmt<R>>` | `child_list` |
| `decorator_list` | `Vec<Expr<R>>` | `child_list` |
| `returns` | `Option<Box<Expr<R>>>` | `optional_child` |
| `type_comment` | `Option<String>` | `ignore` |
| `type_params` | `Vec<TypeParam<R>>` | `child_list` |

## StmtClassDef

Canonical label: `ClassDef`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `name` | `Identifier` | `ignore_identifier` |
| `bases` | `Vec<Expr<R>>` | `child_list` |
| `keywords` | `Vec<Keyword<R>>` | `child_list` |
| `body` | `Vec<Stmt<R>>` | `child_list` |
| `decorator_list` | `Vec<Expr<R>>` | `child_list` |
| `type_params` | `Vec<TypeParam<R>>` | `child_list` |

## StmtReturn

Canonical label: `Return`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `value` | `Option<Box<Expr<R>>>` | `optional_child` |

## StmtDelete

Canonical label: `Delete`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `targets` | `Vec<Expr<R>>` | `child_list` |

## StmtAssign

Canonical label: `Assign`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `targets` | `Vec<Expr<R>>` | `child_list` |
| `value` | `Box<Expr<R>>` | `child` |
| `type_comment` | `Option<String>` | `ignore` |

## StmtTypeAlias

Canonical label: `TypeAlias`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `name` | `Box<Expr<R>>` | `child` |
| `type_params` | `Vec<TypeParam<R>>` | `child_list` |
| `value` | `Box<Expr<R>>` | `child` |

## StmtAugAssign

Canonical label: `AugAssign`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `target` | `Box<Expr<R>>` | `child` |
| `op` | `Operator` | `operator` |
| `value` | `Box<Expr<R>>` | `child` |

## StmtAnnAssign

Canonical label: `AnnAssign`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `target` | `Box<Expr<R>>` | `child` |
| `annotation` | `Box<Expr<R>>` | `child` |
| `value` | `Option<Box<Expr<R>>>` | `optional_child` |
| `simple` | `bool` | `simple_flag` |

## StmtFor

Canonical label: `For`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `target` | `Box<Expr<R>>` | `child` |
| `iter` | `Box<Expr<R>>` | `child` |
| `body` | `Vec<Stmt<R>>` | `child_list` |
| `orelse` | `Vec<Stmt<R>>` | `child_list` |
| `type_comment` | `Option<String>` | `ignore` |

## StmtAsyncFor

Canonical label: `AsyncFor`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `target` | `Box<Expr<R>>` | `child` |
| `iter` | `Box<Expr<R>>` | `child` |
| `body` | `Vec<Stmt<R>>` | `child_list` |
| `orelse` | `Vec<Stmt<R>>` | `child_list` |
| `type_comment` | `Option<String>` | `ignore` |

## StmtWhile

Canonical label: `While`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `test` | `Box<Expr<R>>` | `child` |
| `body` | `Vec<Stmt<R>>` | `child_list` |
| `orelse` | `Vec<Stmt<R>>` | `child_list` |

## StmtIf

Canonical label: `If`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `test` | `Box<Expr<R>>` | `child` |
| `body` | `Vec<Stmt<R>>` | `child_list` |
| `orelse` | `Vec<Stmt<R>>` | `child_list` |

## StmtWith

Canonical label: `With`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `items` | `Vec<WithItem<R>>` | `child_list` |
| `body` | `Vec<Stmt<R>>` | `child_list` |
| `type_comment` | `Option<String>` | `ignore` |

## StmtAsyncWith

Canonical label: `AsyncWith`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `items` | `Vec<WithItem<R>>` | `child_list` |
| `body` | `Vec<Stmt<R>>` | `child_list` |
| `type_comment` | `Option<String>` | `ignore` |

## StmtMatch

Canonical label: `Match`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `subject` | `Box<Expr<R>>` | `child` |
| `cases` | `Vec<MatchCase<R>>` | `child_list` |

## StmtRaise

Canonical label: `Raise`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `exc` | `Option<Box<Expr<R>>>` | `optional_child` |
| `cause` | `Option<Box<Expr<R>>>` | `optional_child` |

## StmtTry

Canonical label: `Try`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `body` | `Vec<Stmt<R>>` | `child_list` |
| `handlers` | `Vec<ExceptHandler<R>>` | `child_list` |
| `orelse` | `Vec<Stmt<R>>` | `child_list` |
| `finalbody` | `Vec<Stmt<R>>` | `child_list` |

## StmtTryStar

Canonical label: `TryStar`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `body` | `Vec<Stmt<R>>` | `child_list` |
| `handlers` | `Vec<ExceptHandler<R>>` | `child_list` |
| `orelse` | `Vec<Stmt<R>>` | `child_list` |
| `finalbody` | `Vec<Stmt<R>>` | `child_list` |

## StmtAssert

Canonical label: `Assert`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `test` | `Box<Expr<R>>` | `child` |
| `msg` | `Option<Box<Expr<R>>>` | `optional_child` |

## StmtImport

Canonical label: `Import`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `names` | `Vec<Alias<R>>` | `child_list` |

## StmtImportFrom

Canonical label: `ImportFrom`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `module` | `Option<Identifier>` | `optional_identifier` |
| `names` | `Vec<Alias<R>>` | `child_list` |
| `level` | `Option<Int>` | `import_level` |

## StmtGlobal

Canonical label: `Global`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `names` | `Vec<Identifier>` | `identifier_list` |

## StmtNonlocal

Canonical label: `Nonlocal`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `names` | `Vec<Identifier>` | `identifier_list` |

## StmtExpr

Canonical label: `Expr`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `value` | `Box<Expr<R>>` | `child` |

## StmtPass

Canonical label: `Pass`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |

## StmtBreak

Canonical label: `Break`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |

## StmtContinue

Canonical label: `Continue`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |

## ExprBoolOp

Canonical label: `BoolOp`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `op` | `BoolOp` | `operator` |
| `values` | `Vec<Expr<R>>` | `child_list` |

## ExprNamedExpr

Canonical label: `NamedExpr`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `target` | `Box<Expr<R>>` | `child` |
| `value` | `Box<Expr<R>>` | `child` |

## ExprBinOp

Canonical label: `BinOp`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `left` | `Box<Expr<R>>` | `child` |
| `op` | `Operator` | `operator` |
| `right` | `Box<Expr<R>>` | `child` |

## ExprUnaryOp

Canonical label: `UnaryOp`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `op` | `UnaryOp` | `operator` |
| `operand` | `Box<Expr<R>>` | `child` |

## ExprLambda

Canonical label: `Lambda`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `args` | `Box<Arguments<R>>` | `child` |
| `body` | `Box<Expr<R>>` | `child` |

## ExprIfExp

Canonical label: `IfExp`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `test` | `Box<Expr<R>>` | `child` |
| `body` | `Box<Expr<R>>` | `child` |
| `orelse` | `Box<Expr<R>>` | `child` |

## ExprDict

Canonical label: `Dict`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `keys` | `Vec<Option<Expr<R>>>` | `optional_list_with_missing_key` |
| `values` | `Vec<Expr<R>>` | `child_list` |

## ExprSet

Canonical label: `Set`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `elts` | `Vec<Expr<R>>` | `child_list` |

## ExprListComp

Canonical label: `ListComp`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `elt` | `Box<Expr<R>>` | `child` |
| `generators` | `Vec<Comprehension<R>>` | `child_list` |

## ExprSetComp

Canonical label: `SetComp`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `elt` | `Box<Expr<R>>` | `child` |
| `generators` | `Vec<Comprehension<R>>` | `child_list` |

## ExprDictComp

Canonical label: `DictComp`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `key` | `Box<Expr<R>>` | `child` |
| `value` | `Box<Expr<R>>` | `child` |
| `generators` | `Vec<Comprehension<R>>` | `child_list` |

## ExprGeneratorExp

Canonical label: `GeneratorExp`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `elt` | `Box<Expr<R>>` | `child` |
| `generators` | `Vec<Comprehension<R>>` | `child_list` |

## ExprAwait

Canonical label: `Await`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `value` | `Box<Expr<R>>` | `child` |

## ExprYield

Canonical label: `Yield`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `value` | `Option<Box<Expr<R>>>` | `optional_child` |

## ExprYieldFrom

Canonical label: `YieldFrom`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `value` | `Box<Expr<R>>` | `child` |

## ExprCompare

Canonical label: `Compare`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `left` | `Box<Expr<R>>` | `child` |
| `ops` | `Vec<CmpOp>` | `operator_list` |
| `comparators` | `Vec<Expr<R>>` | `child_list` |

## ExprCall

Canonical label: `Call`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `func` | `Box<Expr<R>>` | `child` |
| `args` | `Vec<Expr<R>>` | `child_list` |
| `keywords` | `Vec<Keyword<R>>` | `child_list` |

## ExprFormattedValue

Canonical label: `FormattedValue`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `value` | `Box<Expr<R>>` | `child` |
| `conversion` | `ConversionFlag` | `conversion_flag` |
| `format_spec` | `Option<Box<Expr<R>>>` | `optional_child` |

## ExprJoinedStr

Canonical label: `JoinedStr`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `values` | `Vec<Expr<R>>` | `child_list` |

## ExprConstant

Canonical label: `Constant:<type>`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `value` | `Constant` | `constant_label` |
| `kind` | `Option<String>` | `ignore` |

## ExprAttribute

Canonical label: `Attribute`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `value` | `Box<Expr<R>>` | `child` |
| `attr` | `Identifier` | `ignore_identifier` |
| `ctx` | `ExprContext` | `ignore` |

## ExprSubscript

Canonical label: `Subscript`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `value` | `Box<Expr<R>>` | `child` |
| `slice` | `Box<Expr<R>>` | `child` |
| `ctx` | `ExprContext` | `ignore` |

## ExprStarred

Canonical label: `Starred`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `value` | `Box<Expr<R>>` | `child` |
| `ctx` | `ExprContext` | `ignore` |

## ExprName

Canonical label: `Name`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `id` | `Identifier` | `ignore_identifier` |
| `ctx` | `ExprContext` | `ignore` |

## ExprList

Canonical label: `List`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `elts` | `Vec<Expr<R>>` | `child_list` |
| `ctx` | `ExprContext` | `ignore` |

## ExprTuple

Canonical label: `Tuple`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `elts` | `Vec<Expr<R>>` | `child_list` |
| `ctx` | `ExprContext` | `ignore` |

## ExprSlice

Canonical label: `Slice`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `lower` | `Option<Box<Expr<R>>>` | `optional_child` |
| `upper` | `Option<Box<Expr<R>>>` | `optional_child` |
| `step` | `Option<Box<Expr<R>>>` | `optional_child` |

## Comprehension

Canonical label: `Comprehension`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `OptionalRange<R>` | `ignore` |
| `target` | `Expr<R>` | `child` |
| `iter` | `Expr<R>` | `child` |
| `ifs` | `Vec<Expr<R>>` | `child_list` |
| `is_async` | `bool` | `async_flag` |

## ExceptHandlerExceptHandler

Canonical label: `ExceptHandler`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `type` | `Option<Box<Expr<R>>>` | `optional_child` |
| `name` | `Option<Identifier>` | `optional_identifier` |
| `body` | `Vec<Stmt<R>>` | `child_list` |

## Arg

Canonical label: `Arg`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `arg` | `Identifier` | `ignore_identifier` |
| `annotation` | `Option<Box<Expr<R>>>` | `optional_child` |
| `type_comment` | `Option<String>` | `ignore` |

## Keyword

Canonical label: `Keyword`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `arg` | `Option<Identifier>` | `optional_identifier` |
| `value` | `Expr<R>` | `child` |

## Alias

Canonical label: `Alias`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `name` | `Identifier` | `ignore_identifier` |
| `asname` | `Option<Identifier>` | `optional_identifier` |

## WithItem

Canonical label: `WithItem`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `OptionalRange<R>` | `ignore` |
| `context_expr` | `Expr<R>` | `child` |
| `optional_vars` | `Option<Box<Expr<R>>>` | `optional_child` |

## MatchCase

Canonical label: `MatchCase`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `OptionalRange<R>` | `ignore` |
| `pattern` | `Pattern<R>` | `child` |
| `guard` | `Option<Box<Expr<R>>>` | `optional_child` |
| `body` | `Vec<Stmt<R>>` | `child_list` |

## PatternMatchValue

Canonical label: `MatchValue`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `value` | `Box<Expr<R>>` | `child` |

## PatternMatchSingleton

Canonical label: `MatchSingleton`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `value` | `Constant` | `constant_child` |

## PatternMatchSequence

Canonical label: `MatchSequence`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `patterns` | `Vec<Pattern<R>>` | `child_list` |

## PatternMatchMapping

Canonical label: `MatchMapping`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `keys` | `Vec<Expr<R>>` | `child_list` |
| `patterns` | `Vec<Pattern<R>>` | `child_list` |
| `rest` | `Option<Identifier>` | `optional_identifier` |

## PatternMatchClass

Canonical label: `MatchClass`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `cls` | `Box<Expr<R>>` | `child` |
| `patterns` | `Vec<Pattern<R>>` | `child_list` |
| `kwd_attrs` | `Vec<Identifier>` | `identifier_list` |
| `kwd_patterns` | `Vec<Pattern<R>>` | `child_list` |

## PatternMatchStar

Canonical label: `MatchStar`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `name` | `Option<Identifier>` | `optional_identifier` |

## PatternMatchAs

Canonical label: `MatchAs`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `pattern` | `Option<Box<Pattern<R>>>` | `optional_child` |
| `name` | `Option<Identifier>` | `optional_identifier` |

## PatternMatchOr

Canonical label: `MatchOr`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `patterns` | `Vec<Pattern<R>>` | `child_list` |

## TypeParamTypeVar

Canonical label: `TypeVar`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `name` | `Identifier` | `ignore_identifier` |
| `bound` | `Option<Box<Expr<R>>>` | `optional_child` |

## TypeParamParamSpec

Canonical label: `ParamSpec`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `name` | `Identifier` | `ignore_identifier` |

## TypeParamTypeVarTuple

Canonical label: `TypeVarTuple`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `R` | `ignore` |
| `name` | `Identifier` | `ignore_identifier` |

## Arguments

Canonical label: `Arguments`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `OptionalRange<R>` | `ignore` |
| `posonlyargs` | `Vec<ArgWithDefault<R>>` | `child_list` |
| `args` | `Vec<ArgWithDefault<R>>` | `child_list` |
| `vararg` | `Option<Box<Arg<R>>>` | `optional_child` |
| `kwonlyargs` | `Vec<ArgWithDefault<R>>` | `child_list` |
| `kwarg` | `Option<Box<Arg<R>>>` | `optional_child` |

## ArgWithDefault

Canonical label: `ArgWithDefault`

| Field | Upstream type | Projection rule |
|---|---|---|
| `range` | `OptionalRange<R>` | `ignore` |
| `def` | `Arg<R>` | `child` |
| `default` | `Option<Box<Expr<R>>>` | `optional_child` |

## Explicit operator labels

- BoolOp: `And`, `Or`
- Operator: `Add`, `Sub`, `Mult`, `MatMult`, `Div`, `Mod`, `Pow`, `LShift`, `RShift`, `BitOr`, `BitXor`, `BitAnd`, `FloorDiv`
- UnaryOp: `Invert`, `Not`, `UAdd`, `USub`
- CmpOp: `Eq`, `NotEq`, `Lt`, `LtE`, `Gt`, `GtE`, `Is`, `IsNot`, `In`, `NotIn`

## Explicit constant labels

- `Constant:None`
- `Constant:Bool`
- `Constant:Str`
- `Constant:Bytes`
- `Constant:Int`
- `Constant:Tuple`
- `Constant:Float`
- `Constant:Complex`
- `Constant:Ellipsis`

## Synthetic labels

- `Identifier`
- `MissingKey`
- `Async`
- `Sync`
- `Simple`
- `NonSimple`
- `Conversion:None`
- `Conversion:Str`
- `Conversion:Ascii`
- `Conversion:Repr`
- `ImportLevel:Absent`
- `ImportLevel:N`

## Excluded upstream structures

- `ModExpression`
- `ModFunctionType`
- `ModInteractive`
- `PythonArguments`
- `TypeIgnoreTypeIgnore`
