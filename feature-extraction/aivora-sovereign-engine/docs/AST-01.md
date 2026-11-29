# AST-01 — Canonical Structural Specification

## 1. Identity

- Specification ID: AST-01
- Parser: rustpython-parser 0.4.0
- AST definitions: rustpython-ast 0.4.0
- Fingerprint algorithm: SHA-256
- Numerical representation: IEEE 754 binary64
- Feature parity tolerance: 1e-12

## 2. Input contract

Source code is interpreted as UTF-8 Python source.

Parsing uses RustPython module syntax without executing source code.

Empty sources, empty modules, invalid syntax and oversized inputs
are rejected through typed errors.

The maximum source size is 65536 bytes.

## 3. Canonical projection

The canonical representation is a rooted, ordered and field-labelled tree.

The root label is Module and its depth is zero.

Every supported statement, expression, pattern, type parameter and
auxiliary syntactic structure has an explicit projection rule.

Grammatical field order and list element order are preserved.

Operators are represented as explicit nodes.

Source ranges, comments, type comments, type ignores and expression
contexts are excluded.

Mandatory scalar identifier values are omitted when their enclosing
node already represents their syntactic role.

Present optional identifiers produce Identifier nodes.

Identifier lists produce one Identifier node per element.

Absent optional scalar and AST fields produce no node, except for
missing dictionary keys.

## 4. Constant normalization

Constant values are replaced by the following type labels:

- Constant:None
- Constant:Bool
- Constant:Str
- Constant:Bytes
- Constant:Int
- Constant:Tuple
- Constant:Float
- Constant:Complex
- Constant:Ellipsis

Constant kinds and original literal values are excluded.

MatchSingleton retains its node label and contains a normalized
constant child under the value field.

## 5. Special structures

RustPython Arguments and ArgWithDefault are retained directly.

Argument categories and their original order are preserved.

Default expressions remain associated with their corresponding arguments.

Dictionary keys and values retain their original list order.

Missing dictionary keys produce MissingKey nodes in their original
positions within the keys field.

Comprehension nodes contain target, iter, ifs and is_async fields.

The is_async field produces either Async or Sync.

AnnAssign.simple produces either Simple or NonSimple.

FormattedValue.conversion preserves its conversion category through
an explicit synthetic node.

ImportFrom.level produces ImportLevel:Absent when absent and
ImportLevel:N when present, where N is the unsigned decimal value.

Try and TryStar remain distinct node labels.

All synthetic nodes participate in general structural measurements.

## 6. Subtree fingerprints

Each rooted subtree is hashed exactly once in postorder.

The serialization consists of:

1. ASCII domain tag AST-01 followed by one zero byte.
2. Node label byte length as unsigned 32-bit little-endian.
3. Node label encoded as UTF-8.
4. Child count as unsigned 32-bit little-endian.
5. For each child in order:
   - Field label byte length as unsigned 32-bit little-endian.
   - Field label encoded as UTF-8.
   - Child subtree hash as 32 raw bytes.

Persistent fingerprints must not depend on randomized hash functions,
memory addresses or platform-native integer byte order.

## 7. Structural distributions

Node histograms count canonical node labels.

Edge histograms count parent label, field label and child label tuples.

Path histograms count descending paths of exactly three nodes,
including both intervening field labels.

Depth histograms count nodes at each depth.

Subtree sets contain all unique rooted subtree fingerprints.

Local signatures contain the node label and its ordered immediate
field-label and child-label pairs.

Branch signatures include If, IfExp, Match, Try, TryStar and
ExceptHandler nodes.

Loop signatures include For, AsyncFor, While and Comprehension nodes.

Operator histograms include all explicit variants of Operator,
BoolOp, UnaryOp and CmpOp.

Synthetic nodes are not classified as operators.

## 8. Numerical conventions

Cosine similarity returns zero when either histogram has zero norm.

Jaccard similarity returns one when both sets are empty.

Normalized count difference is the absolute difference divided by
the maximum of one and both input counts.

All features are finite binary64 values within the interval [0, 1].

Structural similarity does not establish behavioral equivalence.

## 9. Resource policy

Initial proposed limits:

- Maximum source size: 65536 bytes.
- Maximum canonical node count: 65536.
- Maximum canonical depth: 256.
- Operational pair timeout: 1000 milliseconds.
- Extraction worker memory budget: 512 MiB.

Depth and node limits must be enforced during canonical projection.

Post-parse checks do not protect against every parser recursion failure.

Hard timeouts and process memory limits require external supervision.

Operational limits remain subject to validation before dataset freeze.

Resource failures must never produce fabricated feature vectors.

## 10. Version control

The ordered projection catalog accompanies this specification.

Unsupported variants must not silently map to a generic fallback.

Changes affecting structural measurements or fingerprints require
explicit specification versioning.

Status: implementation specification; experimental validation pending.

## 11. Projection rule semantics

The generated projection catalog records field-level decisions for
the pinned RustPython AST definitions.

Canonical labels are case-sensitive UTF-8 strings.

Statement, expression, pattern and type parameter wrappers do not
produce additional nodes.

The Module root represents module-mode parsing.

The child rule projects one AST child under the original field name.

The optional_child rule projects a child only when present.

The child_list rule projects every child in original list order.

The optional_identifier rule produces an Identifier leaf only when
the identifier is present.

The identifier_list rule produces one Identifier leaf per element.

The ignore_identifier rule discards a mandatory scalar identifier.

The constant_label rule replaces the enclosing Constant expression
label with its normalized constant type label.

The constant_child rule produces a normalized constant leaf.

The optional_list_with_missing_key rule preserves every dictionary
key position, replacing absent keys with MissingKey leaves.

Operator and operator_list rules produce explicit operator leaves.

The conversion_flag rule produces Conversion:None, Conversion:Str,
Conversion:Ascii or Conversion:Repr.

The async_flag rule produces Async or Sync.

The simple_flag rule produces Simple or NonSimple.

The import_level rule produces ImportLevel:Absent or ImportLevel:N.

N is represented in unsigned decimal notation without leading zeros.

The Rust field type_ is projected under the canonical field type.

No synthetic list containers are introduced.

Empty lists produce no child nodes.

PythonArguments is excluded because module parsing uses Arguments.

Interactive, Expression and FunctionType module modes are excluded.

TypeIgnore structures are excluded as comment-derived metadata.

Constant:Tuple is represented as a normalized leaf without
preserving its internal literal values.

The projection catalog is generated during development only.
The runtime implementation must not depend on Python.
