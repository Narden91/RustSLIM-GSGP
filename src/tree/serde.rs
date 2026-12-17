use super::ExprNode;
use crate::types::{FunctionOp, Result, SlimError};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Maximum number of prefix expression tokens accepted when deserializing an [`ExprNode`].
///
/// Prevents OOM denial-of-service from hostile JSON payloads while comfortably supporting
/// arbitrarily deep trees (e.g. depth-5,000+ GP trees use ~10,000 tokens).
pub(crate) const MAX_EXPR_TOKENS: usize = 4_000_000;

#[derive(Debug, Serialize, Deserialize)]
enum ExprToken {
    Terminal(usize),
    Constant(f64),
    Binary(FunctionOp),
}

#[derive(Debug, Serialize)]
struct FlatExpr(Vec<ExprToken>);

impl<'de> Deserialize<'de> for FlatExpr {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserialize_flat_with_limit(deserializer, MAX_EXPR_TOKENS)
    }
}

fn deserialize_flat_with_limit<'de, D: Deserializer<'de>>(
    deserializer: D,
    max_tokens: usize,
) -> std::result::Result<FlatExpr, D::Error> {
    struct FlatExprVisitor {
        max_tokens: usize,
    }

    impl<'de> serde::de::Visitor<'de> for FlatExprVisitor {
        type Value = FlatExpr;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                f,
                "a sequence of at most {} expression tokens",
                self.max_tokens
            )
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let hint = seq.size_hint().unwrap_or(0).min(1024).min(self.max_tokens);
            let mut tokens = Vec::with_capacity(hint);
            while let Some(token) = seq.next_element::<ExprToken>()? {
                if tokens.len() >= self.max_tokens {
                    return Err(serde::de::Error::custom(format!(
                        "expression token stream exceeds maximum of {} tokens",
                        self.max_tokens
                    )));
                }
                if let ExprToken::Constant(c) = token {
                    if !c.is_finite() {
                        return Err(serde::de::Error::custom(format!(
                            "non-finite expression constant {c} is not allowed"
                        )));
                    }
                }
                tokens.push(token);
            }
            Ok(FlatExpr(tokens))
        }
    }

    deserializer.deserialize_seq(FlatExprVisitor { max_tokens })
}

impl ExprNode {
    fn to_flat(&self) -> Result<FlatExpr> {
        let mut tokens = Vec::new();
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            match node {
                Self::Terminal(idx) => tokens.push(ExprToken::Terminal(*idx)),
                Self::Constant(c) => {
                    if !c.is_finite() {
                        return Err(SlimError::Serialization(format!(
                            "cannot serialize non-finite expression constant {c}"
                        )));
                    }
                    tokens.push(ExprToken::Constant(*c));
                }
                Self::Binary { op, left, right } => {
                    tokens.push(ExprToken::Binary(*op));
                    stack.push(right);
                    stack.push(left);
                }
            }
        }
        Ok(FlatExpr(tokens))
    }
}

fn try_from_flat_with_limit(flat: FlatExpr, max_tokens: usize) -> Result<ExprNode> {
    if flat.0.is_empty() {
        return Err(SlimError::Serialization(
            "empty expression token stream".into(),
        ));
    }
    if flat.0.len() > max_tokens {
        return Err(SlimError::Serialization(format!(
            "expression token stream length {} exceeds maximum of {max_tokens} tokens",
            flat.0.len()
        )));
    }

    let mut stack: Vec<ExprNode> = Vec::new();
    for token in flat.0.into_iter().rev() {
        match token {
            ExprToken::Terminal(idx) => stack.push(ExprNode::Terminal(idx)),
            ExprToken::Constant(c) => {
                if !c.is_finite() {
                    return Err(SlimError::Serialization(format!(
                        "non-finite expression constant {c} is not allowed"
                    )));
                }
                stack.push(ExprNode::Constant(c));
            }
            ExprToken::Binary(op) => {
                let left = stack.pop().ok_or_else(|| {
                    SlimError::Serialization(
                        "truncated binary expression: missing left operand".into(),
                    )
                })?;
                let right = stack.pop().ok_or_else(|| {
                    SlimError::Serialization(
                        "truncated binary expression: missing right operand".into(),
                    )
                })?;
                stack.push(ExprNode::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                });
            }
        }
    }

    if stack.len() != 1 {
        return Err(SlimError::Serialization(format!(
            "trailing unconsumed tokens in expression stream ({} roots remaining)",
            stack.len()
        )));
    }

    Ok(stack.pop().expect("verified single root on stack"))
}

impl TryFrom<FlatExpr> for ExprNode {
    type Error = SlimError;

    fn try_from(flat: FlatExpr) -> Result<Self> {
        try_from_flat_with_limit(flat, MAX_EXPR_TOKENS)
    }
}

impl Serialize for ExprNode {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let flat = self.to_flat().map_err(serde::ser::Error::custom)?;
        flat.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ExprNode {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let flat = FlatExpr::deserialize(deserializer)?;
        Self::try_from(flat).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::test_helpers::bin;
    use crate::types::Matrix;

    #[test]
    fn serde_json_roundtrip_and_deep_trees() {
        let tree = bin(
            FunctionOp::Divide,
            bin(
                FunctionOp::Add,
                ExprNode::Terminal(0),
                ExprNode::Constant(2.5),
            ),
            bin(
                FunctionOp::Subtract,
                ExprNode::Terminal(1),
                ExprNode::Constant(-1.0),
            ),
        );
        let json = serde_json::to_string(&tree).unwrap();
        let decoded: ExprNode = serde_json::from_str(&json).unwrap();
        assert_eq!(tree, decoded);

        // Depth-250 left-leaning and right-leaning trees exceed serde_json's default 128 nesting limit.
        let mut left_deep = ExprNode::Terminal(0);
        for i in 1..250usize {
            let op = match i % 4 {
                0 => FunctionOp::Add,
                1 => FunctionOp::Subtract,
                2 => FunctionOp::Multiply,
                _ => FunctionOp::Divide,
            };
            left_deep = bin(op, left_deep, ExprNode::Constant(i as f64));
        }
        assert_eq!(left_deep.depth(), 250);
        let left_json = serde_json::to_string(&left_deep).unwrap();
        let left_decoded: ExprNode = serde_json::from_str(&left_json).unwrap();
        assert_eq!(left_decoded, left_deep);

        let mut right_deep = ExprNode::Terminal(1);
        for i in 1..250usize {
            right_deep = bin(FunctionOp::Add, ExprNode::Constant(i as f64), right_deep);
        }
        assert_eq!(right_deep.depth(), 250);
        let right_json = serde_json::to_string(&right_deep).unwrap();
        let right_decoded: ExprNode = serde_json::from_str(&right_json).unwrap();
        assert_eq!(right_decoded, right_deep);

        // Depth-5000 tree serializes, deserializes, clones, compares, queries metadata, evaluates,
        // and drops iteratively without stack overflow.
        let mut ultra_deep = ExprNode::Terminal(0);
        for _ in 1..5000 {
            ultra_deep = bin(FunctionOp::Add, ultra_deep, ExprNode::Constant(1.0));
        }
        let ultra_json = serde_json::to_string(&ultra_deep).unwrap();
        let ultra_decoded: ExprNode = serde_json::from_str(&ultra_json).unwrap();
        assert_eq!(ultra_decoded.depth(), 5000);
        assert_eq!(ultra_decoded.node_count(), 9999);
        assert_eq!(ultra_decoded, ultra_deep);
        let ultra_cloned = ultra_decoded.clone();
        assert_eq!(ultra_cloned, ultra_deep);
        let x = Matrix::from_rows(&[vec![1.0], vec![2.5]]).unwrap();
        assert_eq!(ultra_decoded.eval(&x).unwrap(), vec![5000.0, 5001.5]);
        assert_eq!(serde_json::to_string(&ultra_decoded).unwrap(), ultra_json);
        drop(ultra_cloned);
        drop(ultra_decoded);
        drop(ultra_deep);
    }

    #[test]
    fn serde_rejects_malformed_non_finite_and_oversized_token_streams() {
        let malformed = [
            "[]",
            r#"[{"Binary":"Add"}]"#,
            r#"[{"Binary":"Add"},{"Terminal":0}]"#,
            r#"[{"Terminal":0},{"Terminal":1}]"#,
            r#"[{"Terminal":0},{"Binary":"Add"},{"Terminal":1}]"#,
            r#"[{"Terminal":0},{"Terminal":1},{"Binary":"Add"}]"#,
            r#"[{"Binary":"Add"},{"Binary":"Multiply"},{"Terminal":0},{"Terminal":1}]"#,
            r#"[{"Constant":null}]"#,
        ];
        for raw in malformed {
            assert!(
                serde_json::from_str::<ExprNode>(raw).is_err(),
                "expected malformed stream to fail: {raw}"
            );
        }

        // Non-finite constants must be rejected on both serialize and deserialize.
        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let leaf = ExprNode::Constant(bad_val);
            assert!(
                serde_json::to_string(&leaf).is_err(),
                "expected non-finite constant {bad_val} to fail serialization"
            );
            let nested = bin(FunctionOp::Add, ExprNode::Terminal(0), leaf);
            assert!(
                serde_json::to_string(&nested).is_err(),
                "expected nested non-finite constant {bad_val} to fail serialization"
            );
            assert!(matches!(
                ExprNode::try_from(FlatExpr(vec![ExprToken::Constant(bad_val)])),
                Err(SlimError::Serialization(_))
            ));
        }

        // Streaming deserializer and TryFrom both reject token streams exceeding the token cap.
        assert_eq!(MAX_EXPR_TOKENS, 4_000_000);
        let seven_tokens = r#"[{"Binary":"Add"},{"Binary":"Add"},{"Binary":"Add"},{"Terminal":0},{"Terminal":0},{"Terminal":0},{"Terminal":0}]"#;
        let mut de_ok = serde_json::Deserializer::from_str(seven_tokens);
        assert!(deserialize_flat_with_limit(&mut de_ok, 7).is_ok());
        let mut de_err = serde_json::Deserializer::from_str(seven_tokens);
        assert!(deserialize_flat_with_limit(&mut de_err, 5).is_err());
        assert!(matches!(
            try_from_flat_with_limit(
                FlatExpr(vec![
                    ExprToken::Binary(FunctionOp::Add),
                    ExprToken::Terminal(0),
                    ExprToken::Terminal(0),
                ]),
                2,
            ),
            Err(SlimError::Serialization(_))
        ));

        // Direct TryFrom returns SlimError::Serialization.
        assert!(matches!(
            ExprNode::try_from(FlatExpr(vec![])),
            Err(SlimError::Serialization(_))
        ));
        assert!(matches!(
            ExprNode::try_from(FlatExpr(vec![
                ExprToken::Binary(FunctionOp::Add),
                ExprToken::Terminal(0),
            ])),
            Err(SlimError::Serialization(_))
        ));
        assert!(matches!(
            ExprNode::try_from(FlatExpr(vec![
                ExprToken::Terminal(0),
                ExprToken::Terminal(1),
            ])),
            Err(SlimError::Serialization(_))
        ));
    }
}
