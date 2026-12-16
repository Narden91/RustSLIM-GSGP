use super::ExprNode;
use crate::types::{FunctionOp, Result, SlimError};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Debug, Serialize, Deserialize)]
enum ExprToken {
    Terminal(usize),
    Constant(f64),
    Binary(FunctionOp),
}

#[derive(Debug, Serialize, Deserialize)]
struct FlatExpr(Vec<ExprToken>);

impl ExprNode {
    fn to_flat(&self) -> FlatExpr {
        let mut tokens = Vec::new();
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            match node {
                Self::Terminal(idx) => tokens.push(ExprToken::Terminal(*idx)),
                Self::Constant(c) => tokens.push(ExprToken::Constant(*c)),
                Self::Binary { op, left, right } => {
                    tokens.push(ExprToken::Binary(*op));
                    stack.push(right);
                    stack.push(left);
                }
            }
        }
        FlatExpr(tokens)
    }
}

impl TryFrom<FlatExpr> for ExprNode {
    type Error = SlimError;

    fn try_from(flat: FlatExpr) -> Result<Self> {
        if flat.0.is_empty() {
            return Err(SlimError::Serialization(
                "empty expression token stream".into(),
            ));
        }

        let mut stack: Vec<ExprNode> = Vec::new();
        for token in flat.0.into_iter().rev() {
            match token {
                ExprToken::Terminal(idx) => stack.push(Self::Terminal(idx)),
                ExprToken::Constant(c) => stack.push(Self::Constant(c)),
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
                    stack.push(Self::Binary {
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
}

impl Serialize for ExprNode {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.to_flat().serialize(serializer)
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

    #[test]
    fn serde_json_roundtrip_and_deep_trees() {
        let tree = bin(
            FunctionOp::Divide,
            bin(FunctionOp::Add, ExprNode::Terminal(0), ExprNode::Constant(2.5)),
            bin(FunctionOp::Subtract, ExprNode::Terminal(1), ExprNode::Constant(-1.0)),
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

        // Depth-5000 tree serializes, deserializes, and drops iteratively without stack overflow.
        let mut ultra_deep = ExprNode::Terminal(0);
        for _ in 1..5000 {
            ultra_deep = bin(FunctionOp::Add, ultra_deep, ExprNode::Constant(1.0));
        }
        let ultra_json = serde_json::to_string(&ultra_deep).unwrap();
        let ultra_decoded: ExprNode = serde_json::from_str(&ultra_json).unwrap();
        assert_eq!(serde_json::to_string(&ultra_decoded).unwrap(), ultra_json);
        drop(ultra_decoded);
        drop(ultra_deep);
    }

    #[test]
    fn serde_rejects_malformed_token_streams() {
        let malformed = [
            "[]",
            r#"[{"Binary":"Add"}]"#,
            r#"[{"Binary":"Add"},{"Terminal":0}]"#,
            r#"[{"Terminal":0},{"Terminal":1}]"#,
            r#"[{"Terminal":0},{"Binary":"Add"},{"Terminal":1}]"#,
            r#"[{"Terminal":0},{"Terminal":1},{"Binary":"Add"}]"#,
            r#"[{"Binary":"Add"},{"Binary":"Multiply"},{"Terminal":0},{"Terminal":1}]"#,
        ];
        for raw in malformed {
            assert!(
                serde_json::from_str::<ExprNode>(raw).is_err(),
                "expected malformed stream to fail: {raw}"
            );
        }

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
