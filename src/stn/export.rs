//! JSON and Graphviz DOT exporters for Search Trajectory Networks.

use super::graph::{NodeRole, StnGraph};
use super::location::write_compact_f64;
use super::trajectory::TransitionKind;
use crate::fs_io::save_json_atomic;
use crate::types::Result;
use std::fmt::Write as _;
use std::path::Path;

#[inline]
const fn dot_node_shape(role: NodeRole) -> &'static str {
    match role {
        NodeRole::Best => "star",
        NodeRole::End => "triangle",
        NodeRole::Start => "box",
        NodeRole::Shared => "diamond",
        NodeRole::Standard => "ellipse",
    }
}

#[inline]
const fn dot_edge_style(kind: TransitionKind) -> &'static str {
    match kind {
        TransitionKind::Inflate => "solid",
        TransitionKind::Deflate => "dashed",
        TransitionKind::BranchSwitch | TransitionKind::BaseChange => "dotted",
    }
}

/// Appends `text` to `out` escaped for a quoted DOT string.
///
/// `record_label` also escapes the characters that are special in record-shaped node labels.
pub(crate) fn write_dot_escaped(text: &str, out: &mut String, record_label: bool) {
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '<' | '>' | '{' | '}' | '|' if record_label => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
}

impl StnGraph {
    /// Serializes the Search Trajectory Network as deterministic pretty-printed JSON.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Serialization`](crate::types::SlimError::Serialization) if JSON
    /// serialization fails.
    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Atomically saves the Search Trajectory Network as pretty-printed JSON at `path`.
    ///
    /// Creates parent directories as needed and writes through a temporary sibling file.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::Serialization`](crate::types::SlimError::Serialization) on JSON
    /// encoding failure or [`SlimError::Io`](crate::types::SlimError::Io) on filesystem errors.
    pub fn save_json(&self, path: &Path) -> Result<()> {
        save_json_atomic(path, self)
    }

    /// Exports the Search Trajectory Network in Graphviz DOT format.
    ///
    /// Node shapes follow Ochoa et al. (2021):
    /// - [`NodeRole::Best`] — `star`
    /// - [`NodeRole::End`] — `triangle`
    /// - [`NodeRole::Start`] — `box`
    /// - [`NodeRole::Shared`] — `diamond`
    /// - [`NodeRole::Standard`] — `ellipse`
    ///
    /// Edge styles reflect the dominant structural transition:
    /// - [`TransitionKind::Inflate`] — `solid`
    /// - [`TransitionKind::Deflate`] — `dashed`
    /// - [`TransitionKind::BranchSwitch`] / [`TransitionKind::BaseChange`] — `dotted`
    #[must_use]
    pub fn to_dot(&self) -> String {
        let mut out = String::with_capacity(128 + self.nodes.len() * 80 + self.edges.len() * 48);
        out.push_str("digraph stn {\n");
        out.push_str("  rankdir=LR;\n");
        out.push_str("  node [fontname=\"Helvetica\"];\n");
        out.push_str("  edge [fontname=\"Helvetica\"];\n");

        for node in &self.nodes {
            out.push_str("  \"");
            write_dot_escaped(&node.id, &mut out, false);
            out.push_str("\" [label=\"");
            write_dot_escaped(&node.label, &mut out, false);
            out.push_str("\\nfit=");
            write_compact_f64(node.best_train_fitness, &mut out);
            let _ = writeln!(
                out,
                ", v={}\", shape={}];",
                node.visits,
                dot_node_shape(node.role)
            );
        }

        for edge in &self.edges {
            out.push_str("  \"");
            write_dot_escaped(&edge.source, &mut out, false);
            out.push_str("\" -> \"");
            write_dot_escaped(&edge.target, &mut out, false);
            let _ = writeln!(
                out,
                "\" [label=\"w={}\", style={}];",
                edge.weight,
                dot_edge_style(edge.dominant_transition)
            );
        }

        out.push_str("}\n");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_escaping_handles_quotes_backslashes_and_newlines() {
        let mut buf = String::new();
        write_dot_escaped("a\"b\\c\nd\re\tf", &mut buf, false);
        assert_eq!(buf, r#"a\"b\\c\nd\re\tf"#);
    }
}
