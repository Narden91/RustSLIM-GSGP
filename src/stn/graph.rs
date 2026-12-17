//! Search Trajectory Network graph construction and Ochoa et al. metrics.

use super::location::{classify_transition, encode_location, LocationMode};
use super::trajectory::{EdgeDirection, RunTrajectory, TransitionKind};
use crate::types::{Result, SlimError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Primary visual and analytical role of a node in a Search Trajectory Network.
///
/// Precedence follows Ochoa et al. (2021): `Best > End > Start > Shared > Standard`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum NodeRole {
    /// Reaches the global best finite fitness within [`StnGraph::best_rel_tol`].
    Best,
    /// Final elite location of at least one run (without achieving global best).
    End,
    /// Initial generation-0 elite location of at least one run.
    Start,
    /// Shared across multiple groups (or multiple runs in a single-group STN).
    Shared,
    /// Intermediate location belonging to a single group/run.
    Standard,
}

/// Counts of structural SLIM transitions aggregated across an edge, a run, or the full graph.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransitionCounts {
    /// Number of [`TransitionKind::Inflate`] transitions.
    pub inflate: usize,
    /// Number of [`TransitionKind::Deflate`] transitions.
    pub deflate: usize,
    /// Number of [`TransitionKind::BranchSwitch`] transitions.
    pub branch_switch: usize,
    /// Number of [`TransitionKind::BaseChange`] transitions.
    pub base_change: usize,
}

impl TransitionCounts {
    fn increment(&mut self, kind: TransitionKind) {
        match kind {
            TransitionKind::Inflate => self.inflate = self.inflate.saturating_add(1),
            TransitionKind::Deflate => self.deflate = self.deflate.saturating_add(1),
            TransitionKind::BranchSwitch => {
                self.branch_switch = self.branch_switch.saturating_add(1);
            }
            TransitionKind::BaseChange => self.base_change = self.base_change.saturating_add(1),
        }
    }

    fn add_assign(&mut self, other: &Self) {
        self.inflate = self.inflate.saturating_add(other.inflate);
        self.deflate = self.deflate.saturating_add(other.deflate);
        self.branch_switch = self.branch_switch.saturating_add(other.branch_switch);
        self.base_change = self.base_change.saturating_add(other.base_change);
    }

    /// Returns the total number of counted transitions across all four kinds.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.inflate
            .saturating_add(self.deflate)
            .saturating_add(self.branch_switch)
            .saturating_add(self.base_change)
    }

    /// Returns the most frequent [`TransitionKind`], breaking ties deterministically in the
    /// order `Inflate > Deflate > BranchSwitch > BaseChange`.
    #[must_use]
    pub const fn dominant(&self) -> TransitionKind {
        let mut best_kind = TransitionKind::Inflate;
        let mut best_count = self.inflate;
        if self.deflate > best_count {
            best_kind = TransitionKind::Deflate;
            best_count = self.deflate;
        }
        if self.branch_switch > best_count {
            best_kind = TransitionKind::BranchSwitch;
            best_count = self.branch_switch;
        }
        if self.base_change > best_count {
            best_kind = TransitionKind::BaseChange;
        }
        best_kind
    }

    /// Normalizes counts into [`TransitionFractions`] (all `0.0` when [`Self::total`] is `0`).
    #[must_use]
    pub fn to_fractions(&self) -> TransitionFractions {
        let total = self.total();
        if total == 0 {
            return TransitionFractions::default();
        }
        let denom = total as f64;
        TransitionFractions {
            inflate: self.inflate as f64 / denom,
            deflate: self.deflate as f64 / denom,
            branch_switch: self.branch_switch as f64 / denom,
            base_change: self.base_change as f64 / denom,
        }
    }
}

/// Relative proportions of each [`TransitionKind`] across all emitted STN edge traversals.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TransitionFractions {
    /// Fraction of transitions classified as [`TransitionKind::Inflate`].
    pub inflate: f64,
    /// Fraction of transitions classified as [`TransitionKind::Deflate`].
    pub deflate: f64,
    /// Fraction of transitions classified as [`TransitionKind::BranchSwitch`].
    pub branch_switch: f64,
    /// Fraction of transitions classified as [`TransitionKind::BaseChange`].
    pub base_change: f64,
}

/// Aggregated location node in a Search Trajectory Network.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StnNode {
    /// Deterministic first-seen node identifier (`"n0"`, `"n1"`, ...).
    pub id: String,
    /// Compact human-readable label produced by the active [`LocationMode`].
    pub label: String,
    /// Primary role derived with precedence `is_best > is_end > is_start > is_shared > Standard`.
    pub role: NodeRole,
    /// Whether this location is the initial generation-0 state of at least one run.
    pub is_start: bool,
    /// Whether this location is the final state of at least one run.
    pub is_end: bool,
    /// Whether this location reaches the global best fitness within [`StnGraph::best_rel_tol`].
    pub is_best: bool,
    /// Whether this location is visited by `>= 2` distinct groups when multiple groups exist,
    /// or by `>= 2` distinct runs in a single-group STN.
    pub is_shared: bool,
    /// Total generations spent at this location (sum of `hold_len` across all event visits).
    pub visits: usize,
    /// Number of distinct runs that visited this location.
    pub run_count: usize,
    /// Sorted set of group labels whose runs visited this location.
    pub groups: BTreeSet<String>,
    /// Best finite training fitness observed at this location (`NaN` if none were finite).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub best_train_fitness: f64,
    /// Best finite test fitness observed at this location, if any run recorded test fitness.
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub best_test_fitness: Option<f64>,
    /// Visit-weighted mean finite training fitness across visits (`NaN` if none were finite).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub mean_train_fitness: f64,
    /// Visit-weighted mean block count (`size`) across visits to this location.
    pub mean_size: f64,
    /// Visit-weighted mean total node count (`nodes_count`) across visits to this location.
    pub mean_nodes_count: f64,
    /// Visit-weighted mean effective depth (`depth`) across visits to this location.
    pub mean_depth: f64,
    /// Number of distinct incoming edges in [`StnGraph::edges`].
    pub in_degree: usize,
    /// Number of distinct outgoing edges in [`StnGraph::edges`].
    pub out_degree: usize,
    /// Sum of incoming edge weights in [`StnGraph::edges`].
    pub in_weight: usize,
    /// Number of consecutive-event self-transitions (`source == target`) observed at this node.
    pub self_loops: usize,
}

/// Directed aggregated transition edge between two nodes in a Search Trajectory Network.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StnEdge {
    /// Source node identifier (`"n..."`).
    pub source: String,
    /// Target node identifier (`"n..."`).
    pub target: String,
    /// Total number of trajectory traversals along this directed edge.
    pub weight: usize,
    /// Sorted set of group labels whose runs traversed this edge.
    pub groups: BTreeSet<String>,
    /// Most frequent structural [`TransitionKind`] observed along this edge.
    pub dominant_transition: TransitionKind,
    /// Exact breakdown of structural transition kinds observed along this edge.
    pub transition_counts: TransitionCounts,
    /// Most frequent fitness [`EdgeDirection`] observed along this edge.
    pub dominant_direction: EdgeDirection,
    /// Mean finite training fitness change (`target - source`) across traversals of this edge.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub mean_fitness_delta: f64,
}

/// Per-run Search Trajectory Network summary statistics for multi-seed comparisons.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunStnSummary {
    /// Run identifier copied from [`RunTrajectory::run_label`].
    pub run_label: String,
    /// Experiment group label copied from [`RunTrajectory::group`].
    pub group: String,
    /// Random seed copied from [`RunTrajectory::seed`].
    pub seed: u64,
    /// Number of distinct STN nodes visited by this run.
    pub n_unique_nodes: usize,
    /// Number of emitted STN transitions traversed by this run.
    pub n_transitions: usize,
    /// Ratio of unique STN nodes visited to total observed generations (`n_unique_nodes / total_generations`,
    /// in `(0.0, 1.0]`; smaller values indicate stronger trajectory compression).
    pub compression_ratio: f64,
    /// Whether this run visited at least one global best node (`StnNode::is_best`).
    pub reached_best: bool,
    /// Number of emitted STN transitions before this run first reached a global best node, if reached.
    pub path_length_to_best: Option<usize>,
    /// Final recorded elite training fitness.
    #[serde(with = "crate::fs_io::f64_serde")]
    pub final_train_fitness: f64,
    /// Final recorded elite test fitness, if evaluated.
    #[serde(default, with = "crate::fs_io::opt_f64_serde")]
    pub final_test_fitness: Option<f64>,
    /// Final recorded elite block count (`size`).
    pub final_size: usize,
    /// Final recorded elite total node count (`nodes_count`).
    pub final_nodes_count: usize,
    /// Per-kind structural transition counts for this run's emitted STN transitions.
    pub transitions: TransitionCounts,
}

/// Global Ochoa et al. network metrics and per-run summaries for an [`StnGraph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StnMetrics {
    /// Total number of merged runs.
    pub n_runs: usize,
    /// Total number of unique STN nodes.
    pub n_nodes: usize,
    /// Total number of directed STN edges.
    pub n_edges: usize,
    /// Number of nodes marked [`StnNode::is_shared`].
    pub n_shared: usize,
    /// Global best finite training fitness across all nodes (`NaN` if none were finite).
    #[serde(with = "crate::fs_io::f64_serde")]
    pub best_fitness: f64,
    /// Sum of `in_degree` across all nodes marked [`StnNode::is_best`].
    pub best_in_degree: usize,
    /// Fraction of runs that reached at least one global best node.
    pub best_reach_fraction: f64,
    /// Mean [`RunStnSummary::path_length_to_best`] over runs that reached a global best node
    /// (`0.0` if no run reached a best node).
    pub mean_path_length: f64,
    /// Number of weakly connected components in the STN graph (computed via iterative BFS).
    pub n_components: usize,
    /// Structural transition-kind fractions across all emitted STN edge traversals.
    pub transition_fractions: TransitionFractions,
    /// Per-run summary entries in the exact order trajectories were added to [`StnBuilder`].
    pub per_run: Vec<RunStnSummary>,
}

/// Search Trajectory Network graph capturing aggregated SLIM-GSGP search dynamics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StnGraph {
    /// Location abstraction mode used to map elite states onto nodes.
    pub mode: LocationMode,
    /// Optimization direction shared by all merged trajectories.
    pub minimization: bool,
    /// Relative fitness tolerance used to classify global best nodes.
    pub best_rel_tol: f64,
    /// Aggregated STN nodes ordered deterministically by first-seen ID (`n0`, `n1`, ...).
    pub nodes: Vec<StnNode>,
    /// Directed STN edges ordered deterministically by `(source_index, target_index)`.
    pub edges: Vec<StnEdge>,
    /// Global and per-run Ochoa et al. STN metrics.
    pub metrics: StnMetrics,
}

#[derive(Debug, Clone)]
struct NodeAccum {
    id: String,
    label: String,
    is_start: bool,
    is_end: bool,
    visits: usize,
    run_count: usize,
    groups: BTreeSet<String>,
    best_train_fitness: Option<f64>,
    best_test_fitness: Option<f64>,
    finite_fit_sum: f64,
    finite_fit_weight: usize,
    size_sum: f64,
    nodes_count_sum: f64,
    depth_sum: f64,
    self_loops: usize,
}

#[derive(Debug, Clone, Default)]
struct EdgeAccum {
    weight: usize,
    groups: BTreeSet<String>,
    transition_counts: TransitionCounts,
    improving: usize,
    neutral: usize,
    worsening: usize,
    finite_delta_sum: f64,
    finite_delta_count: usize,
}

#[derive(Debug, Clone)]
struct RunRecord {
    run_label: String,
    group: String,
    seed: u64,
    total_generations: usize,
    n_unique_nodes: usize,
    steps: Vec<(usize, Option<TransitionKind>)>,
    final_train_fitness: f64,
    final_test_fitness: Option<f64>,
    final_size: usize,
    final_nodes_count: usize,
}

/// Incremental builder that merges one or more [`RunTrajectory`] runs into an [`StnGraph`].
///
/// Nodes receive deterministic first-seen identifiers (`"n0"`, `"n1"`, ...). A node is marked
/// [`StnNode::is_shared`] when visited by at least two distinct groups (in a multi-group STN)
/// or at least two distinct runs (in a single-group STN).
#[derive(Debug, Clone)]
pub struct StnBuilder {
    mode: LocationMode,
    best_rel_tol: f64,
    include_self_loops: bool,
    minimization: Option<bool>,
    key_to_idx: BTreeMap<String, usize>,
    nodes: Vec<NodeAccum>,
    edges: BTreeMap<(usize, usize), EdgeAccum>,
    groups: BTreeSet<String>,
    runs: Vec<RunRecord>,
}

impl StnBuilder {
    /// Creates an empty [`StnBuilder`] using `mode` with default `best_rel_tol = 1e-9` and
    /// `include_self_loops = false`.
    #[must_use]
    pub fn new(mode: LocationMode) -> Self {
        Self {
            mode,
            best_rel_tol: 1e-9,
            include_self_loops: false,
            minimization: None,
            key_to_idx: BTreeMap::new(),
            nodes: Vec::new(),
            edges: BTreeMap::new(),
            groups: BTreeSet::new(),
            runs: Vec::new(),
        }
    }

    /// Sets the relative fitness tolerance used to classify global best nodes (`fit <= best + tol * |best|.max(1)`).
    #[must_use]
    pub fn with_best_rel_tol(mut self, tol: f64) -> Self {
        self.best_rel_tol = tol;
        self
    }

    /// Configures whether consecutive-event self-transitions (`source == target`) are emitted in
    /// [`StnGraph::edges`] in addition to being counted in [`StnNode::self_loops`].
    #[must_use]
    pub fn with_include_self_loops(mut self, include: bool) -> Self {
        self.include_self_loops = include;
        self
    }

    /// Validates, encodes, and merges a single [`RunTrajectory`] into the network.
    ///
    /// This method is atomic: if validation or location encoding fails on any event, the builder
    /// state remains unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if `traj.events` is empty, any event has `hold_len == 0`,
    /// `traj.minimization` disagrees with previously added trajectories, or [`LocationMode::Phenotype`]
    /// encounters an event without non-empty `train_semantics`.
    pub fn add_trajectory(&mut self, traj: &RunTrajectory) -> Result<&mut Self> {
        if traj.events.is_empty() {
            return Err(SlimError::InvalidInput(format!(
                "trajectory '{}' must contain at least one event",
                traj.run_label
            )));
        }
        if let Some(expected) = self.minimization {
            if expected != traj.minimization {
                return Err(SlimError::InvalidInput(format!(
                    "trajectory '{}' minimization ({}) does not match existing STN direction ({expected})",
                    traj.run_label, traj.minimization
                )));
            }
        }
        for (idx, event) in traj.events.iter().enumerate() {
            if event.hold_len == 0 {
                return Err(SlimError::InvalidInput(format!(
                    "trajectory '{}' event {idx} has hold_len = 0; expected >= 1",
                    traj.run_label
                )));
            }
        }

        // Encode all events before mutating builder state so errors leave `self` untouched.
        let mut encoded = Vec::with_capacity(traj.events.len());
        for event in &traj.events {
            encoded.push(encode_location(self.mode, traj.version, event)?);
        }

        let minimization = traj.minimization;
        self.minimization = Some(minimization);
        self.groups.insert(traj.group.clone());

        let mut visited_in_run = BTreeSet::new();
        let mut steps: Vec<(usize, Option<TransitionKind>)> = Vec::with_capacity(traj.events.len());
        let mut sum_holds = 0usize;
        let last_event_idx = traj.events.len() - 1;

        for (ev_idx, (event, (key, label))) in traj.events.iter().zip(encoded).enumerate() {
            let node_idx = if let Some(&existing) = self.key_to_idx.get(&key) {
                existing
            } else {
                let next_idx = self.nodes.len();
                self.key_to_idx.insert(key, next_idx);
                self.nodes.push(NodeAccum {
                    id: format!("n{next_idx}"),
                    label,
                    is_start: false,
                    is_end: false,
                    visits: 0,
                    run_count: 0,
                    groups: BTreeSet::new(),
                    best_train_fitness: None,
                    best_test_fitness: None,
                    finite_fit_sum: 0.0,
                    finite_fit_weight: 0,
                    size_sum: 0.0,
                    nodes_count_sum: 0.0,
                    depth_sum: 0.0,
                    self_loops: 0,
                });
                next_idx
            };

            let w = event.hold_len;
            let wf = w as f64;
            sum_holds = sum_holds.saturating_add(w);

            let node = &mut self.nodes[node_idx];
            if ev_idx == 0 {
                node.is_start = true;
            }
            if ev_idx == last_event_idx {
                node.is_end = true;
            }
            node.visits = node.visits.saturating_add(w);
            node.size_sum += event.size as f64 * wf;
            node.nodes_count_sum += event.nodes_count as f64 * wf;
            node.depth_sum += event.depth as f64 * wf;
            if event.train_fitness.is_finite() {
                update_best(
                    &mut node.best_train_fitness,
                    event.train_fitness,
                    minimization,
                );
                node.finite_fit_sum += event.train_fitness * wf;
                node.finite_fit_weight = node.finite_fit_weight.saturating_add(w);
            }
            if let Some(tf) = event.test_fitness.filter(|v| v.is_finite()) {
                update_best(&mut node.best_test_fitness, tf, minimization);
            }
            if visited_in_run.insert(node_idx) {
                node.run_count = node.run_count.saturating_add(1);
                node.groups.insert(traj.group.clone());
            }

            if ev_idx > 0 {
                let prev_event = &traj.events[ev_idx - 1];
                let prev_idx = steps[ev_idx - 1].0;
                let kind = classify_transition(&prev_event.blocks, &event.blocks);
                if prev_idx == node_idx {
                    self.nodes[node_idx].self_loops =
                        self.nodes[node_idx].self_loops.saturating_add(1);
                }

                let edge = self.edges.entry((prev_idx, node_idx)).or_default();
                edge.weight = edge.weight.saturating_add(1);
                edge.groups.insert(traj.group.clone());
                edge.transition_counts.increment(kind);
                match classify_direction(
                    prev_event.train_fitness,
                    event.train_fitness,
                    minimization,
                ) {
                    EdgeDirection::Improving => edge.improving = edge.improving.saturating_add(1),
                    EdgeDirection::Neutral => edge.neutral = edge.neutral.saturating_add(1),
                    EdgeDirection::Worsening => edge.worsening = edge.worsening.saturating_add(1),
                }
                if prev_event.train_fitness.is_finite() && event.train_fitness.is_finite() {
                    edge.finite_delta_sum += event.train_fitness - prev_event.train_fitness;
                    edge.finite_delta_count = edge.finite_delta_count.saturating_add(1);
                }
                steps.push((node_idx, Some(kind)));
            } else {
                steps.push((node_idx, None));
            }
        }

        let last_event = &traj.events[last_event_idx];
        self.runs.push(RunRecord {
            run_label: traj.run_label.clone(),
            group: traj.group.clone(),
            seed: traj.seed,
            total_generations: traj.total_generations.max(sum_holds),
            n_unique_nodes: visited_in_run.len(),
            steps,
            final_train_fitness: last_event.train_fitness,
            final_test_fitness: last_event.test_fitness,
            final_size: last_event.size,
            final_nodes_count: last_event.nodes_count,
        });

        Ok(self)
    }

    /// Finalizes the accumulated trajectories into a deterministic [`StnGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`SlimError::InvalidInput`] if zero trajectories were added, or
    /// [`SlimError::InvalidConfig`] if `best_rel_tol` is negative or non-finite.
    pub fn build(self) -> Result<StnGraph> {
        if self.runs.is_empty() {
            return Err(SlimError::InvalidInput(
                "cannot build STN graph from zero trajectories".into(),
            ));
        }
        if !self.best_rel_tol.is_finite() || self.best_rel_tol < 0.0 {
            return Err(SlimError::InvalidConfig(format!(
                "best_rel_tol must be finite and non-negative, got {}",
                self.best_rel_tol
            )));
        }

        let minimization = self.minimization.unwrap_or(true);
        let n_nodes = self.nodes.len();

        let mut global_best: Option<f64> = None;
        for acc in &self.nodes {
            if let Some(fit) = acc.best_train_fitness {
                update_best(&mut global_best, fit, minimization);
            }
        }

        let is_best_vec: Vec<bool> = self
            .nodes
            .iter()
            .map(|acc| match (acc.best_train_fitness, global_best) {
                (Some(fit), Some(best)) => {
                    let margin = self.best_rel_tol * best.abs().max(1.0);
                    if minimization {
                        fit <= best + margin
                    } else {
                        fit >= best - margin
                    }
                }
                _ => false,
            })
            .collect();

        let mut in_degree = vec![0usize; n_nodes];
        let mut out_degree = vec![0usize; n_nodes];
        let mut in_weight = vec![0usize; n_nodes];
        let mut edge_pairs: Vec<(usize, usize)> = Vec::with_capacity(self.edges.len());
        let mut total_transitions = TransitionCounts::default();
        let mut edges = Vec::with_capacity(self.edges.len());

        for ((src, dst), acc) in self.edges {
            if src == dst && !self.include_self_loops {
                continue;
            }
            out_degree[src] = out_degree[src].saturating_add(1);
            in_degree[dst] = in_degree[dst].saturating_add(1);
            in_weight[dst] = in_weight[dst].saturating_add(acc.weight);
            edge_pairs.push((src, dst));
            total_transitions.add_assign(&acc.transition_counts);

            let mean_fitness_delta = if acc.finite_delta_count > 0 {
                let raw = acc.finite_delta_sum / acc.finite_delta_count as f64;
                if raw == 0.0 {
                    0.0
                } else {
                    raw
                }
            } else {
                0.0
            };

            edges.push(StnEdge {
                source: self.nodes[src].id.clone(),
                target: self.nodes[dst].id.clone(),
                weight: acc.weight,
                groups: acc.groups,
                dominant_transition: acc.transition_counts.dominant(),
                transition_counts: acc.transition_counts,
                dominant_direction: dominant_direction(acc.improving, acc.neutral, acc.worsening),
                mean_fitness_delta,
            });
        }

        let multi_group = self.groups.len() > 1;
        let mut n_shared = 0usize;
        let mut best_in_degree = 0usize;
        let mut nodes = Vec::with_capacity(n_nodes);

        for (idx, acc) in self.nodes.into_iter().enumerate() {
            let is_best = is_best_vec[idx];
            let is_shared = if multi_group {
                acc.groups.len() > 1
            } else {
                acc.run_count > 1
            };
            if is_shared {
                n_shared += 1;
            }
            if is_best {
                best_in_degree = best_in_degree.saturating_add(in_degree[idx]);
            }
            let role = if is_best {
                NodeRole::Best
            } else if acc.is_end {
                NodeRole::End
            } else if acc.is_start {
                NodeRole::Start
            } else if is_shared {
                NodeRole::Shared
            } else {
                NodeRole::Standard
            };

            let visits_f = acc.visits as f64;
            let mean_train_fitness = if acc.finite_fit_weight > 0 {
                acc.finite_fit_sum / acc.finite_fit_weight as f64
            } else {
                f64::NAN
            };

            nodes.push(StnNode {
                id: acc.id,
                label: acc.label,
                role,
                is_start: acc.is_start,
                is_end: acc.is_end,
                is_best,
                is_shared,
                visits: acc.visits,
                run_count: acc.run_count,
                groups: acc.groups,
                best_train_fitness: acc.best_train_fitness.unwrap_or(f64::NAN),
                best_test_fitness: acc.best_test_fitness,
                mean_train_fitness,
                mean_size: acc.size_sum / visits_f,
                mean_nodes_count: acc.nodes_count_sum / visits_f,
                mean_depth: acc.depth_sum / visits_f,
                in_degree: in_degree[idx],
                out_degree: out_degree[idx],
                in_weight: in_weight[idx],
                self_loops: acc.self_loops,
            });
        }

        let n_runs = self.runs.len();
        let mut per_run = Vec::with_capacity(n_runs);
        let mut reached_count = 0usize;
        let mut path_len_sum = 0usize;

        for run in self.runs {
            let mut n_transitions = 0usize;
            let mut transitions = TransitionCounts::default();
            let mut path_length_to_best = None;

            for (step_pos, &(node_idx, maybe_kind)) in run.steps.iter().enumerate() {
                if step_pos > 0 {
                    let prev_idx = run.steps[step_pos - 1].0;
                    if prev_idx != node_idx || self.include_self_loops {
                        n_transitions = n_transitions.saturating_add(1);
                        if let Some(kind) = maybe_kind {
                            transitions.increment(kind);
                        }
                    }
                }
                if path_length_to_best.is_none() && is_best_vec[node_idx] {
                    path_length_to_best = Some(n_transitions);
                }
            }

            let reached_best = path_length_to_best.is_some();
            if let Some(path_len) = path_length_to_best {
                reached_count += 1;
                path_len_sum = path_len_sum.saturating_add(path_len);
            }

            let denom = run.total_generations.max(1) as f64;
            per_run.push(RunStnSummary {
                run_label: run.run_label,
                group: run.group,
                seed: run.seed,
                n_unique_nodes: run.n_unique_nodes,
                n_transitions,
                compression_ratio: run.n_unique_nodes as f64 / denom,
                reached_best,
                path_length_to_best,
                final_train_fitness: run.final_train_fitness,
                final_test_fitness: run.final_test_fitness,
                final_size: run.final_size,
                final_nodes_count: run.final_nodes_count,
                transitions,
            });
        }

        let best_reach_fraction = reached_count as f64 / n_runs as f64;
        let mean_path_length = if reached_count > 0 {
            path_len_sum as f64 / reached_count as f64
        } else {
            0.0
        };
        let n_components = count_weakly_connected_components(n_nodes, &edge_pairs);
        let transition_fractions = total_transitions.to_fractions();

        let metrics = StnMetrics {
            n_runs,
            n_nodes,
            n_edges: edges.len(),
            n_shared,
            best_fitness: global_best.unwrap_or(f64::NAN),
            best_in_degree,
            best_reach_fraction,
            mean_path_length,
            n_components,
            transition_fractions,
            per_run,
        };

        Ok(StnGraph {
            mode: self.mode,
            minimization,
            best_rel_tol: self.best_rel_tol,
            nodes,
            edges,
            metrics,
        })
    }
}

#[inline]
fn update_best(slot: &mut Option<f64>, candidate: f64, minimization: bool) {
    match *slot {
        None => *slot = Some(candidate),
        Some(current) => {
            let better = if minimization {
                candidate < current
            } else {
                candidate > current
            };
            if better {
                *slot = Some(candidate);
            }
        }
    }
}

#[inline]
fn classify_direction(prev_fit: f64, curr_fit: f64, minimization: bool) -> EdgeDirection {
    if !prev_fit.is_finite() || !curr_fit.is_finite() {
        return EdgeDirection::Neutral;
    }
    if minimization {
        if curr_fit < prev_fit {
            EdgeDirection::Improving
        } else if curr_fit > prev_fit {
            EdgeDirection::Worsening
        } else {
            EdgeDirection::Neutral
        }
    } else if curr_fit > prev_fit {
        EdgeDirection::Improving
    } else if curr_fit < prev_fit {
        EdgeDirection::Worsening
    } else {
        EdgeDirection::Neutral
    }
}

#[inline]
fn dominant_direction(improving: usize, neutral: usize, worsening: usize) -> EdgeDirection {
    let mut best_dir = EdgeDirection::Improving;
    let mut best_count = improving;
    if neutral > best_count {
        best_dir = EdgeDirection::Neutral;
        best_count = neutral;
    }
    if worsening > best_count {
        best_dir = EdgeDirection::Worsening;
    }
    best_dir
}

/// Counts weakly connected components via strictly iterative breadth-first search.
fn count_weakly_connected_components(n_nodes: usize, edges: &[(usize, usize)]) -> usize {
    if n_nodes == 0 {
        return 0;
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for &(u, v) in edges {
        if u != v {
            adj[u].push(v);
            adj[v].push(u);
        }
    }

    let mut visited = vec![false; n_nodes];
    let mut queue = VecDeque::new();
    let mut components = 0usize;

    for start in 0..n_nodes {
        if visited[start] {
            continue;
        }
        components += 1;
        visited[start] = true;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            for &neighbor in &adj[u] {
                if !visited[neighbor] {
                    visited[neighbor] = true;
                    queue.push_back(neighbor);
                }
            }
        }
    }

    components
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iterative_bfs_handles_long_chain_and_multiple_components() {
        // Component 1: 2,000-node directed chain.
        let mut edges = Vec::with_capacity(2_000);
        for i in 0..1_999 {
            edges.push((i, i + 1));
        }
        // Component 2: isolated node 2000.
        // Component 3: converging pair (2001 -> 2003, 2002 -> 2003).
        edges.push((2_001, 2_003));
        edges.push((2_002, 2_003));
        assert_eq!(count_weakly_connected_components(2_004, &edges), 3);
    }
}
