//! Controlled GP experiment. Only the subtree draw rule differs between arms.
use super::{partition, Result, DATA, SEEDS, SPLITS};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::json;
use slim_gsgp::datasets::load_benchmark;
use slim_gsgp::selection::{get_best_indices, select_distinct_parents, tournament_select_index};
use slim_gsgp::tree::{create_grow_random_tree, initialize_trees};
use slim_gsgp::{rmse, Dataset, ExprNode, GpConfig, TreeSpec};

#[derive(Clone, Copy, Debug)]
enum Rule {
    Uniform,
    Reference,
}

fn position(tree: &ExprNode, rule: Rule, root: bool, rng: &mut ChaCha8Rng) -> usize {
    let ExprNode::Binary { left, right, .. } = tree else {
        return 0;
    };
    let n = tree.node_count();
    if matches!(rule, Rule::Uniform) {
        return rng.gen_range(1..n);
    }
    // 0.1.10 uses the same draw for stopping and choosing a branch.
    let p = rng.gen::<f64>();
    if !root && p < 1. / n as f64 {
        return 0;
    }
    let l = left.node_count();
    if p < l as f64 / (n - usize::from(root)) as f64 {
        1 + position(left, rule, false, rng)
    } else {
        1 + l + position(right, rule, false, rng)
    }
}

fn at(tree: &mut ExprNode, index: usize) -> &mut ExprNode {
    if index == 0 {
        return tree;
    }
    let ExprNode::Binary { left, right, .. } = tree else {
        unreachable!("valid preorder index")
    };
    let l = left.node_count();
    if index <= l {
        at(left, index - 1)
    } else {
        at(right, index - l - 1)
    }
}

fn run(train: &Dataset, test: &Dataset, seed: u64, rule: Rule) -> Result<serde_json::Value> {
    let config = GpConfig::default();
    let spec = TreeSpec {
        functions: &config.tree_functions,
        n_features: train.n_features(),
        constants: &config.tree_constants,
        prob_const: config.prob_const,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut draws = ChaCha8Rng::seed_from_u64(seed ^ 0x51ec7);
    let mut population = initialize_trees(config.initializer, 64, 4, &spec, &mut rng);
    let mut fallback = 0;
    for generation in 0..=30 {
        let fitness = population
            .iter()
            .map(|tree| Ok(rmse(&train.y, &tree.eval(&train.x)?)))
            .collect::<Result<Vec<_>>>()?;
        if fitness.iter().any(|f| !f.is_finite()) {
            return Err("nonfinite GP fitness".into());
        }
        let best = &population[get_best_indices(&fitness, 1, true).1];
        if generation == 30 {
            let error = rmse(&test.y, &best.eval(&test.x)?);
            if !error.is_finite() {
                return Err("nonfinite GP prediction".into());
            }
            return Ok(json!({"rmse":error,"fallback":fallback,"nodes":best.node_count()}));
        }
        let mut next = vec![best.clone()];
        while next.len() < 64 {
            let parents = if rng.gen_bool(0.8) {
                let (i, j) = select_distinct_parents(&fitness, 2, true, &mut rng);
                (i, Some(j))
            } else {
                (tournament_select_index(&fitness, 2, true, &mut rng), None)
            };
            let parent = &population[parents.0];
            // Use one child per mating and retain its parent after 64 failed depth checks.
            let child = (0..64).find_map(|_| {
                let mut candidate = parent.clone();
                let index = position(parent, rule, true, &mut draws);
                let replacement = if let Some(j) = parents.1 {
                    let donor = &mut population[j].clone();
                    let k = position(donor, rule, true, &mut draws);
                    at(donor, k).clone()
                } else {
                    create_grow_random_tree(4, &spec, true, &mut rng)
                };
                *at(&mut candidate, index) = replacement;
                (candidate.depth() <= 17).then_some(candidate)
            });
            next.push(child.unwrap_or_else(|| {
                fallback += 1;
                parent.clone()
            }));
        }
        population = next;
    }
    unreachable!("generation 30 returns the selected model")
}

pub(super) fn compare() -> Result<()> {
    for dataset in DATA {
        let data = load_benchmark(dataset)?;
        for split in 8000..8000 + SPLITS as u64 {
            let [train, _, test] = partition(&data, split)?;
            for i in 0..SEEDS {
                let seed = 100 * split + i as u64;
                let uniform = run(&train, &test, seed, Rule::Uniform)?;
                let reference = run(&train, &test, seed, Rule::Reference)?;
                println!(
                    "{}",
                    json!({"data":format!("{dataset:?}"),"split":split,"seed":seed,"uniform":uniform,"reference":reference})
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_skips_inner_left_leaf() {
        use ExprNode::Terminal;
        let add = |a, b| ExprNode::Binary {
            op: slim_gsgp::FunctionOp::Add,
            left: Box::new(a),
            right: Box::new(b),
        };
        let mut tree = add(add(Terminal(0), Terminal(1)), Terminal(2));
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for (i, expected) in [(2, 0), (3, 1), (4, 2)] {
            assert_eq!(*at(&mut tree, i), Terminal(expected));
        }
        let mut counts = [0usize; 5];
        for _ in 0..10000 {
            counts[position(&tree, Rule::Reference, true, &mut rng)] += 1;
        }
        assert_eq!(counts[0] + counts[2], 0);
        for (i, expected) in [(1, 2500), (3, 5000), (4, 2500)] {
            assert!(counts[i].abs_diff(expected) < 200);
        }
    }
}
