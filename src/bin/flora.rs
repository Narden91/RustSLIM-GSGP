//! Command-line runner for general-purpose regression and binary classification
//! evolutionary campaigns and single runs.
//!
//! Subcommands:
//! - `init-config`: generate template regression or classification single-run / campaign JSON configs.
//! - `inspect-config`: validate and summarize any single-run or campaign JSON configuration.
//! - `run`: execute or resume a campaign or single run (auto-detected from the JSON document).
//! - `run-single`: execute a single validated run from a `SingleRunConfig` JSON file.
//! - `status`: summarize campaign progress from `manifest.json` and `attempts.jsonl`.
//! - `analyze`: compute descriptive summaries and paired Wilcoxon + Holm-Bonferroni analysis.
//! - `worker`: internal persistent JSON-line worker loop used in multiprocess mode.

use flora::campaign::{
    load_campaign_status, run_worker_stdio, summarize_campaign_to_dir_with_metric, AttemptStatus,
    CampaignRunnerOptions, SingleRunExecutionOptions, TaskMetrics,
};
use flora::{
    execute_single_run, run_campaign_filtered, AlgorithmConfig, CampaignConfig, ConfigDocument,
    OutputConfig, OutputProfile, PairwiseComparison, RunFilter, RunResult, SingleRunConfig,
};
use std::collections::HashSet;
use std::env;
use std::fmt::Display;
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(2)
        }
    }
}

fn dispatch(args: &[String]) -> Result<ExitCode, String> {
    let Some((cmd, rest)) = args.split_first() else {
        print_global_help();
        return Ok(ExitCode::SUCCESS);
    };
    match cmd.as_str() {
        "-h" | "--help" | "help" => {
            print_global_help();
            Ok(ExitCode::SUCCESS)
        }
        "-V" | "--version" => {
            println!("flora {}", env!("CARGO_PKG_VERSION"));
            Ok(ExitCode::SUCCESS)
        }
        "init-config" => cmd_init_config(rest),
        "inspect-config" => cmd_inspect_config(rest),
        "run" => cmd_run(rest, None),
        path if !path.starts_with('-') && path.to_ascii_lowercase().ends_with(".json") => {
            cmd_run(rest, Some(PathBuf::from(path)))
        }
        "run-single" => cmd_run_single(rest),
        "status" => cmd_status(rest),
        "analyze" => cmd_analyze(rest),
        "worker" => cmd_worker(rest),
        other => Err(format!(
            "unknown subcommand '{other}'; run with --help to see available subcommands"
        )),
    }
}

fn print_global_help() {
    println!(
        "\
flora - FLORA regression and classification campaign CLI

USAGE:
    flora <config.json> [OPTIONS]
    flora <SUBCOMMAND> [OPTIONS]
    flora --version

SUBCOMMANDS:
    init-config      Write a template single-run or sweep campaign JSON configuration
    inspect-config   Validate and summarize any single-run or campaign JSON configuration
    run              Execute a single run or execute/resume a multi-experiment campaign
    run-single       Execute one validated run from a SingleRunConfig JSON file
    status           Report campaign progress from manifest.json and attempts.jsonl
    analyze          Summarize completed campaign runs and run paired Wilcoxon comparisons
    worker           Run persistent stdin/stdout JSON-line worker loop (internal)

Run `flora <SUBCOMMAND> --help` for subcommand options."
    );
}

fn next_flag_value<'a>(
    flag: &str,
    inline_val: Option<&'a str>,
    iter: &mut std::slice::Iter<'a, String>,
) -> Result<&'a str, String> {
    if let Some(val) = inline_val {
        if val.is_empty() {
            return Err(format!("flag '{flag}' requires a non-empty value"));
        }
        return Ok(val);
    }
    match iter.next() {
        Some(v) if v.is_empty() => Err(format!("flag '{flag}' requires a non-empty value")),
        Some(v) => Ok(v.as_str()),
        None => Err(format!("flag '{flag}' requires a value")),
    }
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((k, v)) if k.starts_with("--") => (k, Some(v)),
        _ => (arg, None),
    }
}

fn require_arg<T>(val: Option<T>, flag: &str) -> Result<T, String> {
    val.ok_or_else(|| format!("missing required option '{flag}'"))
}

struct FlagParser<'a> {
    iter: std::slice::Iter<'a, String>,
    flag: &'a str,
    inline: Option<&'a str>,
}

impl<'a> FlagParser<'a> {
    fn value(&mut self) -> Result<&'a str, String> {
        next_flag_value(self.flag, self.inline.take(), &mut self.iter)
    }

    fn string(&mut self) -> Result<String, String> {
        Ok(self.value()?.to_string())
    }

    fn path(&mut self) -> Result<PathBuf, String> {
        Ok(PathBuf::from(self.value()?))
    }

    fn parse<T: FromStr>(&mut self) -> Result<T, String>
    where
        T::Err: Display,
    {
        self.value()?.parse().map_err(|e: T::Err| e.to_string())
    }

    fn int<T: FromStr>(&mut self, kind: &str) -> Result<T, String> {
        let raw = self.value()?;
        raw.parse::<T>()
            .map_err(|_| format!("invalid {kind} for '{}': '{raw}'", self.flag))
    }

    fn unit(&self) -> Result<(), String> {
        if self.inline.is_some() {
            return Err(format!("flag '{}' does not take a value", self.flag));
        }
        Ok(())
    }

    fn try_filter(&mut self, flag: &str, filter: &mut RunFilter) -> Result<bool, String> {
        match flag {
            "--experiment" => filter.experiments.push(self.string()?),
            "--dataset" => filter.datasets.push(self.string()?),
            "--primary-experiment-only" => {
                self.unit()?;
                filter.primary_experiment_only = true;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// Parses CLI flags for `cmd`, returning `Ok(true)` when `--help` was printed.
fn parse_flags<'a>(
    args: &'a [String],
    cmd: &str,
    usage: &str,
    mut handle: impl FnMut(&'a str, &mut FlagParser<'a>) -> Result<bool, String>,
) -> Result<bool, String> {
    let mut p = FlagParser {
        iter: args.iter(),
        flag: "",
        inline: None,
    };
    while let Some(raw) = p.iter.next() {
        let (flag, inline) = split_flag(raw);
        if matches!(flag, "-h" | "--help") {
            println!("USAGE:\n{usage}");
            return Ok(true);
        }
        p.flag = flag;
        p.inline = inline;
        if !handle(flag, &mut p)? {
            return Err(format!("unknown option '{flag}' for {cmd}"));
        }
    }
    Ok(false)
}

#[derive(Clone, Copy)]
enum TemplateKind {
    Regression,
    Classification,
    RegressionSweep,
    ClassificationSweep,
}

impl TemplateKind {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.to_ascii_lowercase().as_str() {
            "regression" => Ok(Self::Regression),
            "classification" => Ok(Self::Classification),
            "regression-sweep" => Ok(Self::RegressionSweep),
            "classification-sweep" => Ok(Self::ClassificationSweep),
            _ => Err(format!(
                "unknown template '{raw}'; expected regression, classification, regression-sweep, or classification-sweep"
            )),
        }
    }
}

fn print_warnings(warnings: &[String]) {
    if !warnings.is_empty() {
        println!("warnings: {}", warnings.len());
        for w in warnings {
            println!("  warning: {w}");
        }
    }
}

fn print_single_run_summary(result: &RunResult) {
    if let Some(dir) = &result.artifact_dir {
        println!("artifact_dir: {dir}");
    }
    let metrics_str = match &result.metrics {
        TaskMetrics::Regression { test, .. } => format!(
            "test_rmse={:.6} test_mae={:.6} test_r2={:.6}",
            test.rmse, test.mae, test.r2
        ),
        TaskMetrics::BinaryClassification { test, .. } => {
            format!(
                "test_ba={:.6} test_auc={:.6}",
                test.balanced_accuracy, test.roc_auc
            )
        }
    };
    println!(
        "run_id={} task={} status={} {metrics_str} nodes={} depth={} wall_secs={:.3}",
        result.run_id,
        result.task,
        result.status,
        result.model_summary.nodes_count,
        result.model_summary.depth,
        result.timings_secs.total
    );
}

fn execute_and_print_single(
    mut cfg: SingleRunConfig,
    out_dir: Option<PathBuf>,
    splits_dir: Option<PathBuf>,
    output_profile: Option<OutputProfile>,
) -> Result<ExitCode, String> {
    if let Some(dir) = out_dir {
        cfg.output_dir = dir;
    }
    if let Some(dir) = splits_dir {
        cfg.splits_dir = Some(dir);
    }
    if let Some(profile) = output_profile {
        cfg.output.profile = profile;
    }
    cfg.validate().map_err(|e| e.to_string())?;
    let result = execute_single_run(&cfg, &SingleRunExecutionOptions::default(), None)
        .map_err(|e| e.to_string())?;
    print_single_run_summary(&result);
    println!("output_dir: {}", cfg.output_dir.display());
    Ok(if result.status == AttemptStatus::Completed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn print_pairwise_comparisons(label: &str, comparisons: &[PairwiseComparison]) {
    println!("{label}: {}", comparisons.len());
    for cmp in comparisons {
        println!(
            "  {} vs {}: n_pairs={}, w={:.4}, p={:.4e}, p_adj={:.4e}, r_rb={:.4}, sig_05={}",
            cmp.group_a,
            cmp.group_b,
            cmp.n_pairs,
            cmp.wilcoxon.w_stat,
            cmp.wilcoxon.p_value,
            cmp.p_adjusted,
            cmp.wilcoxon.rank_biserial,
            cmp.significant_05
        );
    }
}

fn cmd_init_config(args: &[String]) -> Result<ExitCode, String> {
    let (mut template, mut data_dir, mut out_dir, mut config_path) = (None, None, None, None);
    let (mut dataset, mut split_seed, mut workers, mut mode, mut output_profile) =
        (None, None, None, None, None);
    let usage = "    flora init-config --template <regression|classification|regression-sweep|classification-sweep> \\\n        \
        --data-dir <dir> --out-dir <dir> --config <path> [--dataset <name>] [--split-seed <u64>] \\\n        \
        [--workers <n>] [--mode <multiprocess|threads>] [--output-profile <minimal|standard|full>]";
    if parse_flags(args, "init-config", usage, |flag, p| {
        match flag {
            "--template" => template = Some(p.string()?),
            "--data-dir" => data_dir = Some(p.path()?),
            "--out-dir" => out_dir = Some(p.path()?),
            "--config" => config_path = Some(p.path()?),
            "--dataset" => dataset = Some(p.string()?),
            "--split-seed" => split_seed = Some(p.int("u64 integer")?),
            "--workers" => workers = Some(p.int("integer")?),
            "--mode" => mode = Some(p.parse()?),
            "--output-profile" => output_profile = Some(p.parse()?),
            _ => return Ok(false),
        }
        Ok(true)
    })? {
        return Ok(ExitCode::SUCCESS);
    }

    let template = require_arg(template, "--template")?;
    let data_dir = require_arg(data_dir, "--data-dir")?;
    let out_dir = require_arg(out_dir, "--out-dir")?;
    let config_path = require_arg(config_path, "--config")?;

    match TemplateKind::parse(&template)? {
        kind @ (TemplateKind::Regression | TemplateKind::Classification) => {
            if workers.is_some() || mode.is_some() {
                return Err(format!(
                    "--workers and --mode apply to sweep campaign templates, not '--template {template}'"
                ));
            }
            let ds = dataset.unwrap_or_else(|| "dataset_1".to_string());
            let mut cfg = if matches!(kind, TemplateKind::Regression) {
                SingleRunConfig::regression_template(ds, data_dir, out_dir)
            } else {
                SingleRunConfig::classification_template(ds, data_dir, out_dir)
            };
            if let Some(seed) = split_seed {
                cfg.split_seed = seed;
            }
            if let Some(profile) = output_profile {
                cfg.output = OutputConfig::with_profile(profile);
            }
            cfg.save_to_file(&config_path).map_err(|e| e.to_string())?;
            let run_id = cfg
                .to_run_key()
                .and_then(|k| k.run_id())
                .map_err(|e| e.to_string())?;
            println!(
                "wrote single-run config '{}' (template={}, task={}, run_id={}, dataset={}, split_seed={}, output_profile={})",
                config_path.display(),
                template,
                cfg.task,
                run_id,
                cfg.dataset,
                cfg.split_seed,
                cfg.output.profile
            );
        }
        kind @ (TemplateKind::RegressionSweep | TemplateKind::ClassificationSweep) => {
            let mut cfg = if matches!(kind, TemplateKind::RegressionSweep) {
                CampaignConfig::regression_sweep_template(data_dir, out_dir)
            } else {
                CampaignConfig::classification_sweep_template(data_dir, out_dir)
            };
            if let Some(ds) = dataset {
                for exp in &mut cfg.experiments {
                    exp.datasets = vec![ds.clone()];
                }
            }
            if let Some(seed) = split_seed {
                for exp in &mut cfg.experiments {
                    exp.split_seeds = vec![seed];
                }
            }
            if let Some(w) = workers {
                cfg.execution.workers = w;
            }
            if let Some(m) = mode {
                cfg.execution.mode = m;
            }
            if let Some(profile) = output_profile {
                cfg.output = OutputConfig::with_profile(profile);
            }
            cfg.save_to_file(&config_path).map_err(|e| e.to_string())?;
            let (_, summary) = cfg.expand_runs().map_err(|e| e.to_string())?;
            println!(
                "wrote campaign config '{}' (template={}, task={}, unique_runs={}, grid_runs={}, workers={}, mode={}, output_profile={})",
                config_path.display(),
                template,
                cfg.task,
                summary.unique_runs,
                summary.grid_runs,
                cfg.execution.workers,
                cfg.execution.mode,
                cfg.output.profile
            );
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_inspect_config(args: &[String]) -> Result<ExitCode, String> {
    let mut config_path: Option<PathBuf> = None;
    let mut filter = RunFilter::default();
    let usage = "    flora inspect-config --config <path> [--experiment <id>]... \\\n        \
        [--dataset <name>]... [--primary-experiment-only]";
    if parse_flags(args, "inspect-config", usage, |flag, p| {
        if flag == "--config" {
            config_path = Some(p.path()?);
            return Ok(true);
        }
        p.try_filter(flag, &mut filter)
    })? {
        return Ok(ExitCode::SUCCESS);
    }
    let config_path = require_arg(config_path, "--config")?;

    match ConfigDocument::from_file(&config_path).map_err(|e| e.to_string())? {
        ConfigDocument::Campaign(cfg) => {
            let (specs, summary) = cfg
                .expand_runs_filtered(&filter)
                .map_err(|e| e.to_string())?;
            let unique_splits: HashSet<(&str, u64)> = specs
                .iter()
                .map(|s| (s.key.dataset.as_str(), s.key.split_seed))
                .collect();
            println!(
                "type: campaign\ncampaign_name: {}\ntask: {}\nsplit_strategy: {}\ndata_dir: {}\n\
                 output_dir: {}\noutput_profile: {}\n\
                 execution: mode={}, workers={}, timeout_secs={:?}, resume={}, max_retries={}\n\
                 runs: unique={}, grid={}, shared={}, unique_splits={}",
                cfg.campaign_name,
                cfg.task,
                cfg.effective_split_strategy(),
                cfg.data_dir.display(),
                cfg.output_dir.display(),
                cfg.output.profile,
                cfg.execution.mode,
                cfg.execution.workers,
                cfg.execution.worker_timeout_secs,
                cfg.execution.resume,
                cfg.execution.max_retries,
                summary.unique_runs,
                summary.grid_runs,
                summary.shared_runs(),
                unique_splits.len()
            );
            for row in &summary.experiments {
                println!(
                    "  experiment {}: grid={}, new_unique={}, shared={}",
                    row.id, row.grid_runs, row.new_unique_runs, row.shared_runs
                );
            }
            print_warnings(&cfg.diagnostic_warnings());
        }
        ConfigDocument::Single(cfg) => {
            if !filter.is_empty() || filter.primary_experiment_only {
                return Err(
                    "--experiment, --dataset, and --primary-experiment-only apply only to campaign configs"
                        .to_string(),
                );
            }
            let dataset_path = cfg.resolve_dataset_path(None).map_err(|e| e.to_string())?;
            let key = cfg.to_run_key().map_err(|e| e.to_string())?;
            let run_id = key.run_id().map_err(|e| e.to_string())?;
            let config_hash = key.config_hash().map_err(|e| e.to_string())?;
            let (variant, max_depth) = match &cfg.algorithm {
                AlgorithmConfig::Slim {
                    version, max_depth, ..
                } => (Some(version.as_str()), *max_depth),
                AlgorithmConfig::Gsgp { .. } => (None, None),
                AlgorithmConfig::Gp { max_depth, .. } => (None, Some(*max_depth)),
            };
            println!(
                "type: single_run\ntask: {}\nrun_id: {run_id}\nconfig_hash: {config_hash}\n\
                 dataset: {}\ndataset_path: {}\noutput_dir: {}\nsplit_strategy: {}\n\
                 output_profile: {}\n\
                 method: {} (variant={variant:?}, objective={}, imbalance={}, sigma={:?})\n\
                 evolution: pop_size={}, n_iter={}, init_depth={}, max_depth={max_depth:?}, \
                 reconstruct={}, split_seed={}, model_seed={}",
                cfg.task,
                cfg.dataset,
                dataset_path.display(),
                cfg.output_dir.display(),
                cfg.effective_split_strategy(),
                cfg.output.profile,
                cfg.algorithm.method(),
                cfg.objective,
                cfg.preprocessing.imbalance_treatment,
                cfg.effective_sigma(),
                cfg.pop_size,
                cfg.n_iter,
                cfg.init_depth,
                cfg.algorithm.reconstruct(),
                key.split_seed,
                key.model_seed
            );
            print_warnings(&cfg.diagnostic_warnings());
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_run(args: &[String], mut config_path: Option<PathBuf>) -> Result<ExitCode, String> {
    let (mut workers, mut mode, mut out_dir, mut splits_dir, mut output_profile) =
        (None, None, None, None, None);
    let (mut no_resume, mut timeout_secs, mut filter) = (false, None, RunFilter::default());
    let usage = "    flora run --config <path> [--workers <n>] [--mode <multiprocess|threads>] \\\n        \
        [--out-dir <dir>] [--splits-dir <dir>] [--output-profile <minimal|standard|full>] \\\n        \
        [--experiment <id>]... [--dataset <name>]... [--primary-experiment-only] \\\n        \
        [--no-resume] [--timeout-secs <n>]";
    if parse_flags(args, "run", usage, |flag, p| {
        match flag {
            "--config" => {
                if config_path.is_some() {
                    return Err("specify only one configuration file".into());
                }
                config_path = Some(p.path()?);
            }
            "--workers" => workers = Some(p.int("integer")?),
            "--mode" => mode = Some(p.parse()?),
            "--out-dir" => out_dir = Some(p.path()?),
            "--splits-dir" => splits_dir = Some(p.path()?),
            "--output-profile" => output_profile = Some(p.parse()?),
            "--no-resume" => {
                p.unit()?;
                no_resume = true;
            }
            "--timeout-secs" => timeout_secs = Some(p.int("u64 integer")?),
            _ => return p.try_filter(flag, &mut filter),
        }
        Ok(true)
    })? {
        return Ok(ExitCode::SUCCESS);
    }

    let config_path = require_arg(config_path, "--config")?;
    match ConfigDocument::from_file(&config_path).map_err(|e| e.to_string())? {
        ConfigDocument::Campaign(mut cfg) => {
            if let Some(w) = workers {
                cfg.execution.workers = w;
            }
            if let Some(m) = mode {
                cfg.execution.mode = m;
            }
            if let Some(dir) = out_dir {
                cfg.output_dir = dir;
            }
            if let Some(dir) = splits_dir {
                cfg.splits_dir = Some(dir);
            }
            if let Some(profile) = output_profile {
                cfg.output.profile = profile;
            }
            if no_resume {
                cfg.execution.resume = false;
            }
            if let Some(t) = timeout_secs {
                cfg.execution.worker_timeout_secs = Some(t);
            }
            cfg.validate().map_err(|e| e.to_string())?;

            let report = run_campaign_filtered(&cfg, &filter, &CampaignRunnerOptions::default())
                .map_err(|e| e.to_string())?;
            println!(
                "campaign '{}' ({}) finished in {:.3}s: total={}, completed={} (skipped_existing={}), failed={}, invalid_metrics={}, config_mismatch={}, timed_out={}\nmanifest: {}",
                cfg.campaign_name,
                cfg.task,
                report.wall_secs,
                report.total_runs,
                report.completed,
                report.skipped_existing,
                report.failed,
                report.invalid_metrics,
                report.configuration_mismatch,
                report.timed_out,
                report.manifest_path.display()
            );
            if let Some(csv) = &report.results_csv_path {
                println!("results_csv: {}", csv.display());
            }
            let all_ok = report.failed == 0
                && report.invalid_metrics == 0
                && report.configuration_mismatch == 0
                && report.timed_out == 0;
            Ok(if all_ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            })
        }
        ConfigDocument::Single(cfg) => {
            if workers.is_some()
                || mode.is_some()
                || no_resume
                || timeout_secs.is_some()
                || !filter.is_empty()
                || filter.primary_experiment_only
            {
                return Err(
                    "--workers, --mode, --no-resume, --timeout-secs, --experiment, --dataset, and --primary-experiment-only apply only to campaign configs, not single-run configs"
                        .to_string(),
                );
            }
            execute_and_print_single(*cfg, out_dir, splits_dir, output_profile)
        }
    }
}

fn cmd_run_single(args: &[String]) -> Result<ExitCode, String> {
    let (mut config_path, mut out_dir, mut output_profile) = (None, None, None);
    let usage = "    flora run-single --config <path> [--out-dir <dir>] \\\n        \
        [--output-profile <minimal|standard|full>]";
    if parse_flags(args, "run-single", usage, |flag, p| {
        match flag {
            "--config" => config_path = Some(p.path()?),
            "--out-dir" => out_dir = Some(p.path()?),
            "--output-profile" => output_profile = Some(p.parse()?),
            _ => return Ok(false),
        }
        Ok(true)
    })? {
        return Ok(ExitCode::SUCCESS);
    }
    let config_path = require_arg(config_path, "--config")?;
    let cfg = SingleRunConfig::from_file(&config_path).map_err(|e| e.to_string())?;
    execute_and_print_single(cfg, out_dir, None, output_profile)
}

fn cmd_status(args: &[String]) -> Result<ExitCode, String> {
    let mut out_dir: Option<PathBuf> = None;
    if parse_flags(
        args,
        "status",
        "    flora status --out-dir <dir>",
        |flag, p| {
            if flag == "--out-dir" {
                out_dir = Some(p.path()?);
                return Ok(true);
            }
            Ok(false)
        },
    )? {
        return Ok(ExitCode::SUCCESS);
    }
    let out_dir = require_arg(out_dir, "--out-dir")?;
    let s = load_campaign_status(&out_dir).map_err(|e| e.to_string())?;
    println!(
        "campaign_name: {}\nmanifest: {}\nattempts_ledger: {}\ntotal_runs: {}, total_attempts: {}",
        s.campaign_name,
        s.manifest_path.display(),
        s.attempts_path.display(),
        s.total_runs,
        s.total_attempts
    );
    for (status, count) in &s.status_counts {
        println!("  {status}: {count}");
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_analyze(args: &[String]) -> Result<ExitCode, String> {
    let (mut campaign_dir, mut out_dir, mut metric) = (None, None, None);
    let usage = "    flora analyze <campaign_dir> [--out-dir <path>] [--metric <name>]";
    let mut set_campaign_dir = |path: PathBuf| -> Result<(), String> {
        if campaign_dir.is_some() {
            return Err("specify only one campaign directory".to_string());
        }
        campaign_dir = Some(path);
        Ok(())
    };
    if parse_flags(args, "analyze", usage, |flag, p| {
        match flag {
            "--campaign-dir" => set_campaign_dir(p.path()?)?,
            "--out-dir" => out_dir = Some(p.path()?),
            "--metric" => metric = Some(p.string()?),
            other if !other.starts_with('-') && p.inline.is_none() => {
                if other.is_empty() {
                    return Err("campaign_dir must be non-empty".to_string());
                }
                set_campaign_dir(PathBuf::from(other))?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    })? {
        return Ok(ExitCode::SUCCESS);
    }

    let campaign_dir = require_arg(campaign_dir, "<campaign_dir>")?;
    let target_out_dir = out_dir.unwrap_or_else(|| campaign_dir.clone());
    let analysis =
        summarize_campaign_to_dir_with_metric(&campaign_dir, &target_out_dir, metric.as_deref())
            .map_err(|e| e.to_string())?;

    println!(
        "task: {}\nprimary_metric: {} (higher_is_better={})\ngroups: {}",
        analysis.task,
        analysis.primary_metric,
        analysis.higher_is_better,
        analysis.groups.len()
    );
    for g in &analysis.groups {
        println!(
            "  {}: n={}, median={:.6}, iqr={:.6}, mean={:.6}, std={:.6}, ci95=[{:.6}, {:.6}]",
            g.group,
            g.summary.n,
            g.summary.median,
            g.summary.iqr,
            g.summary.mean,
            g.summary.std_sample,
            g.summary.ci95_low,
            g.summary.ci95_high
        );
    }
    print_pairwise_comparisons("pairwise_comparisons", &analysis.pairwise);
    if !analysis.split_aggregated_pairwise.is_empty() {
        print_pairwise_comparisons(
            "split_aggregated_pairwise",
            &analysis.split_aggregated_pairwise,
        );
    }
    if let Some(fr) = &analysis.friedman {
        println!(
            "friedman: n_blocks={}, n_methods={}, chi2={:.4}, p_chi2={:.4e}, iman_davenport_f={:.4}, p_f={:.4e}, nemenyi_cd_05={:.4}",
            fr.result.n_blocks,
            fr.result.n_methods,
            fr.result.chi2_stat,
            fr.result.p_value_chi2,
            fr.result.iman_davenport_f,
            fr.result.p_value_f,
            fr.result.nemenyi_cd_05
        );
        for rank in &fr.method_ranks {
            println!(
                "  {}: avg_rank={:.4}, wins={}, ties={}, losses={}",
                rank.group, rank.avg_rank, rank.wins, rank.ties, rank.losses
            );
        }
    }
    if !analysis.secondary_metrics.is_empty() {
        println!("secondary_metrics: {}", analysis.secondary_metrics.len());
        for sec in &analysis.secondary_metrics {
            println!(
                "  metric {} (higher_is_better={}):",
                sec.metric, sec.higher_is_better
            );
            for g in &sec.groups {
                println!(
                    "    {}: n={}, median={:.6}, iqr={:.6}",
                    g.group, g.summary.n, g.summary.median, g.summary.iqr
                );
            }
            for cmp in sec.pairwise.iter().filter(|c| c.significant_05) {
                println!(
                    "    sig: {} vs {}: p_adj={:.4e}, r_rb={:.4}, median_diff={:.6}",
                    cmp.group_a,
                    cmp.group_b,
                    cmp.p_adjusted,
                    cmp.wilcoxon.rank_biserial,
                    cmp.wilcoxon.median_diff
                );
            }
        }
    }
    println!(
        "analysis_json: {}\nanalysis_csv: {}",
        target_out_dir.join("analysis.json").display(),
        target_out_dir.join("analysis.csv").display()
    );
    Ok(ExitCode::SUCCESS)
}

fn cmd_worker(args: &[String]) -> Result<ExitCode, String> {
    if let Some(first) = args.first() {
        if first == "-h" || first == "--help" {
            println!("USAGE:\n    flora worker");
            return Ok(ExitCode::SUCCESS);
        }
        return Err(format!("worker takes no arguments, got '{first}'"));
    }
    run_worker_stdio().map_err(|e| e.to_string())?;
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn next_flag_value_rejects_empty_inline_and_two_token_values() {
        let empty_args: Vec<String> = Vec::new();
        let mut iter = empty_args.iter();
        let err_inline = next_flag_value("--config", Some(""), &mut iter).unwrap_err();
        assert_eq!(err_inline, "flag '--config' requires a non-empty value");

        let two_token_empty = to_args(&[""]);
        let mut iter = two_token_empty.iter();
        let err_two_token = next_flag_value("--config", None, &mut iter).unwrap_err();
        assert_eq!(err_two_token, "flag '--config' requires a non-empty value");

        let mut iter = empty_args.iter();
        let err_missing = next_flag_value("--config", None, &mut iter).unwrap_err();
        assert_eq!(err_missing, "flag '--config' requires a value");
    }

    #[test]
    fn next_flag_value_accepts_non_empty_inline_and_two_token_values() {
        let empty_args: Vec<String> = Vec::new();
        let (flag, inline) = split_flag("--dataset=housing");
        let mut iter = empty_args.iter();
        assert_eq!(next_flag_value(flag, inline, &mut iter).unwrap(), "housing");

        let two_token = to_args(&["--dataset", "housing"]);
        let mut iter = two_token.iter();
        let (flag, inline) = split_flag(iter.next().unwrap());
        assert_eq!(next_flag_value(flag, inline, &mut iter).unwrap(), "housing");
    }

    #[test]
    fn dispatch_rejects_empty_flag_values_consistently() {
        let cases = [
            to_args(&["run", "--config="]),
            to_args(&["run", "--config", ""]),
            to_args(&["inspect-config", "--config="]),
            to_args(&["inspect-config", "--config", ""]),
            to_args(&["run-single", "--config="]),
            to_args(&["run-single", "--config", ""]),
            to_args(&["inspect-config", "--experiment="]),
            to_args(&["inspect-config", "--experiment", ""]),
            to_args(&["run", "--experiment="]),
            to_args(&["run", "--experiment", ""]),
            to_args(&["init-config", "--dataset="]),
            to_args(&["init-config", "--dataset", ""]),
            to_args(&["inspect-config", "--dataset="]),
            to_args(&["inspect-config", "--dataset", ""]),
            to_args(&["run", "--dataset="]),
            to_args(&["run", "--dataset", ""]),
            to_args(&["status", "--out-dir="]),
            to_args(&["status", "--out-dir", ""]),
        ];

        for args in &cases {
            let err = dispatch(args).unwrap_err();
            assert!(
                err.contains("requires a non-empty value"),
                "expected 'requires a non-empty value' for {args:?}, got: {err}"
            );
        }
    }
}
