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

use slim_gsgp::campaign::{
    load_campaign_status, run_worker_stdio, summarize_campaign_to_dir_with_metric, AttemptStatus,
    CampaignRunnerOptions, SingleRunExecutionOptions, TaskMetrics,
};
use slim_gsgp::{
    execute_single_run, run_campaign_filtered, AlgorithmConfig, CampaignConfig, ConfigDocument,
    ExecutionMode, OutputConfig, OutputProfile, RunFilter, RunResult, SingleRunConfig,
};
use std::collections::HashSet;
use std::env;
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
            println!("slim_campaign {}", env!("CARGO_PKG_VERSION"));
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
slim_campaign - FLORA (slim_gsgp) regression and classification campaign CLI

USAGE:
    slim_campaign <config.json> [OPTIONS]
    slim_campaign <SUBCOMMAND> [OPTIONS]
    slim_campaign --version

SUBCOMMANDS:
    init-config      Write a template single-run or sweep campaign JSON configuration
    inspect-config   Validate and summarize any single-run or campaign JSON configuration
    run              Execute a single run or execute/resume a multi-experiment campaign
    run-single       Execute one validated run from a SingleRunConfig JSON file
    status           Report campaign progress from manifest.json and attempts.jsonl
    analyze          Summarize completed campaign runs and run paired Wilcoxon comparisons
    worker           Run persistent stdin/stdout JSON-line worker loop (internal)

Run `slim_campaign <SUBCOMMAND> --help` for subcommand options."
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

fn parse_usize_flag(flag: &str, raw: &str) -> Result<usize, String> {
    raw.parse::<usize>()
        .map_err(|_| format!("invalid integer for '{flag}': '{raw}'"))
}

fn parse_u64_flag(flag: &str, raw: &str) -> Result<u64, String> {
    raw.parse::<u64>()
        .map_err(|_| format!("invalid u64 integer for '{flag}': '{raw}'"))
}

fn print_single_run_summary(result: &RunResult) {
    if let Some(dir) = &result.artifact_dir {
        println!("artifact_dir: {dir}");
    }
    match &result.metrics {
        TaskMetrics::Regression { test, .. } => {
            println!(
                "run_id={} task={} status={} test_rmse={:.6} test_mae={:.6} test_r2={:.6} nodes={} depth={} wall_secs={:.3}",
                result.run_id,
                result.task,
                result.status,
                test.rmse,
                test.mae,
                test.r2,
                result.model_summary.nodes_count,
                result.model_summary.depth,
                result.timings_secs.total
            );
        }
        TaskMetrics::BinaryClassification { test, .. } => {
            println!(
                "run_id={} task={} status={} test_ba={:.6} test_auc={:.6} nodes={} depth={} wall_secs={:.3}",
                result.run_id,
                result.task,
                result.status,
                test.balanced_accuracy,
                test.roc_auc,
                result.model_summary.nodes_count,
                result.model_summary.depth,
                result.timings_secs.total
            );
        }
    }
}

fn cmd_init_config(args: &[String]) -> Result<ExitCode, String> {
    let mut template: Option<String> = None;
    let mut data_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut config_path: Option<PathBuf> = None;
    let mut dataset: Option<String> = None;
    let mut split_seed: Option<u64> = None;
    let mut workers: Option<usize> = None;
    let mut mode: Option<ExecutionMode> = None;
    let mut output_profile: Option<OutputProfile> = None;

    let mut iter = args.iter();
    while let Some(raw_arg) = iter.next() {
        let (flag, inline) = split_flag(raw_arg);
        match flag {
            "-h" | "--help" => {
                println!(
                    "\
USAGE:
    slim_campaign init-config --template <regression|classification|regression-sweep|classification-sweep> \\
        --data-dir <dir> --out-dir <dir> --config <path> [--dataset <name>] [--split-seed <u64>] \\
        [--workers <n>] [--mode <multiprocess|threads>] [--output-profile <minimal|standard|full>]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--template" => {
                template = Some(next_flag_value(flag, inline, &mut iter)?.to_string());
            }
            "--data-dir" => {
                data_dir = Some(PathBuf::from(next_flag_value(flag, inline, &mut iter)?));
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(next_flag_value(flag, inline, &mut iter)?));
            }
            "--config" => {
                config_path = Some(PathBuf::from(next_flag_value(flag, inline, &mut iter)?));
            }
            "--dataset" => {
                dataset = Some(next_flag_value(flag, inline, &mut iter)?.to_string());
            }
            "--split-seed" => {
                let raw = next_flag_value(flag, inline, &mut iter)?;
                split_seed = Some(parse_u64_flag(flag, raw)?);
            }
            "--workers" => {
                let raw = next_flag_value(flag, inline, &mut iter)?;
                workers = Some(parse_usize_flag(flag, raw)?);
            }
            "--mode" => {
                let raw = next_flag_value(flag, inline, &mut iter)?;
                mode = Some(ExecutionMode::from_str(raw).map_err(|e| e.to_string())?);
            }
            "--output-profile" => {
                let raw = next_flag_value(flag, inline, &mut iter)?;
                output_profile = Some(OutputProfile::from_str(raw).map_err(|e| e.to_string())?);
            }
            other => return Err(format!("unknown option '{other}' for init-config")),
        }
    }

    let template = require_arg(template, "--template")?;
    let data_dir = require_arg(data_dir, "--data-dir")?;
    let out_dir = require_arg(out_dir, "--out-dir")?;
    let config_path = require_arg(config_path, "--config")?;

    if template.eq_ignore_ascii_case("regression")
        || template.eq_ignore_ascii_case("classification")
    {
        if workers.is_some() || mode.is_some() {
            return Err(format!(
                "--workers and --mode apply to sweep campaign templates, not '--template {template}'"
            ));
        }
        let ds = dataset.unwrap_or_else(|| "dataset_1".to_string());
        let mut cfg = if template.eq_ignore_ascii_case("regression") {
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
        let key = cfg.to_run_key().map_err(|e| e.to_string())?;
        let run_id = key.run_id().map_err(|e| e.to_string())?;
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
        return Ok(ExitCode::SUCCESS);
    }

    let mut cfg = if template.eq_ignore_ascii_case("regression-sweep") {
        CampaignConfig::regression_sweep_template(data_dir, out_dir)
    } else if template.eq_ignore_ascii_case("classification-sweep") {
        CampaignConfig::classification_sweep_template(data_dir, out_dir)
    } else {
        return Err(format!(
            "unknown template '{template}'; expected regression, classification, regression-sweep, or classification-sweep"
        ));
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
    Ok(ExitCode::SUCCESS)
}

fn cmd_inspect_config(args: &[String]) -> Result<ExitCode, String> {
    let mut config_path: Option<PathBuf> = None;
    let mut filter = RunFilter::default();
    let mut iter = args.iter();
    while let Some(raw_arg) = iter.next() {
        let (flag, inline) = split_flag(raw_arg);
        match flag {
            "-h" | "--help" => {
                println!(
                    "\
USAGE:
    slim_campaign inspect-config --config <path> [--experiment <id>]... \\
        [--dataset <name>]... [--primary-experiment-only]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--config" => {
                config_path = Some(PathBuf::from(next_flag_value(flag, inline, &mut iter)?));
            }
            "--experiment" => {
                filter
                    .experiments
                    .push(next_flag_value(flag, inline, &mut iter)?.to_string());
            }
            "--dataset" => {
                filter
                    .datasets
                    .push(next_flag_value(flag, inline, &mut iter)?.to_string());
            }
            "--primary-experiment-only" => {
                if inline.is_some() {
                    return Err(
                        "flag '--primary-experiment-only' does not take a value".to_string()
                    );
                }
                filter.primary_experiment_only = true;
            }
            other => return Err(format!("unknown option '{other}' for inspect-config")),
        }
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
            println!("type: campaign");
            println!("campaign_name: {}", cfg.campaign_name);
            println!("task: {}", cfg.task);
            println!("split_strategy: {}", cfg.effective_split_strategy());
            println!("data_dir: {}", cfg.data_dir.display());
            println!("output_dir: {}", cfg.output_dir.display());
            println!("output_profile: {}", cfg.output.profile);
            println!(
                "execution: mode={}, workers={}, timeout_secs={:?}, resume={}, max_retries={}",
                cfg.execution.mode,
                cfg.execution.workers,
                cfg.execution.worker_timeout_secs,
                cfg.execution.resume,
                cfg.execution.max_retries
            );
            println!(
                "runs: unique={}, grid={}, shared={}, unique_splits={}",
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
            let warnings = cfg.diagnostic_warnings();
            if !warnings.is_empty() {
                println!("warnings: {}", warnings.len());
                for w in &warnings {
                    println!("  warning: {w}");
                }
            }
            Ok(ExitCode::SUCCESS)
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
            println!("type: single_run");
            println!("task: {}", cfg.task);
            println!("run_id: {run_id}");
            println!("config_hash: {config_hash}");
            println!("dataset: {}", cfg.dataset);
            println!("dataset_path: {}", dataset_path.display());
            println!("output_dir: {}", cfg.output_dir.display());
            println!("split_strategy: {}", cfg.effective_split_strategy());
            println!("output_profile: {}", cfg.output.profile);
            println!(
                "method: {} (variant={variant:?}, objective={}, imbalance={}, sigma={:?})",
                cfg.algorithm.method(),
                cfg.objective,
                cfg.preprocessing.imbalance_treatment,
                cfg.effective_sigma()
            );
            println!(
                "evolution: pop_size={}, n_iter={}, init_depth={}, max_depth={max_depth:?}, reconstruct={}, split_seed={}, model_seed={}",
                cfg.pop_size,
                cfg.n_iter,
                cfg.init_depth,
                cfg.algorithm.reconstruct(),
                key.split_seed,
                key.model_seed
            );
            let warnings = cfg.diagnostic_warnings();
            if !warnings.is_empty() {
                println!("warnings: {}", warnings.len());
                for w in &warnings {
                    println!("  warning: {w}");
                }
            }
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn cmd_run(args: &[String], mut config_path: Option<PathBuf>) -> Result<ExitCode, String> {
    let mut workers: Option<usize> = None;
    let mut mode: Option<ExecutionMode> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut splits_dir: Option<PathBuf> = None;
    let mut output_profile: Option<OutputProfile> = None;
    let mut no_resume = false;
    let mut timeout_secs: Option<u64> = None;
    let mut filter = RunFilter::default();

    let mut iter = args.iter();
    while let Some(raw_arg) = iter.next() {
        let (flag, inline) = split_flag(raw_arg);
        match flag {
            "-h" | "--help" => {
                println!(
                    "\
USAGE:
    slim_campaign run --config <path> [--workers <n>] [--mode <multiprocess|threads>] \\
        [--out-dir <dir>] [--splits-dir <dir>] [--output-profile <minimal|standard|full>] \\
        [--experiment <id>]... [--dataset <name>]... [--primary-experiment-only] \\
        [--no-resume] [--timeout-secs <n>]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--config" => {
                if config_path.is_some() {
                    return Err("specify only one configuration file".into());
                }
                config_path = Some(PathBuf::from(next_flag_value(flag, inline, &mut iter)?));
            }
            "--workers" => {
                let raw = next_flag_value(flag, inline, &mut iter)?;
                workers = Some(parse_usize_flag(flag, raw)?);
            }
            "--mode" => {
                let raw = next_flag_value(flag, inline, &mut iter)?;
                mode = Some(ExecutionMode::from_str(raw).map_err(|e| e.to_string())?);
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(next_flag_value(flag, inline, &mut iter)?));
            }
            "--splits-dir" => {
                splits_dir = Some(PathBuf::from(next_flag_value(flag, inline, &mut iter)?));
            }
            "--output-profile" => {
                let raw = next_flag_value(flag, inline, &mut iter)?;
                output_profile = Some(OutputProfile::from_str(raw).map_err(|e| e.to_string())?);
            }
            "--experiment" => {
                filter
                    .experiments
                    .push(next_flag_value(flag, inline, &mut iter)?.to_string());
            }
            "--dataset" => {
                filter
                    .datasets
                    .push(next_flag_value(flag, inline, &mut iter)?.to_string());
            }
            "--primary-experiment-only" => {
                if inline.is_some() {
                    return Err(
                        "flag '--primary-experiment-only' does not take a value".to_string()
                    );
                }
                filter.primary_experiment_only = true;
            }
            "--no-resume" => {
                if inline.is_some() {
                    return Err("flag '--no-resume' does not take a value".to_string());
                }
                no_resume = true;
            }
            "--timeout-secs" => {
                let raw = next_flag_value(flag, inline, &mut iter)?;
                timeout_secs = Some(parse_u64_flag(flag, raw)?);
            }
            other => return Err(format!("unknown option '{other}' for run")),
        }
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
                "campaign '{}' ({}) finished in {:.3}s: total={}, completed={} (skipped_existing={}), failed={}, invalid_metrics={}, config_mismatch={}, timed_out={}",
                cfg.campaign_name,
                cfg.task,
                report.wall_secs,
                report.total_runs,
                report.completed,
                report.skipped_existing,
                report.failed,
                report.invalid_metrics,
                report.configuration_mismatch,
                report.timed_out
            );
            println!("manifest: {}", report.manifest_path.display());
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
        ConfigDocument::Single(mut cfg) => {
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
    }
}

fn cmd_run_single(args: &[String]) -> Result<ExitCode, String> {
    let mut config_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut output_profile: Option<OutputProfile> = None;
    let mut iter = args.iter();
    while let Some(raw_arg) = iter.next() {
        let (flag, inline) = split_flag(raw_arg);
        match flag {
            "-h" | "--help" => {
                println!(
                    "\
USAGE:
    slim_campaign run-single --config <path> [--out-dir <dir>] \\
        [--output-profile <minimal|standard|full>]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--config" => {
                config_path = Some(PathBuf::from(next_flag_value(flag, inline, &mut iter)?));
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(next_flag_value(flag, inline, &mut iter)?));
            }
            "--output-profile" => {
                let raw = next_flag_value(flag, inline, &mut iter)?;
                output_profile = Some(OutputProfile::from_str(raw).map_err(|e| e.to_string())?);
            }
            other => return Err(format!("unknown option '{other}' for run-single")),
        }
    }
    let config_path = require_arg(config_path, "--config")?;
    let mut cfg = SingleRunConfig::from_file(&config_path).map_err(|e| e.to_string())?;
    if let Some(dir) = out_dir {
        cfg.output_dir = dir;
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

fn cmd_status(args: &[String]) -> Result<ExitCode, String> {
    let mut out_dir: Option<PathBuf> = None;
    let mut iter = args.iter();
    while let Some(raw_arg) = iter.next() {
        let (flag, inline) = split_flag(raw_arg);
        match flag {
            "-h" | "--help" => {
                println!("USAGE:\n    slim_campaign status --out-dir <dir>");
                return Ok(ExitCode::SUCCESS);
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(next_flag_value(flag, inline, &mut iter)?));
            }
            other => return Err(format!("unknown option '{other}' for status")),
        }
    }
    let out_dir = require_arg(out_dir, "--out-dir")?;
    let summary = load_campaign_status(&out_dir).map_err(|e| e.to_string())?;
    println!("campaign_name: {}", summary.campaign_name);
    println!("manifest: {}", summary.manifest_path.display());
    println!("attempts_ledger: {}", summary.attempts_path.display());
    println!(
        "total_runs: {}, total_attempts: {}",
        summary.total_runs, summary.total_attempts
    );
    for (status, count) in &summary.status_counts {
        println!("  {status}: {count}");
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_analyze(args: &[String]) -> Result<ExitCode, String> {
    let mut campaign_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut metric: Option<String> = None;
    let mut iter = args.iter();
    while let Some(raw_arg) = iter.next() {
        let (flag, inline) = split_flag(raw_arg);
        match flag {
            "-h" | "--help" => {
                println!(
                    "\
USAGE:
    slim_campaign analyze <campaign_dir> [--out-dir <path>] [--metric <name>]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--campaign-dir" => {
                if campaign_dir.is_some() {
                    return Err("specify only one campaign directory".to_string());
                }
                campaign_dir = Some(PathBuf::from(next_flag_value(flag, inline, &mut iter)?));
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(next_flag_value(flag, inline, &mut iter)?));
            }
            "--metric" => {
                metric = Some(next_flag_value(flag, inline, &mut iter)?.to_string());
            }
            other if !other.starts_with('-') && inline.is_none() => {
                if other.is_empty() {
                    return Err("campaign_dir must be non-empty".to_string());
                }
                if campaign_dir.is_some() {
                    return Err("specify only one campaign directory".to_string());
                }
                campaign_dir = Some(PathBuf::from(other));
            }
            other => return Err(format!("unknown option '{other}' for analyze")),
        }
    }

    let campaign_dir = require_arg(campaign_dir, "<campaign_dir>")?;
    let target_out_dir = out_dir.unwrap_or_else(|| campaign_dir.clone());
    let analysis =
        summarize_campaign_to_dir_with_metric(&campaign_dir, &target_out_dir, metric.as_deref())
            .map_err(|e| e.to_string())?;

    println!("task: {}", analysis.task);
    println!(
        "primary_metric: {} (higher_is_better={})",
        analysis.primary_metric, analysis.higher_is_better
    );
    println!("groups: {}", analysis.groups.len());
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
    println!("pairwise_comparisons: {}", analysis.pairwise.len());
    for cmp in &analysis.pairwise {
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
    if !analysis.split_aggregated_pairwise.is_empty() {
        println!(
            "split_aggregated_pairwise: {}",
            analysis.split_aggregated_pairwise.len()
        );
        for cmp in &analysis.split_aggregated_pairwise {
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
    if let Some(friedman) = &analysis.friedman {
        println!(
            "friedman: n_blocks={}, n_methods={}, chi2={:.4}, p_chi2={:.4e}, iman_davenport_f={:.4}, p_f={:.4e}, nemenyi_cd_05={:.4}",
            friedman.result.n_blocks,
            friedman.result.n_methods,
            friedman.result.chi2_stat,
            friedman.result.p_value_chi2,
            friedman.result.iman_davenport_f,
            friedman.result.p_value_f,
            friedman.result.nemenyi_cd_05
        );
        for rank in &friedman.method_ranks {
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
            for cmp in &sec.pairwise {
                if cmp.significant_05 {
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
    }
    println!(
        "analysis_json: {}",
        target_out_dir.join("analysis.json").display()
    );
    println!(
        "analysis_csv: {}",
        target_out_dir.join("analysis.csv").display()
    );
    Ok(ExitCode::SUCCESS)
}

fn cmd_worker(args: &[String]) -> Result<ExitCode, String> {
    if let Some(first) = args.first() {
        if first == "-h" || first == "--help" {
            println!("USAGE:\n    slim_campaign worker");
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
