//! Batched k-NN query report: single vs. batched query API.
//!
//! ```bash
//! cargo run --release --example knn_batch_report
//! ```
//!
//! Writes CSV to stdout and `reports/knn_batch.csv`, plus markdown summary
//! to stderr.
//!
//! Compares N× individual k-NN calls vs. one batched call (shared QueryScratch).
//! Modes: `search_none` / `search_seed` / `batch_none` / `batch_seed`,
//! `search_active` / `batch_active`, `from_entry_single` / `from_entry_batch`.
//!
//! Methodology: 256 query points/observer ids, 1 warmup + 5 timed rounds
//! (median avg ms/query), scaled node params.

use mtree::distance::Distance;
use mtree::{node_params_for_capacity, EntryId, KnnConfig, MTree};
use mtree_experiment::gen_active_data;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::fs;
use std::io::Write;
use std::path::Path;

const QUERY_COUNT: usize = 256;
const TIMED_ROUNDS: usize = 5;
const SIZES: &[usize] = &[1_000, 10_000, 100_000];
const KS: &[usize] = &[1, 10, 50];

#[derive(Clone)]
struct Euclid2d;
impl Distance<(i64, i64)> for Euclid2d {
    type Output = f64;
    fn distance(&self, a: &(i64, i64), b: &(i64, i64)) -> f64 {
        let dx = (a.0 - b.0) as f64;
        let dy = (a.1 - b.1) as f64;
        (dx * dx + dy * dy).sqrt()
    }
}

/// Tree with bool payload (Active flag) for filtered-query comparison.
type Tree = MTree<(i64, i64), bool, f64, mtree::stats::DescendantCounter, Euclid2d>;

#[derive(Clone, Copy)]
enum ReportMode {
    SearchNone,
    SearchSeed,
    BatchNone,
    BatchSeed,
    SearchActive,
    BatchActive,
    FromEntrySingle,
    FromEntryBatch,
}

impl ReportMode {
    fn as_str(self) -> &'static str {
        match self {
            ReportMode::SearchNone => "search_none",
            ReportMode::SearchSeed => "search_seed",
            ReportMode::BatchNone => "batch_none",
            ReportMode::BatchSeed => "batch_seed",
            ReportMode::SearchActive => "search_active",
            ReportMode::BatchActive => "batch_active",
            ReportMode::FromEntrySingle => "from_entry_single",
            ReportMode::FromEntryBatch => "from_entry_batch",
        }
    }
}

#[derive(Clone)]
struct Row {
    n: usize,
    k: usize,
    mode: &'static str,
    is_batch: bool,
    avg_ms: f64,
    avg_routing: f64,
    avg_leaves: f64,
    speedup_vs_single: f64,
}

fn write_csv_header(out: &mut dyn Write) {
    writeln!(
        out,
        "n,k,mode,is_batch,avg_ms,avg_routing,avg_leaves,speedup_vs_single"
    )
    .unwrap();
}

fn write_csv_row(out: &mut dyn Write, row: &Row) {
    writeln!(
        out,
        "{},{},{},{},{:.6},{:.2},{:.2},{:.4}",
        row.n,
        row.k,
        row.mode,
        row.is_batch,
        row.avg_ms,
        row.avg_routing,
        row.avg_leaves,
        row.speedup_vs_single
    )
    .unwrap();
}

fn print_markdown(rows: &[Row]) {
    eprintln!();
    eprintln!("# Batched k-NN report (median avg ms / query)");
    eprintln!();
    eprintln!("speedup_vs_single > 1 means batch is faster.");
    eprintln!();

    for &n in SIZES {
        eprintln!("## n={n}");
        eprintln!();
        eprint!("| k | mode | avg_ms | routing/q | leaves/q | speedup_vs_single |");
        eprintln!();
        eprint!("| --- | --- | ---: | ---: | ---: | ---: |");
        eprintln!();

        for &k in KS {
            for mode in [
                ReportMode::SearchNone,
                ReportMode::BatchNone,
                ReportMode::SearchSeed,
                ReportMode::BatchSeed,
                ReportMode::SearchActive,
                ReportMode::BatchActive,
                ReportMode::FromEntrySingle,
                ReportMode::FromEntryBatch,
            ] {
                let r = rows.iter().find(|row| {
                    row.n == n && row.k == k && row.mode == mode.as_str()
                });
                match r {
                    Some(row) => eprintln!(
                        "| {k} | {} | {:.4} | {:.2} | {:.2} | {:.3}× |",
                        row.mode, row.avg_ms, row.avg_routing, row.avg_leaves,
                        row.speedup_vs_single
                    ),
                    None => eprintln!("| {k} | {} | — | — | — | — |", mode.as_str()),
                }
            }
        }
        eprintln!();
    }
}

fn gen_needles(count: usize, seed: u64) -> Vec<(i64, i64)> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..count)
        .map(|_| {
            (
                rng.gen_range(-10_000..10_000),
                rng.gen_range(-10_000..10_000),
            )
        })
        .collect()
}

/// Unsafe lifetime extension: needles outlive the bench run, so references
/// are safe to transmute to 'static.
fn needle_refs_static<'a>(needles: &'a [(i64, i64)]) -> Vec<&'static (i64, i64)> {
    let refs: Vec<&(i64, i64)> = needles.iter().collect();
    unsafe { std::mem::transmute::<Vec<&(i64, i64)>, Vec<&'static (i64, i64)>>(refs) }
}

fn build_tree(
    min: usize,
    max: usize,
    split: usize,
    data: &[((i64, i64), bool)],
) -> (Tree, Vec<EntryId>) {
    let mut tree = MTree::with_params(min, max, split, Euclid2d);
    let mut ids = Vec::with_capacity(data.len());
    for &(key, active) in data {
        ids.push(tree.insert(key, active).unwrap());
    }
    (tree, ids)
}

fn median_of(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = samples.len() / 2;
    if samples.len() % 2 == 0 {
        (samples[mid - 1] + samples[mid]) / 2.0
    } else {
        samples[mid]
    }
}

/// Measure N× knn_search (single calls). Returns (avg_ms, avg_routing, avg_leaves).
fn measure_single_search(
    tree: &Tree,
    needles: &[(i64, i64)],
    seeds: &[Option<EntryId>],
    k: usize,
) -> (f64, f64, f64) {
    // Warmup
    for (i, needle) in needles.iter().enumerate() {
        let seed = seeds.get(i).copied().flatten();
        let mut cfg = KnnConfig::new();
        if let Some(s) = seed {
            cfg.seed = Some(s);
        }
        let _ = tree.knn_search(needle, k, cfg);
    }

    let mut ms_samples = Vec::with_capacity(TIMED_ROUNDS);
    let mut routing_samples = Vec::with_capacity(TIMED_ROUNDS);
    let mut leaf_samples = Vec::with_capacity(TIMED_ROUNDS);

    for _ in 0..TIMED_ROUNDS {
        mtree::reset_knn_visit_stats();
        let start = std::time::Instant::now();
        for (i, needle) in needles.iter().enumerate() {
            let seed = seeds.get(i).copied().flatten();
            let mut cfg = KnnConfig::new();
            if let Some(s) = seed {
                cfg.seed = Some(s);
            }
            let _ = tree.knn_search(needle, k, cfg);
        }
        let elapsed = start.elapsed();
        let s = mtree::take_knn_visit_stats();
        let q = needles.len() as f64;
        ms_samples.push(elapsed.as_secs_f64() * 1000.0 / q);
        routing_samples.push(s.routing_nodes as f64 / q);
        leaf_samples.push(s.leaves as f64 / q);
    }

    (
        median_of(ms_samples),
        median_of(routing_samples),
        median_of(leaf_samples),
    )
}

/// Measure one knn_batch call. Returns (avg_ms, avg_routing, avg_leaves).
fn measure_batch(
    tree: &Tree,
    point_refs: &[&'static (i64, i64)],
    seeds: &[Option<EntryId>],
    k: usize,
) -> (f64, f64, f64) {
    // Warmup
    let _ = tree.knn_batch(point_refs, k, seeds);

    let mut ms_samples = Vec::with_capacity(TIMED_ROUNDS);
    let mut routing_samples = Vec::with_capacity(TIMED_ROUNDS);
    let mut leaf_samples = Vec::with_capacity(TIMED_ROUNDS);

    for _ in 0..TIMED_ROUNDS {
        mtree::reset_knn_visit_stats();
        let start = std::time::Instant::now();
        let _ = tree.knn_batch(point_refs, k, seeds);
        let elapsed = start.elapsed();
        let s = mtree::take_knn_visit_stats();
        let q = point_refs.len() as f64;
        ms_samples.push(elapsed.as_secs_f64() * 1000.0 / q);
        routing_samples.push(s.routing_nodes as f64 / q);
        leaf_samples.push(s.leaves as f64 / q);
    }

    (
        median_of(ms_samples),
        median_of(routing_samples),
        median_of(leaf_samples),
    )
}

/// Measure N× knn_search with active filter. Returns (avg_ms, avg_routing, avg_leaves).
fn measure_single_active(
    tree: &Tree,
    needles: &[(i64, i64)],
    k: usize,
) -> (f64, f64, f64) {
    // Warmup
    for needle in needles {
        let mut cfg = KnnConfig::new().with_active(|id: EntryId, _v: &bool| id.slot_index() % 2 == 0);
        let _ = tree.knn_search(needle, k, cfg);
    }

    let mut ms_samples = Vec::with_capacity(TIMED_ROUNDS);
    let mut routing_samples = Vec::with_capacity(TIMED_ROUNDS);
    let mut leaf_samples = Vec::with_capacity(TIMED_ROUNDS);

    for _ in 0..TIMED_ROUNDS {
        mtree::reset_knn_visit_stats();
        let start = std::time::Instant::now();
        for needle in needles {
            let mut cfg = KnnConfig::new().with_active(|id: EntryId, _v: &bool| id.slot_index() % 2 == 0);
            let _ = tree.knn_search(needle, k, cfg);
        }
        let elapsed = start.elapsed();
        let s = mtree::take_knn_visit_stats();
        let q = needles.len() as f64;
        ms_samples.push(elapsed.as_secs_f64() * 1000.0 / q);
        routing_samples.push(s.routing_nodes as f64 / q);
        leaf_samples.push(s.leaves as f64 / q);
    }

    (
        median_of(ms_samples),
        median_of(routing_samples),
        median_of(leaf_samples),
    )
}

/// Measure one knn_active_batch call. Returns (avg_ms, avg_routing, avg_leaves).
fn measure_active_batch(
    tree: &Tree,
    point_refs: &[&'static (i64, i64)],
    seeds: &[Option<EntryId>],
    k: usize,
) -> (f64, f64, f64) {
    // Warmup
    let _ = tree.knn_active_batch(point_refs, k, seeds, |_id| true);

    let mut ms_samples = Vec::with_capacity(TIMED_ROUNDS);
    let mut routing_samples = Vec::with_capacity(TIMED_ROUNDS);
    let mut leaf_samples = Vec::with_capacity(TIMED_ROUNDS);

    for _ in 0..TIMED_ROUNDS {
        mtree::reset_knn_visit_stats();
        let start = std::time::Instant::now();
        let _ = tree.knn_active_batch(point_refs, k, seeds, |id| id.slot_index() % 2 == 0);
        let elapsed = start.elapsed();
        let s = mtree::take_knn_visit_stats();
        let q = point_refs.len() as f64;
        ms_samples.push(elapsed.as_secs_f64() * 1000.0 / q);
        routing_samples.push(s.routing_nodes as f64 / q);
        leaf_samples.push(s.leaves as f64 / q);
    }

    (
        median_of(ms_samples),
        median_of(routing_samples),
        median_of(leaf_samples),
    )
}

/// Measure N× knn_from_entry. Returns (avg_ms, avg_routing, avg_leaves).
fn measure_single_from_entry(
    tree: &Tree,
    obs: &[EntryId],
    k: usize,
) -> (f64, f64, f64) {
    // Warmup
    for &id in obs {
        let _ = tree.knn_from_entry(id, k, false, ());
    }

    let mut ms_samples = Vec::with_capacity(TIMED_ROUNDS);
    let mut routing_samples = Vec::with_capacity(TIMED_ROUNDS);
    let mut leaf_samples = Vec::with_capacity(TIMED_ROUNDS);

    for _ in 0..TIMED_ROUNDS {
        mtree::reset_knn_visit_stats();
        let start = std::time::Instant::now();
        for &id in obs {
            let _ = tree.knn_from_entry(id, k, false, ());
        }
        let elapsed = start.elapsed();
        let s = mtree::take_knn_visit_stats();
        let q = obs.len() as f64;
        ms_samples.push(elapsed.as_secs_f64() * 1000.0 / q);
        routing_samples.push(s.routing_nodes as f64 / q);
        leaf_samples.push(s.leaves as f64 / q);
    }

    (
        median_of(ms_samples),
        median_of(routing_samples),
        median_of(leaf_samples),
    )
}

/// Measure one knn_from_observer_batch call. Returns (avg_ms, avg_routing, avg_leaves).
fn measure_from_entry_batch(
    tree: &Tree,
    obs: &[EntryId],
    k: usize,
) -> (f64, f64, f64) {
    // Warmup
    let _ = tree.knn_from_observer_batch(obs, k, false);

    let mut ms_samples = Vec::with_capacity(TIMED_ROUNDS);
    let mut routing_samples = Vec::with_capacity(TIMED_ROUNDS);
    let mut leaf_samples = Vec::with_capacity(TIMED_ROUNDS);

    for _ in 0..TIMED_ROUNDS {
        mtree::reset_knn_visit_stats();
        let start = std::time::Instant::now();
        let _ = tree.knn_from_observer_batch(obs, k, false);
        let elapsed = start.elapsed();
        let s = mtree::take_knn_visit_stats();
        let q = obs.len() as f64;
        ms_samples.push(elapsed.as_secs_f64() * 1000.0 / q);
        routing_samples.push(s.routing_nodes as f64 / q);
        leaf_samples.push(s.leaves as f64 / q);
    }

    (
        median_of(ms_samples),
        median_of(routing_samples),
        median_of(leaf_samples),
    )
}

fn main() {
    let report_dir = Path::new("reports");
    fs::create_dir_all(report_dir).expect("create reports/");
    let csv_path = report_dir.join("knn_batch.csv");
    let mut file = fs::File::create(&csv_path).expect("create csv");

    let mut stdout = std::io::stdout().lock();
    write_csv_header(&mut stdout);
    write_csv_header(&mut file);

    let mut rows = Vec::new();

    for &n in SIZES {
        let data = gen_active_data(n, 42);
        let (min, max, split) = node_params_for_capacity(n);
        let (tree, ids) = build_tree(min, max, split, &data);
        let needles = gen_needles(QUERY_COUNT, 7);
        let point_refs = needle_refs_static(&needles);

        // Nearest entry per needle as seed hint.
        let nearest_ids: Vec<_> = needles
            .iter()
            .map(|needle| tree.knn_search(needle, 1, ())[0].0)
            .collect();
        let seeds_nearest: Vec<Option<EntryId>> = nearest_ids.into_iter().map(Some).collect();
        let seeds_none: Vec<Option<EntryId>> = vec![None; QUERY_COUNT];

        for &k in KS {
            // --- search_none (single) ---
            let (ms, routing, leaves) = measure_single_search(&tree, &needles, &seeds_none, k);
            let baseline_ms = ms;
            let row = Row {
                n, k, mode: ReportMode::SearchNone.as_str(), is_batch: false,
                avg_ms: ms, avg_routing: routing, avg_leaves: leaves,
                speedup_vs_single: f64::NAN,
            };
            write_csv_row(&mut stdout, &row);
            write_csv_row(&mut file, &row);
            rows.push(row);

            // --- batch_none ---
            let (ms, routing, leaves) = measure_batch(&tree, &point_refs, &seeds_none, k);
            let row = Row {
                n, k, mode: ReportMode::BatchNone.as_str(), is_batch: true,
                avg_ms: ms, avg_routing: routing, avg_leaves: leaves,
                speedup_vs_single: if ms > 0.0 { baseline_ms / ms } else { f64::NAN },
            };
            write_csv_row(&mut stdout, &row);
            write_csv_row(&mut file, &row);
            rows.push(row);

            // --- search_seed (single) ---
            let (ms, routing, leaves) =
                measure_single_search(&tree, &needles, &seeds_nearest, k);
            let baseline_ms = ms;
            let row = Row {
                n, k, mode: ReportMode::SearchSeed.as_str(), is_batch: false,
                avg_ms: ms, avg_routing: routing, avg_leaves: leaves,
                speedup_vs_single: f64::NAN,
            };
            write_csv_row(&mut stdout, &row);
            write_csv_row(&mut file, &row);
            rows.push(row);

            // --- batch_seed ---
            let (ms, routing, leaves) =
                measure_batch(&tree, &point_refs, &seeds_nearest, k);
            let row = Row {
                n, k, mode: ReportMode::BatchSeed.as_str(), is_batch: true,
                avg_ms: ms, avg_routing: routing, avg_leaves: leaves,
                speedup_vs_single: if ms > 0.0 { baseline_ms / ms } else { f64::NAN },
            };
            write_csv_row(&mut stdout, &row);
            write_csv_row(&mut file, &row);
            rows.push(row);

            // --- search_active (single with active filter) ---
            let (ms, routing, leaves) = measure_single_active(&tree, &needles, k);
            let baseline_ms = ms;
            let row = Row {
                n, k, mode: ReportMode::SearchActive.as_str(), is_batch: false,
                avg_ms: ms, avg_routing: routing, avg_leaves: leaves,
                speedup_vs_single: f64::NAN,
            };
            write_csv_row(&mut stdout, &row);
            write_csv_row(&mut file, &row);
            rows.push(row);

            // --- batch_active ---
            let (ms, routing, leaves) =
                measure_active_batch(&tree, &point_refs, &seeds_none, k);
            let row = Row {
                n, k, mode: ReportMode::BatchActive.as_str(), is_batch: true,
                avg_ms: ms, avg_routing: routing, avg_leaves: leaves,
                speedup_vs_single: if ms > 0.0 { baseline_ms / ms } else { f64::NAN },
            };
            write_csv_row(&mut stdout, &row);
            write_csv_row(&mut file, &row);
            rows.push(row);

            // --- from_entry_single vs from_entry_batch ---
            let mut rng = StdRng::seed_from_u64(11);
            let obs: Vec<EntryId> = (0..QUERY_COUNT.min(n))
                .map(|_| ids[rng.gen_range(0..ids.len())])
                .collect();

            let (ms, routing, leaves) = measure_single_from_entry(&tree, &obs, k);
            let baseline_ms = ms;
            let row = Row {
                n, k, mode: ReportMode::FromEntrySingle.as_str(), is_batch: false,
                avg_ms: ms, avg_routing: routing, avg_leaves: leaves,
                speedup_vs_single: f64::NAN,
            };
            write_csv_row(&mut stdout, &row);
            write_csv_row(&mut file, &row);
            rows.push(row);

            let (ms, routing, leaves) = measure_from_entry_batch(&tree, &obs, k);
            let row = Row {
                n, k, mode: ReportMode::FromEntryBatch.as_str(), is_batch: true,
                avg_ms: ms, avg_routing: routing, avg_leaves: leaves,
                speedup_vs_single: if ms > 0.0 { baseline_ms / ms } else { f64::NAN },
            };
            write_csv_row(&mut stdout, &row);
            write_csv_row(&mut file, &row);
            rows.push(row);
        }
    }

    print_markdown(&rows);
    eprintln!("CSV written to {}", csv_path.display());
}
