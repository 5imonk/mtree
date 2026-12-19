//! Benchmark: batched k-NN / Active-RkNN query API (mtree ≥2.1.1).
//!
//! Run: cargo bench --bench knn_batch
//!
//! Compares the batched query API (single QueryScratch reused across all
//! points) against N× individual calls:
//! - knn_batch            vs. N× knn_search (no seed / with seed)
//! - knn_active_batch     vs. N× knn_search with active filter
//! - knn_from_observer_batch vs N× knn_from_entry
//! - active_graph_neighbors_batch vs N× knn_graph_active_neighbors
//!
//! Uses mtree_experiment helpers where possible; defines its own Euclid2d
//! tree type because benches use bool payload (Active) for the active-filter
//! comparison.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use mtree::distance::Distance;
use mtree::{EntryId, KnnConfig, MTree};
use mtree_experiment::gen_active_data;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::time::Duration;

const NEEDLE_COUNT: usize = 256;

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

/// Tree with bool payload (Active flag) so we can benchmark filtered queries.
type Tree = MTree<(i64, i64), bool, f64, mtree::stats::DescendantCounter, Euclid2d>;

#[derive(Clone, Copy)]
enum Policy {
    Fixed,
    Scaled,
}

impl Policy {
    fn as_str(self) -> &'static str {
        match self {
            Policy::Fixed => "fixed",
            Policy::Scaled => "scaled",
        }
    }
}

fn new_tree(policy: Policy, n: usize) -> Tree {
    match policy {
        Policy::Fixed => MTree::with_distance(Euclid2d),
        Policy::Scaled => MTree::with_capacity_hint(n, Euclid2d),
    }
}

fn gen_data(n: usize, seed: u64) -> Vec<((i64, i64), bool)> {
    gen_active_data(n, seed)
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

/// Prepared tree + needles + seeds for batched vs. single comparison.
struct Prepared {
    tree: Tree,
    ids: Vec<EntryId>,
    needles: Vec<(i64, i64)>,
    point_refs: Vec<&'static (i64, i64)>, // safe: needles outlive the bench run
    seeds_none: Vec<Option<EntryId>>,
    seeds_nearest: Vec<Option<EntryId>>,
}

fn prepare(n: usize, policy: Policy, k: usize) -> Prepared {
    let data = gen_data(n, 42);
    let needles = gen_needles(NEEDLE_COUNT, 7);
    let mut tree = new_tree(policy, n);
    let mut ids = Vec::with_capacity(n);
    for (key, active) in &data {
        ids.push(tree.insert(*key, *active).unwrap());
    }

    // Nearest entry per needle as seed hint.
    let nearest_ids: Vec<_> = needles
        .iter()
        .map(|needle| tree.knn_search(needle, 1, ())[0].0)
        .collect();

    // Needle references — needles outlive this bench group (static lifetime).
    let needle_refs: Vec<&(i64, i64)> = needles.iter().collect();
    let point_refs: Vec<&'static (i64, i64)> = unsafe {
        std::mem::transmute::<Vec<&(i64, i64)>, Vec<&'static (i64, i64)>>(needle_refs)
    };

    let seeds_none: Vec<Option<EntryId>> = vec![None; NEEDLE_COUNT];
    let seeds_nearest: Vec<Option<EntryId>> = nearest_ids.into_iter().map(Some).collect();

    Prepared {
        tree,
        ids,
        needles,
        point_refs,
        seeds_none,
        seeds_nearest,
    }
}

// ---------------------------------------------------------------------------
// knn_batch vs N× knn_search
// ---------------------------------------------------------------------------

fn bench_knn_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("knn_batch");
    group.sample_size(20);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(5));

    let ks = [1usize, 10, 50];
    let sizes = [1_000usize, 10_000, 100_000];

    for &n in &sizes {
        for policy in [Policy::Fixed, Policy::Scaled] {
            let prep = prepare(n, policy, 10); // k is per-bench below
            let prefix = format!("n={n}/policy={}/", policy.as_str());

            for &k in &ks {
                // --- single: N× knn_search, no seed ---
                let id_single_none = BenchmarkId::new(format!("{prefix}single_none_k{k}"), n);
                group.bench_with_input(id_single_none, &prep, |b, prep| {
                    b.iter(|| {
                        for needle in &prep.needles {
                            black_box(prep.tree.knn_search(needle, k, ()));
                        }
                    })
                });

                // --- batch: knn_batch, no seed ---
                let id_batch_none = BenchmarkId::new(format!("{prefix}batch_none_k{k}"), n);
                group.bench_with_input(id_batch_none, &prep, |b, prep| {
                    b.iter(|| {
                        black_box(prep.tree.knn_batch(&prep.point_refs, k, &prep.seeds_none));
                    })
                });

                // --- single: N× knn_search with nearest seed ---
                let id_single_seed = BenchmarkId::new(format!("{prefix}single_seed_k{k}"), n);
                group.bench_with_input(id_single_seed, &prep, |b, prep| {
                    let seeds = &prep.seeds_nearest;
                    b.iter(|| {
                        for (i, needle) in prep.needles.iter().enumerate() {
                            let mut cfg = KnnConfig::new();
                            cfg.seed = seeds[i];
                            black_box(prep.tree.knn_search(needle, k, cfg));
                        }
                    })
                });

                // --- batch: knn_batch with nearest seed ---
                let id_batch_seed = BenchmarkId::new(format!("{prefix}batch_seed_k{k}"), n);
                group.bench_with_input(id_batch_seed, &prep, |b, prep| {
                    b.iter(|| {
                        black_box(prep.tree.knn_batch(
                            &prep.point_refs,
                            k,
                            &prep.seeds_nearest,
                        ));
                    })
                });
            }
        }
    }

    group.finish();
}

// ---------------------------------------------------------------------------
// knn_active_batch vs N× knn_search with active filter
// ---------------------------------------------------------------------------

fn bench_knn_active_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("knn_active_batch");
    group.sample_size(20);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(5));

    let ks = [1usize, 10, 50];
    let sizes = [1_000usize, 10_000, 100_000];

    for &n in &sizes {
        for policy in [Policy::Fixed, Policy::Scaled] {
            let data = gen_active_data(n, 42);
            let mut tree = new_tree(policy, n);
            let mut ids = Vec::with_capacity(n);
            for (key, active) in &data {
                ids.push(tree.insert(*key, *active).unwrap());
            }

            let needles = gen_needles(NEEDLE_COUNT, 7);
            let needle_refs: Vec<&(i64, i64)> = needles.iter().collect();
            let point_refs: Vec<&'static (i64, i64)> = unsafe {
                std::mem::transmute::<Vec<&(i64, i64)>, Vec<&'static (i64, i64)>>(needle_refs)
            };
            let seeds: Vec<Option<EntryId>> = vec![None; NEEDLE_COUNT];

            for &k in &ks {
                let prefix = format!("n={n}/policy={}/k{k}/", policy.as_str());

                // --- single: N× knn_search with active filter ---
                let id_single = BenchmarkId::new(format!("{prefix}single"), n);
                group.bench_with_input(id_single, &n, |b, _| {
                    let mut tree_clone = tree.clone();
                    b.iter(|| {
                        for needle in &needles {
                            let mut cfg = KnnConfig::new().with_active(
                                |id: EntryId, _v: &bool| tree_clone.payload(id).unwrap_or(false),
                            );
                            black_box(tree_clone.knn_search(needle, k, cfg));
                        }
                    })
                });

                // --- batch: knn_active_batch ---
                let id_batch = BenchmarkId::new(format!("{prefix}batch"), n);
                group.bench_with_input(id_batch, &n, |b, _| {
                    let mut tree_clone = tree.clone();
                    b.iter(|| {
                        black_box(tree_clone.knn_active_batch(
                            &point_refs,
                            k,
                            &seeds,
                            |id: EntryId| tree_clone.payload(id).unwrap_or(false),
                        ));
                    })
                });
            }
        }
    }

    group.finish();
}

// ---------------------------------------------------------------------------
// knn_from_observer_batch vs N× knn_from_entry
// ---------------------------------------------------------------------------

fn bench_knn_from_observer_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("knn_from_observer_batch");
    group.sample_size(20);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(5));

    let ks = [1usize, 10, 50];
    let sizes = [1_000usize, 10_000, 100_000];

    for &n in &sizes {
        for policy in [Policy::Fixed, Policy::Scaled] {
            let data = gen_active_data(n, 42);
            let mut tree = new_tree(policy, n);
            let mut ids = Vec::with_capacity(n);
            for (key, active) in &data {
                ids.push(tree.insert(*key, *active).unwrap());
            }

            // Sample 256 observer ids.
            let mut rng = StdRng::seed_from_u64(11);
            let obs: Vec<EntryId> = (0..NEEDLE_COUNT.min(n))
                .map(|_| ids[rng.gen_range(0..ids.len())])
                .collect();

            for &k in &ks {
                let prefix = format!("n={n}/policy={}/k{k}/", policy.as_str());

                // --- single: N× knn_from_entry ---
                let id_single = BenchmarkId::new(format!("{prefix}single"), n);
                group.bench_with_input(id_single, &n, |b, _| {
                    let mut tree_clone = tree.clone();
                    let obs_clone = obs.clone();
                    b.iter(|| {
                        for &id in &obs_clone {
                            black_box(tree_clone.knn_from_entry(id, k, false, ()));
                        }
                    })
                });

                // --- batch: knn_from_observer_batch ---
                let id_batch = BenchmarkId::new(format!("{prefix}batch"), n);
                group.bench_with_input(id_batch, &n, |b, _| {
                    let mut tree_clone = tree.clone();
                    let obs_clone = obs.clone();
                    b.iter(|| {
                        black_box(tree_clone.knn_from_observer_batch(&obs_clone, k, false));
                    })
                });
            }
        }
    }

    group.finish();
}

// ---------------------------------------------------------------------------
// active_graph_neighbors_batch vs N× knn_graph_active_neighbors
// ---------------------------------------------------------------------------

fn bench_active_graph_neighbors_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("active_graph_neighbors_batch");
    group.sample_size(20);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(5));

    let ks = [5usize, 20];
    let sizes = [1_000usize, 10_000, 100_000];

    for &n in &sizes {
        for &k in &ks {
            let data = gen_active_data(n, 42);
            let mut tree = MTree::with_knn_graphs(k, k, Euclid2d);
            let mut ids = Vec::with_capacity(n);
            for (key, active) in &data {
                ids.push(tree.insert(*key, *active).unwrap());
            }
            let active_ids: Vec<EntryId> = ids
                .iter()
                .zip(data.iter())
                .filter(|(_, (_, a))| *a)
                .map(|(id, _)| *id)
                .collect();
            tree.set_active_membership(&active_ids, &[]);
            tree.rebuild_active_graph(&active_ids);

            let limit = k;

            let prefix = format!("n={n}/k{k}/limit{limit}/");

            // --- single: N× knn_graph_active_neighbors ---
            let id_single = BenchmarkId::new(format!("{prefix}single"), n);
            group.bench_with_input(id_single, &n, |b, _| {
                let mut tree_clone = tree.clone();
                let ids_clone = active_ids.clone();
                b.iter(|| {
                    for &id in &ids_clone {
                        black_box(tree_clone.knn_graph_active_neighbors(id));
                    }
                })
            });

            // --- batch: active_graph_neighbors_batch ---
            let id_batch = BenchmarkId::new(format!("{prefix}batch"), n);
            group.bench_with_input(id_batch, &n, |b, _| {
                let mut tree_clone = tree.clone();
                let ids_clone = active_ids.clone();
                b.iter(|| {
                    black_box(tree_clone.active_graph_neighbors_batch(&ids_clone, limit));
                })
            });
        }
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_knn_batch,
    bench_knn_active_batch,
    bench_knn_from_observer_batch,
    bench_active_graph_neighbors_batch
);
criterion_main!(benches);
