//! Benchmark: Active-RkNN membership flips — N× einzel vs Batch vs Rebuild.
//!
//! Run: cargo bench --bench rknn_active
//!
//! Auto-Rebuild-Schwelle in mtree: 25%. Misst rebuild / set_active_membership / N× Einzel-Flips.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use mtree::{EntryId, MTree};
use mtree_experiment::{gen_active_data, Euclid2d, Key2d};
use std::time::Duration;

fn build_dual_tree(
    k: usize,
    data: &[(Key2d, bool)],
) -> (
    MTree<Key2d, bool, f64, mtree::stats::DescendantCounter, Euclid2d>,
    Vec<EntryId>,
) {
    let mut tree = MTree::with_knn_graphs(k, k, Euclid2d);
    let mut ids = Vec::with_capacity(data.len());
    for &(key, active) in data {
        ids.push(tree.insert(key, active).unwrap());
    }
    let initial: Vec<EntryId> = ids
        .iter()
        .copied()
        .zip(data.iter())
        .filter(|(_, (_, a))| *a)
        .map(|(id, _)| id)
        .collect();
    tree.rebuild_active_graph(&initial);
    (tree, ids)
}

fn flip_sets(
    ids: &[EntryId],
    data: &[(Key2d, bool)],
    flip_frac: f64,
) -> (Vec<EntryId>, Vec<EntryId>, Vec<EntryId>) {
    let active: Vec<EntryId> = ids
        .iter()
        .copied()
        .zip(data.iter())
        .filter(|(_, (_, a))| *a)
        .map(|(id, _)| id)
        .collect();
    let idle: Vec<EntryId> = ids
        .iter()
        .copied()
        .zip(data.iter())
        .filter(|(_, (_, a))| !*a)
        .map(|(id, _)| id)
        .collect();
    let n_flip = ((active.len() as f64) * flip_frac).round() as usize;
    let n_flip = n_flip.max(1).min(active.len()).min(idle.len());
    let to_idle: Vec<_> = active.iter().copied().take(n_flip).collect();
    let to_active: Vec<_> = idle.iter().copied().take(n_flip).collect();
    let mut target = active;
    target.retain(|id| !to_idle.contains(id));
    target.extend(to_active.iter().copied());
    (to_active, to_idle, target)
}

fn bench_active_flip(c: &mut Criterion) {
    let mut group = c.benchmark_group("rknn_active_flip");
    group.measurement_time(Duration::from_secs(8));
    group.warm_up_time(Duration::from_secs(2));

    for &n in &[200usize, 1_000] {
        for &k in &[5usize, 20] {
            for &frac in &[0.05_f64, 0.25, 0.50] {
                let data = gen_active_data(n, 42 + n as u64);
                let (base, ids) = build_dual_tree(k, &data);
                let (to_active, to_idle, target) = flip_sets(&ids, &data, frac);
                let tag = format!("n{n}_k{k}_f{frac}");

                group.bench_with_input(
                    BenchmarkId::new(format!("rebuild_{tag}"), n),
                    &n,
                    |b, _| {
                        b.iter_batched(
                            || base.clone(),
                            |mut tree| {
                                tree.rebuild_active_graph(black_box(&target));
                                black_box(tree.is_active_member(target[0]));
                            },
                            criterion::BatchSize::LargeInput,
                        )
                    },
                );

                group.bench_with_input(
                    BenchmarkId::new(format!("batch_set_{tag}"), n),
                    &n,
                    |b, _| {
                        b.iter_batched(
                            || base.clone(),
                            |mut tree| {
                                tree.set_active_membership(
                                    black_box(&to_active),
                                    black_box(&to_idle),
                                );
                                black_box(tree.knn_graph_active_enabled());
                            },
                            criterion::BatchSize::LargeInput,
                        )
                    },
                );

                group.bench_with_input(
                    BenchmarkId::new(format!("single_loop_{tag}"), n),
                    &n,
                    |b, _| {
                        b.iter_batched(
                            || base.clone(),
                            |mut tree| {
                                for &id in &to_idle {
                                    tree.set_active_membership(&[], &[id]);
                                }
                                for &id in &to_active {
                                    tree.set_active_membership(&[id], &[]);
                                }
                                black_box(tree.knn_graph_active_enabled());
                            },
                            criterion::BatchSize::LargeInput,
                        )
                    },
                );
            }
        }
    }
    group.finish();
}

criterion_group!(benches, bench_active_flip);
criterion_main!(benches);
