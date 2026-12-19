// Copyright (c) 2020 CN Group, TU Wien
// Released under the GNU Lesser General Public License version 3,
// see accompanying file LICENSE or <https://www.gnu.org/licenses/>.

//! Batched k-NN / Active-RkNN Query API.
//!
//! Batch-Varianten der k-NN- und Active-Graph-Queries. Mehrere
//! Observer/Punkte werden mit einem einzigen wiederverwendeten
//! [`QueryScratch`](crate::scratch::QueryScratch) abgefragt, was
//! wiederholte Einzelaufrufe effizienter macht.

use crate::entry::EntryId;
use crate::search_config::{KnnConfig, NoFilter};
use crate::scratch::with_tls_scratch;
use crate::stats::NodeStats;
use crate::tree::{dist_value_as_f64, DistanceType, MTree};
use std::hash::Hash;

impl<K, V, D, S, Dist> MTree<K, V, D, S, Dist>
where
    K: Clone + Send + Sync + Hash + Eq + Default,
    V: Send + Sync,
    D: DistanceType,
    S: NodeStats<K, V> + Default + Clone,
    Dist: crate::distance::Distance<K, Output = D>,
{
    /// Mehrere Punkte auf einmal: k-Nearest-Neighbors pro Punkt.
    ///
    /// `seeds[i]` ist ein optionaler nearby Observer für M-Tree-Pruning bei
    /// `points[i]`. Der Seed dient als Pruning-Hint (dessen Leaf wird zuerst
    /// besucht, die echte Distanz wird berechnet), er ist nicht Teil des
    /// Ergebnisses.
    ///
    /// Rückgabe: Ein `Vec` pro Eingabepunkt, jeweils sortiert nach Entfernung
    /// (aufsteigend). Die Entfernung ist die erweiterte Metrik
    /// `d(K,K) + |εa − εb|` als `f64`.
    ///
    /// # Beispiel
    ///
    /// ```rust
    /// # use mtree::MTree;
    /// # use mtree::distance::Distance;
    /// # use mtree::stats::DescendantCounter;
    /// struct Euclid2d;
    /// impl Distance<(i64, i64)> for Euclid2d {
    ///     type Output = f64;
    ///     fn distance(&self, a: &(i64, i64), b: &(i64, i64)) -> f64 {
    ///         let dx = (a.0 - b.0) as f64;
    ///         let dy = (a.1 - b.1) as f64;
    ///         (dx * dx + dy * dy).sqrt()
    ///     }
    /// }
    /// let mut tree: MTree<(i64, i64), (), f64, DescendantCounter, Euclid2d> =
    ///     MTree::with_distance(Euclid2d);
    /// let _ = tree.insert((0, 0), ());
    /// let _ = tree.insert((1, 1), ());
    /// let _ = tree.insert((2, 2), ());
    /// let results = tree.knn_batch(
    ///     &[&(0, 0), &(2, 2)],
    ///     2,
    ///     &[None, None],
    /// );
    /// assert_eq!(results.len(), 2);
    /// ```
    pub fn knn_batch(
        &self,
        points: &[&K],
        k: usize,
        seeds: &[Option<EntryId>],
    ) -> Vec<Vec<(EntryId, f64)>> {
        debug_assert_eq!(
            points.len(),
            seeds.len(),
            "points and seeds must have the same length"
        );
        with_tls_scratch(|scratch| {
            let mut out = Vec::with_capacity(points.len());
            for (i, point) in points.iter().enumerate() {
                let seed = seeds.get(i).copied().flatten();
                let mut cfg = KnnConfig::<D, NoFilter>::new();
                if let Some(seed_id) = seed {
                    cfg.seed = Some(seed_id);
                }
                let hits = self.knn_search_with_scratch(point, k, cfg, scratch);
                out.push(
                    hits.into_iter()
                        .map(|(id, dist)| (id, dist_value_as_f64(dist)))
                        .collect(),
                );
            }
            out
        })
    }

    /// Mehrere Punkte auf einmal: k-Nearest-**active**-Observer pro Punkt.
    ///
    /// `is_active` filtert beobachtete Observer heraus; nur aktive Einträge
    /// zählen für `k` und den Pruning-Radius. `seeds[i]` ist ein optionaler
    /// nearby Observer für M-Tree-Pruning bei `points[i]`.
    ///
    /// Rückgabe: Ein `Vec` pro Eingabepunkt, jeweils sortiert nach Entfernung
    /// (aufsteigend), enthält nur aktive Observer.
    ///
    /// Die Entfernung ist die erweiterte Metrik `d(K,K) + |εa − εb|` als `f64`.
    pub fn knn_active_batch(
        &self,
        points: &[&K],
        k: usize,
        seeds: &[Option<EntryId>],
        is_active: impl Fn(EntryId) -> bool,
    ) -> Vec<Vec<(EntryId, f64)>> {
        debug_assert_eq!(
            points.len(),
            seeds.len(),
            "points and seeds must have the same length"
        );
        with_tls_scratch(|scratch| {
            let mut out = Vec::with_capacity(points.len());
            for (i, point) in points.iter().enumerate() {
                let seed = seeds.get(i).copied().flatten();
                let mut cfg = KnnConfig::<D, NoFilter>::new();
                if let Some(seed_id) = seed {
                    cfg.seed = Some(seed_id);
                }
                // `is_active` wird per &-Referenz erfasst (kein `move`),
                // damit es über alle Iterationen hinweg nutzbar bleibt.
                let cfg = cfg.with_active(|id: EntryId, _v: &V| is_active(id));
                let hits = self.knn_search_with_scratch(point, k, cfg, scratch);
                out.push(
                    hits.into_iter()
                        .map(|(id, dist)| (id, dist_value_as_f64(dist)))
                        .collect(),
                );
            }
            out
        })
    }

    /// Mehrere Observer auf einmal: k-Nearest-**andere** Observer von jedem
    /// `obs`.
    ///
    /// Delegiert an [`MTree::knn_from_entry`] (FromEntry-Modus: der Observer
    /// selbst hat Distanz 0, sein Leaf wird zuerst besucht).
    /// `include_self` bestimmt, ob der Observer selbst in der Liste erscheinen
    /// darf.
    ///
    /// Rückgabe: `None` wenn der Observer unbekannt ist, sonst ein `Vec` pro
    /// Observer, sortiert nach Entfernung (aufsteigend).
    ///
    /// Die Entfernung ist die erweiterte Metrik `d(K,K) + |εa − εb|` als `f64`.
    pub fn knn_from_observer_batch(
        &self,
        obs: &[EntryId],
        k: usize,
        include_self: bool,
    ) -> Vec<Option<Vec<(EntryId, f64)>>> {
        with_tls_scratch(|scratch| {
            obs.iter()
                .map(|&id| {
                    let hits = self.knn_from_entry_with_scratch(id, k, include_self, (), scratch);
                    hits.map(|hits| {
                        hits.into_iter()
                            .map(|(id, dist)| (id, dist_value_as_f64(dist)))
                            .collect()
                    })
                })
                .collect()
        })
    }

    /// Mehrere Observer auf einmal: Active-Graph-Nachbarn (bis zu `limit`).
    ///
    /// Liest die bereits materialisierte Forward-Liste aus dem Active-kNN-Graphen
    /// und schneidet sie auf `limit` Einträge. Keine Traversierung des Baums.
    ///
    /// Rückgabe: `None` wenn der Active-Graph nicht aktiviert ist oder der
    /// Observer kein Mitglied des Active-Universums ist. sonst ein `Vec` pro
    /// Observer mit bis zu `limit` Einträgen, sortiert nach Entfernung
    /// (aufsteigend, wie im Graph gespeichert).
    pub fn active_graph_neighbors_batch(
        &self,
        obs: &[EntryId],
        limit: usize,
    ) -> Vec<Option<Vec<(EntryId, f64)>>> {
        obs.iter()
            .map(|&id| {
                self.knn_graph_active_neighbors(id)
                    .map(|list| list.iter().take(limit).copied().collect())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::Distance;

    /// Euklidische Distanz für (i64, i64) — wie in `src/tests.rs`.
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

    type TestTree = MTree<(i64, i64), (), f64, crate::stats::DescendantCounter, Euclid2d>;

    fn make_tree() -> TestTree {
        let mut tree: TestTree = MTree::with_distance(Euclid2d);
        let _ = tree.insert((0, 0), ());
        let _ = tree.insert((1, 0), ());
        let _ = tree.insert((0, 1), ());
        let _ = tree.insert((1, 1), ());
        let _ = tree.insert((2, 2), ());
        tree
    }

    #[test]
    fn test_knn_batch_matches_single() {
        let tree = make_tree();
        let ids: Vec<EntryId> = tree.iter().collect();
        let points: Vec<(i64, i64)> = ids.iter().map(|id| tree.key(*id).unwrap()).collect();
        let point_refs: Vec<&(i64, i64)> = points.iter().collect();
        let seeds: Vec<Option<EntryId>> = vec![None; point_refs.len()];

        let batch = tree.knn_batch(&point_refs, 3, &seeds);
        assert_eq!(batch.len(), point_refs.len());

        for (i, point) in point_refs.iter().enumerate() {
            let single: Vec<(EntryId, f64)> = tree.knn_search(*point, 3, ());
            assert_eq!(batch[i], single, "mismatch at point {}", i);
        }
    }

    #[test]
    fn test_knn_batch_with_seeds_matches_single() {
        let tree = make_tree();
        let ids: Vec<EntryId> = tree.iter().collect();
        let points: Vec<(i64, i64)> = ids.iter().map(|id| tree.key(*id).unwrap()).collect();
        let point_refs: Vec<&(i64, i64)> = points.iter().collect();
        let seeds: Vec<Option<EntryId>> = ids.iter().map(|&id| Some(id)).collect();

        let batch = tree.knn_batch(&point_refs, 3, &seeds);
        assert_eq!(batch.len(), point_refs.len());

        for (i, point) in point_refs.iter().enumerate() {
            let mut cfg = KnnConfig::<f64, NoFilter>::new();
            cfg.seed = seeds[i];
            let single: Vec<(EntryId, f64)> = tree.knn_search(*point, 3, cfg);
            assert_eq!(batch[i], single, "mismatch at point {}", i);
        }
    }

    #[test]
    fn test_knn_batch_empty() {
        let tree = make_tree();
        let batch: Vec<Vec<(EntryId, f64)>> = tree.knn_batch(&[], 3, &[]);
        assert!(batch.is_empty());
    }

    #[test]
    fn test_knn_batch_k_zero() {
        let tree = make_tree();

        let points: Vec<(i64, i64)> = vec![(0, 0), (1, 0)];
        let point_refs: Vec<&(i64, i64)> = points.iter().collect();
        let seeds: Vec<Option<EntryId>> = vec![None, None];

        let batch = tree.knn_batch(&point_refs, 0, &seeds);
        assert_eq!(batch.len(), 2);
        for hits in &batch {
            assert!(hits.is_empty());
        }
    }

    #[test]
    fn test_knn_active_batch_matches_single() {
        let tree = make_tree();
        let ids: Vec<EntryId> = tree.iter().collect();
        let points: Vec<(i64, i64)> = ids.iter().map(|id| tree.key(*id).unwrap()).collect();
        let point_refs: Vec<&(i64, i64)> = points.iter().collect();
        let seeds: Vec<Option<EntryId>> = vec![None; point_refs.len()];

        // Alle Einträge sind aktiv → gleich mit knn_batch
        let is_active = |_id: EntryId| true;
        let batch = tree.knn_active_batch(&point_refs, 3, &seeds, is_active);
        assert_eq!(batch.len(), point_refs.len());

        for (i, point) in point_refs.iter().enumerate() {
            let mut cfg = KnnConfig::<f64, NoFilter>::new();
            cfg.seed = seeds[i];
            let cfg = cfg.with_active(|_id: EntryId, _v: &()| true);
            let single: Vec<(EntryId, f64)> = tree.knn_search(*point, 3, cfg);
            assert_eq!(batch[i], single, "mismatch at point {}", i);
        }
    }

    #[test]
    fn test_knn_active_batch_filters_inactive() {
        let tree = make_tree();
        let ids: Vec<EntryId> = tree.iter().collect();
        let points: Vec<(i64, i64)> = ids.iter().map(|id| tree.key(*id).unwrap()).collect();
        let point_refs: Vec<&(i64, i64)> = points.iter().collect();
        let seeds: Vec<Option<EntryId>> = vec![None; point_refs.len()];

        // Nur der erste Eintrag ist aktiv
        let first_id = ids[0];
        let is_active = move |id: EntryId| id == first_id;
        let batch = tree.knn_active_batch(&point_refs, 3, &seeds, is_active);
        assert_eq!(batch.len(), point_refs.len());

        for (i, point) in point_refs.iter().enumerate() {
            let mut cfg = KnnConfig::<f64, NoFilter>::new();
            cfg.seed = seeds[i];
            let cfg = cfg.with_active(move |id: EntryId, _v: &()| id == first_id);
            let single: Vec<(EntryId, f64)> = tree.knn_search(*point, 3, cfg);
            assert_eq!(batch[i], single, "mismatch at point {}", i);
        }
    }

    #[test]
    fn test_knn_from_observer_batch_matches_single() {
        let tree = make_tree();
        let ids: Vec<EntryId> = tree.iter().collect();

        let batch = tree.knn_from_observer_batch(&ids, 3, false);
        assert_eq!(batch.len(), ids.len());

        for (i, &id) in ids.iter().enumerate() {
            let single = tree.knn_from_entry(id, 3, false, ()).unwrap_or_default();
            assert_eq!(batch[i], Some(single), "mismatch at observer {}", i);
        }
    }

    #[test]
    fn test_knn_from_observer_batch_include_self() {
        let tree = make_tree();
        let ids: Vec<EntryId> = tree.iter().collect();
        let id = ids[0];

        let batch = tree.knn_from_observer_batch(&[id], 3, true);
        assert_eq!(batch.len(), 1);
        let hits = batch[0].as_ref().unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0], (id, 0.0), "self should be first with distance 0");
    }

    #[test]
    fn test_knn_from_observer_batch_unknown_observer() {
        let tree = make_tree();
        let unknown = EntryId::from_index(999);
        let batch = tree.knn_from_observer_batch(&[unknown], 3, false);
        assert_eq!(batch, vec![None]);
    }

    #[test]
    fn test_active_graph_neighbors_batch_matches_single() {
        let mut tree: TestTree = MTree::with_knn_graphs(5, 5, Euclid2d);
        let mut ids = Vec::new();
        for p in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 2)] {
            ids.push(tree.insert(p, ()).unwrap());
        }
        tree.set_active_membership(&ids, &[]);
        tree.rebuild_active_graph(&ids);

        let batch = tree.active_graph_neighbors_batch(&ids, 3);
        assert_eq!(batch.len(), ids.len());

        for (i, &id) in ids.iter().enumerate() {
            let single = tree.knn_graph_active_neighbors(id).unwrap_or(&[]);
            let single: Vec<(EntryId, f64)> = single.iter().take(3).copied().collect();
            assert_eq!(batch[i], Some(single), "mismatch at observer {}", i);
        }
    }

    #[test]
    fn test_active_graph_neighbors_batch_limit() {
        let mut tree: TestTree = MTree::with_knn_graphs(5, 5, Euclid2d);
        let mut ids = Vec::new();
        for p in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 2)] {
            ids.push(tree.insert(p, ()).unwrap());
        }
        tree.set_active_membership(&ids, &[]);
        tree.rebuild_active_graph(&ids);

        let batch = tree.active_graph_neighbors_batch(&ids, 1);
        assert_eq!(batch.len(), ids.len());
        for hits in &batch {
            let hits = hits.as_ref().unwrap();
            assert!(hits.len() <= 1);
        }
    }

    #[test]
    fn test_active_graph_neighbors_batch_graph_disabled() {
        let tree = make_tree();
        let ids: Vec<EntryId> = tree.iter().collect();

        let batch = tree.active_graph_neighbors_batch(&ids, 5);
        for hits in &batch {
            assert_eq!(*hits, None);
        }
    }
}
