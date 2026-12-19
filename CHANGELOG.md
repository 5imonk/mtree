# Changelog

## [Unreleased]

## [2.1.2]

Kompatible Erweiterung seit 2.1.1. Default-Bäume unverändert.

### Added

- Batched k-NN / Active-RkNN Query API: `MTree::knn_batch`, `MTree::knn_active_batch`, `MTree::knn_from_observer_batch`, `MTree::active_graph_neighbors_batch` (Modul `knn_batch`). Mehrere Punkte/Observer mit einem wiederverwendeten `QueryScratch` abfragen; Ergebnisse identisch zu den Einzelfunktionen.

### Changed

- Inkrementelle `max_knn_distance`-Updates im kNN-Graph.
- Distanzwerte über `DistanceType` statt unsicherer `f64`-Transmutes.

### Fixed

- kNN-Sortierung mit `total_cmp`, damit NaN-Distanzen nicht mehr paniken.

## [2.1.1]

Opt-in Active-RkNN-Schicht (Option A). Default-Bäume ohne Graph unverändert.

### Added

- Active-RkNN (Option A): zweiter `knn_graph_active` + Membership-Bitset + `max_knn_distance_active`.
- APIs: `with_knn_graphs` / `enable_active_knn_graph` / `with_capacity_hint_knn_graphs`, `set_active_membership`, `rebuild_active_graph`, `rknn_active_search` / `rknn_active_from_entry`, `knn_graph_active_neighbors`.
- Batch-Diff mit Auto-Rebuild-Schwelle (~25%); Tree-Erase/Update nur bei Active-Membership.
- SDO (Sibling): Active-Graph nach `fit` syncen; Graph-χ bevorzugt Active-Listen.

## [2.1.0]

Opt-in kNN-Graph / RkNN (Side-State A1–A5). Default-Bäume ohne Graph unverändert.

### Added

- Opt-in materialisierter kNN-Graph: `MTree::with_knn_graph`, `with_capacity_hint_knn_graph`, `insert_with_knn_hits`.
- Reverse-kNN: `rknn_search` / `rknn_search_eps` / `rknn_from_entry` mit `max_knn_distance`-Pruning.
- Insert-/Erase-Maintenance (Forward + Reverse); `update_key` über erase+reinsert.
- `RoutingNode::max_knn_distance`; Graph-APIs `knn_graph_enabled` / `knn_graph_k_max` / `knn_graph_neighbors`.
- Plan/Stand: `docs/RKNN_SDO_PLAN.md`; Stress-Tests inkl. Identity-ε-Metrik `d+|εa−εb|`.

## [2.0.0]

Breaking Release: Ownership-Arena, monomorphe Distanz und Query-Hotpath.

### Breaking

- `Distance::clone_box` entfernt; bisherige Overrides kompilieren nicht mehr.
- `MTree` hat einen neuen Typparameter `Dist` (Default `DynDistance`); Constructors speichern die Distanz monomorph statt als `Box<dyn Distance>`.
- Type-erased Distanz über `MTree::with_dyn_distance`; `with_distance` / `with_params` / `with_capacity_hint` sind monomorph.
- `MTree::new` für `Vec<f32>`/`Vec<f64>` nutzt `EuclideanDistance` direkt.
- `MTree: Clone` verlangt jetzt `V: Clone`, `S: Clone`, `Dist: Clone`.
- Default-Knotengrößen `16/64/16` (`DEFAULT_*`); `node_params_for_capacity`-Clamp `16…64` (vorher `5/100/20` bzw. `8…100`).
- `Query` / `RangeQuery` / `FilteredQuery` / `FilteredRangeQuery` leihen `&MTree` (Lifetime) und tragen `Dist`; kein Arc/Mutex-Sharing mehr über Query-Lebensdauer.
- `NodeStats::{add,remove}_descendant` nimmt `(&K, &V)` statt `&(K, V)`.

### Added

- `DynDistance`, `EuclideanDistance`, `QueryScratch`, `DEFAULT_{MIN,MAX}_NODE_SIZE`, `DEFAULT_SPLIT_SAMPLING`.
- `knn_search_with_scratch` / `knn_from_entry_with_scratch` für wiederverwendbaren Query-Scratch.
- Routing-Arena + `NodeId`; Queries unter `&self` ohne per-node Locks (parallele Reader bleiben erlaubt).
- Hotpath-Docs: `docs/PERF_HOTPATH_STREAM.md`, `docs/PERF_NEXT_SDO_SAFE.md`.

## [1.0.0]

Erste stabile API. `knn_search`, `knn_from_entry`, `search`, `range_search` und `iter` liefern `EntryId`. Key, Payload und Epsilon liest man mit `MTree::key`, `MTree::payload` und `MTree::epsilon`. Knoten und `PlaceholderQueue` bleiben intern.
