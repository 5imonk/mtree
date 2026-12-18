# AGENTS.md — Hinweise für KI-Agenten und Beiträger

Kurzkontext für Arbeit an diesem Workspace. Nutzer-Einstieg: [README.md](README.md). RkNN-Design gegen den Consumer: [docs/RKNN_SDO_PLAN.md](docs/RKNN_SDO_PLAN.md). Hotpath-Constraints: [docs/PERF_NEXT_SDO_SAFE.md](docs/PERF_NEXT_SDO_SAFE.md).

## Workspace

- Dieses Verzeichnis ist `main` von [`5imonk/mtree`](https://github.com/5imonk/mtree): eine Library-Crate (`src/lib.rs`), Version aus `Cargo.toml` (aktuell **2.1.1**, `mtree::VERSION`). Kein Workspace, keine Benches auf `main`.
- Primärer Consumer: [`../sdo`](../sdo) ([`AGENTS.md`](../sdo/AGENTS.md), [`ARCHITECTURE.md`](../sdo/ARCHITECTURE.md)). Pin dort `path = "../mtree"`, nicht stillschweigend auf Git umstellen und den Pin nicht ohne Auftrag anheben.
- **mtree ist Teil des SDO-Algorithmus.** Observer-Koordinaten sind M-Tree-Keys. Forward-kNN, der All-Live-Graph (`k_max = x`) und der Active-RkNN-Graph (Clustering, sobald χ gesetzt ist) kommen aus dieser Crate. `crates/sdo/src/tree_index.rs` mappt `ObserverIndex` ↔ `EntryId`.
- Sprache im Dialog mit dem Maintainer: **Deutsch**. README, Changelog und die Docs unter `docs/` bleiben Deutsch.
- Keine Secrets committen; keine Force-Pushes auf `main`; Commits nur auf ausdrückliche Anweisung. Lizenz LGPL-3.0. ELKI-Code nicht portieren (AGPL).

## Repo-Layout: Library und Standalone-Branch

`main` und die Mess-Harness teilen **keine** Historie. `experiment/benches` ist ein Orphan-Branch (eigener Root-Commit) und als Worktree ausgecheckt. Der Ordnername ist nur der lokale Checkout; Issues, PRs und CI liegen auf `5imonk/mtree`. Es gibt kein zweites GitHub-Repo `mtree-experiment`.

```
rust/
  mtree/               # main — diese Library
  mtree-experiment/    # experiment/benches — Criterion, Reports, Viz
  sdo/                 # Consumer, path = "../mtree"
```

| Worktree | Branch | Inhalt |
|----------|--------|--------|
| `.` (dieser Baum) | `main` | M-Tree, Queries, opt-in Live- und Active-kNN-Graph |
| `../mtree-experiment` | `experiment/benches` | Crate `mtree-experiment` (`publish = false`): Criterion-Benches, Report-Examples, Dashboard `viz/` |

Die Harness hängt per `path = "../mtree"` mit Feature `knn_stats` an **diesem** Checkout. Änderungen an der Library sind dort sofort sichtbar; die Harness-Quellen liegen nur auf dem Orphan. Hinweise für Arbeit in dem Worktree: [`../mtree-experiment/AGENTS.md`](../mtree-experiment/AGENTS.md). Diese Datei hier steht nur auf `main`.

Andere Remote-Branches (`release/*`, `feat/rknn-*`, `experiment/knn-seed-hint`, …) haben gemeinsame Historie mit `main` und sind Feature- oder Release-Branches, keine zweiten Standalone-Bäume. `release/*` sind Versionsstände, keine Arbeitskopie der Harness.

### Dieser Baum (`main`)

```
mtree/
├── src/
│   ├── tree.rs              # MTree: Insert, Erase, Cover, Graph-Hooks
│   ├── search.rs            # Forward-kNN, Range, Annulus (LB-PQ)
│   ├── query.rs             # Query / RangeQuery
│   ├── filtered/            # Filter (`with_active`, include_inactive)
│   ├── search_config.rs     # KnnConfig, SearchConfig, RangeSearchConfig
│   ├── rknn.rs              # Insert/Erase-Pflege der Graphen, rknn_*
│   ├── knn_graph.rs         # Side-State: Forward-Listen, Reverse, k_max
│   ├── node.rs              # RoutingNode / ObjectNode, max_knn_distance
│   ├── distance.rs          # Metrik, Point, Identity-ε
│   ├── entry.rs             # EntryId, DuplicateKey
│   ├── scratch.rs           # QueryScratch für &self-Queries
│   ├── stats.rs             # NodeStats
│   └── knn_stats/           # nur Feature knn_stats
├── docs/                    # RkNN-Plan, Hotpath-Handoffs
├── CHANGELOG.md
└── README.md
```

Öffentliche Suche bleibt `knn_search` / `knn_from_entry` / `search` / `range_search`. Graph ist opt-in: `with_knn_graph`, `with_knn_graphs`, `enable_active_knn_graph`, `set_active_membership`, `rknn_search`, `rknn_from_entry`, `rknn_active_*`. Feature `knn_stats` hat ausgeschaltet keinen Laufzeitanteil.

### Harness (`experiment/benches`)

```
mtree-experiment/
├── benches/     # criterion: mtree_benches, knn_seed_hint, rknn_graph, rknn_active
├── examples/    # CSV-Reports (Query-Matrix, Baseline, Stream-Mix, Param-Sweep, RkNN-Mutate, …)
├── src/lib.rs   # gemeinsame Helfer für Benches und Examples
└── viz/         # statisches Dashboard über reports/ und Criterion-CSV
```

Wall-clock- und Report-Messung gehört hierhin, nicht nach `src/` der Library. Reports unter `reports/` sind generiert und nicht versioniert. Dashboard: `python3 -m http.server 8765`, dann `http://localhost:8765/viz/`.

## Consumer-Leitplanken (nicht ohne Absprache brechen)

Quelle der harten Constraints: [docs/PERF_NEXT_SDO_SAFE.md](docs/PERF_NEXT_SDO_SAFE.md) und [docs/RKNN_SDO_PLAN.md](docs/RKNN_SDO_PLAN.md). SDO-Semantik im Zweifel in `../sdo` nachlesen, nicht aus dem Plan erraten.

- Queries bleiben unter `&self` und parallel lesbar (Rayon in sdo). `knn_search` / `knn_from_entry` / `search` / `range_search` nicht auf `&mut self` ziehen. Mutation nur unter `&mut MTree`.
- Filter (`with_active`), Seed, `knn_from_entry`, Annulus/Range, `insert_with_identity` / ε, `EntryId`, `erase_by_id`, `update_value`, `update_key` bleiben.
- Metrik ist `d'(a,b) = Distance(K_a, K_b) + |ε_a − ε_b|`. SDO ruft Reverse nach Insert über `rknn_from_entry` auf (gespeichertes ε), nicht über einen Needle mit ε = 0.
- Batch-Punkte von SDO gehören nicht in den Baum. Live-Graph und Active-Graph sind zwei Side-Graphen auf demselben Baum; Membership setzt der Consumer (`set_active_membership` / Rebuild), nicht ein Predicate-Diff in mtree.
- Korrektheit (exaktes kNN, Filter, Forward↔Reverse nach Insert/Erase/Replace) vor Mikro-Optimierung.
- API-Brüche sind `3.0`, kompatible Erweiterungen `2.x`, Fixes `2.1.z`. Changelog in `CHANGELOG.md`.

## Tests

Nach Änderungen an Suche, Graph oder Mutation:

```bash
cargo test
```

Mit Visit-Zählern: `cargo test --features knn_stats`. RkNN-Fälle liegen in `src/tests.rs` (`rknn_*`).

Leistung nur in `../mtree-experiment` messen (`cargo bench -p mtree-experiment`, bzw. `cargo run --release --example …`). Ein sdo-Dependency-Bump ist kein Teil der Arbeit hier, außer der Auftrag sagt das.

## Dokumentation

Bei API- oder Semantik-Änderungen, die sdo trifft (Signaturen, Graph-`k_max`, ε, Filter, Parallelität), dieselbe Session:

1. [README.md](README.md) — wenn sich die Nutzer-Oberfläche ändert
2. [CHANGELOG.md](CHANGELOG.md) — bei versioniertem Verhalten
3. [docs/RKNN_SDO_PLAN.md](docs/RKNN_SDO_PLAN.md) — wenn sich RkNN-/Graph-Stand oder offene Layer ändern
4. [docs/PERF_NEXT_SDO_SAFE.md](docs/PERF_NEXT_SDO_SAFE.md) — wenn sich eine Consumer-Constraint ändert

Kleine lokale Fixes ohne API-Wirkung brauchen keine Doc-Runde. Keine neuen Markdown-Dateien außer explizit gewünscht.

## Scope

Keine unaufgeforderten Refactors. Feature-Branches für größere Themen anlegen, wenn der Nutzer das will. Die Harness nicht in `main` mergen; sie bleibt Orphan.
