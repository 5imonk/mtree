# AGENTS.md — Hinweise für KI-Agenten und Beiträger

Kurzkontext für Arbeit in diesem Worktree. Nutzer-Einstieg: [README.md](README.md). Library, Semantik und Consumer-Constraints: [`../mtree/AGENTS.md`](../mtree/AGENTS.md), [`../mtree/docs/RKNN_SDO_PLAN.md`](../mtree/docs/RKNN_SDO_PLAN.md), [`../mtree/docs/PERF_NEXT_SDO_SAFE.md`](../mtree/docs/PERF_NEXT_SDO_SAFE.md).

## Workspace

- Dieses Verzeichnis ist der Orphan-Branch `experiment/benches` von [`5imonk/mtree`](https://github.com/5imonk/mtree), als Worktree ausgecheckt. Der Ordnername `mtree-experiment` ist nur der lokale Checkout. Issues, PRs und CI liegen auf `5imonk/mtree`. Es gibt kein zweites GitHub-Repo `mtree-experiment`.
- `experiment/benches` teilt **keine** Historie mit `main`. Nicht nach einem Merge-Base mit `main` suchen und die Harness nicht nach `main` mergen.
- Crate `mtree-experiment` (`publish = false`). Einzige Abhängigkeit auf die Library: `path = "../mtree"` mit Feature `knn_stats`. Den Pin nicht stillschweigend auf Git umstellen.
- Sprache im Dialog mit dem Maintainer: **Deutsch**. README und diese Datei bleiben Deutsch.
- Keine Secrets committen. Keine Force-Pushes. Commits nur auf ausdrückliche Anweisung. Generierte Artefakte unter `reports/`, `target/` und Criterion-HTML nicht committen (`Cargo.lock` ist hier ignoriert).

## Repo-Layout: Library und Orphan

```
rust/
  mtree/               # main — Library
  mtree-experiment/    # experiment/benches — dieser Baum
  sdo/                 # Consumer der Library, path = "../mtree"
```

| Worktree | Branch | Inhalt |
|----------|--------|--------|
| `../mtree` | `main` | M-Tree, Queries, opt-in Live- und Active-kNN-Graph |
| `.` (dieser Baum) | `experiment/benches` | Criterion-Benches, Report-Examples, Dashboard `viz/` |

Andere Remote-Branches (`release/*`, `feat/rknn-*`, …) haben gemeinsame Historie mit `main`. Das sind Feature- oder Release-Branches, keine zweiten Standalone-Bäume. `release/*` sind Versionsstände der Library, keine Arbeitskopie dieser Harness.

Änderungen an der Library gehören nach `../mtree` und sind hier sofort sichtbar, weil der Path-Pin auf diesen Checkout zeigt. Die Harness-Quellen existieren nur auf diesem Orphan. API, Semantik, Changelog und Library-Docs nicht aus diesem Baum heraus ändern, außer der Auftrag sagt das.

### Dieser Baum (`experiment/benches`)

```
mtree-experiment/
├── src/lib.rs   # gemeinsame Helfer: Daten, Params, Query-Modi, Median-Messung, RkNN-Phasen
├── benches/     # criterion, harness = false
├── examples/    # CSV-Reports nach reports/
├── viz/         # statisches Dashboard (vanilla JS) über die CSVs
└── reports/     # generiert, gitignored
```

| Bench | Datei | Inhalt |
|-------|--------|--------|
| `mtree_benches` | `benches/mtree_benches.rs` | Baum-Operationen |
| `knn_seed_hint` | `benches/knn_seed_hint.rs` | Seed-Hint |
| `rknn_graph` | `benches/rknn_graph.rs` | Graph-Maintenance |
| `rknn_active` | `benches/rknn_active.rs` | Active-RkNN: N× Einzel-Flip vs. Batch vs. Rebuild |

| Example | CSV |
|---------|-----|
| `knn_query_matrix_report` | `reports/knn_query_matrix.csv` |
| `knn_baseline_latency_report` | `reports/knn_baseline_latency.csv` |
| `knn_stream_mix_report` | `reports/knn_stream_mix.csv` |
| `knn_param_sweep_report` | `reports/knn_param_sweep.csv` |
| `rknn_mutate_cost_report` | `reports/rknn_mutate_cost.csv` |
| `knn_seed_hint_report` | `reports/knn_seed_hint.csv` |
| `knn_from_entry_report` | `reports/knn_from_entry.csv` |
| `export_criterion_csv` | `reports/criterion_benches.csv` |

`viz/` ist die einzige getrackte HTML/CSS/JS-Fläche. `.gitignore` ignoriert `*.html` / `*.css` / `*.js` global und nimmt `viz/**` per Negation wieder auf. Neue Dashboard-Dateien gehören unter `viz/`, sonst fallen sie aus dem Index.

### Library (`main`, nicht dieser Baum)

```
../mtree/
├── src/           # MTree, Suche, Filter, Graph, knn_stats
├── docs/          # RkNN-Plan, Hotpath-Constraints
├── CHANGELOG.md
└── AGENTS.md
```

Öffentliche Suche dort: `knn_search` / `knn_from_entry` / `search` / `range_search`. Graph ist opt-in. Feature `knn_stats` (Visit-Zähler) ist hier angeschaltet und hat auf `main` ohne Feature keinen Laufzeitanteil.

## Was hier gemessen wird

Gemeinsame Methodik steckt in `src/lib.rs`. Reports und Benches sollen sie benutzen, nicht eigene Timer und Daten-Generatoren daneben legen.

- Punkte: eindeutige 2D-Keys in `[-10_000, 10_000)`, Payload `Active` alternierend (~50 %). Distanz monomorph `Euclid2d` (kein `DynDistance` auf dem Query-Pfad).
- Query-Matrix: `QUERY_COUNT = 256` feste Query-`EntryId`s, 1 Warmup + `TIMED_ROUNDS = 5`, Median der avg ms/Query. Modi `needle_none` / `needle_hint` / `from_entry`. Policies `fixed` (Library-Defaults) und `scaled` (`node_params_for_capacity`).
- `needle_hint` nutzt Seed-Wissen, das die Vergleichs-Libraries nicht bekommen. Headline gegen Metrik-Peers (`vpsearch`, `vp_tree`, `ball-tree`) ist `needle_none`. `kiddo` und `rstar` sind die Euclidean-Obergrenze. `kiddo` bleibt auf 5.3, `generator` auf `=0.8.11` (Host-rustc; 6.x / 0.8.12 wollen neuere rustc). Diesen Pin nicht nebenbei anheben.
- RkNN-Mutate zerlegt discover / mutate_graph / mutate_plain / refresh. `selective_total` ist discover + plain + refresh, der Vergleichswert zu `mutate_graph`.
- `build_ms` und Insert/Erase/`update_key` sind Nebenmetriken.

Wall-clock und Reports gehören in diesen Baum. Keine Criterion-Benches und keine Report-Binaries nach `../mtree/src/` legen.

## Dashboard

```bash
python3 -m http.server 8765
# http://localhost:8765/viz/
```

Hash-Routen in `viz/js/app.js`, Views unter `viz/js/views/`. Fehlende CSVs zeigen den Erzeugungsbefehl. Eine neue Report-CSV braucht in derselben Session: Example, Spalten, View, Navigation und den Abschnitt in [README.md](README.md).

## Tests und Läufe

```bash
cargo test
cargo bench --bench rknn_active
cargo run --release --example knn_query_matrix_report
cargo run --release --example export_criterion_csv
```

Reports im Release-Build. Debug ist für die großen `n` (bis 100k) keine brauchbare Zeitmessung. Nach einer Library-Änderung in `../mtree` hier neu bauen; die Path-Dependency zieht den lokalen Stand.

## Scope

Keine unaufgeforderten Refactors. Feature-Branches für größere Themen anlegen, wenn der Nutzer das will. Die Harness bleibt Orphan. Kleine lokale Fixes ohne neue CSV, View oder Befehl brauchen keine README-Runde. Keine neuen Markdown-Dateien außer explizit gewünscht.
