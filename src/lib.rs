// Copyright (c) 2020 CN Group, TU Wien
// Released under the GNU Lesser General Public License version 3,
// see accompanying file LICENSE or <https://www.gnu.org/licenses/>.

pub mod distance;
pub mod entry;
pub mod filtered;
pub(crate) mod knn_graph;
pub(crate) mod node;
pub(crate) mod placeholder_queue;
pub mod query;
mod rknn;
mod scratch;
mod search;
pub mod search_config;
pub mod stats;
pub mod tree;

#[cfg(feature = "knn_stats")]
pub mod knn_stats;

#[cfg(test)]
mod tests;

pub use distance::{
    epsilon_from, epsilon_from_hash, identity_hash, AsCoordinates, DynDistance, EuclideanDistance,
    Point, EPSILON_MAX,
};
pub use entry::{DuplicateKey, EntryId, UpdateKeyError};
pub use filtered::{FilteredQuery, FilteredRangeQuery};
pub use query::{Query, RangeQuery};
pub use scratch::QueryScratch;
pub use search_config::{KnnConfig, RangeSearchConfig, SearchConfig};
pub use stats::NodeStats;
pub use tree::{
    node_params_for_capacity, MTree, DEFAULT_MAX_NODE_SIZE, DEFAULT_MIN_NODE_SIZE,
    DEFAULT_SPLIT_SAMPLING,
};

/// Crate-Version aus `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(feature = "knn_stats")]
pub use knn_stats::{knn_visit_stats, reset_knn_visit_stats, take_knn_visit_stats, KnnVisitStats};
