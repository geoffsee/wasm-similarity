use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::slice::ChunksExact;
use wasm_bindgen::prelude::*;

use crate::{
    CosineDistMetric, CosineSimMetric, DataspaceMetric, EuclideanMetric, SquaredEuclideanMetric,
};

// The last zero-based row index must fit in a JavaScript safe integer.
const MAX_ROWS: u64 = 1 << f64::MANTISSA_DIGITS;

/// Scoring metric for a streaming top-k search.
#[wasm_bindgen]
#[derive(Clone, Copy, Default)]
/// ```rust
/// use wasm_similarity::{TopK, TopKMetric};
///
/// let mut search = TopK::new(Box::new([0.0, 0.0]), 1.0, Some(TopKMetric::EuclideanDistance)).unwrap();
/// search.add_batch(&[3.0, 4.0]).unwrap();
/// assert_eq!(search.results(), [5.0, 0.0]);
/// ```
///
pub enum TopKMetric {
    #[default]
    CosineDistance,
    CosineSimilarity,
    EuclideanDistance,
    SquaredEuclideanDistance,
}

impl TopKMetric {
    fn score_sign(self) -> f64 {
        match self {
            Self::CosineSimilarity => -1.0,
            _ => 1.0,
        }
    }
}

struct ScoredRow {
    // Lower is better for the heap, including when the metric is similarity.
    sort_score: f64,
    index: u64,
}

impl Ord for ScoredRow {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sort_score
            .total_cmp(&other.sort_score)
            .then_with(|| self.index.cmp(&other.index))
    }
}

impl PartialOrd for ScoredRow {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for ScoredRow {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for ScoredRow {}

/// ```rust
/// use wasm_similarity::TopK;
///
/// let mut search = TopK::new(Box::new([1.0, 0.0]), 2.0, None).unwrap();
/// for batch in [[0.0, 1.0, 1.0, 0.0], [-1.0, 0.0, 2.0, 0.0]] {
///     search.add_batch(&batch).unwrap();
/// }
/// assert_eq!(search.results(), [0.0, 1.0, 0.0, 3.0]);
/// ```
///
/// Ranks vectors batch by batch, retaining the query and at most `k` matches.
#[wasm_bindgen]
pub struct TopK {
    query: Box<[f64]>,
    k: usize,
    metric: TopKMetric,
    rows_seen: u64,
    matches: BinaryHeap<ScoredRow>,
}

#[wasm_bindgen]
impl TopK {
    /// ```rust
    /// use wasm_similarity::TopK;
    ///
    /// let search = TopK::new(Box::new([1.0, 0.0]), 2.0, None).unwrap();
    /// assert!(search.results().is_empty());
    /// ```
    ///
    /// Starts a search with a nonempty query and an unsigned 32-bit integer `k`.
    /// Cosine distance is used when `metric` is omitted.
    #[wasm_bindgen(constructor)]
    pub fn new(query: Box<[f64]>, k: f64, metric: Option<TopKMetric>) -> Result<Self, JsError> {
        if query.is_empty() {
            return Err(JsError::new("query must have at least one dimension"));
        }
        if !(0.0..=u32::MAX as f64).contains(&k) || k.fract() != 0.0 {
            return Err(JsError::new(
                "k must be an integer between 0 and 4294967295",
            ));
        }

        Ok(Self {
            query,
            k: k as usize,
            metric: metric.unwrap_or_default(),
            rows_seen: 0,
            matches: BinaryHeap::new(),
        })
    }

    /// ```rust
    /// use wasm_similarity::TopK;
    ///
    /// let mut search = TopK::new(Box::new([1.0, 0.0]), 2.0, None).unwrap();
    /// // Two vectors of dimension two.
    /// search.add_batch(&[0.0, 1.0, 1.0, 0.0]).unwrap();
    /// assert_eq!(search.results(), [0.0, 1.0, 1.0, 0.0]);
    /// ```
    ///
    /// Adds row-major vectors. The batch length must be a multiple of the query dimension.
    #[wasm_bindgen(js_name = addBatch)]
    pub fn add_batch(&mut self, flat: &[f64]) -> Result<(), JsError> {
        let vectors = flat.chunks_exact(self.query.len());
        if !vectors.remainder().is_empty() {
            return Err(JsError::new(
                "batch length must be a multiple of the query dimension",
            ));
        }
        let end_index = self
            .rows_seen
            .checked_add(vectors.len() as u64)
            .filter(|&rows| rows <= MAX_ROWS)
            .ok_or_else(|| JsError::new("row index exceeds the JavaScript safe integer range"))?;

        if self.k != 0 {
            match self.metric {
                TopKMetric::CosineDistance => self.add_vectors::<CosineDistMetric>(vectors),
                TopKMetric::CosineSimilarity => self.add_vectors::<CosineSimMetric>(vectors),
                TopKMetric::EuclideanDistance => self.add_vectors::<EuclideanMetric>(vectors),
                TopKMetric::SquaredEuclideanDistance => {
                    self.add_vectors::<SquaredEuclideanMetric>(vectors)
                }
            }
        }
        self.rows_seen = end_index;
        Ok(())
    }

    /// ```rust
    /// use wasm_similarity::TopK;
    ///
    /// let mut search = TopK::new(Box::new([1.0, 0.0]), 2.0, None).unwrap();
    /// search.add_batch(&[1.0, 0.0]).unwrap();
    /// search.add_batch(&[2.0, 0.0]).unwrap();
    /// let ranked = search.results();
    /// let matches: Vec<_> = ranked.chunks_exact(2).map(|pair| (pair[0], pair[1] as u64)).collect();
    /// assert_eq!(matches, [(0.0, 0), (0.0, 1)]);
    /// ```
    ///
    /// Returns the current `[score, index, ...]` pairs in best-first order.
    /// Equal scores are ordered by their zero-based row position across all batches.
    pub fn results(&self) -> Vec<f64> {
        let mut rows: Vec<_> = self.matches.iter().collect();
        rows.sort_unstable();
        let sign = self.metric.score_sign();
        let mut pairs = Vec::with_capacity(rows.len() * 2);
        for row in rows {
            pairs.push(sign * row.sort_score);
            pairs.push(row.index as f64);
        }
        pairs
    }
}

impl TopK {
    fn add_vectors<M: DataspaceMetric>(&mut self, vectors: ChunksExact<'_, f64>) {
        let sign = self.metric.score_sign();
        for (offset, vector) in vectors.enumerate() {
            let score = M::compute(&self.query, vector);
            if !M::filter(score) {
                continue;
            }
            let row = ScoredRow {
                sort_score: sign * score,
                index: self.rows_seen + offset as u64,
            };
            if self.matches.len() < self.k {
                self.matches.push(row);
            } else {
                let mut worst = self.matches.peek_mut().expect("a full heap is nonempty");
                if row < *worst {
                    *worst = row;
                }
            }
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    #[test]
    fn keeps_global_indices_up_to_the_safe_integer_limit() {
        let mut search = TopK::new(Box::new([1.0]), 1.0, None).unwrap();
        search.rows_seen = MAX_ROWS - 2;
        search.add_batch(&[-1.0, 1.0]).unwrap();
        assert_eq!(search.results(), [0.0, (MAX_ROWS - 1) as f64]);
    }
}
