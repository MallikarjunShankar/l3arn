//! Unsupervised clustering estimators.
//!
//! [`Clusterer`] models assign labels to training rows.
//! [`Predictor`] models additionally assign
//! labels to unseen feature rows. DBSCAN and agglomerative clustering do not
//! implement `Predictor`, so they cannot predict unseen samples.
use std::collections::BTreeSet;

use ndarray::{Array1, Array2, ArrayView1};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::error::{MlError, Result};
use crate::math::{cholesky, log_sum_exp};
use crate::serialization::{deserialize_model, serialize_model, ModelSerialization};
use crate::traits::{Clusterer, Predictor};

#[derive(Debug, Clone)]
/// Lloyd-style K-means clustering with k-means++ initialization.
///
/// The default has `8` clusters, one initialization, `300` iterations, tolerance
/// `1e-4`, and an operating-system-derived seed. Use [`KMeans::with_seed`] for
/// reproducibility.
pub struct KMeans {
    n_clusters: usize,
    n_init: usize,
    max_iter: usize,
    tol: f64,
    seed: Option<u64>,
    centroids: Option<Array2<f64>>,
    labels: Option<Array1<usize>>,
    inertia: Option<f64>,
    n_iter: Option<usize>,
}

impl Default for KMeans {
    fn default() -> Self {
        Self {
            n_clusters: 8,
            n_init: 1,
            max_iter: 300,
            tol: 1e-4,
            seed: None,
            centroids: None,
            labels: None,
            inertia: None,
            n_iter: None,
        }
    }
}

impl KMeans {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_n_clusters(mut self, n_clusters: usize) -> Self {
        self.n_clusters = n_clusters;
        self
    }

    pub fn with_n_init(mut self, n_init: usize) -> Self {
        self.n_init = n_init;
        self
    }

    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    pub fn centroids(&self) -> Option<&Array2<f64>> {
        self.centroids.as_ref()
    }

    pub fn inertia(&self) -> Option<f64> {
        self.inertia
    }

    pub fn n_iter(&self) -> Option<usize> {
        self.n_iter
    }
}

fn sq_dist(a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(p, q)| {
            let d = p - q;
            d * d
        })
        .sum()
}

fn nearest(row: ArrayView1<f64>, centroids: &Array2<f64>) -> (usize, f64) {
    let mut best = 0usize;
    let mut best_d = f64::INFINITY;
    for (c, centroid) in centroids.rows().into_iter().enumerate() {
        let d = sq_dist(row, centroid);
        if d < best_d {
            best_d = d;
            best = c;
        }
    }
    (best, best_d)
}

fn assign(x: &Array2<f64>, centroids: &Array2<f64>) -> Result<(Array1<usize>, f64)> {
    let mut labels = Vec::with_capacity(x.nrows());
    let mut inertia = 0.0_f64;
    for row in x.rows() {
        let (c, d) = nearest(row, centroids);
        if !d.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: "squared distance overflowed".to_string(),
            });
        }
        labels.push(c);
        inertia += d;
    }
    if !inertia.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: "inertia overflowed".to_string(),
        });
    }
    Ok((Array1::from_vec(labels), inertia))
}

fn init_plus_plus(x: &Array2<f64>, k: usize, rng: &mut ChaCha8Rng) -> Result<Array2<f64>> {
    let n = x.nrows();
    let mut centroids = Array2::<f64>::zeros((k, x.ncols()));
    let first = rng.random_range(0..n);
    centroids.row_mut(0).assign(&x.row(first));

    let mut min_d = vec![f64::INFINITY; n];
    for c in 1..=k {
        let last = centroids.row(c - 1).to_owned();
        let mut total = 0.0_f64;
        for i in 0..n {
            let d = sq_dist(x.row(i), last.view());
            if !d.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: "squared distance overflowed during initialization".to_string(),
                });
            }
            if d < min_d[i] {
                min_d[i] = d;
            }
            total += min_d[i];
        }
        if c == k {
            break;
        }
        if !total.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: "initialization weights overflowed".to_string(),
            });
        }

        let chosen = if total <= 0.0 {
            rng.random_range(0..n)
        } else {
            let target = rng.random::<f64>() * total;
            let mut acc = 0.0_f64;
            let mut pick = None;
            let mut last_positive = 0usize;
            for i in 0..n {
                if min_d[i] > 0.0 {
                    last_positive = i;
                    acc += min_d[i];
                    if acc > target {
                        pick = Some(i);
                        break;
                    }
                }
            }
            pick.unwrap_or(last_positive)
        };
        centroids.row_mut(c).assign(&x.row(chosen));
    }
    Ok(centroids)
}

fn run_once(
    x: &Array2<f64>,
    k: usize,
    max_iter: usize,
    tol: f64,
    rng: &mut ChaCha8Rng,
) -> Result<(Array2<f64>, Array1<usize>, f64, usize)> {
    let d = x.ncols();
    let mut centroids = init_plus_plus(x, k, rng)?;
    let mut n_iter = 0usize;

    for iteration in 0..max_iter {
        n_iter = iteration + 1;
        let (labels, _) = assign(x, &centroids)?;

        let mut max_abs = Array2::<f64>::zeros((k, d));
        for (i, &l) in labels.iter().enumerate() {
            for j in 0..d {
                let a = x[[i, j]].abs();
                if a > max_abs[[l, j]] {
                    max_abs[[l, j]] = a;
                }
            }
        }

        let mut means = Array2::<f64>::zeros((k, d));
        let mut counts = vec![0usize; k];
        for (i, &l) in labels.iter().enumerate() {
            counts[l] += 1;
            let count = counts[l] as f64;
            for j in 0..d {
                let scale = max_abs[[l, j]];
                if scale > 0.0 {
                    let u = x[[i, j]] / scale;
                    means[[l, j]] += (u - means[[l, j]]) / count;
                }
            }
        }

        let mut new_centroids = centroids.clone();
        for c in 0..k {
            if counts[c] > 0 {
                for j in 0..d {
                    new_centroids[[c, j]] = means[[c, j]] * max_abs[[c, j]];
                }
            }
        }
        if new_centroids.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "centroid update overflowed".to_string(),
            });
        }

        let shift: f64 = new_centroids
            .iter()
            .zip(centroids.iter())
            .map(|(a, b)| {
                let diff = a - b;
                diff * diff
            })
            .sum();
        centroids = new_centroids;
        if !shift.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: "centroid shift overflowed".to_string(),
            });
        }
        if shift <= tol {
            break;
        }
    }

    let (labels, inertia) = assign(x, &centroids)?;
    Ok((centroids, labels, inertia, n_iter))
}

impl Clusterer for KMeans {
    fn fit(&mut self, x: &Array2<f64>) -> Result<()> {
        if self.n_clusters == 0 {
            return Err(MlError::InvalidParameter {
                name: "n_clusters",
                reason: "must be at least 1".to_string(),
            });
        }
        if self.n_init == 0 {
            return Err(MlError::InvalidParameter {
                name: "n_init",
                reason: "must be at least 1".to_string(),
            });
        }
        if self.max_iter == 0 {
            return Err(MlError::InvalidParameter {
                name: "max_iter",
                reason: "must be at least 1".to_string(),
            });
        }
        if !self.tol.is_finite() || self.tol < 0.0 {
            return Err(MlError::InvalidParameter {
                name: "tol",
                reason: format!("must be finite and non-negative, got {}", self.tol),
            });
        }
        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "input matrix has no rows or no columns".to_string(),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "input matrix".to_string(),
            });
        }
        if self.n_clusters > x.nrows() {
            return Err(MlError::InvalidParameter {
                name: "n_clusters",
                reason: format!(
                    "must not exceed the number of samples ({}), got {}",
                    x.nrows(),
                    self.n_clusters
                ),
            });
        }

        let mut rng = match self.seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => ChaCha8Rng::from_os_rng(),
        };

        let mut best: Option<(Array2<f64>, Array1<usize>, f64, usize)> = None;
        for _ in 0..self.n_init {
            let result = run_once(x, self.n_clusters, self.max_iter, self.tol, &mut rng)?;
            let better = match &best {
                Some((_, _, inertia, _)) => result.2 < *inertia,
                None => true,
            };
            if better {
                best = Some(result);
            }
        }

        let (centroids, labels, inertia, n_iter) = best.ok_or_else(|| MlError::EmptyInput {
            context: "no initialization was run".to_string(),
        })?;

        self.centroids = Some(centroids);
        self.labels = Some(labels);
        self.inertia = Some(inertia);
        self.n_iter = Some(n_iter);
        Ok(())
    }

    fn labels(&self) -> Result<&Array1<usize>> {
        self.labels.as_ref().ok_or(MlError::NotFitted {
            estimator: "KMeans",
        })
    }
}

impl Predictor for KMeans {
    type Output = usize;

    fn predict(&self, x: &Array2<f64>) -> Result<Array1<usize>> {
        let centroids = self.centroids.as_ref().ok_or(MlError::NotFitted {
            estimator: "KMeans",
        })?;

        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "prediction matrix has no rows or no columns".to_string(),
            });
        }
        if x.ncols() != centroids.ncols() {
            return Err(MlError::ShapeMismatch {
                expected: format!("{} features", centroids.ncols()),
                actual: format!("{} features", x.ncols()),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "prediction features".to_string(),
            });
        }

        let (labels, _) = assign(x, centroids)?;
        Ok(labels)
    }
}

/// Sentinel label used by [`DBSCAN`] for samples classified as noise.
pub const NOISE: usize = usize::MAX;

#[derive(Debug, Clone)]
/// Density-based clustering that does not support prediction on unseen samples.
///
/// The default neighborhood radius is `0.5` and the minimum neighborhood size
/// is `5`. Noise receives [`NOISE`] in the training labels.
pub struct DBSCAN {
    eps: f64,
    min_samples: usize,
    labels: Option<Array1<usize>>,
}

impl Default for DBSCAN {
    fn default() -> Self {
        Self {
            eps: 0.5,
            min_samples: 5,
            labels: None,
        }
    }
}

impl DBSCAN {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    pub fn with_min_samples(mut self, min_samples: usize) -> Self {
        self.min_samples = min_samples;
        self
    }
}

fn euclidean(a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (p, q)| acc.hypot(p - q))
}

fn region_query(x: &Array2<f64>, i: usize, eps: f64) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    let row = x.row(i);
    for j in 0..x.nrows() {
        let d = euclidean(row, x.row(j));
        if !d.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: "distance overflowed".to_string(),
            });
        }
        if d <= eps {
            out.push(j);
        }
    }
    Ok(out)
}

impl Clusterer for DBSCAN {
    fn fit(&mut self, x: &Array2<f64>) -> Result<()> {
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(MlError::InvalidParameter {
                name: "eps",
                reason: format!("must be finite and positive, got {}", self.eps),
            });
        }
        if self.min_samples == 0 {
            return Err(MlError::InvalidParameter {
                name: "min_samples",
                reason: "must be at least 1".to_string(),
            });
        }
        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "input matrix has no rows or no columns".to_string(),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "input matrix".to_string(),
            });
        }

        let n = x.nrows();
        let mut labels = vec![NOISE; n];
        let mut visited = vec![false; n];
        let mut queued = vec![false; n];
        let mut cluster = 0usize;

        for i in 0..n {
            if visited[i] {
                continue;
            }
            visited[i] = true;
            let neighbors = region_query(x, i, self.eps)?;
            if neighbors.len() < self.min_samples {
                continue;
            }

            labels[i] = cluster;
            queued[i] = true;
            let mut touched = vec![i];
            let mut queue: Vec<usize> = Vec::new();
            for &q in &neighbors {
                if !queued[q] {
                    queued[q] = true;
                    touched.push(q);
                    queue.push(q);
                }
            }

            let mut head = 0usize;
            while head < queue.len() {
                let p = queue[head];
                head += 1;
                if labels[p] == NOISE {
                    labels[p] = cluster;
                }
                if visited[p] {
                    continue;
                }
                visited[p] = true;
                let p_neighbors = region_query(x, p, self.eps)?;
                if p_neighbors.len() >= self.min_samples {
                    for &q in &p_neighbors {
                        if !queued[q] {
                            queued[q] = true;
                            touched.push(q);
                            queue.push(q);
                        }
                    }
                }
            }

            for t in touched {
                queued[t] = false;
            }
            cluster += 1;
        }

        self.labels = Some(Array1::from_vec(labels));
        Ok(())
    }

    fn labels(&self) -> Result<&Array1<usize>> {
        self.labels.as_ref().ok_or(MlError::NotFitted {
            estimator: "DBSCAN",
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
/// Merge criterion for [`AgglomerativeClustering`].
pub enum Linkage {
    /// Merges clusters at their nearest pair of samples.
    Single,
    /// Merges clusters at their farthest pair of samples.
    Complete,
    /// Merges clusters using average pairwise distances between their samples.
    Average,
    #[default]
    /// Minimizes the increase in within-cluster variance.
    Ward,
}

#[derive(Debug, Clone)]
/// Bottom-up hierarchical clustering that does not support unseen predictions.
///
/// The default requests `2` clusters and uses Ward linkage.
pub struct AgglomerativeClustering {
    n_clusters: usize,
    linkage: Linkage,
    labels: Option<Array1<usize>>,
}

impl Default for AgglomerativeClustering {
    fn default() -> Self {
        Self {
            n_clusters: 2,
            linkage: Linkage::Ward,
            labels: None,
        }
    }
}

impl AgglomerativeClustering {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_n_clusters(mut self, n_clusters: usize) -> Self {
        self.n_clusters = n_clusters;
        self
    }

    pub fn with_linkage(mut self, linkage: Linkage) -> Self {
        self.linkage = linkage;
        self
    }
}

fn weighted_average(da: f64, db: f64, na: f64, nb: f64) -> f64 {
    let total = na + nb;
    (na / total) * da + (nb / total) * db
}

fn ward_update(dam: f64, dbm: f64, dab: f64, na: f64, nb: f64, nm: f64) -> f64 {
    let total = na + nb + nm;
    let scale = dam.max(dbm).max(dab);
    if scale <= 0.0 {
        return 0.0;
    }
    let a = dam / scale;
    let b = dbm / scale;
    let c = dab / scale;
    let value = ((na + nm) / total) * a + ((nb + nm) / total) * b - (nm / total) * c;
    let result = value * scale;
    if result < 0.0 { 0.0 } else { result }
}

impl Clusterer for AgglomerativeClustering {
    fn fit(&mut self, x: &Array2<f64>) -> Result<()> {
        if self.n_clusters == 0 {
            return Err(MlError::InvalidParameter {
                name: "n_clusters",
                reason: "must be at least 1".to_string(),
            });
        }
        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "input matrix has no rows or no columns".to_string(),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "input matrix".to_string(),
            });
        }
        let n = x.nrows();
        if self.n_clusters > n {
            return Err(MlError::InvalidParameter {
                name: "n_clusters",
                reason: format!(
                    "must not exceed the number of samples ({}), got {}",
                    n, self.n_clusters
                ),
            });
        }

        let ward = self.linkage == Linkage::Ward;
        let mut dist = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let d = if ward {
                    let s = sq_dist(x.row(i), x.row(j));
                    if !s.is_finite() {
                        return Err(MlError::NonFiniteValue {
                            context: "squared distance overflowed".to_string(),
                        });
                    }
                    s
                } else {
                    let e = euclidean(x.row(i), x.row(j));
                    if !e.is_finite() {
                        return Err(MlError::NonFiniteValue {
                            context: "distance overflowed".to_string(),
                        });
                    }
                    e
                };
                dist[i][j] = d;
                dist[j][i] = d;
            }
        }

        let mut active = vec![true; n];
        let mut sizes = vec![1usize; n];
        let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        let mut remaining = n;

        while remaining > self.n_clusters {
            let mut best = f64::INFINITY;
            let mut pair = (0usize, 0usize);
            let mut found = false;
            for i in 0..n {
                if !active[i] {
                    continue;
                }
                for j in (i + 1)..n {
                    if !active[j] {
                        continue;
                    }
                    if !found || dist[i][j] < best {
                        best = dist[i][j];
                        pair = (i, j);
                        found = true;
                    }
                }
            }
            if !found {
                return Err(MlError::Singular {
                    context: "no pair of clusters available to merge".to_string(),
                });
            }

            let (a, b) = pair;
            let na = sizes[a] as f64;
            let nb = sizes[b] as f64;
            let dab = dist[a][b];
            for m in 0..n {
                if !active[m] || m == a || m == b {
                    continue;
                }
                let dam = dist[a][m];
                let dbm = dist[b][m];
                let nm = sizes[m] as f64;
                let updated = match self.linkage {
                    Linkage::Single => dam.min(dbm),
                    Linkage::Complete => dam.max(dbm),
                    Linkage::Average => weighted_average(dam, dbm, na, nb),
                    Linkage::Ward => ward_update(dam, dbm, dab, na, nb, nm),
                };
                if !updated.is_finite() {
                    return Err(MlError::NonFiniteValue {
                        context: "linkage distance became non-finite".to_string(),
                    });
                }
                dist[a][m] = updated;
                dist[m][a] = updated;
            }

            let moved = std::mem::take(&mut members[b]);
            members[a].extend(moved);
            sizes[a] += sizes[b];
            active[b] = false;
            remaining -= 1;
        }

        let mut labels = vec![0usize; n];
        let mut next = 0usize;
        for c in 0..n {
            if active[c] {
                for &i in &members[c] {
                    labels[i] = next;
                }
                next += 1;
            }
        }

        self.labels = Some(Array1::from_vec(labels));
        Ok(())
    }

    fn labels(&self) -> Result<&Array1<usize>> {
        self.labels.as_ref().ok_or(MlError::NotFitted {
            estimator: "AgglomerativeClustering",
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
/// Covariance representation used by [`GaussianMixture`].
pub enum CovarianceType {
    #[default]
    Full,
    Diag,
}

#[derive(Debug, Clone)]
/// Gaussian mixture model fitted with an expectation-maximization loop.
///
/// The default uses one full-covariance component, `100` iterations, tolerance
/// `1e-3`, covariance regularization `1e-6`, and a random seed derived from the
/// operating system.
pub struct GaussianMixture {
    n_components: usize,
    max_iter: usize,
    tol: f64,
    reg_covar: f64,
    covariance_type: CovarianceType,
    seed: Option<u64>,
    weights: Option<Array1<f64>>,
    means: Option<Array2<f64>>,
    covariances: Option<Vec<Array2<f64>>>,
    labels: Option<Array1<usize>>,
    n_iter: Option<usize>,
}

impl Default for GaussianMixture {
    fn default() -> Self {
        Self {
            n_components: 1,
            max_iter: 100,
            tol: 1e-3,
            reg_covar: 1e-6,
            covariance_type: CovarianceType::Full,
            seed: None,
            weights: None,
            means: None,
            covariances: None,
            labels: None,
            n_iter: None,
        }
    }
}

impl GaussianMixture {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_n_components(mut self, n_components: usize) -> Self {
        self.n_components = n_components;
        self
    }

    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    pub fn with_reg_covar(mut self, reg_covar: f64) -> Self {
        self.reg_covar = reg_covar;
        self
    }

    pub fn with_covariance_type(mut self, covariance_type: CovarianceType) -> Self {
        self.covariance_type = covariance_type;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    pub fn weights(&self) -> Option<&Array1<f64>> {
        self.weights.as_ref()
    }

    pub fn means(&self) -> Option<&Array2<f64>> {
        self.means.as_ref()
    }

    pub fn covariances(&self) -> Option<&[Array2<f64>]> {
        self.covariances.as_deref()
    }

    pub fn n_iter(&self) -> Option<usize> {
        self.n_iter
    }
}

fn gmm_log_prob(
    x: &Array2<f64>,
    weights: &Array1<f64>,
    means: &Array2<f64>,
    covs: &[Array2<f64>],
    covariance_type: CovarianceType,
) -> Result<Array2<f64>> {
    let n = x.nrows();
    let d = x.ncols();
    let k = weights.len();
    let ln_two_pi = (2.0 * std::f64::consts::PI).ln();
    let mut out = Array2::<f64>::zeros((n, k));

    for c in 0..k {
        let lw = weights[c].ln();
        match covariance_type {
            CovarianceType::Full => {
                let l = cholesky(&covs[c])?;
                let log_det: f64 = 2.0 * (0..d).map(|i| l[[i, i]].ln()).sum::<f64>();
                let mut z = vec![0.0_f64; d];
                for r in 0..n {
                    for i in 0..d {
                        let mut s = x[[r, i]] - means[[c, i]];
                        for j in 0..i {
                            s -= l[[i, j]] * z[j];
                        }
                        z[i] = s / l[[i, i]];
                    }
                    let maha: f64 = z.iter().map(|v| v * v).sum();
                    out[[r, c]] = lw - 0.5 * (d as f64 * ln_two_pi + log_det + maha);
                }
            }
            CovarianceType::Diag => {
                let vars: Vec<f64> = (0..d).map(|i| covs[c][[i, i]]).collect();
                if vars.iter().any(|v| !(*v > 0.0) || !v.is_finite()) {
                    return Err(MlError::Singular {
                        context: format!(
                            "diagonal covariance of component {c} is not positive definite"
                        ),
                    });
                }
                let log_det: f64 = vars.iter().map(|v| v.ln()).sum();
                for r in 0..n {
                    let mut maha = 0.0_f64;
                    for i in 0..d {
                        let diff = x[[r, i]] - means[[c, i]];
                        maha += diff * diff / vars[i];
                    }
                    out[[r, c]] = lw - 0.5 * (d as f64 * ln_two_pi + log_det + maha);
                }
            }
        }
    }

    if out.iter().any(|v| !v.is_finite()) {
        return Err(MlError::NonFiniteValue {
            context: "component log probability became non-finite".to_string(),
        });
    }
    Ok(out)
}

fn gmm_e_step(log_prob: &Array2<f64>) -> Result<(Array2<f64>, f64)> {
    let n = log_prob.nrows();
    let k = log_prob.ncols();
    let mut resp = Array2::<f64>::zeros((n, k));
    let mut total = 0.0_f64;
    for r in 0..n {
        let row = log_prob.row(r).to_owned();
        let lse = log_sum_exp(&row)?;
        for c in 0..k {
            resp[[r, c]] = (row[c] - lse).exp();
        }
        total += lse;
    }
    let lower_bound = total / n as f64;
    if !lower_bound.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: "log-likelihood became non-finite".to_string(),
        });
    }
    Ok((resp, lower_bound))
}

fn gmm_m_step(
    x: &Array2<f64>,
    resp: &Array2<f64>,
    fallback_means: &Array2<f64>,
    reg_covar: f64,
    covariance_type: CovarianceType,
) -> Result<(Array1<f64>, Array2<f64>, Vec<Array2<f64>>)> {
    let n = x.nrows();
    let d = x.ncols();
    let k = resp.ncols();

    let mut nk = Array1::<f64>::zeros(k);
    let mut raw = vec![0.0_f64; k];
    for c in 0..k {
        let s: f64 = resp.column(c).sum();
        raw[c] = s;
        nk[c] = s + 10.0 * f64::EPSILON;
    }
    let nk_total = nk.sum();
    let weights = &nk / nk_total;

    let mut means = Array2::<f64>::zeros((k, d));
    for c in 0..k {
        if raw[c] <= 0.0 {
            means.row_mut(c).assign(&fallback_means.row(c));
            continue;
        }
        for r in 0..n {
            let w = resp[[r, c]];
            if w != 0.0 {
                for j in 0..d {
                    means[[c, j]] += w * x[[r, j]];
                }
            }
        }
        for j in 0..d {
            means[[c, j]] /= raw[c];
        }
    }

    let mut covs: Vec<Array2<f64>> = Vec::with_capacity(k);
    for c in 0..k {
        let mut cov = Array2::<f64>::zeros((d, d));
        let mut diff = vec![0.0_f64; d];
        for r in 0..n {
            let w = resp[[r, c]];
            if w == 0.0 {
                continue;
            }
            for j in 0..d {
                diff[j] = x[[r, j]] - means[[c, j]];
            }
            match covariance_type {
                CovarianceType::Full => {
                    for a in 0..d {
                        for b in a..d {
                            cov[[a, b]] += w * diff[a] * diff[b];
                        }
                    }
                }
                CovarianceType::Diag => {
                    for a in 0..d {
                        cov[[a, a]] += w * diff[a] * diff[a];
                    }
                }
            }
        }
        for a in 0..d {
            for b in a..d {
                let v = if raw[c] > 0.0 {
                    cov[[a, b]] / raw[c]
                } else {
                    0.0
                };
                cov[[a, b]] = v;
                cov[[b, a]] = v;
            }
            cov[[a, a]] += reg_covar;
        }
        covs.push(cov);
    }

    if weights.iter().any(|v| !v.is_finite())
        || means.iter().any(|v| !v.is_finite())
        || covs.iter().any(|m| m.iter().any(|v| !v.is_finite()))
    {
        return Err(MlError::NonFiniteValue {
            context: "mixture parameters overflowed".to_string(),
        });
    }

    Ok((weights, means, covs))
}

fn argmax_rows(log_prob: &Array2<f64>) -> Array1<usize> {
    let mut out = Vec::with_capacity(log_prob.nrows());
    for row in log_prob.rows() {
        let mut best = 0usize;
        let mut best_v = row[0];
        for (j, &v) in row.iter().enumerate().skip(1) {
            if v > best_v {
                best_v = v;
                best = j;
            }
        }
        out.push(best);
    }
    Array1::from_vec(out)
}

impl Clusterer for GaussianMixture {
    fn fit(&mut self, x: &Array2<f64>) -> Result<()> {
        if self.n_components == 0 {
            return Err(MlError::InvalidParameter {
                name: "n_components",
                reason: "must be at least 1".to_string(),
            });
        }
        if self.max_iter == 0 {
            return Err(MlError::InvalidParameter {
                name: "max_iter",
                reason: "must be at least 1".to_string(),
            });
        }
        if !self.tol.is_finite() || self.tol < 0.0 {
            return Err(MlError::InvalidParameter {
                name: "tol",
                reason: format!("must be finite and non-negative, got {}", self.tol),
            });
        }
        if !self.reg_covar.is_finite() || self.reg_covar < 0.0 {
            return Err(MlError::InvalidParameter {
                name: "reg_covar",
                reason: format!("must be finite and non-negative, got {}", self.reg_covar),
            });
        }
        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "input matrix has no rows or no columns".to_string(),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "input matrix".to_string(),
            });
        }
        let n = x.nrows();
        let k = self.n_components;
        if k > n {
            return Err(MlError::InvalidParameter {
                name: "n_components",
                reason: format!(
                    "must not exceed the number of samples ({}), got {}",
                    n, k
                ),
            });
        }

        let mut rng = match self.seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => ChaCha8Rng::from_os_rng(),
        };

        let centroids = init_plus_plus(x, k, &mut rng)?;
        let (initial_labels, _) = assign(x, &centroids)?;
        let mut resp = Array2::<f64>::zeros((n, k));
        for (i, &l) in initial_labels.iter().enumerate() {
            resp[[i, l]] = 1.0;
        }

        let (mut weights, mut means, mut covs) =
            gmm_m_step(x, &resp, &centroids, self.reg_covar, self.covariance_type)?;

        let mut prev = f64::NEG_INFINITY;
        let mut n_iter = 0usize;
        for iteration in 0..self.max_iter {
            n_iter = iteration + 1;
            let log_prob = gmm_log_prob(x, &weights, &means, &covs, self.covariance_type)?;
            let (new_resp, lower_bound) = gmm_e_step(&log_prob)?;
            if iteration > 0 && (lower_bound - prev).abs() <= self.tol {
                break;
            }
            prev = lower_bound;
            let (w, m, c) =
                gmm_m_step(x, &new_resp, &means, self.reg_covar, self.covariance_type)?;
            weights = w;
            means = m;
            covs = c;
        }

        let final_log_prob = gmm_log_prob(x, &weights, &means, &covs, self.covariance_type)?;
        let labels = argmax_rows(&final_log_prob);

        self.weights = Some(weights);
        self.means = Some(means);
        self.covariances = Some(covs);
        self.labels = Some(labels);
        self.n_iter = Some(n_iter);
        Ok(())
    }

    fn labels(&self) -> Result<&Array1<usize>> {
        self.labels.as_ref().ok_or(MlError::NotFitted {
            estimator: "GaussianMixture",
        })
    }
}

impl Predictor for GaussianMixture {
    type Output = usize;

    fn predict(&self, x: &Array2<f64>) -> Result<Array1<usize>> {
        let (weights, means, covs) = match (&self.weights, &self.means, &self.covariances) {
            (Some(w), Some(m), Some(c)) => (w, m, c),
            _ => {
                return Err(MlError::NotFitted {
                    estimator: "GaussianMixture",
                });
            }
        };

        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "prediction matrix has no rows or no columns".to_string(),
            });
        }
        if x.ncols() != means.ncols() {
            return Err(MlError::ShapeMismatch {
                expected: format!("{} features", means.ncols()),
                actual: format!("{} features", x.ncols()),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "prediction features".to_string(),
            });
        }

        let log_prob = gmm_log_prob(x, weights, means, covs, self.covariance_type)?;
        Ok(argmax_rows(&log_prob))
    }
}

#[derive(Serialize, Deserialize)]
struct KMeansState {
    n_clusters: usize,
    n_init: usize,
    max_iter: usize,
    tol: f64,
    seed: Option<u64>,
    centroids: Option<Array2<f64>>,
    labels: Option<Array1<usize>>,
    inertia: Option<f64>,
    n_iter: Option<usize>,
}

#[derive(Serialize, Deserialize)]
struct DBSCANState {
    eps: f64,
    min_samples: usize,
    labels: Option<Array1<usize>>,
}

#[derive(Serialize, Deserialize)]
struct AgglomerativeClusteringState {
    n_clusters: usize,
    linkage: Linkage,
    labels: Option<Array1<usize>>,
}

#[derive(Serialize, Deserialize)]
struct GaussianMixtureState {
    n_components: usize,
    max_iter: usize,
    tol: f64,
    reg_covar: f64,
    covariance_type: CovarianceType,
    seed: Option<u64>,
    weights: Option<Array1<f64>>,
    means: Option<Array2<f64>>,
    covariances: Option<Vec<Array2<f64>>>,
    labels: Option<Array1<usize>>,
    n_iter: Option<usize>,
}

fn invalid_serialized_state(message: impl Into<String>) -> MlError {
    MlError::Serialization(message.into())
}

fn validate_finite_nonnegative(
    estimator: &str,
    parameter: &str,
    value: f64,
) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(invalid_serialized_state(format!(
            "{estimator} has an invalid {parameter}"
        )));
    }
    Ok(())
}

fn validate_finite_positive(
    estimator: &str,
    parameter: &str,
    value: f64,
) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(invalid_serialized_state(format!(
            "{estimator} has an invalid {parameter}"
        )));
    }
    Ok(())
}

fn validate_contiguous_labels(
    estimator: &str,
    labels: &Array1<usize>,
    expected_clusters: Option<usize>,
    allow_noise: bool,
) -> Result<()> {
    if labels.is_empty() {
        return Err(invalid_serialized_state(format!(
            "{estimator} has an empty label array"
        )));
    }

    let mut unique = BTreeSet::new();
    for &label in labels {
        if allow_noise && label == NOISE {
            continue;
        }
        unique.insert(label);
    }

    if let Some(expected) = expected_clusters {
        if unique.len() != expected {
            return Err(invalid_serialized_state(format!(
                "{estimator} label count does not match n_clusters"
            )));
        }
    }

    for (expected, &label) in unique.iter().enumerate() {
        if label != expected {
            return Err(invalid_serialized_state(format!(
                "{estimator} contains invalid or non-contiguous cluster labels"
            )));
        }
    }

    Ok(())
}

impl ModelSerialization for KMeans {
    fn to_json(&self) -> Result<String> {
        let state = KMeansState {
            n_clusters: self.n_clusters,
            n_init: self.n_init,
            max_iter: self.max_iter,
            tol: self.tol,
            seed: self.seed,
            centroids: self.centroids.clone(),
            labels: self.labels.clone(),
            inertia: self.inertia,
            n_iter: self.n_iter,
        };

        serialize_model("KMeans", &state)
    }

    fn from_json(json: &str) -> Result<Self> {
        let state: KMeansState = deserialize_model(json, "KMeans")?;

        if state.n_clusters == 0 {
            return Err(invalid_serialized_state(
                "KMeans has an invalid n_clusters",
            ));
        }
        if state.n_init == 0 {
            return Err(invalid_serialized_state("KMeans has an invalid n_init"));
        }
        if state.max_iter == 0 {
            return Err(invalid_serialized_state(
                "KMeans has an invalid max_iter",
            ));
        }
        validate_finite_nonnegative("KMeans", "tol", state.tol)?;

        match (
            &state.centroids,
            &state.labels,
            state.inertia,
            state.n_iter,
        ) {
            (None, None, None, None) => {}
            (Some(centroids), Some(labels), Some(inertia), Some(n_iter)) => {
                if centroids.nrows() != state.n_clusters || centroids.ncols() == 0 {
                    return Err(invalid_serialized_state(
                        "KMeans centroid dimensions do not match n_clusters",
                    ));
                }

                if centroids.iter().any(|value| !value.is_finite()) {
                    return Err(invalid_serialized_state(
                        "KMeans contains non-finite centroids",
                    ));
                }

                if labels.is_empty() || labels.len() < state.n_clusters {
                    return Err(invalid_serialized_state(
                        "KMeans has an invalid label array",
                    ));
                }

                if labels.iter().any(|&label| label >= state.n_clusters) {
                    return Err(invalid_serialized_state(
                        "KMeans contains an invalid cluster label",
                    ));
                }

                if !inertia.is_finite() || inertia < 0.0 {
                    return Err(invalid_serialized_state(
                        "KMeans has an invalid inertia",
                    ));
                }

                if n_iter == 0 || n_iter > state.max_iter {
                    return Err(invalid_serialized_state(
                        "KMeans has an invalid iteration count",
                    ));
                }
            }
            _ => {
                return Err(invalid_serialized_state(
                    "KMeans has inconsistent fitted and unfitted state",
                ));
            }
        }

        Ok(Self {
            n_clusters: state.n_clusters,
            n_init: state.n_init,
            max_iter: state.max_iter,
            tol: state.tol,
            seed: state.seed,
            centroids: state.centroids,
            labels: state.labels,
            inertia: state.inertia,
            n_iter: state.n_iter,
        })
    }
}

impl ModelSerialization for DBSCAN {
    fn to_json(&self) -> Result<String> {
        let state = DBSCANState {
            eps: self.eps,
            min_samples: self.min_samples,
            labels: self.labels.clone(),
        };

        serialize_model("DBSCAN", &state)
    }

    fn from_json(json: &str) -> Result<Self> {
        let state: DBSCANState = deserialize_model(json, "DBSCAN")?;

        validate_finite_positive("DBSCAN", "eps", state.eps)?;

        if state.min_samples == 0 {
            return Err(invalid_serialized_state(
                "DBSCAN has an invalid min_samples",
            ));
        }

        if let Some(labels) = &state.labels {
            validate_contiguous_labels("DBSCAN", labels, None, true)?;
        }

        Ok(Self {
            eps: state.eps,
            min_samples: state.min_samples,
            labels: state.labels,
        })
    }
}

impl ModelSerialization for AgglomerativeClustering {
    fn to_json(&self) -> Result<String> {
        let state = AgglomerativeClusteringState {
            n_clusters: self.n_clusters,
            linkage: self.linkage,
            labels: self.labels.clone(),
        };

        serialize_model("AgglomerativeClustering", &state)
    }

    fn from_json(json: &str) -> Result<Self> {
        let state: AgglomerativeClusteringState =
            deserialize_model(json, "AgglomerativeClustering")?;

        if state.n_clusters == 0 {
            return Err(invalid_serialized_state(
                "AgglomerativeClustering has an invalid n_clusters",
            ));
        }

        if let Some(labels) = &state.labels {
            if state.n_clusters > labels.len() {
                return Err(invalid_serialized_state(
                    "AgglomerativeClustering n_clusters exceeds the fitted sample count",
                ));
            }

            validate_contiguous_labels(
                "AgglomerativeClustering",
                labels,
                Some(state.n_clusters),
                false,
            )?;
        }

        Ok(Self {
            n_clusters: state.n_clusters,
            linkage: state.linkage,
            labels: state.labels,
        })
    }
}

fn validate_gmm_covariances(
    covariance_type: CovarianceType,
    covariances: &[Array2<f64>],
    n_components: usize,
    n_features: usize,
) -> Result<()> {
    if covariances.len() != n_components {
        return Err(invalid_serialized_state(
            "GaussianMixture covariance count does not match n_components",
        ));
    }

    for (component, covariance) in covariances.iter().enumerate() {
        if covariance.nrows() != n_features || covariance.ncols() != n_features {
            return Err(invalid_serialized_state(format!(
                "GaussianMixture covariance dimensions are invalid for component {component}"
            )));
        }

        if covariance.iter().any(|value| !value.is_finite()) {
            return Err(invalid_serialized_state(format!(
                "GaussianMixture covariance contains non-finite values for component {component}"
            )));
        }

        match covariance_type {
            CovarianceType::Full => {
                for row in 0..n_features {
                    for column in (row + 1)..n_features {
                        if covariance[[row, column]] != covariance[[column, row]] {
                            return Err(invalid_serialized_state(format!(
                                "GaussianMixture covariance is not symmetric for component {component}"
                            )));
                        }
                    }
                }

                if cholesky(covariance).is_err() {
                    return Err(invalid_serialized_state(format!(
                        "GaussianMixture covariance is not positive definite for component {component}"
                    )));
                }
            }
            CovarianceType::Diag => {
                for row in 0..n_features {
                    if covariance[[row, row]] <= 0.0 {
                        return Err(invalid_serialized_state(format!(
                            "GaussianMixture diagonal variance is not positive for component {component}"
                        )));
                    }

                    for column in 0..n_features {
                        if row != column && covariance[[row, column]] != 0.0 {
                            return Err(invalid_serialized_state(format!(
                                "GaussianMixture diagonal covariance has a non-zero off-diagonal value for component {component}"
                            )));
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

impl ModelSerialization for GaussianMixture {
    fn to_json(&self) -> Result<String> {
        let state = GaussianMixtureState {
            n_components: self.n_components,
            max_iter: self.max_iter,
            tol: self.tol,
            reg_covar: self.reg_covar,
            covariance_type: self.covariance_type,
            seed: self.seed,
            weights: self.weights.clone(),
            means: self.means.clone(),
            covariances: self.covariances.clone(),
            labels: self.labels.clone(),
            n_iter: self.n_iter,
        };

        serialize_model("GaussianMixture", &state)
    }

    fn from_json(json: &str) -> Result<Self> {
        let state: GaussianMixtureState = deserialize_model(json, "GaussianMixture")?;

        if state.n_components == 0 {
            return Err(invalid_serialized_state(
                "GaussianMixture has an invalid n_components",
            ));
        }
        if state.max_iter == 0 {
            return Err(invalid_serialized_state(
                "GaussianMixture has an invalid max_iter",
            ));
        }
        validate_finite_nonnegative("GaussianMixture", "tol", state.tol)?;
        validate_finite_nonnegative("GaussianMixture", "reg_covar", state.reg_covar)?;

        match (
            &state.weights,
            &state.means,
            &state.covariances,
            &state.labels,
            state.n_iter,
        ) {
            (None, None, None, None, None) => {}
            (Some(weights), Some(means), Some(covariances), Some(labels), Some(n_iter)) => {
                if weights.len() != state.n_components {
                    return Err(invalid_serialized_state(
                        "GaussianMixture weight dimensions do not match n_components",
                    ));
                }

                if means.nrows() != state.n_components || means.ncols() == 0 {
                    return Err(invalid_serialized_state(
                        "GaussianMixture mean dimensions do not match n_components",
                    ));
                }

                if weights
                    .iter()
                    .any(|weight| !weight.is_finite() || *weight <= 0.0 || *weight > 1.0)
                {
                    return Err(invalid_serialized_state(
                        "GaussianMixture contains invalid mixture weights",
                    ));
                }

                let weight_sum: f64 = weights.iter().sum();
                if !weight_sum.is_finite() || (weight_sum - 1.0).abs() > 1e-8 {
                    return Err(invalid_serialized_state(
                        "GaussianMixture weights do not sum to one",
                    ));
                }

                if means.iter().any(|value| !value.is_finite()) {
                    return Err(invalid_serialized_state(
                        "GaussianMixture contains non-finite means",
                    ));
                }

                validate_gmm_covariances(
                    state.covariance_type,
                    covariances,
                    state.n_components,
                    means.ncols(),
                )?;

                if labels.is_empty() || labels.len() < state.n_components {
                    return Err(invalid_serialized_state(
                        "GaussianMixture has an invalid label array",
                    ));
                }

                if labels.iter().any(|&label| label >= state.n_components) {
                    return Err(invalid_serialized_state(
                        "GaussianMixture contains an invalid component label",
                    ));
                }

                if n_iter == 0 || n_iter > state.max_iter {
                    return Err(invalid_serialized_state(
                        "GaussianMixture has an invalid iteration count",
                    ));
                }
            }
            _ => {
                return Err(invalid_serialized_state(
                    "GaussianMixture has inconsistent fitted and unfitted state",
                ));
            }
        }

        Ok(Self {
            n_components: state.n_components,
            max_iter: state.max_iter,
            tol: state.tol,
            reg_covar: state.reg_covar,
            covariance_type: state.covariance_type,
            seed: state.seed,
            weights: state.weights,
            means: state.means,
            covariances: state.covariances,
            labels: state.labels,
            n_iter: state.n_iter,
        })
    }
}