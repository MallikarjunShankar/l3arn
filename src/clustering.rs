use ndarray::{Array1, Array2, ArrayView1};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::error::{MlError, Result};
use crate::traits::{Clusterer, Predictor};

#[derive(Debug, Clone)]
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

pub const NOISE: usize = usize::MAX;

#[derive(Debug, Clone)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Linkage {
    Single,
    Complete,
    Average,
    #[default]
    Ward,
}

#[derive(Debug, Clone)]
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