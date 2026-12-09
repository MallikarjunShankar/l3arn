use ndarray::{Array1, Array2};

use crate::error::{MlError, Result};

fn norm2(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(0.0, f64::hypot)
}

fn pow2(k: i32) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

fn scale_pow2(mut x: f64, mut e: i32) -> f64 {
    while e != 0 {
        let step = e.clamp(-1000, 1000);
        x *= pow2(step);
        e -= step;
    }
    x
}

fn exponent(x: f64) -> i32 {
    let biased = ((x.to_bits() >> 52) & 0x7ff) as i32;
    if biased == 0 {
        exponent(scale_pow2(x, 54)) - 54
    } else {
        biased - 1023
    }
}

fn max_abs<'a>(values: impl Iterator<Item = &'a f64>) -> f64 {
    values.fold(0.0_f64, |acc, v| acc.max(v.abs()))
}

pub(crate) fn solve_qr(a: &Array2<f64>, b: &Array1<f64>) -> Result<Array1<f64>> {
    let (m, n) = a.dim();

    if m == 0 || n == 0 {
        return Err(MlError::EmptyInput {
            context: "linear system has no rows or no columns".to_string(),
        });
    }
    if b.len() != m {
        return Err(MlError::ShapeMismatch {
            expected: format!("right-hand side of length {m}"),
            actual: format!("right-hand side of length {}", b.len()),
        });
    }
    if m < n {
        return Err(MlError::ShapeMismatch {
            expected: format!("at least {n} rows for {n} columns"),
            actual: format!("{m} rows (underdetermined system)"),
        });
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(MlError::NonFiniteValue {
            context: "coefficient matrix".to_string(),
        });
    }
    if b.iter().any(|v| !v.is_finite()) {
        return Err(MlError::NonFiniteValue {
            context: "right-hand side".to_string(),
        });
    }

    let a_max = max_abs(a.iter());
    if a_max == 0.0 {
        return Err(MlError::Singular {
            context: "coefficient matrix is entirely zero".to_string(),
        });
    }
    let ea = exponent(a_max);
    let b_max = max_abs(b.iter());
    let eb = if b_max == 0.0 { 0 } else { exponent(b_max) };

    let mut r = a.mapv(|v| scale_pow2(v, -ea));
    let mut qtb = b.mapv(|v| scale_pow2(v, -eb));

    if a
        .iter()
        .zip(r.iter())
        .any(|(before, after)| *before != 0.0 && *after == 0.0)
    {
        return Err(MlError::Singular {
            context: "input scaling lost a nonzero coefficient matrix value due to floating-point underflow"
                .to_string(),
        });
    }
    if b
        .iter()
        .zip(qtb.iter())
        .any(|(before, after)| *before != 0.0 && *after == 0.0)
    {
        return Err(MlError::Singular {
            context: "input scaling lost a nonzero right-hand side value due to floating-point underflow"
                .to_string(),
        });
    }

    let mut max_col_norm = 0.0_f64;
    for j in 0..n {
        let col_norm = norm2(r.column(j).iter().copied());
        if !col_norm.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: format!("norm of column {j} overflowed"),
            });
        }
        max_col_norm = max_col_norm.max(col_norm);
    }
    let tol = m.max(n) as f64 * f64::EPSILON * max_col_norm;

    let mut v = vec![0.0_f64; m];

    for k in 0..n {
        let x0 = r[[k, k]];
        let norm = norm2((k..m).map(|i| r[[i, k]]));
        if !norm.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: format!("norm of column {k} overflowed during factorization"),
            });
        }
        if norm == 0.0 {
            continue;
        }

        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let tau = 1.0 - x0 / alpha;
        let denom = x0 / norm - alpha / norm;

        v[k] = 1.0;
        for i in (k + 1)..m {
            v[i] = (r[[i, k]] / norm) / denom;
        }

        for j in (k + 1)..n {
            let mut dot = r[[k, j]];
            for i in (k + 1)..m {
                dot += v[i] * r[[i, j]];
            }
            let w = tau * dot;
            r[[k, j]] -= w;
            for i in (k + 1)..m {
                r[[i, j]] -= w * v[i];
            }
            if !dot.is_finite() || !w.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: format!("reflector update for column {j} became non-finite"),
                });
            }
        }

        let mut dot = qtb[k];
        for i in (k + 1)..m {
            dot += v[i] * qtb[i];
        }
        let w = tau * dot;
        if !dot.is_finite() || !w.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: "reflector update of the right-hand side became non-finite".to_string(),
            });
        }
        qtb[k] -= w;
        for i in (k + 1)..m {
            qtb[i] -= w * v[i];
        }

        r[[k, k]] = alpha;
    }

    if (0..n).any(|i| r[[i, i]].abs() <= tol) {
        return Err(MlError::Singular {
            context: "matrix is rank-deficient or numerically ill-conditioned".to_string(),
        });
    }

    let mut x = Array1::<f64>::zeros(n);
    for i in (0..n).rev() {
        let mut sum = qtb[i];
        for j in (i + 1)..n {
            sum -= r[[i, j]] * x[j];
        }
        let xi = sum / r[[i, i]];
        if !xi.is_finite() {
            return Err(MlError::Singular {
                context: "back substitution overflowed; matrix is numerically singular".to_string(),
            });
        }
        x[i] = xi;
    }

    let shift = eb - ea;
    let scaled = x.mapv(|v| scale_pow2(v, shift));
    if scaled.iter().any(|v| !v.is_finite()) {
        return Err(MlError::Singular {
            context: "solution is not representable as a finite f64".to_string(),
        });
    }
    if x
        .iter()
        .zip(scaled.iter())
        .any(|(before, after)| *before != 0.0 && *after == 0.0)
    {
        return Err(MlError::Singular {
            context: "solution component underflowed to zero and is not representable at f64 precision"
                .to_string(),
        });
    }

    Ok(scaled)
}

fn validate_square(a: &Array2<f64>) -> Result<usize> {
    let (m, n) = a.dim();

    if m == 0 || n == 0 {
        return Err(MlError::EmptyInput {
            context: "matrix has no rows or no columns".to_string(),
        });
    }
    if m != n {
        return Err(MlError::ShapeMismatch {
            expected: "a square matrix".to_string(),
            actual: format!("a {m}x{n} matrix"),
        });
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(MlError::NonFiniteValue {
            context: "coefficient matrix".to_string(),
        });
    }

    Ok(n)
}

fn cholesky_scaled(a: &Array2<f64>) -> Result<(Array2<f64>, i32)> {
    let n = validate_square(a)?;

    let a_max = max_abs(a.iter());
    if a_max == 0.0 {
        return Err(MlError::Singular {
            context: "matrix is entirely zero and not positive definite".to_string(),
        });
    }
    let ea = exponent(a_max);
    let e = ea - (ea & 1);

    let s = a.mapv(|v| scale_pow2(v, -e));
    if a
        .iter()
        .zip(s.iter())
        .any(|(before, after)| *before != 0.0 && *after == 0.0)
    {
        return Err(MlError::Singular {
            context: "input scaling lost a nonzero matrix value due to floating-point underflow"
                .to_string(),
        });
    }

    let s_max = max_abs(s.iter());
    let sym_tol = n as f64 * f64::EPSILON * s_max;
    for i in 0..n {
        for j in (i + 1)..n {
            if (s[[i, j]] - s[[j, i]]).abs() > sym_tol {
                return Err(MlError::InvalidParameter {
                    name: "a",
                    reason: format!("matrix is not symmetric at ({i}, {j})"),
                });
            }
        }
    }

    let max_diag = (0..n).map(|i| s[[i, i]]).fold(0.0_f64, f64::max);
    let pivot_tol = n as f64 * f64::EPSILON * max_diag;

    let mut l = Array2::<f64>::zeros((n, n));
    for j in 0..n {
        let mut sum = s[[j, j]];
        for k in 0..j {
            sum -= l[[j, k]] * l[[j, k]];
        }
        if !(sum > pivot_tol) {
            return Err(MlError::Singular {
                context: format!(
                    "matrix is not positive definite or is numerically singular (pivot {j})"
                ),
            });
        }
        let d = sum.sqrt();
        l[[j, j]] = d;

        for i in (j + 1)..n {
            let mut sum = 0.5 * (s[[i, j]] + s[[j, i]]);
            for k in 0..j {
                sum -= l[[i, k]] * l[[j, k]];
            }
            let value = sum / d;
            if !value.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: format!("Cholesky entry ({i}, {j}) became non-finite"),
                });
            }
            l[[i, j]] = value;
        }
    }

    Ok((l, e))
}

pub(crate) fn cholesky(a: &Array2<f64>) -> Result<Array2<f64>> {
    let (ls, e) = cholesky_scaled(a)?;
    let h = e / 2;

    let l = ls.mapv(|v| scale_pow2(v, h));
    if l.iter().any(|v| !v.is_finite()) {
        return Err(MlError::Singular {
            context: "Cholesky factor is not representable as finite f64 values".to_string(),
        });
    }
    if ls
        .iter()
        .zip(l.iter())
        .any(|(before, after)| *before != 0.0 && *after == 0.0)
    {
        return Err(MlError::Singular {
            context: "Cholesky factor entry underflowed to zero and is not representable at f64 precision"
                .to_string(),
        });
    }

    Ok(l)
}

pub(crate) fn solve_cholesky(a: &Array2<f64>, b: &Array1<f64>) -> Result<Array1<f64>> {
    let n = validate_square(a)?;

    if b.len() != n {
        return Err(MlError::ShapeMismatch {
            expected: format!("right-hand side of length {n}"),
            actual: format!("right-hand side of length {}", b.len()),
        });
    }
    if b.iter().any(|v| !v.is_finite()) {
        return Err(MlError::NonFiniteValue {
            context: "right-hand side".to_string(),
        });
    }

    let (l, e) = cholesky_scaled(a)?;

    let b_max = max_abs(b.iter());
    let eb = if b_max == 0.0 { 0 } else { exponent(b_max) };
    let bs = b.mapv(|v| scale_pow2(v, -eb));
    if b
        .iter()
        .zip(bs.iter())
        .any(|(before, after)| *before != 0.0 && *after == 0.0)
    {
        return Err(MlError::Singular {
            context: "input scaling lost a nonzero right-hand side value due to floating-point underflow"
                .to_string(),
        });
    }

    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let mut sum = bs[i];
        for k in 0..i {
            sum -= l[[i, k]] * y[k];
        }
        let yi = sum / l[[i, i]];
        if !yi.is_finite() {
            return Err(MlError::Singular {
                context: "forward substitution overflowed; matrix is numerically singular"
                    .to_string(),
            });
        }
        y[i] = yi;
    }

    let mut x = Array1::<f64>::zeros(n);
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[[k, i]] * x[k];
        }
        let xi = sum / l[[i, i]];
        if !xi.is_finite() {
            return Err(MlError::Singular {
                context: "backward substitution overflowed; matrix is numerically singular"
                    .to_string(),
            });
        }
        x[i] = xi;
    }

    let shift = eb - e;
    let scaled = x.mapv(|v| scale_pow2(v, shift));
    if scaled.iter().any(|v| !v.is_finite()) {
        return Err(MlError::Singular {
            context: "solution is not representable as a finite f64".to_string(),
        });
    }
    if x
        .iter()
        .zip(scaled.iter())
        .any(|(before, after)| *before != 0.0 && *after == 0.0)
    {
        return Err(MlError::Singular {
            context: "solution component underflowed to zero and is not representable at f64 precision"
                .to_string(),
        });
    }

    Ok(scaled)
}

pub(crate) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn validate_values(values: &Array1<f64>) -> Result<()> {
    if values.is_empty() {
        return Err(MlError::EmptyInput {
            context: "values array is empty".to_string(),
        });
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(MlError::NonFiniteValue {
            context: "values array".to_string(),
        });
    }
    Ok(())
}

pub(crate) fn log_sum_exp(values: &Array1<f64>) -> Result<f64> {
    validate_values(values)?;

    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = values.iter().map(|v| (v - max).exp()).sum();
    let result = max + sum.ln();

    if !result.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: "log-sum-exp result is not representable as a finite f64".to_string(),
        });
    }

    Ok(result)
}

pub(crate) fn softmax(values: &Array1<f64>) -> Result<Array1<f64>> {
    validate_values(values)?;

    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps = values.mapv(|v| (v - max).exp());
    let sum = exps.sum();

    Ok(exps / sum)
}