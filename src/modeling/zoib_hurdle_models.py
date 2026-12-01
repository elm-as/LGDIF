"""Bimodal [0, 1] LGD models: OLS, LightGBM, Two-Stage Hurdle, and Zero-One Inflated Beta (ZOIB)."""

from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import beta as beta_dist
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from src.core.lgd_config import LgdModelConfig
from src.core.lgd_contracts import LgdDatasetBundle, LgdDistributionForecast


def _estimate_beta_precision(y_int: np.ndarray, mu_int: np.ndarray, cfg: LgdModelConfig) -> float:
    """Estimate Beta precision phi via bounded maximum likelihood on interior (0, 1) outcomes."""
    if len(y_int) < 10:
        return 10.0
    y_safe = np.clip(y_int, 1e-4, 1.0 - 1e-4)
    mu_safe = np.clip(mu_int, 1e-3, 1.0 - 1e-3)

    def neg_log_lik(phi: float) -> float:
        a = np.maximum(mu_safe * phi, 1e-3)
        b = np.maximum((1.0 - mu_safe) * phi, 1e-3)
        ll = beta_dist.logpdf(y_safe, a, b)
        return float(-np.mean(np.where(np.isfinite(ll), ll, -20.0)))

    res = minimize_scalar(
        neg_log_lik,
        bounds=(cfg.beta_precision_floor, cfg.beta_precision_cap),
        method="bounded",
    )
    return float(np.clip(res.x, cfg.beta_precision_floor, cfg.beta_precision_cap))


def _compute_zoib_quantiles(
    probs: tuple[np.ndarray, np.ndarray],
    beta_params: tuple[np.ndarray, float],
    quantile_level: float,
) -> np.ndarray:
    """Invert the Zero-One Inflated Beta CDF F(y) = p0 + (1-p0-p1)*BetaCDF(y) analytically."""
    p_zero, p_one = probs
    mu, phi = beta_params
    p_int = np.maximum(1.0 - p_zero - p_one, 1e-6)
    a = np.maximum(mu * phi, 1e-3)
    b = np.maximum((1.0 - mu) * phi, 1e-3)

    out = np.empty_like(mu, dtype=np.float64)
    at_zero = quantile_level <= p_zero
    at_one = quantile_level >= (1.0 - p_one)
    in_mid = ~(at_zero | at_one)

    out[at_zero] = 0.0
    out[at_one] = 1.0
    if np.any(in_mid):
        u_scaled = np.clip((quantile_level - p_zero[in_mid]) / p_int[in_mid], 1e-5, 1.0 - 1e-5)
        out[in_mid] = beta_dist.ppf(u_scaled, a[in_mid], b[in_mid])
    return np.clip(out, 0.0, 1.0)


def _build_gaussian_clipped_forecast(
    model_name: str,
    preds: tuple[np.ndarray, np.ndarray, np.ndarray],
    elapsed: float,
) -> LgdDistributionForecast:
    """Wrap a point-regression model into a clipped [0, 1] distributional forecast."""
    y_train, train_pred, test_pred = preds
    resid_std = max(float(np.std(y_train - train_pred)), 0.02)
    mean_clipped = np.clip(test_pred, 0.0, 1.0)
    q10 = np.clip(mean_clipped - 1.2816 * resid_std, 0.0, 1.0)
    q50 = mean_clipped.copy()
    q90 = np.clip(mean_clipped + 1.2816 * resid_std, 0.0, 1.0)
    p_zero = (test_pred <= 0.01).astype(np.float64) * 0.05
    p_one = (test_pred >= 0.99).astype(np.float64) * 0.50
    return LgdDistributionForecast(
        model_name=model_name,
        mean_pred=mean_clipped,
        p_zero=p_zero,
        p_one=p_one,
        beta_mu=np.clip(mean_clipped, 0.02, 0.98),
        beta_phi=max(2.0, min(50.0, 0.25 / (resid_std ** 2))),
        q10=q10,
        q50=q50,
        q90=q90,
        train_seconds=round(elapsed, 4),
    )


def fit_predict_ols_baseline(dataset: LgdDatasetBundle, cfg: LgdModelConfig) -> LgdDistributionForecast:
    """Fit regularized linear baseline (Ridge) clipped to [0, 1] as naive LGD benchmark."""
    t0 = time.perf_counter()
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(dataset.x_train)
    x_te = scaler.transform(dataset.x_test)
    model = Ridge(alpha=10.0, random_state=cfg.seed)
    model.fit(x_tr, dataset.y_train)
    return _build_gaussian_clipped_forecast(
        "Clipped OLS Baseline",
        (dataset.y_train, model.predict(x_tr), model.predict(x_te)),
        time.perf_counter() - t0,
    )


def fit_predict_lgbm_regressor(dataset: LgdDatasetBundle, cfg: LgdModelConfig) -> LgdDistributionForecast:
    """Fit single-stage LightGBM L2 regressor on [0, 1] LGD without boundary heads."""
    t0 = time.perf_counter()
    model = lgb.LGBMRegressor(
        n_estimators=180,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=cfg.seed,
        verbose=-1,
    )
    model.fit(dataset.x_train, dataset.y_train)
    return _build_gaussian_clipped_forecast(
        "Single-Stage LightGBM",
        (dataset.y_train, model.predict(dataset.x_train), model.predict(dataset.x_test)),
        time.perf_counter() - t0,
    )


def fit_predict_two_stage_hurdle(dataset: LgdDatasetBundle, cfg: LgdModelConfig) -> LgdDistributionForecast:
    """Fit Two-Stage Hurdle LGD: LightGBM P(LGD=1) classifier + interior Beta-calibrated GBDT."""
    t0 = time.perf_counter()
    y_is_one = (dataset.y_train >= cfg.one_eps).astype(np.int32)
    clf_one = lgb.LGBMClassifier(
        n_estimators=160,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=35,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=cfg.seed,
        verbose=-1,
    )
    clf_one.fit(dataset.x_train, y_is_one)
    p_one = np.clip(clf_one.predict_proba(dataset.x_test)[:, 1], 0.0, 0.995)

    p_zero_const = float((dataset.y_train <= cfg.zero_eps).mean())
    p_zero = np.full(len(dataset.x_test), min(p_zero_const, 0.05), dtype=np.float64)
    p_one = np.minimum(p_one, 1.0 - p_zero - 1e-4)

    int_mask = (dataset.y_train > cfg.zero_eps) & (dataset.y_train < cfg.one_eps)
    reg_int = lgb.LGBMRegressor(
        n_estimators=160,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=cfg.seed + 1,
        verbose=-1,
    )
    reg_int.fit(dataset.x_train[int_mask], dataset.y_train[int_mask])
    mu_tr = np.clip(reg_int.predict(dataset.x_train[int_mask]), 0.02, 0.98)
    mu_te = np.clip(reg_int.predict(dataset.x_test), 0.02, 0.98)
    phi = _estimate_beta_precision(dataset.y_train[int_mask], mu_tr, cfg)

    mean_pred = np.clip(p_one * 1.0 + (1.0 - p_zero - p_one) * mu_te, 0.0, 1.0)
    q10 = _compute_zoib_quantiles((p_zero, p_one), (mu_te, phi), 0.10)
    q50 = _compute_zoib_quantiles((p_zero, p_one), (mu_te, phi), 0.50)
    q90 = _compute_zoib_quantiles((p_zero, p_one), (mu_te, phi), 0.90)
    return LgdDistributionForecast(
        model_name="Two-Stage Hurdle (LGBM + Beta)",
        mean_pred=mean_pred,
        p_zero=p_zero,
        p_one=p_one,
        beta_mu=mu_te,
        beta_phi=round(phi, 4),
        q10=q10,
        q50=q50,
        q90=q90,
        train_seconds=round(time.perf_counter() - t0, 4),
    )


def fit_predict_zoib_beta(dataset: LgdDatasetBundle, cfg: LgdModelConfig) -> LgdDistributionForecast:
    """Fit parametric Zero-One Inflated Beta (ZOIB) with logit-link mean and MLE precision."""
    t0 = time.perf_counter()
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(dataset.x_train)
    x_te = scaler.transform(dataset.x_test)

    y_is_one = (dataset.y_train >= cfg.one_eps).astype(np.int32)
    y_is_zero = (dataset.y_train <= cfg.zero_eps).astype(np.int32)

    lr_one = LogisticRegression(C=0.5, max_iter=500, random_state=cfg.seed)
    lr_one.fit(x_tr, y_is_one)
    p_one = np.clip(lr_one.predict_proba(x_te)[:, 1], 0.0, 0.99)

    if y_is_zero.sum() >= 5:
        lr_zero = LogisticRegression(C=0.3, max_iter=500, random_state=cfg.seed)
        lr_zero.fit(x_tr, y_is_zero)
        p_zero = np.clip(lr_zero.predict_proba(x_te)[:, 1], 0.0, 0.20)
    else:
        p_zero = np.full(len(x_te), float(y_is_zero.mean()), dtype=np.float64)

    total_b = p_zero + p_one
    scale = np.where(total_b > 0.99, 0.99 / np.maximum(total_b, 1e-6), 1.0)
    p_zero = p_zero * scale
    p_one = p_one * scale

    int_mask = (dataset.y_train > cfg.zero_eps) & (dataset.y_train < cfg.one_eps)
    y_int = np.clip(dataset.y_train[int_mask], 1e-3, 1.0 - 1e-3)
    logit_model = Ridge(alpha=15.0, random_state=cfg.seed)
    logit_model.fit(x_tr[int_mask], logit(y_int))
    mu_tr = np.clip(expit(logit_model.predict(x_tr[int_mask])), 0.02, 0.98)
    mu_te = np.clip(expit(logit_model.predict(x_te)), 0.02, 0.98)
    phi = _estimate_beta_precision(y_int, mu_tr, cfg)

    mean_pred = np.clip(p_one * 1.0 + (1.0 - p_zero - p_one) * mu_te, 0.0, 1.0)
    q10 = _compute_zoib_quantiles((p_zero, p_one), (mu_te, phi), 0.10)
    q50 = _compute_zoib_quantiles((p_zero, p_one), (mu_te, phi), 0.50)
    q90 = _compute_zoib_quantiles((p_zero, p_one), (mu_te, phi), 0.90)
    return LgdDistributionForecast(
        model_name="Zero-One Inflated Beta (ZOIB)",
        mean_pred=mean_pred,
        p_zero=p_zero,
        p_one=p_one,
        beta_mu=mu_te,
        beta_phi=round(phi, 4),
        q10=q10,
        q50=q50,
        q90=q90,
        train_seconds=round(time.perf_counter() - t0, 4),
    )
