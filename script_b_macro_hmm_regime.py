#!/usr/bin/env python3

import argparse
import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


REQUIRED_SERIES = [
    "china_gdp_yoy",
    "china_cpi_yoy",
    "china_ppi_yoy",
    "china_pmi",
    "china_non_manufacturing_pmi",
    "china_lpr_1y",
    "china_shibor_3m",
    "china_gold_reserve",
    "china_commodity_price_index",
    "china_enterprise_boom_index",
    "usa_gdp_growth",
    "usa_cpi_yoy",
    "usa_ppi_yoy",
    "usa_core_pce_yoy",
    "usa_ism_pmi",
    "usa_services_pmi",
    "usa_unemployment_rate",
    "usa_consumer_confidence",
    "usa_michigan_sentiment",
    "china_10y_yield",
    "china_10y_2y_spread",
    "usa_10y_yield",
    "usa_10y_2y_spread",
]

COUNTRY_SERIES = {
    "china": [
        "china_gdp_yoy",
        "china_cpi_yoy",
        "china_ppi_yoy",
        "china_pmi",
        "china_non_manufacturing_pmi",
        "china_lpr_1y",
        "china_shibor_3m",
        "china_gold_reserve",
        "china_commodity_price_index",
        "china_enterprise_boom_index",
        "china_10y_yield",
        "china_10y_2y_spread",
    ],
    "usa": [
        "usa_gdp_growth",
        "usa_cpi_yoy",
        "usa_ppi_yoy",
        "usa_core_pce_yoy",
        "usa_ism_pmi",
        "usa_services_pmi",
        "usa_unemployment_rate",
        "usa_consumer_confidence",
        "usa_michigan_sentiment",
        "usa_10y_yield",
        "usa_10y_2y_spread",
    ],
}

REGION_NAMES = {
    "china": "中国",
    "usa": "美国",
}


@dataclass
class PreparedData:
    region_key: str
    region_name: str
    features: pd.DataFrame
    growth_score: pd.Series
    inflation_score: pd.Series
    growth_column: str
    inflation_column: str
    diagnostics: Dict[str, object]


class GaussianHMM:
    def __init__(
        self,
        n_states: int = 4,
        n_iter: int = 200,
        tol: float = 1e-4,
        n_init: int = 6,
        random_state: int = 42,
        min_covar: float = 1e-4,
    ) -> None:
        self.n_states = n_states
        self.n_iter = n_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state
        self.min_covar = min_covar
        self.startprob_: np.ndarray
        self.transmat_: np.ndarray
        self.means_: np.ndarray
        self.covars_: np.ndarray
        self.log_likelihood_: float
        self.n_iter_: int

    @staticmethod
    def _logsumexp(array: np.ndarray, axis: int = None, keepdims: bool = False) -> np.ndarray:
        max_value = np.max(array, axis=axis, keepdims=True)
        stable = np.exp(array - max_value)
        summed = np.sum(stable, axis=axis, keepdims=True)
        output = np.log(summed) + max_value
        if not keepdims and axis is not None:
            output = np.squeeze(output, axis=axis)
        return output

    def _initialize_params(self, x: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_samples = x.shape[0]
        chosen = rng.choice(n_samples, size=self.n_states, replace=n_samples < self.n_states)
        means = x[chosen].copy()
        overall_var = np.var(x, axis=0) + self.min_covar
        covars = np.repeat(overall_var[None, :], self.n_states, axis=0)
        startprob = rng.dirichlet(np.ones(self.n_states))
        transition_prior = np.ones((self.n_states, self.n_states))
        np.fill_diagonal(transition_prior, 6.0)
        transmat = np.vstack([rng.dirichlet(transition_prior[i]) for i in range(self.n_states)])
        return startprob, transmat, means, covars

    def _log_emission(self, x: np.ndarray, means: np.ndarray, covars: np.ndarray) -> np.ndarray:
        covars = np.maximum(covars, self.min_covar)
        n_features = x.shape[1]
        output = np.empty((x.shape[0], self.n_states))
        log_norm = -0.5 * (n_features * np.log(2.0 * np.pi) + np.sum(np.log(covars), axis=1))
        for state in range(self.n_states):
            diff = x - means[state]
            quadratic = np.sum((diff * diff) / covars[state], axis=1)
            output[:, state] = log_norm[state] - 0.5 * quadratic
        return output

    def _forward_backward(
        self,
        log_emission: np.ndarray,
        startprob: np.ndarray,
        transmat: np.ndarray,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        n_samples = log_emission.shape[0]
        log_start = np.log(np.maximum(startprob, 1e-12))
        log_trans = np.log(np.maximum(transmat, 1e-12))

        log_alpha = np.empty_like(log_emission)
        log_alpha[0] = log_start + log_emission[0]
        for t in range(1, n_samples):
            transition_term = log_alpha[t - 1][:, None] + log_trans
            log_alpha[t] = log_emission[t] + self._logsumexp(transition_term, axis=0)

        log_beta = np.zeros_like(log_emission)
        for t in range(n_samples - 2, -1, -1):
            continuation = log_trans + log_emission[t + 1][None, :] + log_beta[t + 1][None, :]
            log_beta[t] = self._logsumexp(continuation, axis=1)

        log_likelihood = float(self._logsumexp(log_alpha[-1], axis=0))
        log_gamma = log_alpha + log_beta - log_likelihood
        gamma = np.exp(log_gamma)

        xi_sum = np.zeros((self.n_states, self.n_states))
        for t in range(n_samples - 1):
            block = (
                log_alpha[t][:, None]
                + log_trans
                + log_emission[t + 1][None, :]
                + log_beta[t + 1][None, :]
                - log_likelihood
            )
            xi_sum += np.exp(block)
        return log_likelihood, gamma, xi_sum

    def _fit_once(self, x: np.ndarray, rng: np.random.Generator) -> Tuple[float, Dict[str, np.ndarray], int]:
        startprob, transmat, means, covars = self._initialize_params(x, rng)
        start_prior = np.full(self.n_states, 0.2)
        trans_prior = np.full((self.n_states, self.n_states), 0.2)
        np.fill_diagonal(trans_prior, 1.0)
        previous = None
        final_log_likelihood = -np.inf
        final_iter = 0

        for iteration in range(1, self.n_iter + 1):
            log_emission = self._log_emission(x, means, covars)
            log_likelihood, gamma, xi_sum = self._forward_backward(log_emission, startprob, transmat)

            gamma_sum = np.maximum(gamma.sum(axis=0), 1e-12)
            startprob = np.maximum(gamma[0] + start_prior, 1e-12)
            startprob /= startprob.sum()

            trans_denom = np.maximum(gamma[:-1].sum(axis=0) + trans_prior.sum(axis=1), 1e-12)
            transmat = (xi_sum + trans_prior) / trans_denom[:, None]
            transmat = np.maximum(transmat, 1e-12)
            transmat /= transmat.sum(axis=1, keepdims=True)

            means = (gamma.T @ x) / gamma_sum[:, None]
            covars = np.empty_like(covars)
            for state in range(self.n_states):
                diff = x - means[state]
                covars[state] = (gamma[:, state][:, None] * diff * diff).sum(axis=0) / gamma_sum[state]
            covars = np.maximum(covars, self.min_covar)

            final_log_likelihood = log_likelihood
            final_iter = iteration
            if previous is not None and abs(log_likelihood - previous) < self.tol:
                break
            previous = log_likelihood

        params = {
            "startprob": startprob,
            "transmat": transmat,
            "means": means,
            "covars": covars,
        }
        return final_log_likelihood, params, final_iter

    def fit(self, x: np.ndarray) -> "GaussianHMM":
        rng = np.random.default_rng(self.random_state)
        best_score = -np.inf
        best_params = None
        best_iter = 0

        for _ in range(self.n_init):
            score, params, used_iter = self._fit_once(x, np.random.default_rng(rng.integers(0, 1_000_000_000)))
            if score > best_score:
                best_score = score
                best_params = params
                best_iter = used_iter

        if best_params is None:
            raise RuntimeError("HMM 训练失败")

        self.startprob_ = best_params["startprob"]
        self.transmat_ = best_params["transmat"]
        self.means_ = best_params["means"]
        self.covars_ = best_params["covars"]
        self.log_likelihood_ = float(best_score)
        self.n_iter_ = best_iter
        return self

    def score_samples(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        log_emission = self._log_emission(x, self.means_, self.covars_)
        log_likelihood, gamma, _ = self._forward_backward(log_emission, self.startprob_, self.transmat_)
        return log_likelihood, gamma


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="从 SQLite 读取宏观数据并训练四状态高斯 HMM")
    parser.add_argument("--db-path", default="macro.db", help="SQLite 数据库路径")
    parser.add_argument("--states", type=int, default=4, help="隐状态数量，默认 4")
    parser.add_argument("--min-months", type=int, default=60, help="建模所需的最少月度样本数")
    parser.add_argument("--end-date", default="", help="可选，分析截止日期，如 2026-03-31")
    parser.add_argument("--region", choices=["all", "china", "usa"], default="all", help="分析区域，默认同时输出中国和美国")
    parser.add_argument("--output-json", default="", help="可选，结果写入 JSON 文件")
    return parser


def load_panel(db_path: Path, end_date: str) -> pd.DataFrame:
    placeholders = ",".join("?" for _ in REQUIRED_SERIES)
    query = f"""
        SELECT o.series_id, o.period_date, o.value
        FROM macro_observations o
        WHERE o.series_id IN ({placeholders})
        ORDER BY o.period_date
    """
    with sqlite3.connect(db_path) as connection:
        raw = pd.read_sql_query(query, connection, params=REQUIRED_SERIES)

    if raw.empty:
        raise ValueError("数据库中没有找到宏观指标，请先运行脚本A")

    raw["period_date"] = pd.to_datetime(raw["period_date"])
    if end_date:
        raw = raw[raw["period_date"] <= pd.to_datetime(end_date)]
    monthly_series = {}
    for series_id, group in raw.groupby("series_id"):
        series = group.sort_values("period_date").set_index("period_date")["value"].astype(float)
        monthly = series.resample("M").last()
        monthly_series[series_id] = monthly.rename(series_id)
    panel = pd.concat(monthly_series.values(), axis=1).sort_index()
    panel = panel.ffill(limit=6)
    return panel


def zscore(series: pd.Series) -> pd.Series:
    clean = pd.to_numeric(series, errors="coerce")
    mean = clean.mean()
    std = clean.std(ddof=0)
    if pd.isna(std) or std < 1e-12:
        return pd.Series(np.zeros(len(clean)), index=clean.index)
    return (clean - mean) / std


def annualized_pct_change(series: pd.Series, periods: int) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.pct_change(periods=periods, fill_method=None) * 100.0


def composite(parts: List[pd.Series]) -> pd.Series:
    frame = pd.concat(parts, axis=1)
    return frame.mean(axis=1, skipna=True)


def series_or_nan(panel: pd.DataFrame, column: str) -> pd.Series:
    if column in panel.columns:
        return pd.to_numeric(panel[column], errors="coerce")
    return pd.Series(np.nan, index=panel.index, dtype=float)


def prepare_country_features(panel: pd.DataFrame, region_key: str, min_months: int) -> PreparedData:
    region_series = COUNTRY_SERIES[region_key]
    available_series = sorted(set(panel.columns) & set(region_series))
    missing_series = sorted(set(region_series) - set(panel.columns))

    if region_key == "china":
        commodity_momentum = annualized_pct_change(series_or_nan(panel, "china_commodity_price_index"), 3)
        gold_reserve_momentum = annualized_pct_change(series_or_nan(panel, "china_gold_reserve"), 12)
        growth_parts = pd.concat(
            [
                zscore(series_or_nan(panel, "china_gdp_yoy")).rename("china_gdp_yoy"),
                zscore(series_or_nan(panel, "china_pmi") - 50.0).rename("china_pmi"),
                zscore(series_or_nan(panel, "china_non_manufacturing_pmi") - 50.0).rename("china_non_manufacturing_pmi"),
                zscore(series_or_nan(panel, "china_enterprise_boom_index") - 100.0).rename("china_enterprise_boom_index"),
            ],
            axis=1,
        )
        inflation_parts = pd.concat(
            [
                zscore(series_or_nan(panel, "china_cpi_yoy")).rename("china_cpi_yoy"),
                zscore(series_or_nan(panel, "china_ppi_yoy")).rename("china_ppi_yoy"),
                zscore(commodity_momentum).rename("china_commodity_momentum"),
            ],
            axis=1,
        )
        liquidity_parts = pd.concat(
            [
                zscore(-series_or_nan(panel, "china_lpr_1y")).rename("china_lpr_1y"),
                zscore(-series_or_nan(panel, "china_shibor_3m")).rename("china_shibor_3m"),
                zscore(-series_or_nan(panel, "china_10y_yield")).rename("china_10y_yield"),
                zscore(series_or_nan(panel, "china_10y_2y_spread")).rename("china_10y_2y_spread"),
            ],
            axis=1,
        )
        growth_score = growth_parts.mean(axis=1, skipna=True)
        inflation_score = inflation_parts.mean(axis=1, skipna=True)
        raw_features = pd.DataFrame(
            {
                "overall_growth": growth_score,
                "overall_inflation": inflation_score,
                "policy_liquidity": liquidity_parts.mean(axis=1, skipna=True),
                "commodity_momentum": zscore(commodity_momentum),
                "gold_reserve_momentum": zscore(gold_reserve_momentum),
            }
        )
        availability = pd.DataFrame(
            {
                "growth_count": growth_parts.notna().sum(axis=1),
                "inflation_count": inflation_parts.notna().sum(axis=1),
                "liquidity_count": liquidity_parts.notna().sum(axis=1),
            }
        )
        raw_features = raw_features.loc[
            (availability["growth_count"] >= 2)
            & (availability["inflation_count"] >= 2)
            & (availability["liquidity_count"] >= 2)
        ]
    else:
        growth_parts = pd.concat(
            [
                zscore(series_or_nan(panel, "usa_gdp_growth")).rename("usa_gdp_growth"),
                zscore(series_or_nan(panel, "usa_ism_pmi") - 50.0).rename("usa_ism_pmi"),
                zscore(series_or_nan(panel, "usa_services_pmi") - 50.0).rename("usa_services_pmi"),
                zscore(-series_or_nan(panel, "usa_unemployment_rate")).rename("usa_unemployment_rate"),
                zscore(series_or_nan(panel, "usa_consumer_confidence")).rename("usa_consumer_confidence"),
                zscore(series_or_nan(panel, "usa_michigan_sentiment")).rename("usa_michigan_sentiment"),
            ],
            axis=1,
        )
        inflation_parts = pd.concat(
            [
                zscore(series_or_nan(panel, "usa_cpi_yoy")).rename("usa_cpi_yoy"),
                zscore(series_or_nan(panel, "usa_ppi_yoy")).rename("usa_ppi_yoy"),
                zscore(series_or_nan(panel, "usa_core_pce_yoy")).rename("usa_core_pce_yoy"),
            ],
            axis=1,
        )
        liquidity_parts = pd.concat(
            [
                zscore(-series_or_nan(panel, "usa_10y_yield")).rename("usa_10y_yield"),
                zscore(series_or_nan(panel, "usa_10y_2y_spread")).rename("usa_10y_2y_spread"),
            ],
            axis=1,
        )
        demand_parts = pd.concat(
            [
                zscore(series_or_nan(panel, "usa_consumer_confidence")).rename("usa_consumer_confidence"),
                zscore(series_or_nan(panel, "usa_michigan_sentiment")).rename("usa_michigan_sentiment"),
            ],
            axis=1,
        )
        growth_score = growth_parts.mean(axis=1, skipna=True)
        inflation_score = inflation_parts.mean(axis=1, skipna=True)
        raw_features = pd.DataFrame(
            {
                "overall_growth": growth_score,
                "overall_inflation": inflation_score,
                "policy_liquidity": liquidity_parts.mean(axis=1, skipna=True),
                "labor_tightness": zscore(-series_or_nan(panel, "usa_unemployment_rate")),
                "demand_sentiment": demand_parts.mean(axis=1, skipna=True),
            }
        )
        availability = pd.DataFrame(
            {
                "growth_count": growth_parts.notna().sum(axis=1),
                "inflation_count": inflation_parts.notna().sum(axis=1),
                "liquidity_count": liquidity_parts.notna().sum(axis=1),
                "demand_count": demand_parts.notna().sum(axis=1),
            }
        )
        raw_features = raw_features.loc[
            (availability["growth_count"] >= 3)
            & (availability["inflation_count"] >= 2)
            & (availability["liquidity_count"] >= 2)
            & (availability["demand_count"] >= 1)
        ]

    coverage = raw_features.notna().mean()
    kept_columns = coverage[coverage >= 0.65].index.tolist()
    for core_column in ["overall_growth", "overall_inflation"]:
        if core_column not in kept_columns:
            raise ValueError(f"{REGION_NAMES[region_key]} {core_column} 覆盖率不足，无法判定宏观四象限")
    features = raw_features[kept_columns]
    if features.empty:
        raise ValueError(f"{REGION_NAMES[region_key]} 可用于 HMM 的特征为空")

    row_threshold = max(2, math.ceil(len(kept_columns) * 0.7))
    features = features.dropna(thresh=row_threshold)
    features = features.ffill().bfill()
    features = features.apply(zscore)

    aligned_growth = zscore(growth_score.reindex(features.index).ffill().bfill())
    aligned_inflation = zscore(inflation_score.reindex(features.index).ffill().bfill())

    if len(features) < min_months:
        raise ValueError(f"{REGION_NAMES[region_key]} 可用月度样本只有 {len(features)} 条，少于最少要求 {min_months}")

    diagnostics = {
        "region": REGION_NAMES[region_key],
        "available_series_count": len(available_series),
        "missing_series": missing_series,
        "kept_feature_columns": kept_columns,
        "feature_coverage": {column: round(float(coverage[column]), 4) for column in kept_columns},
        "sample_start": features.index.min().strftime("%Y-%m-%d"),
        "sample_end": features.index.max().strftime("%Y-%m-%d"),
        "sample_count": int(len(features)),
    }
    return PreparedData(
        region_key=region_key,
        region_name=REGION_NAMES[region_key],
        features=features,
        growth_score=aligned_growth,
        inflation_score=aligned_inflation,
        growth_column="overall_growth",
        inflation_column="overall_inflation",
        diagnostics=diagnostics,
    )


def assign_labels(state_points: np.ndarray) -> List[str]:
    quadrants = [
        ("复苏", np.array([1.0, -1.0])),
        ("过热", np.array([1.0, 1.0])),
        ("滞胀", np.array([-1.0, 1.0])),
        ("衰退", np.array([-1.0, -1.0])),
    ]
    labels = []
    for point in state_points:
        best = max(quadrants, key=lambda item: -float(np.sum((point - item[1]) ** 2)))
        labels.append(best[0])
    return labels


def aggregate_quadrant_probabilities(probabilities: np.ndarray, labels: List[str]) -> Dict[str, float]:
    result = {"复苏": 0.0, "过热": 0.0, "滞胀": 0.0, "衰退": 0.0}
    for idx, label in enumerate(labels):
        result[label] += float(probabilities[idx])
    return {key: round(value, 6) for key, value in result.items()}


def decode_result(model: GaussianHMM, prepared: PreparedData) -> Dict[str, object]:
    x = prepared.features.to_numpy(dtype=float)
    log_likelihood, gamma = model.score_samples(x)
    latest_posterior = gamma[-1]
    next_state_distribution = latest_posterior @ model.transmat_
    growth_idx = prepared.features.columns.get_loc(prepared.growth_column)
    inflation_idx = prepared.features.columns.get_loc(prepared.inflation_column)
    state_points = model.means_[:, [growth_idx, inflation_idx]]
    labels = assign_labels(state_points)

    states = []
    for state_id, label in enumerate(labels):
        states.append(
            {
                "state_id": state_id,
                "quadrant": label,
                "current_probability": round(float(latest_posterior[state_id]), 6),
                "next_step_probability": round(float(next_state_distribution[state_id]), 6),
                "transition_row": {
                    f"state_{target}": round(float(model.transmat_[state_id, target]), 6)
                    for target in range(model.n_states)
                },
                "feature_center": {
                    column: round(float(model.means_[state_id, column_index]), 6)
                    for column_index, column in enumerate(prepared.features.columns)
                },
            }
        )

    current_quadrant_prob = aggregate_quadrant_probabilities(latest_posterior, labels)
    next_quadrant_prob = aggregate_quadrant_probabilities(next_state_distribution, labels)

    return {
        "model_summary": {
            "region": prepared.region_name,
            "states": model.n_states,
            "features": prepared.features.columns.tolist(),
            "log_likelihood": round(float(log_likelihood), 6),
            "train_iterations": model.n_iter_,
            **prepared.diagnostics,
        },
        "current_observation": {
            "date": prepared.features.index[-1].strftime("%Y-%m-%d"),
            "growth_score": round(float(prepared.growth_score.iloc[-1]), 6),
            "inflation_score": round(float(prepared.inflation_score.iloc[-1]), 6),
            "most_likely_hidden_state": int(np.argmax(latest_posterior)),
            "most_likely_quadrant": max(current_quadrant_prob, key=current_quadrant_prob.get),
            "quadrant_probabilities": current_quadrant_prob,
            "next_quadrant_probabilities": next_quadrant_prob,
        },
        "hidden_states": states,
    }


def run(db_path: Path, states: int, min_months: int, end_date: str) -> Dict[str, object]:
    panel = load_panel(db_path, end_date)
    region_keys = ["china", "usa"]
    results: Dict[str, object] = {}
    for region_key in region_keys:
        prepared = prepare_country_features(panel, region_key=region_key, min_months=min_months)
        model = GaussianHMM(n_states=states)
        model.fit(prepared.features.to_numpy(dtype=float))
        results[region_key] = decode_result(model, prepared)
    return results


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    result = run(
        db_path=Path(args.db_path).expanduser().resolve(),
        states=args.states,
        min_months=args.min_months,
        end_date=args.end_date,
    )
    if args.region != "all":
        result = result[args.region]

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output_json:
        output_path = Path(args.output_json).expanduser().resolve()
        output_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
