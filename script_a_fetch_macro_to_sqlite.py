#!/usr/bin/env python3

import argparse
import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import akshare as ak
import pandas as pd


@dataclass(frozen=True)
class SeriesSpec:
    series_id: str
    name: str
    country: str
    category: str
    frequency: str
    unit: str
    value_column: str


@dataclass(frozen=True)
class DatasetSpec:
    function_name: str
    date_column: str
    date_parser: str
    series: List[SeriesSpec]


DATASETS: List[DatasetSpec] = [
    DatasetSpec(
        function_name="macro_china_gdp",
        date_column="季度",
        date_parser="china_quarter",
        series=[
            SeriesSpec("china_gdp_yoy", "中国 GDP 同比", "CN", "growth", "quarterly", "%", "国内生产总值-同比增长"),
        ],
    ),
    DatasetSpec(
        function_name="macro_china_cpi",
        date_column="月份",
        date_parser="china_month",
        series=[
            SeriesSpec("china_cpi_yoy", "中国 CPI 同比", "CN", "inflation", "monthly", "%", "全国-同比增长"),
        ],
    ),
    DatasetSpec(
        function_name="macro_china_ppi",
        date_column="月份",
        date_parser="china_month",
        series=[
            SeriesSpec("china_ppi_yoy", "中国 PPI 同比", "CN", "inflation", "monthly", "%", "当月同比增长"),
        ],
    ),
    DatasetSpec(
        function_name="macro_china_pmi_yearly",
        date_column="日期",
        date_parser="date",
        series=[
            SeriesSpec("china_pmi", "中国官方制造业 PMI", "CN", "leading", "monthly", "index", "今值"),
        ],
    ),
    DatasetSpec(
        function_name="macro_china_non_man_pmi",
        date_column="日期",
        date_parser="date",
        series=[
            SeriesSpec("china_non_manufacturing_pmi", "中国官方非制造业 PMI", "CN", "leading", "monthly", "index", "今值"),
        ],
    ),
    DatasetSpec(
        function_name="macro_china_lpr",
        date_column="TRADE_DATE",
        date_parser="date",
        series=[
            SeriesSpec("china_lpr_1y", "中国 LPR 1Y", "CN", "rates", "daily", "%", "LPR1Y"),
            SeriesSpec("china_lpr_5y", "中国 LPR 5Y", "CN", "rates", "daily", "%", "LPR5Y"),
        ],
    ),
    DatasetSpec(
        function_name="macro_china_shibor_all",
        date_column="日期",
        date_parser="date",
        series=[
            SeriesSpec("china_shibor_3m", "中国 Shibor 3M", "CN", "rates", "daily", "%", "3M-定价"),
        ],
    ),
    DatasetSpec(
        function_name="macro_china_foreign_exchange_gold",
        date_column="统计时间",
        date_parser="year_month_dot",
        series=[
            SeriesSpec("china_gold_reserve", "中国央行黄金储备", "CN", "reserve", "monthly", "万盎司", "黄金储备"),
        ],
    ),
    DatasetSpec(
        function_name="macro_china_commodity_price_index",
        date_column="日期",
        date_parser="date",
        series=[
            SeriesSpec("china_commodity_price_index", "中国大宗商品价格指数", "CN", "commodity", "weekly", "index", "最新值"),
        ],
    ),
    DatasetSpec(
        function_name="macro_china_enterprise_boom_index",
        date_column="季度",
        date_parser="china_quarter",
        series=[
            SeriesSpec("china_enterprise_boom_index", "中国企业景气指数", "CN", "leading", "quarterly", "index", "企业景气指数-指数"),
        ],
    ),
    DatasetSpec(
        function_name="macro_usa_gdp_monthly",
        date_column="日期",
        date_parser="date",
        series=[
            SeriesSpec("usa_gdp_growth", "美国 GDP 增速", "US", "growth", "monthly", "%", "今值"),
        ],
    ),
    DatasetSpec(
        function_name="macro_usa_cpi_yoy",
        date_column="时间",
        date_parser="date",
        series=[
            SeriesSpec("usa_cpi_yoy", "美国 CPI 同比", "US", "inflation", "monthly", "%", "现值"),
        ],
    ),
    DatasetSpec(
        function_name="macro_usa_ppi",
        date_column="日期",
        date_parser="date",
        series=[
            SeriesSpec("usa_ppi_yoy", "美国 PPI", "US", "inflation", "monthly", "%", "今值"),
        ],
    ),
    DatasetSpec(
        function_name="macro_usa_core_pce_price",
        date_column="日期",
        date_parser="date",
        series=[
            SeriesSpec("usa_core_pce_yoy", "美国核心 PCE 同比", "US", "inflation", "monthly", "%", "今值"),
        ],
    ),
    DatasetSpec(
        function_name="macro_usa_ism_pmi",
        date_column="日期",
        date_parser="date",
        series=[
            SeriesSpec("usa_ism_pmi", "美国 ISM 制造业 PMI", "US", "leading", "monthly", "index", "今值"),
        ],
    ),
    DatasetSpec(
        function_name="macro_usa_services_pmi",
        date_column="日期",
        date_parser="date",
        series=[
            SeriesSpec("usa_services_pmi", "美国服务业 PMI", "US", "leading", "monthly", "index", "今值"),
        ],
    ),
    DatasetSpec(
        function_name="macro_usa_unemployment_rate",
        date_column="日期",
        date_parser="date",
        series=[
            SeriesSpec("usa_unemployment_rate", "美国失业率", "US", "labor", "monthly", "%", "今值"),
        ],
    ),
    DatasetSpec(
        function_name="macro_usa_cb_consumer_confidence",
        date_column="日期",
        date_parser="date",
        series=[
            SeriesSpec("usa_consumer_confidence", "美国谘商会消费者信心指数", "US", "leading", "monthly", "index", "今值"),
        ],
    ),
    DatasetSpec(
        function_name="macro_usa_michigan_consumer_sentiment",
        date_column="日期",
        date_parser="date",
        series=[
            SeriesSpec("usa_michigan_sentiment", "美国密歇根消费者信心指数", "US", "leading", "monthly", "index", "今值"),
        ],
    ),
    DatasetSpec(
        function_name="bond_zh_us_rate",
        date_column="日期",
        date_parser="date",
        series=[
            SeriesSpec("china_10y_yield", "中国 10Y 国债收益率", "CN", "rates", "daily", "%", "中国国债收益率10年"),
            SeriesSpec("china_10y_2y_spread", "中国 10Y-2Y 利差", "CN", "rates", "daily", "%", "中国国债收益率10年-2年"),
            SeriesSpec("usa_10y_yield", "美国 10Y 国债收益率", "US", "rates", "daily", "%", "美国国债收益率10年"),
            SeriesSpec("usa_10y_2y_spread", "美国 10Y-2Y 利差", "US", "rates", "daily", "%", "美国国债收益率10年-2年"),
        ],
    ),
]


def parse_date(value: object, parser_name: str) -> Optional[pd.Timestamp]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    if parser_name == "date":
        return pd.to_datetime(text, errors="coerce")
    if parser_name == "china_month":
        normalized = text.replace("年", "-").replace("月份", "").replace("月", "")
        timestamp = pd.to_datetime(normalized, format="%Y-%m", errors="coerce")
        if pd.isna(timestamp):
            return None
        return timestamp + pd.offsets.MonthEnd(0)
    if parser_name == "year_month_dot":
        normalized = text.replace(".", "-")
        timestamp = pd.to_datetime(normalized, format="%Y-%m", errors="coerce")
        if pd.isna(timestamp):
            return None
        return timestamp + pd.offsets.MonthEnd(0)
    if parser_name == "china_quarter":
        year_text, quarter_text = text.split("年第")
        year = int(year_text)
        quarter_marker = quarter_text
        if quarter_marker == "1季度":
            month = 3
        elif quarter_marker == "2季度":
            month = 6
        elif quarter_marker == "3季度":
            month = 9
        elif quarter_marker == "4季度":
            month = 12
        elif quarter_marker == "1-2季度":
            month = 6
        elif quarter_marker == "1-3季度":
            month = 9
        elif quarter_marker == "1-4季度":
            month = 12
        else:
            return None
        return pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    raise ValueError(f"unsupported parser: {parser_name}")


def ensure_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS macro_series_catalog (
            series_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            country TEXT NOT NULL,
            category TEXT NOT NULL,
            frequency TEXT NOT NULL,
            unit TEXT NOT NULL,
            source_function TEXT NOT NULL,
            source_column TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS macro_observations (
            series_id TEXT NOT NULL,
            period_date TEXT NOT NULL,
            value REAL NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (series_id, period_date),
            FOREIGN KEY (series_id) REFERENCES macro_series_catalog(series_id)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS macro_fetch_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            function_name TEXT NOT NULL,
            status TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            message TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    connection.commit()


def register_series(connection: sqlite3.Connection, dataset: DatasetSpec, fetched_at: str) -> None:
    rows = [
        (
            series.series_id,
            series.name,
            series.country,
            series.category,
            series.frequency,
            series.unit,
            dataset.function_name,
            series.value_column,
            fetched_at,
        )
        for series in dataset.series
    ]
    connection.executemany(
        """
        INSERT INTO macro_series_catalog (
            series_id, name, country, category, frequency, unit, source_function, source_column, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(series_id) DO UPDATE SET
            name = excluded.name,
            country = excluded.country,
            category = excluded.category,
            frequency = excluded.frequency,
            unit = excluded.unit,
            source_function = excluded.source_function,
            source_column = excluded.source_column,
            updated_at = excluded.updated_at
        """,
        rows,
    )
    connection.commit()


def normalize_dataset(dataset: DatasetSpec, frame: pd.DataFrame, fetched_at: str) -> List[tuple]:
    normalized_rows: List[tuple] = []
    base = frame.copy()
    for column in [dataset.date_column, *[series.value_column for series in dataset.series]]:
        if column not in base.columns:
            raise KeyError(f"{dataset.function_name} 缺少字段 {column}")
    base["__parsed_date"] = base[dataset.date_column].apply(lambda value: parse_date(value, dataset.date_parser))
    base = base.dropna(subset=["__parsed_date"])
    for series in dataset.series:
        values = pd.to_numeric(base[series.value_column], errors="coerce")
        subset = pd.DataFrame(
            {
                "series_id": series.series_id,
                "period_date": pd.to_datetime(base["__parsed_date"]).dt.strftime("%Y-%m-%d"),
                "value": values,
                "fetched_at": fetched_at,
            }
        ).dropna(subset=["value"])
        subset = subset.drop_duplicates(subset=["series_id", "period_date"], keep="last")
        normalized_rows.extend(list(subset.itertuples(index=False, name=None)))
    return normalized_rows


def write_observations(connection: sqlite3.Connection, rows: List[tuple]) -> int:
    connection.executemany(
        """
        INSERT INTO macro_observations (series_id, period_date, value, fetched_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(series_id, period_date) DO UPDATE SET
            value = excluded.value,
            fetched_at = excluded.fetched_at
        """,
        rows,
    )
    connection.commit()
    return len(rows)


def log_run(connection: sqlite3.Connection, function_name: str, status: str, row_count: int, message: str) -> None:
    connection.execute(
        """
        INSERT INTO macro_fetch_runs (function_name, status, row_count, message, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (function_name, status, row_count, message, datetime.utcnow().isoformat(timespec="seconds")),
    )
    connection.commit()


def select_datasets(requested_series: Optional[Iterable[str]]) -> List[DatasetSpec]:
    if not requested_series:
        return DATASETS
    requested = {item.strip() for item in requested_series if item.strip()}
    selected: List[DatasetSpec] = []
    for dataset in DATASETS:
        series = [series for series in dataset.series if series.series_id in requested]
        if series:
            selected.append(
                DatasetSpec(
                    function_name=dataset.function_name,
                    date_column=dataset.date_column,
                    date_parser=dataset.date_parser,
                    series=series,
                )
            )
    return selected


def run(db_path: Path, requested_series: Optional[Iterable[str]]) -> Dict[str, object]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    fetched_at = datetime.utcnow().isoformat(timespec="seconds")
    selected_datasets = select_datasets(requested_series)
    if not selected_datasets:
        raise ValueError("没有匹配到可抓取的 series_id")

    summary = {
        "database": str(db_path),
        "fetched_at": fetched_at,
        "datasets": [],
        "total_rows": 0,
        "failed_functions": [],
    }

    with sqlite3.connect(db_path) as connection:
        ensure_schema(connection)
        for dataset in selected_datasets:
            try:
                register_series(connection, dataset, fetched_at)
                function = getattr(ak, dataset.function_name)
                raw = function()
                rows = normalize_dataset(dataset, raw, fetched_at)
                row_count = write_observations(connection, rows)
                message = f"ok: {row_count}"
                log_run(connection, dataset.function_name, "success", row_count, message)
                summary["datasets"].append(
                    {
                        "function_name": dataset.function_name,
                        "series_ids": [series.series_id for series in dataset.series],
                        "rows": row_count,
                    }
                )
                summary["total_rows"] += row_count
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                log_run(connection, dataset.function_name, "failed", 0, message)
                summary["failed_functions"].append(
                    {
                        "function_name": dataset.function_name,
                        "series_ids": [series.series_id for series in dataset.series],
                        "error": message,
                    }
                )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="从 AkShare 抓取宏观指标并写入 SQLite")
    parser.add_argument("--db-path", default="macro.db", help="SQLite 数据库路径")
    parser.add_argument(
        "--series",
        default="",
        help="可选，逗号分隔的 series_id 列表；为空时抓取全部",
    )
    parser.add_argument(
        "--list-series",
        action="store_true",
        help="只列出可抓取的 series_id，不执行抓取",
    )
    return parser


def list_series() -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    for dataset in DATASETS:
        for series in dataset.series:
            items.append(
                {
                    "series_id": series.series_id,
                    "name": series.name,
                    "country": series.country,
                    "category": series.category,
                    "frequency": series.frequency,
                    "function_name": dataset.function_name,
                    "source_column": series.value_column,
                }
            )
    return items


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_series:
        print(json.dumps(list_series(), ensure_ascii=False, indent=2))
        return

    requested_series = [item.strip() for item in args.series.split(",") if item.strip()]
    result = run(Path(args.db_path).expanduser().resolve(), requested_series or None)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
