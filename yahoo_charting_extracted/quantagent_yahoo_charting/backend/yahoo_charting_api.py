from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import yfinance as yf
from flask import Flask, jsonify, render_template, request, send_file

import static_util

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
UI_DIR = PROJECT_DIR / "ui"

app = Flask(__name__, template_folder=str(UI_DIR))


class YahooChartingService:
    def __init__(self) -> None:
        self.asset_mapping = {
            "SPX": "S&P 500",
            "BTC": "Bitcoin",
            "GC": "Gold Futures",
            "NQ": "Nasdaq Futures",
            "CL": "Crude Oil",
            "ES": "E-mini S&P 500",
            "DJI": "Dow Jones",
            "QQQ": "Invesco QQQ Trust",
            "VIX": "Volatility Index",
            "DXY": "US Dollar Index",
            "AAPL": "Apple Inc.",
            "TSLA": "Tesla Inc.",
        }
        self.yfinance_symbols = {
            "SPX": "^GSPC",
            "BTC": "BTC-USD",
            "GC": "GC=F",
            "NQ": "NQ=F",
            "CL": "CL=F",
            "ES": "ES=F",
            "DJI": "^DJI",
            "QQQ": "QQQ",
            "VIX": "^VIX",
            "DXY": "DX-Y.NYB",
        }
        self.yfinance_intervals = {
            "1m": "1m",
            "2m": "2m",
            "5m": "5m",
            "15m": "15m",
            "30m": "30m",
            "60m": "60m",
            "1h": "1h",
            "90m": "90m",
            "1d": "1d",
            "1w": "1wk",
            "1mo": "1mo",
        }

    def get_timeframe_date_limits(self, timeframe: str) -> Dict[str, Any]:
        limits = {
            "1m": {"max_days": 7, "description": "1 minute data: max 7 days"},
            "2m": {"max_days": 60, "description": "2 minute data: max 60 days"},
            "5m": {"max_days": 60, "description": "5 minute data: max 60 days"},
            "15m": {"max_days": 60, "description": "15 minute data: max 60 days"},
            "30m": {"max_days": 60, "description": "30 minute data: max 60 days"},
            "60m": {"max_days": 730, "description": "1 hour data: max 730 days"},
            "1h": {"max_days": 730, "description": "1 hour data: max 730 days"},
            "90m": {"max_days": 60, "description": "90 minute data: max 60 days"},
            "1d": {"max_days": 100000, "description": "1 day data: max available history"},
            "1w": {"max_days": 100000, "description": "1 week data: max available history"},
            "1mo": {"max_days": 100000, "description": "1 month data: max available history"},
        }
        return limits.get(timeframe, {"max_days": 730, "description": "Default: max 730 days"})

    def validate_date_range(
        self,
        start_date: str,
        end_date: str,
        timeframe: str,
        start_time: str = "00:00",
        end_time: str = "23:59",
    ) -> Dict[str, Any]:
        try:
            start = datetime.strptime(f"{start_date} {start_time}", "%Y-%m-%d %H:%M")
            end = datetime.strptime(f"{end_date} {end_time}", "%Y-%m-%d %H:%M")
            if start >= end:
                return {"valid": False, "error": "Start date/time must be before end date/time"}

            max_days = self.get_timeframe_date_limits(timeframe)["max_days"]
            days_diff = (end - start).total_seconds() / (24 * 3600)
            if days_diff > max_days:
                return {
                    "valid": False,
                    "error": f"Time range too large for {timeframe}.",
                    "max_days": max_days,
                    "current_days": round(days_diff, 2),
                }
            return {"valid": True, "days": round(days_diff, 2)}
        except ValueError as exc:
            return {"valid": False, "error": f"Invalid date/time format: {exc}"}

    def fetch_yfinance_data_with_datetime(
        self,
        symbol: str,
        interval: str,
        start_datetime: datetime,
        end_datetime: datetime,
    ) -> pd.DataFrame:
        yf_symbol = self.yfinance_symbols.get(symbol, symbol)
        yf_interval = self.yfinance_intervals.get(interval, interval)
        df = yf.download(
            tickers=yf_symbol,
            start=start_datetime,
            end=end_datetime,
            interval=yf_interval,
            auto_adjust=True,
            prepost=False,
            progress=False,
        )
        if df is None or df.empty:
            return pd.DataFrame()

        df = df.reset_index()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        rename_map = {"Date": "Datetime"}
        df = df.rename(columns=rename_map)
        required = ["Datetime", "Open", "High", "Low", "Close"]
        if not all(col in df.columns for col in required):
            return pd.DataFrame()

        return df[required].copy()


service = YahooChartingService()


@app.route("/")
def index():
    return render_template("demo_new.html")


@app.route("/output")
def output():
    return render_template("output.html")


@app.route("/api/assets")
def assets():
    return jsonify(
        {
            "assets": [
                {"code": code, "name": service.asset_mapping.get(code, code)}
                for code in sorted(service.asset_mapping.keys())
            ]
        }
    )


@app.route("/api/timeframe-limits/<timeframe>")
def timeframe_limits(timeframe: str):
    return jsonify(service.get_timeframe_date_limits(timeframe))


@app.route("/api/validate-date-range", methods=["POST"])
def validate_date_range():
    data = request.get_json() or {}
    return jsonify(
        service.validate_date_range(
            data.get("start_date", ""),
            data.get("end_date", ""),
            data.get("timeframe", ""),
            data.get("start_time", "00:00"),
            data.get("end_time", "23:59"),
        )
    )


@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.get_json() or {}
    asset = data.get("asset", "DJI")
    timeframe = data.get("timeframe", "1d")
    start_date = data.get("start_date")
    end_date = data.get("end_date")
    start_time = data.get("start_time", "00:00")
    end_time = data.get("end_time", "23:59")

    if not start_date or not end_date:
        return jsonify({"error": "start_date and end_date are required"}), 400

    try:
        start_dt = datetime.strptime(f"{start_date} {start_time}", "%Y-%m-%d %H:%M")
        end_dt = datetime.strptime(f"{end_date} {end_time}", "%Y-%m-%d %H:%M")
    except ValueError:
        return jsonify({"error": "Invalid date/time format. Use YYYY-MM-DD and HH:MM"}), 400

    df = service.fetch_yfinance_data_with_datetime(asset, timeframe, start_dt, end_dt)
    if df.empty:
        return jsonify({"error": "No data available for the specified parameters"}), 404

    kline_data = {
        "Datetime": pd.to_datetime(df["Datetime"]).dt.strftime("%Y-%m-%d %H:%M:%S").tolist(),
        "Open": df["Open"].tolist(),
        "High": df["High"].tolist(),
        "Low": df["Low"].tolist(),
        "Close": df["Close"].tolist(),
    }
    pattern_result = static_util.generate_kline_image(kline_data)
    trend_result = static_util.generate_trend_image(kline_data)

    return jsonify(
        {
            "success": True,
            "asset_name": service.asset_mapping.get(asset, asset),
            "timeframe": timeframe,
            "data_length": len(df),
            "pattern_chart": pattern_result.get("pattern_image", ""),
            "trend_chart": trend_result.get("trend_image", ""),
            "date_range": {
                "start": str(df["Datetime"].min()),
                "end": str(df["Datetime"].max()),
            },
        }
    )


@app.route("/api/images/<image_type>")
def get_image(image_type: str):
    file_map = {
        "pattern": "kline_chart.png",
        "trend": "trend_graph.png",
        "pattern_chart": "pattern_chart.png",
        "trend_chart": "trend_chart.png",
    }
    image_name = file_map.get(image_type)
    if not image_name:
        return jsonify({"error": "Invalid image type"}), 400

    image_path = BASE_DIR / image_name
    if not image_path.exists():
        return jsonify({"error": "Image not found"}), 404
    return send_file(str(image_path), mimetype="image/png")


@app.route("/assets/<path:filename>")
def serve_assets(filename: str):
    asset_path = UI_DIR / "assets" / filename
    if not asset_path.exists():
        return jsonify({"error": "Asset not found"}), 404
    return send_file(str(asset_path))


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5050)
