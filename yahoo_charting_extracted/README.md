Yahoo Finance + Charting extraction

This folder contains extracted code from the two repos, focused on:
- Yahoo Finance data fetch logic
- Chart generation logic
- Charting UI pages

Source repos:
- `QuantAgent-main` (Yahoo + charting UI)
- `tvdatafeed-main` (TradingView data feed, not Yahoo)

Structure:
- `quantagent_yahoo_charting/backend/`
  - `web_interface.py`: Flask endpoints, Yahoo fetch (`yfinance`), API routes
  - `yahoo_charting_api.py`: standalone minimal Yahoo fetch + charting API entrypoint
  - `static_util.py`: candlestick/trend chart image generation
  - `graph_util.py`: trendline and plotting helpers used by chart generation
  - `color_style.py`: mplfinance style configuration
- `quantagent_yahoo_charting/ui/`
  - `demo_new.html`: main UI for selecting asset/timeframe and running analysis
  - `output.html`: chart/result display page
  - `assets/`: images used by UI
- `notes/`
  - repo notes and reuse guidance

Important:
- Yahoo fetch implementation is in `web_interface.py`:
  - `fetch_yfinance_data(...)`
  - `fetch_yfinance_data_with_datetime(...)`
  - `/api/analyze` endpoint
- Standalone run command (recommended for reuse):
  - `python backend/yahoo_charting_api.py`
  - server starts at `http://127.0.0.1:5050`
- `tvdatafeed-main` does not fetch Yahoo; it fetches TradingView websocket data.
