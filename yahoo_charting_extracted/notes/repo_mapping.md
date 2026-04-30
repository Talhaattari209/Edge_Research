Repo mapping for extracted charting code

1) QuantAgent-main
- Uses Yahoo Finance via `yfinance`.
- Provides Flask API + HTML UI.
- Includes matplotlib/mplfinance chart generation utilities.

Key files copied:
- `web_interface.py`
- `static_util.py`
- `graph_util.py`
- `color_style.py`
- `templates/demo_new.html`
- `templates/output.html`
- `assets/*`

2) tvdatafeed-main
- Uses TradingView websocket (`wss://data.tradingview.com/...`) via `tvDatafeed/main.py`.
- Supports intraday intervals, but this is TradingView data, not Yahoo.
- No Yahoo data-fetch implementation to extract from this repo.
