# Finora — Streamlit investment tools

## Run in Visual Studio Code

1. Install Python 3.10 or newer.
2. Open this folder in Visual Studio Code.
3. Open the terminal (`Terminal` → `New Terminal`).
4. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

The app opens in your browser, usually at `http://localhost:8501`.

## Notes
- The app contains the 10 tools described in the supplied brief.
- Market-data pages use Yahoo Finance through `yfinance`; internet access is required.
- Market data is cached for 15 minutes. Use **Refresh cached data** at the top of a page to clear the cache.
- Calculators and brokerage charges are simplified educational estimates. Verify current charges with your broker.
- Paper trading uses virtual cash only. Its portfolio is stored in the current Streamlit session and resets when the session is cleared.
