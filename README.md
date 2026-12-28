# DCF Valuation Engine

Estimates what a stock is worth from its free cash flow, runs a Monte Carlo simulation around the assumptions, and labels it undervalued, fairly valued or overvalued. It has a Streamlit app and works for US and Indian (`.NS`) tickers, with data from `yfinance`.

**Status:** the engine and app work. The predictions are not validated yet: 85 calls were logged on 8 July 2026 and can be graded from January 2027.

## Example

MSFT, as logged in `results/calls_log.csv` on 8 July 2026:

| | |
|---|---|
| Price | $388.84 |
| DCF value | $202.12 |
| Monte Carlo mean | $231.60 |
| Verdict | Overvalued |

DCF value at other discount rates, with the same inputs (3.2% growth, 2.5% terminal growth):

| Discount rate | 7% | 8% | 9% | 10% | 11% |
|---|---|---|---|---|---|
| Value per share | $220.24 | $178.94 | $150.35 | $129.38 | $113.36 |

## How it works

1. Takes the latest free cash flow and its historical growth rate.
2. Sets the discount rate from beta (4% + 3% × beta, with beta kept between 0.8 and 2.0).
3. Projects five years of cash flow, adds a Gordon Growth terminal value, and adjusts for net cash.
4. Repeats this thousands of times with varied growth, discount and terminal rates.
5. Compares the price with the simulated mean to give a verdict.

The app also has a batch screener for ranking several tickers.

## Run it

Python 3.10 or later.

```bash
git clone https://github.com/shivaumsharma/dcf-valuation-engine.git
cd dcf-valuation-engine
pip install -r requirements.txt
streamlit run app.py
```

## Results so far

Everything here comes from a rough test, not a real backtest. It pairs prices from about six months earlier with **today's** company data, because `yfinance` does not provide past fundamentals. The model therefore sees information that was not available at the time, which can make it look better than it is.

**DCF verdicts:** 37.6% correct on 85 stocks. Always answering "undervalued" would have scored 52.9%.

**Classifier**, trained on 84 of the same rows:

| Model | 5-fold CV accuracy | CV macro F1 | Held-out accuracy (21 stocks) |
|---|---|---|---|
| Logistic regression (selected) | 62% ± 9% | 0.46 | 76% |
| XGBoost | 44% ± 8% | 0.30 | 67% |

Always answering "undervalued" scores 52% on these rows. Logistic regression got none of the three fairly valued stocks in the held-out set right. With this little data, neither model is reliable.

Sources: `results/backtest_report_demo.txt` and `results/ml_classifier_metrics.json`.

## The real test

`python backtest_engine.py generate` records today's verdict and price for the stocks in `universe.py`. At least six months later, `python backtest_engine.py evaluate` grades them against what the price did, counting a move within ±5% as fairly valued. `python train_classifier.py` can then retrain on those results.

An earlier version measured agreement with analyst price targets. I dropped that because agreeing with analysts does not make a call correct. The old output is kept in `results/validation_results.csv`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `dcf_engine.py` | Data fetch, DCF, Monte Carlo, sensitivity |
| `backtest_engine.py` | Logs calls and grades them |
| `feature_engineering.py`, `ml_classifier.py`, `train_classifier.py` | Classifier |
| `universe.py` | The 100 stocks used for testing |
| `results/` | Logged calls, graded calls, backtest reports and classifier metrics |
| `notebooks/validation.ipynb` | The earlier check against analyst price targets |

## Limits

- Very sensitive to the discount rate, as the table above shows.
- Weak for companies with negative or uneven free cash flow, and for banks.
- No automated tests yet.

Not investment advice.

Assisted by Claude.

## License

[MIT](LICENSE)
