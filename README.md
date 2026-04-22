# 📊 Bitcoin Sentiment × Hyperliquid Trader Analysis

> **Primetrade.ai Data Science Assignment** — Exploring the relationship between Bitcoin market sentiment (Fear & Greed Index) and trader performance on Hyperliquid.

---

## 🔍 Objective

Analyse 211,000+ trades from 32 Hyperliquid traders across a 2-year period (May 2023 – May 2025) and correlate their performance against Bitcoin's daily Fear & Greed Index to uncover hidden patterns and actionable trading insights.

---

## 📁 Project Structure

```
├── analysis.py              # Full analysis & chart generation script
├── output/
│   ├── fig1_sentiment_overview.png    # 6-panel sentiment dashboard
│   ├── fig2_timeseries.png            # Daily PnL & FG index over time
│   ├── fig3_top_bottom_traders.png    # Top 10 vs bottom 10 traders
│   ├── fig4_buy_sell_sentiment.png    # Buy vs sell by sentiment
│   ├── fig5_coin_heatmap.png          # Top 10 coins PnL heatmap
│   └── fig6_fg_vs_pnl_scatter.png    # FG index correlation scatter
└── README.md
```

> **Note:** The raw CSV datasets (`historical_data.csv`, `fear_greed_index.csv`) are excluded from the repo due to file size. Download them from the links provided in the assignment.

---

## 📊 Key Stats

| Metric | Value |
|--------|-------|
| Total Trades | 211,218 |
| Unique Traders | 32 |
| Unique Coins | 246 |
| Date Range | May 2023 → May 2025 |
| Total PnL | $10,254,486.95 |
| Overall Win Rate | 41.1% |

---

## 🔑 Key Findings

### 1. Sentiment vs PnL Quality

| Sentiment | Total PnL | Mean PnL/Trade | Win Rate | # Trades |
|-----------|-----------|----------------|----------|----------|
| Extreme Fear | $739,110 | $34.54 | 37.1% | 21,400 |
| Fear | $3,357,155 | $54.29 | **42.1%** | **61,837** |
| Neutral | $1,292,921 | $34.31 | 39.7% | 37,686 |
| Greed | $2,150,129 | $42.74 | 38.5% | 50,303 |
| Extreme Greed | $2,715,171 | **$67.89** | **46.5%** | 39,992 |

- **Fear periods** attract the most volume and total PnL — but that's a quantity effect.
- **Extreme Greed** delivers the best *quality*: highest mean PnL ($67.89) and win rate (46.5%).

### 2. Top Traders Win via Position Sizing, Not Win Rate
The #1 trader generated **$2.14M with only a 33.7% win rate** — a textbook asymmetric strategy (cut losses fast, ride winners big).

### 3. HYPE Dominance
**HYPE + @107 perpetual ≈ $4.7M** (47% of all profits). These are Hyperliquid-native traders with structural edge in their home token.

### 4. Weak Macro Correlation
**Pearson r = −0.083** between FG index value and daily PnL. Sentiment alone is a poor signal — trader skill and coin selection matter far more.

### 5. Buy-Side Dominance
BUY positions outperform SELL in total PnL across every sentiment category, consistent with the 2023–25 bull market.

---

## 📈 Charts

### Sentiment Performance Dashboard
![fig1](output/fig1_sentiment_overview.png)

### Daily PnL & FG Index Timeline
![fig2](output/fig2_timeseries.png)

### Top 10 vs Bottom 10 Traders
![fig3](output/fig3_top_bottom_traders.png)

### Buy vs Sell by Sentiment
![fig4](output/fig4_buy_sell_sentiment.png)

### Top 10 Coins Heatmap
![fig5](output/fig5_coin_heatmap.png)

### Fear & Greed vs Daily PnL
![fig6](output/fig6_fg_vs_pnl_scatter.png)

---

## 🚀 How to Run

```bash
# Create a compatible environment
conda create -n analysis_env python=3.11 pandas=2.2 numpy=1.26 matplotlib=3.8 -y
conda activate analysis_env

# Place the CSV files in the same folder, then:
python analysis.py
# Charts are saved to ./output/
```

---

## 🧠 Strategic Framework

```
Extreme Greed → High-conviction LONG in trending coins (SOL, ETH, HYPE)
Fear          → Mixed; high volume, dip-buys + momentum shorts
Extreme Fear  → Selective contrarian longs only, strict sizing
Neutral       → Reduce size, wait for breakout confirmation
```

---

*Analysis by Navya Balusu | Primetrade.ai Hiring Assignment | April 2026*
