import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')
import os

# ── paths ──────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

# ── load data ──────────────────────────────────────────────────────────────
print("Loading data...")
fg = pd.read_csv(os.path.join(BASE, "fear_greed_index.csv"))
tr = pd.read_csv(os.path.join(BASE, "historical_data.csv"))

# ── clean fear/greed ───────────────────────────────────────────────────────
fg.columns = fg.columns.str.strip().str.lower()
fg['date'] = pd.to_datetime(fg['date'])
fg['value'] = pd.to_numeric(fg['value'], errors='coerce')
fg['classification'] = fg['classification'].str.strip()

# ── clean trades ───────────────────────────────────────────────────────────
tr.columns = tr.columns.str.strip().str.lower().str.replace(' ', '_')
tr.rename(columns={
    'execution_price':'exec_price',
    'size_tokens':'size_tokens',
    'size_usd':'size_usd',
    'closed_pnl':'closed_pnl',
    'start_position':'start_position',
    'timestamp_ist':'timestamp_ist'
}, inplace=True)

tr['closed_pnl'] = pd.to_numeric(tr['closed_pnl'], errors='coerce').fillna(0)
tr['size_usd']   = pd.to_numeric(tr['size_usd'],   errors='coerce').fillna(0)
tr['exec_price'] = pd.to_numeric(tr['exec_price'],  errors='coerce')

# parse date from timestamp_ist (format: DD-MM-YYYY HH:MM)
tr['date'] = pd.to_datetime(tr['timestamp_ist'], dayfirst=True, errors='coerce').dt.normalize()
tr = tr.dropna(subset=['date'])

# ── merge ──────────────────────────────────────────────────────────────────
merged = tr.merge(fg[['date','value','classification']], on='date', how='left')
merged = merged.dropna(subset=['classification'])
print(f"Merged rows: {len(merged):,}  |  Unique dates: {merged['date'].nunique()}")

# ── sentiment order ────────────────────────────────────────────────────────
sent_order = ['Extreme Fear','Fear','Neutral','Greed','Extreme Greed']
palette    = {
    'Extreme Fear':'#e74c3c',
    'Fear'        :'#e67e22',
    'Neutral'     :'#f1c40f',
    'Greed'       :'#2ecc71',
    'Extreme Greed':'#1abc9c'
}

# ── aggregate by sentiment ─────────────────────────────────────────────────
by_sent = merged.groupby('classification').agg(
    total_pnl   =('closed_pnl','sum'),
    mean_pnl    =('closed_pnl','mean'),
    median_pnl  =('closed_pnl','median'),
    trade_count =('closed_pnl','count'),
    win_count   =('closed_pnl', lambda x: (x>0).sum()),
    vol_usd     =('size_usd','sum')
).reindex(sent_order).dropna()
by_sent['win_rate'] = by_sent['win_count'] / by_sent['trade_count'] * 100

# ── daily agg ─────────────────────────────────────────────────────────────
daily = merged.groupby(['date','classification','value']).agg(
    pnl=('closed_pnl','sum'),
    trades=('closed_pnl','count')
).reset_index()

# ── account level ─────────────────────────────────────────────────────────
acc = merged.groupby(['account','classification']).agg(
    pnl=('closed_pnl','sum'),
    trades=('closed_pnl','count'),
    wins=('closed_pnl', lambda x:(x>0).sum())
).reset_index()
acc['win_rate'] = acc['wins']/acc['trades']*100

# top / bottom traders overall
overall_acc = merged.groupby('account').agg(
    total_pnl=('closed_pnl','sum'),
    trades=('closed_pnl','count'),
    wins=('closed_pnl',lambda x:(x>0).sum())
).reset_index()
overall_acc['win_rate'] = overall_acc['wins']/overall_acc['trades']*100
overall_acc['short_acc'] = overall_acc['account'].str[:8]+'...'

# ── coin analysis ──────────────────────────────────────────────────────────
coin_sent = merged.groupby(['coin','classification']).agg(
    pnl=('closed_pnl','sum'),
    trades=('closed_pnl','count')
).reset_index()
top_coins = merged.groupby('coin')['closed_pnl'].sum().nlargest(10).index.tolist()

# ── side analysis ─────────────────────────────────────────────────────────
side_sent = merged.groupby(['side','classification']).agg(
    pnl=('closed_pnl','sum'),
    trades=('closed_pnl','count'),
    wins=('closed_pnl',lambda x:(x>0).sum())
).reset_index()
side_sent['win_rate']=side_sent['wins']/side_sent['trades']*100

# ══════════════════════════════════════════════════════════════════════════
# PLOT HELPERS
# ══════════════════════════════════════════════════════════════════════════
DARK  = '#0d1117'
CARD  = '#161b22'
TEXT  = '#e6edf3'
MUTED = '#8b949e'
GRID  = '#21262d'

def dark_fig(w=14, h=8):
    fig = plt.figure(figsize=(w,h), facecolor=DARK)
    return fig

def style_ax(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for sp in ax.spines.values(): sp.set_color(GRID)
    ax.grid(axis='y', color=GRID, linewidth=0.5)
    if title:   ax.set_title(title, color=TEXT, fontsize=12, fontweight='bold', pad=10)
    if xlabel:  ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    if ylabel:  ax.set_ylabel(ylabel, color=MUTED, fontsize=9)

colors = [palette.get(s,'#8b949e') for s in by_sent.index]

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 1 – Sentiment Overview Dashboard
# ══════════════════════════════════════════════════════════════════════════
fig = dark_fig(18,10)
fig.suptitle('Bitcoin Market Sentiment vs Trader Performance', color=TEXT, fontsize=16, fontweight='bold', y=0.98)
gs = gridspec.GridSpec(2,3,figure=fig,hspace=0.45,wspace=0.35)

# 1a – Total PnL per sentiment
ax1 = fig.add_subplot(gs[0,0])
bars = ax1.bar(by_sent.index, by_sent['total_pnl']/1e3, color=colors, edgecolor=DARK, linewidth=0.5)
for b in bars:
    v = b.get_height()
    ax1.text(b.get_x()+b.get_width()/2, v+(0.5 if v>=0 else -2), f'{v:.1f}K', ha='center', va='bottom', color=TEXT, fontsize=8)
ax1.axhline(0, color=MUTED, linewidth=0.7, linestyle='--')
style_ax(ax1,'Total PnL by Sentiment','','PnL (USD thousands)')
ax1.set_xticks(range(len(by_sent.index)))
ax1.set_xticklabels(by_sent.index, rotation=20, ha='right', fontsize=8)

# 1b – Win Rate
ax2 = fig.add_subplot(gs[0,1])
bars2 = ax2.bar(by_sent.index, by_sent['win_rate'], color=colors, edgecolor=DARK, linewidth=0.5)
ax2.axhline(50, color=MUTED, linewidth=0.7, linestyle='--', label='50% line')
for b in bars2:
    ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, f'{b.get_height():.1f}%', ha='center', va='bottom', color=TEXT, fontsize=8)
style_ax(ax2,'Win Rate by Sentiment','','Win Rate (%)')
ax2.set_xticks(range(len(by_sent.index)))
ax2.set_xticklabels(by_sent.index, rotation=20, ha='right', fontsize=8)

# 1c – Trade Volume
ax3 = fig.add_subplot(gs[0,2])
bars3 = ax3.bar(by_sent.index, by_sent['vol_usd']/1e6, color=colors, edgecolor=DARK, linewidth=0.5)
for b in bars3:
    ax3.text(b.get_x()+b.get_width()/2, b.get_height()+0.2, f'{b.get_height():.0f}M', ha='center', va='bottom', color=TEXT, fontsize=8)
style_ax(ax3,'Trade Volume by Sentiment','','Volume (USD millions)')
ax3.set_xticks(range(len(by_sent.index)))
ax3.set_xticklabels(by_sent.index, rotation=20, ha='right', fontsize=8)

# 1d – Mean PnL per trade
ax4 = fig.add_subplot(gs[1,0])
bars4 = ax4.bar(by_sent.index, by_sent['mean_pnl'], color=colors, edgecolor=DARK, linewidth=0.5)
ax4.axhline(0, color=MUTED, linewidth=0.7, linestyle='--')
for b in bars4:
    v=b.get_height()
    ax4.text(b.get_x()+b.get_width()/2, v+(0.01 if v>=0 else -0.05), f'{v:.3f}', ha='center', va='bottom', color=TEXT, fontsize=8)
style_ax(ax4,'Mean PnL per Trade by Sentiment','','Mean PnL (USD)')
ax4.set_xticks(range(len(by_sent.index)))
ax4.set_xticklabels(by_sent.index, rotation=20, ha='right', fontsize=8)

# 1e – Trade count
ax5 = fig.add_subplot(gs[1,1])
bars5 = ax5.bar(by_sent.index, by_sent['trade_count']/1e3, color=colors, edgecolor=DARK, linewidth=0.5)
for b in bars5:
    ax5.text(b.get_x()+b.get_width()/2, b.get_height()+0.2, f'{b.get_height():.0f}K', ha='center', va='bottom', color=TEXT, fontsize=8)
style_ax(ax5,'Trade Count by Sentiment','','Trades (thousands)')
ax5.set_xticks(range(len(by_sent.index)))
ax5.set_xticklabels(by_sent.index, rotation=20, ha='right', fontsize=8)

# 1f – FG index distribution pie
ax6 = fig.add_subplot(gs[1,2])
sizes = by_sent['trade_count']
wedge_colors = [palette[s] for s in sizes.index]
wedges, texts, autotexts = ax6.pie(sizes, labels=sizes.index, colors=wedge_colors,
    autopct='%1.1f%%', startangle=140, textprops={'color':TEXT,'fontsize':8},
    wedgeprops={'edgecolor':DARK,'linewidth':1})
for at in autotexts: at.set_color(DARK); at.set_fontsize(7)
ax6.set_title('Trade Distribution\nby Sentiment', color=TEXT, fontsize=12, fontweight='bold')
ax6.set_facecolor(CARD)

plt.savefig(os.path.join(OUT,'fig1_sentiment_overview.png'), dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()
print("✓ fig1 saved")

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 2 – Daily PnL timeseries coloured by sentiment
# ══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2,1,figsize=(18,9),facecolor=DARK)
fig.suptitle('Daily PnL & Sentiment Over Time', color=TEXT, fontsize=14, fontweight='bold')

daily_sorted = daily.sort_values('date')
ax = axes[0]
ax.set_facecolor(CARD)
for sent in sent_order:
    sub = daily_sorted[daily_sorted['classification']==sent]
    ax.scatter(sub['date'], sub['pnl']/1e3, color=palette[sent], alpha=0.6, s=8, label=sent)
ax.axhline(0, color=MUTED, linewidth=0.7, linestyle='--')
style_ax(ax,'Daily Aggregate PnL','','PnL (USD thousands)')
ax.legend(fontsize=8, facecolor=CARD, labelcolor=TEXT, markerscale=2)

ax2 = axes[1]
ax2.set_facecolor(CARD)
fg_sorted = fg.sort_values('date')
for sent in sent_order:
    sub = fg_sorted[fg_sorted['classification']==sent]
    ax2.scatter(sub['date'], sub['value'], color=palette[sent], alpha=0.7, s=6, label=sent)
ax2.axhline(25, color='#e74c3c', linewidth=0.5, linestyle=':', alpha=0.5)
ax2.axhline(75, color='#2ecc71', linewidth=0.5, linestyle=':', alpha=0.5)
style_ax(ax2,'Fear & Greed Index Value','Date','FG Index (0-100)')
ax2.legend(fontsize=8, facecolor=CARD, labelcolor=TEXT, markerscale=2)

plt.tight_layout()
plt.savefig(os.path.join(OUT,'fig2_timeseries.png'), dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()
print("✓ fig2 saved")

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 3 – Top 10 Traders & their sentiment breakdown
# ══════════════════════════════════════════════════════════════════════════
top10 = overall_acc.nlargest(10,'total_pnl')
bot10 = overall_acc.nsmallest(10,'total_pnl')

fig, axes = plt.subplots(1,2,figsize=(18,7),facecolor=DARK)
fig.suptitle('Top 10 vs Bottom 10 Traders by Total PnL', color=TEXT, fontsize=14, fontweight='bold')

for ax_idx, (df_sub, title) in enumerate([(top10,'Top 10 Profitable Traders'),(bot10,'Top 10 Loss-Making Traders')]):
    ax = axes[ax_idx]
    ax.set_facecolor(CARD)
    clrs = ['#2ecc71' if v>=0 else '#e74c3c' for v in df_sub['total_pnl']]
    bars = ax.barh(df_sub['short_acc'], df_sub['total_pnl']/1e3, color=clrs, edgecolor=DARK)
    for b in bars:
        v=b.get_width()
        ax.text(v+(0.2 if v>=0 else -0.2), b.get_y()+b.get_height()/2,
                f'${v:.1f}K', va='center', ha='left' if v>=0 else 'right', color=TEXT, fontsize=8)
    ax.axvline(0, color=MUTED, linewidth=0.7)
    style_ax(ax, title, 'PnL (USD thousands)', 'Trader')
    ax.tick_params(axis='y', labelsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT,'fig3_top_bottom_traders.png'), dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()
print("✓ fig3 saved")

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 4 – Buy vs Sell PnL by Sentiment
# ══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1,2,figsize=(16,6),facecolor=DARK)
fig.suptitle('Buy vs Sell Performance by Sentiment', color=TEXT, fontsize=14, fontweight='bold')

for ax_i, metric in enumerate(['pnl','win_rate']):
    ax = axes[ax_i]
    ax.set_facecolor(CARD)
    sides = side_sent['side'].unique()
    side_colors = {'BUY':'#2ecc71','SELL':'#e74c3c','A':'#3498db','B':'#9b59b6'}
    x = np.arange(len(sent_order))
    n = len(sides)
    w = 0.8/n
    for i,side in enumerate(sides):
        sub = side_sent[side_sent['side']==side].set_index('classification').reindex(sent_order)
        vals = sub[metric].fillna(0)
        clr = side_colors.get(str(side).upper(), '#8b949e')
        ax.bar(x + i*w - 0.4 + w/2, vals/1e3 if metric=='pnl' else vals, w*0.9,
               label=str(side), color=clr, edgecolor=DARK, linewidth=0.5, alpha=0.85)
    ax.axhline(0, color=MUTED, linewidth=0.7, linestyle='--')
    ax.set_xticks(x)
    ax.set_xticklabels(sent_order, rotation=20, ha='right', fontsize=8)
    ylabel = 'PnL (USD thousands)' if metric=='pnl' else 'Win Rate (%)'
    title  = 'Total PnL by Side & Sentiment' if metric=='pnl' else 'Win Rate by Side & Sentiment'
    style_ax(ax, title, 'Sentiment', ylabel)
    ax.legend(fontsize=8, facecolor=CARD, labelcolor=TEXT)

plt.tight_layout()
plt.savefig(os.path.join(OUT,'fig4_buy_sell_sentiment.png'), dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()
print("✓ fig4 saved")

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 5 – Top 10 Coins PnL by Sentiment (heatmap-style)
# ══════════════════════════════════════════════════════════════════════════
pivot = coin_sent[coin_sent['coin'].isin(top_coins)].pivot_table(
    index='coin', columns='classification', values='pnl', aggfunc='sum').reindex(columns=sent_order).fillna(0)

fig, ax = plt.subplots(figsize=(14,7),facecolor=DARK)
ax.set_facecolor(CARD)
im = ax.imshow(pivot.values/1e3, aspect='auto', cmap='RdYlGn')
ax.set_xticks(range(len(sent_order)))
ax.set_xticklabels(sent_order, color=TEXT, fontsize=10)
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels(pivot.index, color=TEXT, fontsize=9)
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        v = pivot.values[i,j]/1e3
        ax.text(j,i,f'{v:.1f}K', ha='center', va='center', color='black' if abs(v)<100 else 'white', fontsize=9, fontweight='bold')
cbar = plt.colorbar(im, ax=ax)
cbar.ax.yaxis.set_tick_params(color=TEXT)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT)
cbar.set_label('PnL (USD thousands)', color=TEXT)
style_ax(ax,'Top 10 Coins: PnL by Sentiment','Sentiment','Coin')
fig.suptitle('Coin Performance Heatmap Across Market Sentiment', color=TEXT, fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT,'fig5_coin_heatmap.png'), dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()
print("✓ fig5 saved")

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 6 – Scatter: FG value vs daily PnL
# ══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12,7),facecolor=DARK)
ax.set_facecolor(CARD)
for sent in sent_order:
    sub = daily[daily['classification']==sent]
    ax.scatter(sub['value'], sub['pnl']/1e3, color=palette[sent], alpha=0.5, s=20, label=sent)

# regression line
x_vals = daily['value'].values
y_vals = daily['pnl'].values/1e3
mask = np.isfinite(x_vals) & np.isfinite(y_vals)
m,b = np.polyfit(x_vals[mask], y_vals[mask], 1)
x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
ax.plot(x_line, m*x_line+b, color='white', linewidth=1.5, linestyle='--', label=f'Trend (slope={m:.2f})')

style_ax(ax,'Fear & Greed Value vs Daily PnL','Fear & Greed Index (0-100)','Daily PnL (USD thousands)')
ax.legend(fontsize=8, facecolor=CARD, labelcolor=TEXT)
corr = np.corrcoef(x_vals[mask], y_vals[mask])[0,1]
ax.text(0.02,0.95, f'Pearson r = {corr:.3f}', transform=ax.transAxes, color=TEXT, fontsize=10,
        bbox=dict(facecolor=GRID,alpha=0.8,edgecolor='none'))
plt.tight_layout()
plt.savefig(os.path.join(OUT,'fig6_fg_vs_pnl_scatter.png'), dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()
print("✓ fig6 saved")

# ══════════════════════════════════════════════════════════════════════════
# PRINT SUMMARY STATS
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)
print(f"\nTotal trades analysed : {len(merged):,}")
print(f"Unique traders        : {merged['account'].nunique():,}")
print(f"Unique coins          : {merged['coin'].nunique():,}")
print(f"Date range            : {merged['date'].min().date()} → {merged['date'].max().date()}")
print(f"\nOverall total PnL     : ${merged['closed_pnl'].sum():,.2f}")
print(f"Overall win rate      : {(merged['closed_pnl']>0).mean()*100:.1f}%")

print("\n--- PnL by Sentiment ---")
print(by_sent[['total_pnl','mean_pnl','win_rate','trade_count']].round(3).to_string())

print("\n--- Correlation: FG value vs daily PnL ---")
print(f"Pearson r = {corr:.4f}")

print("\n--- Top 5 Traders (total PnL) ---")
print(top10[['account','total_pnl','win_rate','trades']].head(5).to_string(index=False))

print("\n--- Top 10 Coins by PnL ---")
coin_totals = merged.groupby('coin')['closed_pnl'].sum().nlargest(10)
print(coin_totals.to_string())

print(f"\nAll charts saved to: {OUT}")
print("DONE ✓")
