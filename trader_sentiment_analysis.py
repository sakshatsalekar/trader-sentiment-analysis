import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load datasets
trades = pd.read_csv("historical_data.csv")
sentiment = pd.read_csv("fear_greed_index.csv")

# Prepare date columns
trades['Timestamp IST'] = pd.to_datetime(
    trades['Timestamp IST'],
    errors='coerce'
)

trades['Date'] = trades['Timestamp IST'].dt.date

sentiment['Date'] = pd.to_datetime(
    sentiment['date'],
    errors='coerce'
).dt.date

# Merge trading data with sentiment data
df = trades.merge(
    sentiment,
    on='Date',
    how='left'
)

# Create win/loss indicator
df['Win'] = df['Closed PnL'] > 0

# Total PnL by sentiment
total_pnl = (
    df.groupby('classification')['Closed PnL']
    .sum()
    .sort_values(ascending=False)
)

plt.figure(figsize=(8, 5))
total_pnl.plot(kind='bar')
plt.title("Total PnL by Sentiment")
plt.ylabel("Total PnL")
plt.tight_layout()
plt.savefig("total_pnl_by_sentiment.png")
plt.close()

# Average PnL by sentiment
avg_pnl = (
    df.groupby('classification')['Closed PnL']
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(8, 5))
avg_pnl.plot(kind='bar')
plt.title("Average PnL by Sentiment")
plt.ylabel("Average PnL")
plt.tight_layout()
plt.savefig("average_pnl_by_sentiment.png")
plt.close()

# Win rate analysis
win_rate = (
    df.groupby('classification')['Win']
    .mean() * 100
)

plt.figure(figsize=(8, 5))
win_rate.sort_values(ascending=False).plot(kind='bar')
plt.title("Win Rate by Sentiment")
plt.ylabel("Win Rate (%)")
plt.tight_layout()
plt.savefig("win_rate_by_sentiment.png")
plt.close()

# Position size analysis
avg_size = (
    df.groupby('classification')['Size USD']
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(8, 5))
avg_size.plot(kind='bar')
plt.title("Average Position Size by Sentiment")
plt.ylabel("Average Size USD")
plt.tight_layout()
plt.savefig("position_size_by_sentiment.png")
plt.close()

# Buy vs Sell performance
buy_sell = (
    df.groupby(
        ['classification', 'Side']
    )['Closed PnL']
    .mean()
    .unstack()
)

buy_sell.plot(
    kind='bar',
    figsize=(10, 5)
)

plt.title("Buy vs Sell Performance")
plt.ylabel("Average Closed PnL")
plt.tight_layout()
plt.savefig("buy_vs_sell_analysis.png")
plt.close()

# Trade count by sentiment
trade_count = df['classification'].value_counts()

plt.figure(figsize=(8, 5))
trade_count.plot(kind='bar')
plt.title("Trade Count by Sentiment")
plt.ylabel("Number of Trades")
plt.tight_layout()
plt.savefig("trade_count_by_sentiment.png")
plt.close()

# Summary report
summary = pd.DataFrame({
    'Trade Count':
        df.groupby('classification').size(),

    'Total PnL':
        df.groupby('classification')['Closed PnL'].sum(),

    'Average PnL':
        df.groupby('classification')['Closed PnL'].mean(),

    'Win Rate %':
        df.groupby('classification')['Win'].mean() * 100,

    'Avg Position Size':
        df.groupby('classification')['Size USD'].mean()
})

summary = summary.round(2)

summary.to_csv(
    "summary_report.csv"
)

print("\nSummary Report")
print(summary)

print("\nFiles Generated:")
print("total_pnl_by_sentiment.png")
print("average_pnl_by_sentiment.png")
print("win_rate_by_sentiment.png")
print("position_size_by_sentiment.png")
print("buy_vs_sell_analysis.png")
print("trade_count_by_sentiment.png")
print("summary_report.csv")