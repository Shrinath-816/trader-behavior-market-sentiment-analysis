import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")


trades = pd.read_csv("historical_data.csv")
sentiment = pd.read_csv("fear_greed_index.csv")

print(trades.info())
print(sentiment.info())
trades = trades.rename(columns={
    'Account': 'account',
    'Coin': 'coin',
    'Execution Price': 'execution_price',
    'Size USD': 'size_usd',
    'Size Tokens': 'size_tokens',
    'Closed PnL': 'closed_pnl'
})
# Timestamp is in milliseconds
trades['time'] = pd.to_datetime(trades['Timestamp'], unit='ms')
trades['date'] = trades['time'].dt.date

sentiment['date'] = pd.to_datetime(sentiment['date']).dt.date
trades = trades.dropna(subset=['closed_pnl', 'size_usd'])
def simplify_sentiment(x):
    if 'Fear' in x:
        return 'Fear'
    elif 'Greed' in x:
        return 'Greed'
    else:
        return 'Neutral'

sentiment['market_sentiment'] = sentiment['classification'].apply(simplify_sentiment)
df = trades.merge(
    sentiment[['date', 'market_sentiment', 'value']],
    on='date',
    how='left'
)
# Trade result
df['trade_result'] = np.where(df['closed_pnl'] > 0, 'Win', 'Loss')

# Risk proxy using USD size
df['risk_usd'] = df['size_usd']

# Risk adjusted return
df['risk_adjusted_pnl'] = df['closed_pnl'] / df['risk_usd']
trader_pnl = df.groupby('account')['closed_pnl'].sum()

df['trader_type'] = df['account'].map(
    lambda x: 'Profitable' if trader_pnl[x] > 0 else 'Losing'
)
avg_pnl = df.groupby('market_sentiment')['closed_pnl'].mean()
print(avg_pnl)
plt.figure(figsize=(8,5))
sns.boxplot(x='market_sentiment', y='closed_pnl', data=df)
plt.title("PnL Distribution Across Market Sentiments")
plt.xlabel("Market Sentiment")
plt.ylabel("Closed PnL")
plt.show()
win_rate = (
    df.groupby('market_sentiment')['trade_result']
      .value_counts(normalize=True)
      .unstack()
)
print(win_rate)
win_rate_plot = (
    df.groupby('market_sentiment')['trade_result']
      .value_counts(normalize=True)
      .rename('rate')
      .reset_index()
)

plt.figure(figsize=(8,5))
sns.barplot(
    x='market_sentiment',
    y='rate',
    hue='trade_result',
    data=win_rate_plot
)
plt.title("Win/Loss Rate by Market Sentiment")
plt.ylabel("Proportion")
plt.show()
daily_pnl = (
    df.groupby(['date', 'market_sentiment'])['closed_pnl']
      .sum()
      .reset_index()
)

plt.figure(figsize=(12,5))
sns.lineplot(
    data=daily_pnl,
    x='date',
    y='closed_pnl',
    hue='market_sentiment'
)
plt.title("Daily PnL Trend by Market Sentiment")
plt.xlabel("Date")
plt.ylabel("Total Closed PnL")
plt.show()
df.groupby(['market_sentiment', 'trader_type'])['closed_pnl'].mean()
loss_severity = (
    df[df['closed_pnl'] < 0]
    .groupby('market_sentiment')['closed_pnl']
    .mean()
)
print(loss_severity)
risk_adjusted = (
    df.groupby('market_sentiment')['risk_adjusted_pnl']
      .mean()
)
print(risk_adjusted)
df['strategy_signal'] = np.where(
    (df['market_sentiment'] == 'Greed') & (df['risk_usd'] > df['risk_usd'].median()),
    'Reduce Risk',
    'Normal Trade'
)

strategy_perf = df.groupby('strategy_signal')['closed_pnl'].mean()
print(strategy_perf)
