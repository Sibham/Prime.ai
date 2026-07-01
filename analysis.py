import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the Datasets (Updated with your actual filename)
print("Loading datasets...")
df = pd.read_csv('historical_data.csv')
sentiment_df = pd.read_csv('fear_greed_index.csv') 

# 2. Preprocess
# Convert timestamps to Date objects so we can merge them
df['Date'] = pd.to_datetime(df['Timestamp IST'], format='%d-%m-%Y %H:%M').dt.strftime('%d-%m-%Y')

# Match your lowercase column names from the downloaded file
sentiment_df['Date'] = pd.to_datetime(sentiment_df['date']).dt.strftime('%d-%m-%Y')
sentiment_df = sentiment_df.rename(columns={'classification': 'Classification'})

# Create a win identifier (1 if PnL is positive, 0 if negative)
df['is_win'] = (df['Closed PnL'] > 0).astype(int)

# 3. Merge Datasets
merged_df = pd.merge(df, sentiment_df, on='Date', how='inner')

# 4. Generate Insights
# Total PnL by sentiment
pnl_by_sentiment = merged_df.groupby('Classification')['Closed PnL'].sum().reset_index()
print("\n--- Total PnL by Sentiment ---")
print(pnl_by_sentiment)

# Win rate by sentiment
trades_by_sentiment = merged_df.groupby('Classification').agg(
    total_trades=('Account', 'count'),
    winning_trades=('is_win', 'sum')
).reset_index()
trades_by_sentiment['win_rate'] = (trades_by_sentiment['winning_trades'] / trades_by_sentiment['total_trades']) * 100
print("\n--- Win Rate by Sentiment ---")
print(trades_by_sentiment)