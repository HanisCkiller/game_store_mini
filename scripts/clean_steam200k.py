import pandas as pd
from pathlib import Path
import numpy as np
from datetime import datetime, timedelta

# === 1. Define paths ===
BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"

RAW.mkdir(parents=True, exist_ok=True)
PROCESSED.mkdir(parents=True, exist_ok=True)

raw_file = RAW / "steam-200k.csv"

# === 2. Load the raw CSV ===
df = pd.read_csv(raw_file, header=None)
df.columns = ["user_id", "game_name", "action", "value", "other"]

print("Original dataset shape:", df.shape)
print(df.head())

# === 3. Keep only 'play' rows ===
play_df = df[df["action"] == "play"].copy()
play_df = play_df[["user_id", "game_name", "value"]]
play_df.rename(columns={"value": "playtime_hours"}, inplace=True)

print("After filtering 'play':", play_df.shape)

# === 4. Assign unique game IDs ===
unique_games = play_df["game_name"].unique()
game_to_id = {name: idx for idx, name in enumerate(unique_games)}

play_df["game_id"] = play_df["game_name"].map(game_to_id)

# Save games metadata
games_df = pd.DataFrame({
    "game_id": list(game_to_id.values()),
    "game_name": list(game_to_id.keys())
})
games_df.to_csv(PROCESSED / "games.csv", index=False)
print("Number of unique games:", len(games_df))

# === 5. Generate fake timestamps ===
start_date = datetime(2023, 1, 1)
end_date = datetime(2025, 9, 22)
total_days = (end_date - start_date).days

np.random.seed(42)
random_days = np.random.randint(0, total_days, size=len(play_df))
play_df["purchase_timestamp"] = [
    start_date + timedelta(days=int(d), hours=np.random.randint(0, 24), minutes=np.random.randint(0, 60))
    for d in random_days
]

# === 6. Filter for active users (>=5 interactions) ===
user_counts = play_df["user_id"].value_counts()
active_users = user_counts[user_counts >= 5].index
play_df = play_df[play_df["user_id"].isin(active_users)].copy()

print("Active users count:", len(active_users))

# === 7. Leave-One-Out split ===
play_df.sort_values(["user_id", "purchase_timestamp"], inplace=True)

last_idx = play_df.groupby("user_id")["purchase_timestamp"].idxmax()
test_df = play_df.loc[last_idx].copy()
train_df = play_df.drop(index=last_idx).copy()

# === 8. Save final outputs ===
train_df.to_csv(PROCESSED / "interactions_train.csv", index=False)
test_df.to_csv(PROCESSED / "interactions_test.csv", index=False)

users_df = pd.DataFrame({"user_id": sorted(play_df["user_id"].unique())})
users_df.to_csv(PROCESSED / "users.csv", index=False)

print("Processing complete! Files saved in:", PROCESSED)