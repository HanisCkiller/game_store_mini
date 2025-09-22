# app/app.py
import pandas as pd
import streamlit as st
from pathlib import Path
import sys

# --- Make sure we can import models/ from the project root ---
BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.append(str(BASE))

from models.nmf_recommender import NMFRecommender  # noqa: E402

DATA = BASE / "data" / "processed"

@st.cache_data
def load_data():
    train = pd.read_csv(DATA / "interactions_train.csv")
    test = pd.read_csv(DATA / "interactions_test.csv")
    games = pd.read_csv(DATA / "games.csv")
    return train, test, games

@st.cache_resource
def get_model(train_df):
    model = NMFRecommender(n_factors=40)
    model.fit(train_df)
    return model

def attach_images(games_df):
    """
    Optional: join cover images if you have a CSV like:
      data/processed/images.csv with columns [game_id, image_url]
    Else, just return the original df.
    """
    images_csv = DATA / "images.csv"
    if images_csv.exists():
        imgs = pd.read_csv(images_csv)
        return games_df.merge(imgs, on="game_id", how="left")
    games_df["image_url"] = None
    return games_df

def game_details(gid, games_df):
    row = games_df[games_df["game_id"] == gid]
    if row.empty:
        return None
    return row.iloc[0]

# ---------------- APP ----------------
st.set_page_config(page_title="Mini Game Store Recommender", page_icon="🎮", layout="wide")
st.title("🎮 Mini Game Store — NMF Recommendations")

train_df, test_df, games_df = load_data()
games_df = attach_images(games_df)  # adds optional image_url column
model = get_model(train_df)

# Sidebar controls
st.sidebar.header("Controls")
user_ids = sorted(train_df["user_id"].unique())
user_id = st.sidebar.selectbox("Select a user", user_ids)
top_k = st.sidebar.slider("Top-K", 3, 20, 8, 1)

# Search bar (by game name)
search_term = st.text_input("🔎 Search game by name")
if search_term:
    matches = games_df[games_df["game_name"].str.contains(search_term, case=False, na=False)]
    st.caption(f"Found {len(matches)} games")
    st.dataframe(matches.sort_values("game_name").reset_index(drop=True), use_container_width=True)

# Tabs
tab1, tab2, tab3 = st.tabs(["⭐ Recommendations", "🕹️ User history", "📘 Game details"])

with tab1:
    st.subheader("Personalized Top-K Recommendations")
    ids = model.recommend(user_id, top_k=top_k)
    if not ids:
        st.warning("No recommendations for this user (try another).")
    else:
        rec = games_df[games_df["game_id"].isin(ids)].copy()
        # preserve ranking order
        order_map = {gid: i for i, gid in enumerate(ids)}
        rec["__rank"] = rec["game_id"].map(order_map)
        rec = rec.sort_values("__rank").drop(columns="__rank").reset_index(drop=True)

        # Optional gallery with images
        if "image_url" in rec.columns and rec["image_url"].notna().any():
            cols = st.columns(4)
            for i, (_, row) in enumerate(rec.iterrows()):
                with cols[i % 4]:
                    if pd.notna(row.get("image_url")):
                        st.image(row["image_url"], use_container_width=True)
                    st.caption(f"{row['game_name']} (ID: {row['game_id']})")
        st.dataframe(rec, use_container_width=True)

with tab2:
    st.subheader(f"User {user_id} history (by playtime)")
    hist = model.user_history(user_id, train_df)
    hist_named = hist.merge(games_df[["game_id", "game_name"]], on="game_id", how="left")
    st.dataframe(hist_named, use_container_width=True)

with tab3:
    st.subheader("Game details")
    gid_input = st.text_input("Enter a game_id to view details")
    if gid_input:
        # game_id dtype must match your CSV (int/str). We'll try both conversions.
        try_ids = [gid_input]
        try:
            try_ids.append(int(gid_input))
        except:
            pass
        found = None
        for gid in try_ids:
            row = game_details(gid, games_df)
            if row is not None:
                found = row
                break
        if found is None:
            st.error("Game not found.")
        else:
            if pd.notna(found.get("image_url")):
                st.image(found["image_url"], width=300)
            st.write(f"**Game ID:** {found['game_id']}")
            st.write(f"**Name:** {found['game_name']}")
            # extend with tags/genres if you add them later