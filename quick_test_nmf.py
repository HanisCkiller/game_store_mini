# quick_test_nmf.py
import pandas as pd
from models.nmf_recommender import NMFRecommender

train = pd.read_csv("data/processed/interactions_train.csv")
model = NMFRecommender(n_factors=40)
model.fit(train)

some_user = train["user_id"].iloc[0]
print("User:", some_user)
print("Top-5:", model.recommend(some_user, top_k=5))