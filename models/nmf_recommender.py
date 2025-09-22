# models/nmf_recommender.py
import pandas as pd
import numpy as np
from sklearn.decomposition import NMF

class NMFRecommender:
    """
    Matrix factorization using Non-negative Matrix Factorization (NMF).
    Works directly on a user–item playtime matrix (non-negative).
    """
    def __init__(self, n_factors=40, random_state=42, max_iter=400):
        self.n_factors = n_factors
        self.random_state = random_state
        self.max_iter = max_iter

        self.model = None
        self.user_index = None       # pandas Index of user_ids
        self.item_index = None       # pandas Index of game_ids
        self.user_factors = None     # (n_users, n_factors)
        self.item_factors = None     # (n_items, n_factors)
        self.ui = None               # dense user-item matrix (numpy)

    def fit(self, train_df, value_col="playtime_hours"):
        """
        train_df columns: [user_id, game_id, playtime_hours, ...]
        """
        ui = train_df.pivot_table(index="user_id", columns="game_id",
                                  values=value_col, fill_value=0.0)
        self.user_index = ui.index
        self.item_index = ui.columns
        self.ui = ui.values.astype(float)

        # NMF
        self.model = NMF(
            n_components=self.n_factors,
            random_state=self.random_state,
            init="nndsvda",
            max_iter=self.max_iter
        )
        W = self.model.fit_transform(self.ui)   # users x factors
        H = self.model.components_              # factors x items

        self.user_factors = W
        self.item_factors = H.T                 # items x factors

    def _user_row(self, user_id):
        # map a user_id to row index in ui
        loc = np.where(self.user_index == user_id)[0]
        if len(loc) == 0:
            return None
        return loc[0]

    def recommend(self, user_id, top_k=10):
        """
        Return a list of game_id (same dtype as in train_df) for the given user.
        Excludes items already consumed in training.
        """
        if self.model is None:
            raise RuntimeError("Call fit() first.")

        uidx = self._user_row(user_id)
        if uidx is None:
            return []

        # predicted scores = dot(user_factors, item_factors^T)
        scores = self.user_factors[uidx] @ self.item_factors.T  # (n_items,)
        consumed = self.ui[uidx] > 0
        scores = scores.copy()
        scores[consumed] = -np.inf

        # top-k indices
        if top_k <= 0:
            return []
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return list(self.item_index[top_idx])

    def recommend_scores(self, user_id, top_k=10):
        """
        Return list of (game_id, score) pairs ordered by score desc.
        """
        if self.model is None:
            raise RuntimeError("Call fit() first.")

        uidx = self._user_row(user_id)
        if uidx is None:
            return []

        scores = self.user_factors[uidx] @ self.item_factors.T
        consumed = self.ui[uidx] > 0
        scores = scores.copy()
        scores[consumed] = -np.inf

        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(self.item_index[i], float(scores[i])) for i in top_idx]

    def user_history(self, user_id, train_df, value_col="playtime_hours"):
        """
        Return the user's consumed items (game_id, value) sorted by value desc.
        """
        df = train_df[train_df["user_id"] == user_id]
        return df.sort_values(value_col, ascending=False)[["game_id", value_col]]