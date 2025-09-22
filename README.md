# 🎮 Mini Game Store Recommender

A personalized game recommendation system built on the **Steam 200k dataset**, featuring a collaborative filtering engine, interactive Streamlit demo, and offline evaluation metrics.  

This project is designed to showcase:
- **End-to-end data pipeline**
- **Matrix factorization (NMF)** for recommendations
- **Interactive web demo** with Streamlit
- **Portfolio-ready structure** for interviews or personal use

---

## 🌟 Features
- **Data Cleaning & Preparation**
  - Processes raw `steam-200k.csv` into:
    - `interactions_train.csv`
    - `interactions_test.csv`
    - `games.csv`
    - `users.csv`

- **Modeling**
  - NMF-based recommendation engine (`models/nmf_recommender.py`)
  - Generates **personalized Top-K game recommendations**

- **Streamlit Interactive Demo**
  - User selector for personalized recommendations
  - Adjustable Top-K slider
  - Search bar for games
  - Tabs:
    - Recommendations
    - User history
    - Game details
  - Optional cover image display for a richer UI

- **Offline Metrics for Evaluation**
  - Hit Rate @ K
  - Precision @ K
  - Recall @ K
  - MAP @ K

---