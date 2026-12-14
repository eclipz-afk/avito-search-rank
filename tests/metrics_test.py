import pandas as pd
from pathlib import Path

from scripts.metrics import mean_ndcg_at_k
from scripts.split import split


root_path = Path(__file__).resolve().parents[1]
df_train = pd.read_csv(root_path / "data" / "train.csv.gz")

train_dt, valid_df = split(df_train)
pctr_ndcg = mean_ndcg_at_k(valid_df, score_column="pctr")

print(f"pCTR NDCG@10: {pctr_ndcg:.8f}")