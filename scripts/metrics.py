import math

import pandas as pd


def dcg_at_k(relevances: list[float], k: int = 10) -> float:
    top_k = relevances[:k]
    return sum(
        rel / math.log2(idx + 2)
        for idx, rel in enumerate(top_k)
    )


def ndcg_at_k(
    item_ids: list[str],
    scores: list[float],
    relevances: list[float],
    k: int = 10,
) -> float:
    ranked = sorted(
        zip(item_ids, scores, relevances),
        key=lambda row: (-row[1], row[0]),
    )

    ranked_rels = [rel for _, _, rel in ranked]

    dcg = dcg_at_k(ranked_rels, k)
    idcg = dcg_at_k(sorted(relevances, reverse=True), k)

    return 0.0 if idcg == 0 else dcg / idcg


def mean_ndcg_at_k(
    df: pd.DataFrame, 
    score_column: str = "score",
    k: int = 10
) -> float:
    search_scores = []
    for _, search in df.groupby("search_id", sort=False):
        if not search["target"].gt(0).any():
            continue
        search_scores.append(ndcg_at_k(
            search["item_id"].tolist(),
            search[score_column].tolist(),
            search["target"].tolist(),
            k,
        ))

    return sum(search_scores) / len(search_scores) if search_scores else math.nan
