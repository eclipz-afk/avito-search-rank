import pandas as pd


def split(df: pd.DataFrame, valid_start: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by day, leaving one full day for the 24-hour label window."""
    train_df = df.loc[df["day"] < valid_start - 1]
    valid_df = df.loc[df["day"] >= valid_start]
    
    return train_df, valid_df
