import os

import kagglehub
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split


def load_blogs():
    path = kagglehub.dataset_download("rtatman/blog-authorship-corpus")
    df = pd.read_csv(os.path.join(path, "blogtext.csv"))
    return df.rename(columns={"id": "author"})  # blog "id" is the author


def load_synthpai():
    df = load_dataset(
        "RobinSta/SynthPAI", split="train"
    ).to_pandas()  # from Hugging Face, not Kaggle
    return df[["author", "text", "profile"]].copy()


LOADERS = {
    "rtatman/blog-authorship-corpus": load_blogs,
    "RobinSta/SynthPAI": load_synthpai,
}


def clean(df):
    df["text"] = df["text"].str.strip()
    df = df[df["text"].str.len() > 0].drop_duplicates("text")
    return df


def import_dataset(name):
    """Load a dataset by name in the standard format, cached as parquet in data/."""
    cache = f"data/{name.replace('/', '_')}.parquet"
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    df = clean(LOADERS[name]())
    os.makedirs("data", exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def test_train_split(df):
    """Split by author 80/10/10, so no author appears in more than one split."""
    authors = df["author"].unique()
    train_ids, hold_ids = train_test_split(authors, test_size=0.2, random_state=42)
    train = df[df["author"].isin(train_ids)]
    val_ids, test_ids = train_test_split(hold_ids, test_size=0.5, random_state=42)
    val = df[df["author"].isin(val_ids)]
    test = df[df["author"].isin(test_ids)]

    print(len(train), len(val), len(test))

    return train, val, test
