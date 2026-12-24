from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def build(root: Path, seed: int = 2026, negatives: int = 99) -> dict:
    dataset = root / "ReChorus/data/MovieLens_1M"
    archive = dataset / "ml-1m.zip"
    raw = dataset / "ml-1m"
    for name in ("ratings.dat", "movies.dat"):
        if not (raw / name).exists():
            if not archive.exists():
                raise FileNotFoundError(f"Missing {archive}; download the official GroupLens ml-1m.zip first.")
            with zipfile.ZipFile(archive) as zf:
                zf.extract(f"ml-1m/{name}", dataset)
    ratings = pd.read_csv(raw / "ratings.dat", sep="::", engine="python",
                          names=["original_user", "original_item", "rating", "time"],
                          dtype={"original_user": "int64", "original_item": "int64", "rating": "float32", "time": "int64"})
    ratings = ratings.loc[ratings.rating >= 4].copy()
    while True:
        before = len(ratings)
        user_counts = ratings.groupby('original_user').size()
        item_counts = ratings.groupby('original_item').size()
        ratings = ratings.loc[ratings.original_user.isin(user_counts[user_counts >= 5].index) &
                              ratings.original_item.isin(item_counts[item_counts >= 5].index)].copy()
        if len(ratings) == before:
            break
    ratings["original_user"] = pd.Categorical(ratings.original_user, categories=sorted(ratings.original_user.unique())).codes + 1
    ratings["original_item"] = pd.Categorical(ratings.original_item, categories=sorted(ratings.original_item.unique())).codes + 1
   
    ratings = ratings.sort_values(["time", "original_user", "original_item"], kind="stable").reset_index(drop=True)
    days = (ratings.time - ratings.time.min()) // 86400
    cutoff1, cutoff2 = int(days.max() * .8), int(days.max() * .9)
    train = ratings.loc[days <= cutoff1].copy()
    dev = ratings.loc[(days > cutoff1) & (days <= cutoff2)].copy()
    test = ratings.loc[days > cutoff2].copy()
    train_users, train_items = set(train.original_user), set(train.original_item)
    dev = dev.loc[dev.original_user.isin(train_users) & dev.original_item.isin(train_items)].copy()
    test = test.loc[test.original_user.isin(train_users) & test.original_item.isin(train_items)].copy()
    all_items = np.asarray(sorted(set(train.original_item) | set(dev.original_item) | set(test.original_item)), dtype=np.int64)
    seen = {int(u): set(map(int, g.original_item)) for u, g in pd.concat([train, dev, test]).groupby("original_user")}
    rng = np.random.default_rng(seed)
    for frame in (dev, test):
        neg = np.empty((len(frame), negatives), dtype=np.int64)
        for row, uid in enumerate(frame.original_user.to_numpy()):
            available = np.setdiff1d(all_items, np.fromiter(seen[int(uid)], dtype=np.int64), assume_unique=True)
            if len(available) < negatives:
                raise ValueError(f"User {uid}: only {len(available)} available negatives; need {negatives}.")
            neg[row] = rng.choice(available, size=negatives, replace=False)
        frame["neg_items"] = [json.dumps(row.tolist()) for row in neg]
    for name, frame in (("train", train), ("dev", dev), ("test", test)):
        out = pd.DataFrame({"user_id": frame.original_user, "item_id": frame.original_item, "time": frame.time})
        if name != "train":
            out["neg_items"] = frame.neg_items
        out.to_csv(dataset / f"{name}.csv", sep="\t", index=False)
    manifest = {"source": "MovieLens-1M ratings.dat, official GroupLens archive", "implicit_positive": "rating >= 4; iterative positive 5-core",
                "split": "calendar-time 80/10/10, matching ReChorus notebook; dev/test cold users and items removed", "negative_samples": negatives,
                "negative_sampling": "uniform without replacement among rated-positive catalogue items not observed in train/dev/test for that user",
                "random_seed": seed, "counts": {"users": int(ratings.original_user.nunique()), "items": int(ratings.original_item.nunique()),
                "interactions_positive": len(ratings), "train": len(train), "dev": len(dev), "test": len(test)}}
    (root / "provenance/movielens_split.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(build(args.root.resolve()), indent=2))
