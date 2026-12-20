import numpy as np, polars as pl, pandas as pd, lightgbm as lgb, gc


def make(name):
    d = pl.read_parquet(name + ".pq")
    g = d["search_id"].rle_id().to_numpy().astype(int)
    assert g.max() + 1 == d["search_id"].n_unique()
    y = d["target"].to_numpy() if name == "train" else None
    x = pd.DataFrame(
        {
            c: d[c].to_numpy().astype("f")
            for c in d.columns
            if c not in ["target", "search_id", "item_id", "query", "title"]
        }
    )
    x["locn"] = (
        d.select(pl.len().over("search_id", "location_id")).to_series().to_numpy()
    )
    x["titleN"] = d.select(pl.len().over("search_id", "title")).to_series().to_numpy()
    x["priceN"] = d.select(pl.len().over("search_id", "price")).to_series().to_numpy()
    del d
    x["n"] = np.bincount(g)[g]
    x["locshare"] = x.locn / x.n
    x["lp"] = np.log1p(x.price.clip(lower=0))
    x["dist"] = x.price_vs_user_logcat_median_7d.abs()
    for c in ["lp", "pctr", "item_age_days", "dist", "txt6", "user_item_views_7d"]:
        a = x[c].groupby(g, sort=False)
        x[c + "rank"] = a.rank(pct=True)
        x[c + "rel"] = x[c] - a.transform("mean")
        if c in ["lp", "pctr"]:
            x[c + "std"] = a.transform("std")
            x[c + "gap"] = x[c] - a.transform("max")
            x[c + "med"] = x[c] - a.transform("median")
    x["absmed"] = x.lpmed.abs()
    x["prank"] = x.pctr.groupby(g).rank(ascending=False)
    print(name, x.shape, flush=True)
    return x, g, y


def dcg(g, y, s):
    idx = np.lexsort((-s, g))
    r = np.arange(len(g)) - np.repeat(
        np.r_[0, np.bincount(g).cumsum()[:-1]], np.bincount(g)
    )
    return np.bincount(g, weights=y[idx] * (r < 10) / np.log2(2 + r))


x, g, y = make("train")
ideal = dcg(g, y, y)
mask = x.day.values >= 3
x.drop(columns="day", inplace=True)
a = ideal[g] > 0
wt = np.where(y > 0, y, 1) / np.maximum(ideal[g], 1)


def fit(m, n):
    ds = lgb.Dataset(x.loc[m].astype("f"), (y[m] > 0).astype(int), weight=wt[m])
    return lgb.train(
        dict(
            objective="binary",
            num_leaves=31,
            min_data_in_leaf=220,
            learning_rate=0.085,
            feature_fraction=0.82,
            max_bin=100,
            num_threads=2,
            verbosity=-1,
            force_col_wise=True,
        ),
        ds,
        n,
    )


model = fit(a & ~mask, 120)
v = x.loc[mask]
gv = pd.factorize(g[mask])[0]
yv = y[mask]
best = -1
for i in [0, 50, 85, 120]:
    s = model.predict(v, num_iteration=i, num_threads=2) if i else v.pctr.values
    z = dcg(gv, yv, yv)
    b = z > 0
    score = (dcg(gv, yv, s)[b] / z[b]).mean()
    print(i, score, b.sum(), flush=True)
    if score > best:
        best = score
        it = i
del v, model
gc.collect()
model = fit(a, it) if it else None
del x, g, y
gc.collect()
t, _, _ = make("test")
s = model.predict(t.drop(columns="day"), num_threads=2) if it else t.pctr.values
keys = ["search_id", "item_id"]
test = pl.read_parquet("test.pq", columns=keys).with_columns(pl.Series("score", s))
out = (
    pl.read_csv("sample_submission.csv")
    .select(keys)
    .join(test, on=keys, how="left", validate="1:1", maintain_order="left")
)
assert out.height == len(s) and np.isfinite(out["score"].to_numpy()).all()
out.write_csv("submission.csv")
