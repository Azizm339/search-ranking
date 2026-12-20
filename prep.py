import polars as pl, numpy as np, sys, re

for name in sys.argv[1:]:
    d = pl.read_csv(name + ".csv.gz", infer_schema_length=50000)
    print(
        name,
        d.shape,
        d.group_by("day").len(),
        d["search_id"].n_unique(),
        d["item_id"].n_unique(),
        flush=True,
    )

    def features(q, t):
        q = (q or "").lower().replace("ё", "е")
        t = (t or "").lower().replace("ё", "е")
        a = q.split()
        b = t.split()
        return (
            len(q),
            len(t),
            len(a),
            len(b),
            q in t,
            q == t,
            sum(w in t for w in a) / max(len(a), 1),
            sum(w[:4] in t for w in a) / max(len(a), 1),
            len(set(a) & set(b)),
            sum(w.isdigit() for w in a if w in t),
        )

    f = np.array(
        [features(q, t) for q, t in d.select("query", "title").iter_rows()], dtype="f"
    )
    d = d.with_columns([pl.Series("txt" + str(i), v) for i, v in enumerate(f.T)])
    d.write_parquet(name + ".pq")
