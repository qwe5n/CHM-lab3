import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

BASE = Path(__file__).resolve().parent
SEED = 67
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_SPECIES = "versicolor"
THRESHOLD = 4.0


def clean_floats(values):
    res = []
    for x in values:
        if x is None:
            continue
        f = float(x)
        if not math.isnan(f):
            res.append(f)
    return res


def calc_min(values):
    data = clean_floats(values)
    res = data[0]
    for x in data[1:]:
        if x < res:
            res = x
    return res


def calc_max(values):
    data = clean_floats(values)
    res = data[0]
    for x in data[1:]:
        if x > res:
            res = x
    return res


def calc_mean(values):
    data = clean_floats(values)
    total = 0.0
    for x in data:
        total += x
    return total / len(data)


def calc_quantile(values, q):
    data = sorted(clean_floats(values))
    pos = q * (len(data) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return data[lo]
    w = pos - lo
    return data[lo] * (1.0 - w) + data[hi] * w


def calc_median(values):
    return calc_quantile(values, 0.5)


def calc_std(values, ddof=1):
    # ddof=1 -> выборочное стандартное отклонение
    data = clean_floats(values)
    m = calc_mean(data)
    acc = 0.0
    for x in data:
        d = x - m
        acc += d * d
    return math.sqrt(acc / (len(data) - ddof))


def calc_corr(xs, ys):
    a = clean_floats(xs)
    b = clean_floats(ys)
    ma = calc_mean(a)
    mb = calc_mean(b)
    num = 0.0
    sa = 0.0
    sb = 0.0
    for x, y in zip(a, b):
        dx = x - ma
        dy = y - mb
        num += dx * dy
        sa += dx * dx
        sb += dy * dy
    return num / math.sqrt(sa * sb)


def describe_series(values):
    data = clean_floats(values)
    lo = calc_min(data)
    hi = calc_max(data)
    q25 = calc_quantile(data, 0.25)
    q75 = calc_quantile(data, 0.75)
    return {
        "n": len(data),
        "min": lo,
        "max": hi,
        "mean": calc_mean(data),
        "median": calc_median(data),
        "std": calc_std(data, ddof=1),
        "q25": q25,
        "q75": q75,
        "range": hi - lo,
        "iqr": q75 - q25,
    }


def make_summary_table(groups, index_name):
    rows = {}
    for name, vals in groups.items():
        rows[name] = describe_series(vals)
    df = pd.DataFrame(rows).T
    df["n"] = df["n"].astype(int)
    df.index.name = index_name
    return df


def make_corr_matrix(df, cols):
    data = {}
    for c1 in cols:
        col_vals = []
        for c2 in cols:
            col_vals.append(calc_corr(df[c1].tolist(), df[c2].tolist()))
        data[c1] = col_vals
    mat = pd.DataFrame(data, index=cols, columns=cols)
    mat.index.name = "feature"
    return mat


def max_corr_pair(corr_df):
    cols = list(corr_df.columns)
    best = (cols[0], cols[1], corr_df.iloc[0, 1])
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr_df.iloc[i, j]
            if abs(val) > abs(best[2]):
                best = (cols[i], cols[j], val)
    return best


def ecdf_curve(values):
    s = sorted(clean_floats(values))
    n = len(s)
    xs = []
    ys = []
    for i, v in enumerate(s, start=1):
        if xs and xs[-1] == v:
            ys[-1] = i / n
        else:
            xs.append(v)
            ys.append(i / n)
    return np.array(xs, dtype=float), np.array(ys, dtype=float)


def ecdf_value(values, x0):
    xs, ys = ecdf_curve(values)
    result = 0.0
    for x, y in zip(xs, ys):
        if x <= x0:
            result = float(y)
        else:
            break
    return result


def generate_synthetic(rng):
    a = rng.normal(0.0, 1.0, 1000)
    b = rng.uniform(-3.0, 3.0, 1000)
    c = np.concatenate([rng.normal(-2.0, 0.5, 500), rng.normal(2.0, 0.5, 500)])
    rng.shuffle(c)
    return pd.DataFrame({"A": a, "B": b, "C": c})


def load_iris_clean():
    raw = load_iris(as_frame=True)
    df = raw.data.copy()
    df.columns = FEATURES
    names = [str(raw.target_names[i]) for i in raw.target]
    df["species"] = names
    return df


def run_bootstrap(values, rng, n_boot=1000):
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    means = []
    medians = []
    for _ in range(n_boot):
        draw = rng.choice(arr, size=n, replace=True)
        means.append(calc_mean(draw))
        medians.append(calc_median(draw))
    df = pd.DataFrame({"mean": means, "median": medians})
    df.index = pd.RangeIndex(1, n_boot + 1, name="iter")
    return df


def compute():
    rng = np.random.default_rng(SEED)
    abc = generate_synthetic(rng)
    iris = load_iris_clean()

    samples = {k: abc[k].to_numpy() for k in ("A", "B", "C")}
    groups = {
        sp: iris.loc[iris["species"] == sp, "petal_length"].to_numpy()
        for sp in ("setosa", "versicolor", "virginica")
    }

    schema = pd.DataFrame({
        "dtype": iris.dtypes.astype(str),
        "missing": iris.isna().sum(),
    })
    schema.index.name = "column"

    counts = iris["species"].value_counts().reindex(["setosa", "versicolor", "virginica"]).to_frame("n")
    counts["fraction"] = counts["n"] / len(iris)
    counts.index.name = "species"

    iris_cols = {col: iris[col].tolist() for col in FEATURES}
    summary_df = make_summary_table({**samples, **iris_cols}, "name")
    petal_df = make_summary_table(groups, "species")

    sorted_a = pd.DataFrame({"A": sorted(samples["A"].tolist())})
    sorted_a.index = pd.RangeIndex(1, len(sorted_a) + 1, name="rank")

    corr_df = make_corr_matrix(iris, FEATURES)

    thr_rows = []
    for sp, vals in groups.items():
        le = sum(1 for v in vals if v <= THRESHOLD)
        eq = sum(1 for v in vals if v == THRESHOLD)
        thr_rows.append({
            "species": sp,
            "n": len(vals),
            "ecdf_at_4": ecdf_value(vals, THRESHOLD),
            "count_eq_4": eq,
            "count_le_4": le,
            "fraction_le_4": le / len(vals),
        })
    threshold_df = pd.DataFrame(thr_rows).set_index("species")

    med_rows = []
    for name, vals in {**samples, **groups}.items():
        m = calc_median(vals)
        f_left = sum(1 for v in vals if v < m) / len(vals)
        f_at = ecdf_value(vals, m)
        med_rows.append({"group": name, "median": m, "F_left": f_left, "F_at_median": f_at})
    ecdf_med_df = pd.DataFrame(med_rows).set_index("group")

    boot_df = run_bootstrap(groups[TARGET_SPECIES], rng, n_boot=1000)
    boot_stats = make_summary_table({"mean": boot_df["mean"], "median": boot_df["median"]}, "stat")
    boot_stats.insert(0, "original", [petal_df.loc[TARGET_SPECIES, "mean"], petal_df.loc[TARGET_SPECIES, "median"]])

    tables = {
        "iris_schema": schema,
        "species_counts": counts,
        "summary": summary_df,
        "petal_by_species": petal_df,
        "sorted_A": sorted_a,
        "correlations": corr_df,
        "threshold_4cm": threshold_df,
        "ecdf_medians": ecdf_med_df,
        "bootstrap": boot_df,
        "bootstrap_summary": boot_stats,
    }
    return abc, iris, samples, groups, tables


def main():
    from plots import build_all_plots

    abc, iris, samples, groups, tables = compute()
    for folder in ("data", "tables", "png", "html"):
        (BASE / folder).mkdir(exist_ok=True)

    abc.to_csv(BASE / "data" / "synthetic.csv", index=False)
    iris.to_csv(BASE / "data" / "iris.csv", index=False)
    for name, df in tables.items():
        df.to_csv(BASE / "tables" / f"{name}.csv")

    print("Iris: одна строка = одно растение, измерения в см.")
    print(iris.head(5).to_string(index=False))
    print("Размер:", iris.shape)

    for name, df in tables.items():
        if name == "bootstrap":
            continue
        view = pd.concat([df.head(5), df.tail(5)]) if name == "sorted_A" else df
        print(f"\n--- {name} ---")
        print(view.to_string(float_format=lambda v: f"{v:.4f}"))

    max_std = tables["summary"].loc[["A", "B", "C"], "std"].idxmax()
    max_iqr = tables["summary"].loc[FEATURES, "iqr"].idxmax()
    f1, f2, r = max_corr_pair(tables["correlations"])
    print(f"\nМакс. std среди A, B, C: {max_std}")
    print(f"Макс. IQR среди признаков Iris: {max_iqr}")
    print(f"Макс. |r|: {f1} и {f2} (r = {r:.4f})")
    print(f"Бутстреп ({TARGET_SPECIES}): сильнее меняется {tables['bootstrap_summary']['std'].idxmax()}")

    build_all_plots(BASE, samples, iris, groups, tables, TARGET_SPECIES, THRESHOLD, ecdf_curve)
    print("\nГотово. Результаты сохранены в", BASE)


if __name__ == "__main__":
    main()
