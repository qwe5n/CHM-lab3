import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = ("#1f77b4", "#ff7f0e", "#2ca02c")
NAMES_RU = ["Длина\nчашелистика", "Ширина\nчашелистика", "Длина\nлепестка", "Ширина\nлепестка"]


def save_png(fig, base, name):
    fig.savefig(base / "png" / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def save_html(fig, base, name):
    # include_plotlyjs=True чтобы открывалось без интернета
    fig.write_html(
        base / "html" / f"{name}.html",
        full_html=True,
        include_plotlyjs=True,
        config={"displaylogo": False, "responsive": True},
    )


def plot_histograms(base, samples):
    all_vals = np.concatenate(list(samples.values()))
    edges = np.linspace(all_vals.min(), all_vals.max(), 21)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), sharex=True, sharey=True)
    titles = {"A": "A: N(0, 1)", "B": "B: U[-3, 3]", "C": "C: смесь"}
    for ax, (key, arr), color in zip(axes, samples.items(), PALETTE):
        ax.hist(arr, bins=edges, color=color, alpha=0.8, edgecolor="white", linewidth=0.6)
        m = float(np.mean(arr))
        med = float(np.median(arr))
        ax.axvline(m, color="crimson", linestyle="--", linewidth=1.6, label=f"среднее = {m:.3f}")
        ax.axvline(med, color="black", linestyle=":", linewidth=1.8, label=f"медиана = {med:.3f}")
        ax.set_title(titles[key])
        ax.set_xlabel("Значение (усл. ед.)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Число наблюдений")
    fig.suptitle("Гистограммы выборок A, B, C (20 общих интервалов)")
    plt.tight_layout()
    save_png(fig, base, "01_histograms")

    c = samples["C"]
    lo, hi = float(c.min()), float(c.max())
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), sharex=True)
    pfig = make_subplots(rows=1, cols=3, subplot_titles=["5 интервалов", "15 интервалов", "40 интервалов"])
    for idx, nbins in enumerate((5, 15, 40)):
        b_edges = np.linspace(lo, hi, nbins + 1)
        ax = axes[idx]
        ax.hist(c, bins=b_edges, color=PALETTE[2], alpha=0.82, edgecolor="white", linewidth=0.6)
        ax.set_title(f"{nbins} интервалов")
        ax.set_xlabel("Значение (усл. ед.)")
        ax.grid(axis="y", alpha=0.3)

        pfig.add_trace(
            go.Histogram(
                x=c.tolist(),
                xbins=dict(start=lo, end=hi, size=(hi - lo) / nbins),
                marker_color=PALETTE[2],
                marker_line=dict(color="white", width=0.6),
                showlegend=False,
            ),
            row=1,
            col=idx + 1,
        )
        pfig.update_xaxes(title_text="Значение (усл. ед.)", row=1, col=idx + 1)
        pfig.update_yaxes(title_text="Число наблюдений", row=1, col=idx + 1)
    axes[0].set_ylabel("Число наблюдений")
    fig.suptitle("Выборка C при 5, 15 и 40 интервалах")
    plt.tight_layout()
    save_png(fig, base, "02_bins")

    pfig.update_layout(title="Выборка C при разном числе интервалов", height=420, width=1080)
    save_html(pfig, base, "02_bins")


def plot_species(base, groups):
    labels = list(groups.keys())
    counts = [len(v) for v in groups.values()]
    total = sum(counts)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    bars = ax.bar(labels, counts, color=PALETTE, width=0.56)
    for bar, cnt in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{cnt} ({cnt / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylim(0, max(counts) + 12)
    ax.set(title="Количество растений по видам Iris", xlabel="Вид", ylabel="Число растений, шт.")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    save_png(fig, base, "03_counts")

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    bp = ax.boxplot(list(groups.values()), tick_labels=labels, whis=1.5, patch_artist=True)
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    for line in bp["medians"]:
        line.set_color("black")
        line.set_linewidth(1.8)
    ax.set(title="Длина лепестка (petal_length) по видам, усы 1.5 IQR", xlabel="Вид", ylabel="Длина лепестка, см")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    save_png(fig, base, "04_boxplot")


def plot_scatter(base, iris, groups):
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    pfig = go.Figure()
    for sp, color in zip(groups.keys(), PALETTE):
        sub = iris[iris["species"] == sp]
        ax.scatter(
            sub["petal_length"], sub["petal_width"],
            color=color, label=sp, alpha=0.82, s=38, edgecolors="white", linewidths=0.4,
        )
        pfig.add_trace(go.Scatter(
            x=sub["petal_length"].tolist(),
            y=sub["petal_width"].tolist(),
            mode="markers",
            name=sp,
            marker=dict(color=color, size=8, opacity=0.85, line=dict(color="white", width=0.5)),
            hovertemplate=f"Вид: {sp}<br>petal_length: %{{x}} см<br>petal_width: %{{y}} см<extra></extra>",
        ))
    ax.set(title="Диаграмма рассеяния petal_length и petal_width", xlabel="Длина лепестка, см", ylabel="Ширина лепестка, см")
    ax.legend(title="Вид")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    save_png(fig, base, "05_scatter")

    pfig.update_layout(
        title="Диаграмма рассеяния petal_length и petal_width",
        xaxis_title="Длина лепестка, см",
        yaxis_title="Ширина лепестка, см",
        legend_title="Вид",
        width=820,
        height=520,
    )
    save_html(pfig, base, "05_scatter")


def plot_heatmap(base, corr_df):
    z = corr_df.to_numpy()
    cols = list(corr_df.columns)

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(z, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), NAMES_RU, fontsize=9)
    ax.set_yticks(range(len(cols)), NAMES_RU, fontsize=9)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{z[i, j]:.2f}", ha="center", va="center",
                    color="white" if abs(z[i, j]) > 0.65 else "black", fontsize=11)
    fig.colorbar(im, ax=ax, label="r Пирсона")
    ax.set_title("Корреляционная матрица признаков Iris")
    plt.tight_layout()
    save_png(fig, base, "06_correlations")

    text_mat = [[f"{v:.2f}" for v in row] for row in z]
    pfig = go.Figure(go.Heatmap(
        z=z.tolist(), x=cols, y=cols, zmin=-1, zmax=1,
        colorscale="RdBu_r", text=text_mat, texttemplate="%{text}", textfont_size=14,
        colorbar=dict(title="r Пирсона"),
    ))
    pfig.update_layout(
        title="Корреляционная матрица признаков Iris (Пирсон)",
        yaxis_autorange="reversed",
        width=680,
        height=560,
    )
    save_html(pfig, base, "06_correlations")


def plot_ecdf(base, groups, ecdf_fn, limit=None):
    is_iris = limit is not None
    name = "08_ecdf_iris" if is_iris else "07_ecdf_samples"
    title = "ECDF длины лепестка по видам" if is_iris else "ECDF синтетических выборок A, B, C"
    xlabel = "Длина лепестка, см" if is_iris else "Значение (усл. ед.)"

    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    for (label, vals), color in zip(groups.items(), PALETTE):
        xs, ys = ecdf_fn(vals)
        med = float(np.median(vals))
        unit = " см" if is_iris else ""
        ax.step(xs, ys, where="post", color=color, linewidth=1.8, label=f"{label} (med={med:.2f}{unit})")
        ax.scatter([med], [0.5], color=color, s=30, zorder=5)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1.0, label="уровень 0.5")
    if is_iris:
        ax.axvline(limit, color="crimson", linestyle=":", linewidth=1.4, label=f"x = {limit:.1f} см")
    ax.set(title=title, xlabel=xlabel, ylabel="Накопленная доля (0..1)", ylim=(-0.02, 1.03))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    save_png(fig, base, name)


def plot_bootstrap(base, boot_df, orig_series, species):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    for ax, col, label, color in zip(axes, ("mean", "median"), ("Среднее", "Медиана"), PALETTE):
        ax.hist(boot_df[col], bins=20, color=color, alpha=0.82, edgecolor="white", linewidth=0.6)
        orig_val = float(orig_series[col])
        ax.axvline(orig_val, color="crimson", linestyle="--", linewidth=1.8, label=f"исходное = {orig_val:.3f}")
        ax.set_title(f"Бутстреп: {label}")
        ax.set_xlabel("Длина лепестка, см")
        ax.set_ylabel("Число выборок")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Устойчивость среднего и медианы ({species}, {len(boot_df)} бутстреп-выборок)")
    plt.tight_layout()
    save_png(fig, base, "09_bootstrap")


def build_all_plots(base, samples, iris, groups, tables, species, limit, ecdf_fn):
    plot_histograms(base, samples)
    plot_species(base, groups)
    plot_scatter(base, iris, groups)
    plot_heatmap(base, tables["correlations"])
    plot_ecdf(base, samples, ecdf_fn)
    plot_ecdf(base, groups, ecdf_fn, limit=limit)
    plot_bootstrap(base, tables["bootstrap"], tables["bootstrap_summary"]["original"], species)
