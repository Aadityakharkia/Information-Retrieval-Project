"""
report/make_update_figures.py
Builds the tables and the figure of the IEEE update report (report/healthnest_update_ieee/) from the saved
BEIR results, so the numbers in the paper always match eval/results/beir_summary.json.

Run from the project root:  .venv/bin/python report/make_update_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "healthnest_update_ieee"
SUMMARY = ROOT / "eval" / "results" / "beir_summary.json"
CLUSTERS = ROOT / "eval" / "results" / "cluster_eval.json"  # from: python -m eval.cluster_eval

ORDER = ["sparse", "bm25", "dense", "hybrid", "rrf"]
NAMES = {"sparse": "TF-IDF (lnc.ltc)", "bm25": "BM25", "dense": "Dense (MiniLM)",
         "hybrid": "Hybrid RRF (TF-IDF + Dense)", "rrf": "Lexical RRF (TF-IDF + BM25)"}
SHORT = {"sparse": "TF-IDF", "bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid\nRRF", "rrf": "Lexical\nRRF"}
LANGS = [("en", "English"), ("hinglish", "Hinglish"), ("hindi", "Hindi")]
# Validated categorical palette (blue, orange, aqua) on a white page; hatching keeps it readable in print.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
HATCHES = ["", "//", ".."]


def bold_best(values, fmt="{:.3f}", higher=True):
    best = max(values) if higher else min(values)
    return [("\\textbf{" + fmt.format(v) + "}") if v == best else fmt.format(v) for v in values]


def overall_table(r):
    cols = [("NDCG@10", True), ("MAP@10", True), ("Recall@10", True), ("P@10", True), ("MRR@10", True)]
    cells = {c: bold_best([r[k]["overall"][c] for k in ORDER]) for c, _ in cols}
    lat = bold_best([r[k]["latency"]["mean_ms"] for k in ORDER], "{:.1f}", higher=False)
    rows = []
    for i, k in enumerate(ORDER):
        rows.append(f"{NAMES[k].split(' (')[0]} & " + " & ".join(cells[c][i] for c, _ in cols) + f" & {lat[i]} \\\\")
    return "\n".join(rows) + "\n\\bottomrule\n"


def language_table(r):
    rows = []
    for metric in ("NDCG@10", "MRR@10"):
        per_lang = {l: bold_best([r[k][l][metric] for k in ORDER]) for l, _ in LANGS}
        for i, k in enumerate(ORDER):
            first = f"\\multirow{{5}}{{*}}{{{metric.replace('NDCG', 'nDCG')}}}" if i == 0 else ""
            rows.append(f"{first} & {NAMES[k].split(' (')[0]} & " + " & ".join(per_lang[l][i] for l, _ in LANGS) + " \\\\")
        rows.append("\\midrule" if metric == "NDCG@10" else "")
    return "\n".join(x for x in rows if x) + "\n\\bottomrule\n"


def figure(r):
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": "#52514e",
                         "axes.labelcolor": "#0b0b0b", "xtick.color": "#0b0b0b", "ytick.color": "#52514e",
                         "hatch.linewidth": 0.6, "hatch.color": "white"})
    fig, ax = plt.subplots(figsize=(3.45, 2.15))
    width, gap = 0.26, 0.02
    for j, (lang, label) in enumerate(LANGS):
        xs = [i + (j - 1) * (width + gap) for i in range(len(ORDER))]
        ys = [r[k][lang]["NDCG@10"] for k in ORDER]
        ax.bar(xs, ys, width=width, color=COLORS[j], hatch=HATCHES[j], label=label, linewidth=0, zorder=2)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([SHORT[k] for k in ORDER])
    ax.set_ylabel("nDCG@10 (BEIR)")
    ax.set_ylim(0, 0.7)
    ax.yaxis.grid(True, color="#e6e5e1", linewidth=0.5, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.14), handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / "fig_beir_language.pdf")
    fig.savefig(OUT / "figures" / "fig_beir_language.png", dpi=220)


def fmt_p(p):
    if p is None:
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def cluster_table(d):
    """Table IV: K-Means vs. HAC at the app's default k, means over the queries."""
    m, x = d["main"], d["extra"]
    get = lambda meth, metric: m[meth].get(metric, {}).get("mean")
    rows = [
        ("Purity (question type)", "purity", True), ("NMI (question type)$^\\ast$", "nmi", True),
        ("ARI (question type)", "ari", True), ("ARI (source answer)", "ari_answer", False),
        ("Silhouette (cosine)", "silhouette", False), ("Best-cluster precision", "best_precision", True),
        ("Relevant share in best cluster", "best_recall_share", True), ("Singleton clusters / query", "singletons", False),
        ("Largest-cluster share", "largest_share", False), ("Time (ms / query)", "ms", False),
    ]
    out = []
    for name, key, has_random in rows:
        vals = [get("kmeans", key), get("hac", key)]
        digits = 1 if key == "ms" else 2 if key == "singletons" else 3
        cells = [f"{v:.{digits}f}" if v is not None else "--" for v in vals]
        rnd = get("random", key) if has_random else None
        p = (m["wilcoxon"].get(key) or {}).get("p")
        out.append(f"{name} & {cells[0]} & {cells[1]} & {(f'{rnd:.3f}'.replace('-', '$-$')) if rnd is not None else '--'} & {fmt_p(p)} \\\\")
    s_ = x["kmeans_seed_stability_ari"]["mean"]
    out.append(f"Seed stability (ARI) & {s_:.3f} & 1.000 & -- & -- \\\\")
    return "\n".join(out) + "\n\\bottomrule\n"


def main():
    data = json.loads(SUMMARY.read_text())
    r = data["retrieval_eval"]
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "tables" / "beir_overall.tex").write_text(overall_table(r))
    (OUT / "tables" / "beir_language.tex").write_text(language_table(r))
    figure(r)
    if CLUSTERS.exists():
        (OUT / "tables" / "cluster_main.tex").write_text(cluster_table(json.loads(CLUSTERS.read_text())))
    print("BEIR run", data["created_at"], "->", OUT)


if __name__ == "__main__":
    main()
