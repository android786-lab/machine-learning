"""Build and open a simple results screen for the last lab run."""

import html
import socket
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

from config import FIGURE_DIR, PROJECT_ROOT
from helpers import composition_table, rows_for
from runtime import load_state

DASHBOARD_PATH = PROJECT_ROOT / "dashboard.html"
DEFAULT_PORT = 8765

CHART_SECTIONS = [
    ("Data", ["01_label_counts.png", "02_feature_distributions.png", "03_feature_correlation.png"]),
    ("PCA", ["04_pca_variance.png", "05_pca_label_scatter.png"]),
    ("K-Means", ["06_kmeans_elbow_silhouette.png", "07_K-Means_clusters_on_the_PCA_plane__k___2_.png"]),
    ("Agglomerative clustering", [
        "08_dendrogram.png",
        "09_linkage_comparison.png",
        "10_Agglomerative_clusters_on_the_PCA_plane__ward__k___2_.png",
    ]),
    ("GMM", [
        "11_gmm_aic_bic.png",
        "12_GMM_hard_clusters_on_the_PCA_plane__7_components_.png",
        "13_GMM_anomaly_score_on_the_PCA_plane__brighter___more_unusual_.png",
        "14_GMM_anomaly_scores__top_5__treated_as_unusual_.png",
    ]),
    ("SOM", [
        "15_som_umatrice_hitmap.png",
        "16_SOM_quantization_error_on_the_PCA_plane__brighter___more_unu.png",
        "17_SOM_quantization_error__top_5__treated_as_unusual_.png",
    ]),
    ("Cluster patterns", [
        "18_K-Means_cluster_sizes.png",
        "19_K-Means_cluster_profiles__z-scored_feature_means_.png",
        "20_Agglomerative_cluster_sizes.png",
        "21_Agglomerative_cluster_profiles__z-scored_feature_means_.png",
        "22_GMM_cluster_sizes.png",
        "23_GMM_cluster_profiles__z-scored_feature_means_.png",
    ]),
    ("Evaluation", [
        "24_internal_metrics.png",
        "25_K-Means__normal_vs_attack_inside_each_cluster.png",
        "26_Agglomerative__normal_vs_attack_inside_each_cluster.png",
        "27_GMM__normal_vs_attack_inside_each_cluster.png",
        "28_roc_curves.png",
    ]),
]


def _fmt(value, digits=3):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    return f"{float(value):.{digits}f}"


def _table_html(frame, digits=3):
    shown = frame.copy()
    for col in shown.columns:
        if pd.api.types.is_numeric_dtype(shown[col]):
            shown[col] = shown[col].map(lambda value: _fmt(value, digits) if pd.notna(value) else "n/a")
    header = "".join(f"<th>{html.escape(str(col))}</th>" for col in ["algorithm", *shown.columns])
    rows = []
    for index, row in shown.iterrows():
        cells = "".join(f"<td>{html.escape(str(row[col]))}</td>" for col in shown.columns)
        rows.append(f"<tr><th>{html.escape(str(index))}</th>{cells}</tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _plain_table(frame, digits=2):
    shown = frame.copy()
    for col in shown.columns:
        if pd.api.types.is_numeric_dtype(shown[col]):
            shown[col] = shown[col].map(lambda value: _fmt(value, digits) if pd.notna(value) else "n/a")
    header = "".join(f"<th>{html.escape(str(col))}</th>" for col in shown.columns)
    rows = []
    for _, row in shown.iterrows():
        cells = "".join(f"<td>{html.escape(str(row[col]))}</td>" for col in shown.columns)
        rows.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _chart_html(filename):
    path = FIGURE_DIR / filename
    if not path.exists():
        return ""
    title = filename.replace(".png", "").replace("_", " ")
    return (
        f'<figure><img src="figures/{html.escape(filename)}" alt="{html.escape(title)}">'
        f"<figcaption>{html.escape(title)}</figcaption></figure>"
    )


def build_dashboard():
    state = load_state()
    needed = ["df", "y_true", "dataset_source", "internal_df", "external_df", "detection_df", "results", "findings"]
    missing = [key for key in needed if key not in state]
    if missing:
        raise SystemExit("Run main.py first. No saved result was found for the dashboard.")

    df = state["df"]
    y_true = state["y_true"]
    source = state["dataset_source"]
    internal_df = state["internal_df"]
    external_df = state["external_df"]
    detection_df = state["detection_df"]
    results = state["results"]
    findings = state["findings"]
    n_rows = len(y_true)
    n_attack = int(np.asarray(y_true).sum())
    n_normal = n_rows - n_attack

    mix_columns = ["cluster", "size", "normal_percent", "attack_percent"]
    kmeans_comp = composition_table(y_true, results["K-Means"]["labels"]).reset_index()[mix_columns]
    mix_tables = []
    for method in ["K-Means", "Agglomerative", "GMM"]:
        _, _, y_used = rows_for(method, results, state["X_pca"], state["raw_numeric"], y_true)
        comp = composition_table(y_used, results[method]["labels"]).reset_index()[mix_columns]
        mix_tables.append(f"<h3>{html.escape(method)} cluster mix</h3>{_plain_table(comp)}")

    finding_items = []
    for method, cluster_ids in findings.items():
        ids = ", ".join(str(item) for item in cluster_ids) if cluster_ids else "none"
        finding_items.append(f"<li><strong>{html.escape(method)}</strong>: {html.escape(ids)}</li>")

    chart_blocks = []
    used = set()
    for title, names in CHART_SECTIONS:
        figures = []
        for name in names:
            block = _chart_html(name)
            if block:
                figures.append(block)
                used.add(name)
        if figures:
            chart_blocks.append(f"<h2>{html.escape(title)}</h2><div class='charts'>{''.join(figures)}</div>")

    extra = []
    if FIGURE_DIR.exists():
        for path in sorted(FIGURE_DIR.glob("*.png")):
            if path.name not in used:
                extra.append(_chart_html(path.name))
    if extra:
        chart_blocks.append(f"<h2>Other charts</h2><div class='charts'>{''.join(extra)}</div>")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Network Traffic Anomaly Detection - Results</title>
  <style>
    body {{ margin: 0; font-family: Segoe UI, Arial, sans-serif; background: #f4f6f8; color: #1f2933; }}
    header {{ background: #16324f; color: white; padding: 24px 32px; }}
    header p {{ margin: 8px 0 0; max-width: 900px; line-height: 1.45; }}
    main {{ padding: 24px 32px 48px; }}
    h2 {{ margin-top: 32px; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }}
    .card {{ background: white; border-radius: 10px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
    .card span {{ display: block; color: #52606d; font-size: 13px; }}
    .card strong {{ display: block; margin-top: 6px; font-size: 22px; }}
    table {{ border-collapse: collapse; width: 100%; background: white; margin: 12px 0 20px; }}
    th, td {{ border: 1px solid #d9e2ec; padding: 8px 10px; text-align: left; font-size: 14px; }}
    th {{ background: #e8eef4; }}
    .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }}
    figure {{ margin: 0; background: white; padding: 12px; border-radius: 10px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
    img {{ width: 100%; height: auto; display: block; }}
    figcaption {{ margin-top: 8px; color: #52606d; font-size: 13px; }}
    .note {{ background: #fff8e8; border: 1px solid #f0d9a6; padding: 12px 14px; border-radius: 8px; }}
  </style>
</head>
<body>
  <header>
    <h1>Group 16 - Network Traffic Anomaly Detection</h1>
    <p>Yeh result screen hai. Model ne label ke baghair unusual traffic dhoonda. Label sirf check ke liye use hua.</p>
  </header>
  <main>
    <p class="note">Source: <strong>{html.escape(str(source))}</strong>. Agar source synthetic hai, to real NSL-KDD file data folder mein nahi mili thi.</p>
    <div class="cards">
      <div class="card"><span>Rows</span><strong>{n_rows:,}</strong></div>
      <div class="card"><span>Normal</span><strong>{n_normal:,}</strong></div>
      <div class="card"><span>Attack</span><strong>{n_attack:,}</strong></div>
      <div class="card"><span>PCA components</span><strong>{html.escape(str(state.get("n_components", "n/a")))}</strong></div>
      <div class="card"><span>K-Means k</span><strong>{html.escape(str(state.get("best_k", "n/a")))}</strong></div>
      <div class="card"><span>Best ROC-AUC</span><strong>{_fmt(detection_df["roc_auc"].max())}</strong></div>
    </div>

    <h2>Internal metrics</h2>
    <p>Yeh scores label use nahi karte. Silhouette higher is better. Davies-Bouldin lower is better.</p>
    {_table_html(internal_df)}

    <h2>External metrics</h2>
    <p>Yeh scores held-out label se agreement dikhate hain. Higher is better.</p>
    {_table_html(external_df)}

    <h2>GMM and SOM detection</h2>
    <p>Top 5 percent unusual rows. ROC-AUC ranking check karta hai.</p>
    {_table_html(detection_df)}

    <h2>Clusters flagged before labels were checked</h2>
    <ul>{''.join(finding_items)}</ul>

    {''.join(mix_tables)}
    {''.join(chart_blocks)}
  </main>
</body>
</html>
"""
    DASHBOARD_PATH.write_text(page, encoding="utf-8")
    return DASHBOARD_PATH


def _free_port(start=DEFAULT_PORT):
    for port in range(start, start + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("No free local port found for the dashboard.")


def open_dashboard(open_browser=True):
    path = build_dashboard()
    port = _free_port()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(PROJECT_ROOT), **kwargs)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}/dashboard.html"
    print(f"Screen: {url}")
    if open_browser:
        webbrowser.open(url)
    return server, url
