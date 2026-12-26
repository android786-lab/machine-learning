"""One function per lab step. Numbered files and main.py both call these."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from minisom import MiniSom
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve
from sklearn.mixture import GaussianMixture

from config import (
    AGGLOMERATIVE_MAX_ROWS,
    CONTAMINATION,
    DENDROGRAM_SAMPLE,
    K_CANDIDATES,
    KEY_FEATURES,
    LINKAGE_COMPARE_SAMPLE,
    PCA_VARIANCE,
    RANDOM_STATE,
    SAMPLE_SIZE,
    SOM_COLS,
    SOM_ITERATIONS,
    SOM_LEARNING_RATE,
    SOM_ROWS,
    SOM_SIGMA,
)
from helpers import (
    cluster_means,
    detection_scores,
    external_metrics,
    fit_agglomerative,
    internal_metrics,
    load_traffic_data,
    plot_attack_share,
    plot_cluster_sizes,
    plot_clusters,
    plot_profile_heatmap,
    plot_score_histogram,
    plot_score_scatter,
    preprocess_features,
    resolve_data_dir,
    rows_for,
    safe_silhouette,
    sample_indices,
    to_binary_attack,
    unusual_cluster_report,
)
from runtime import finish_plot, require_state


def step_01_load_data(state):
    print("Step 1: Data load")
    data_dir = resolve_data_dir()
    df, dataset_source = load_traffic_data(data_dir, SAMPLE_SIZE, RANDOM_STATE)
    df = df.dropna(subset=["label"]).reset_index(drop=True)

    missing_cells = int(df.isna().sum().sum())
    missing_by_col = df.isna().sum()
    missing_by_col = missing_by_col[missing_by_col > 0].sort_values(ascending=False)
    if not missing_by_col.empty:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.barh(missing_by_col.index.astype(str)[::-1], missing_by_col.to_numpy()[::-1], color="#F58518", label="Missing cells")
        ax.set_xlabel("Missing cells")
        ax.set_ylabel("Column")
        ax.set_title("Missing values by column")
        ax.legend()
        finish_plot(fig, "missing_values")

    label_counts = df["label"].astype(str).str.strip().value_counts()

    top_labels = label_counts.head(12).sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    binary_name = np.where(
        df["label"].astype(str).str.strip().str.lower().str.rstrip(".").eq("normal"),
        "normal",
        "attack",
    )
    binary_counts = pd.Series(binary_name).value_counts().reindex(["normal", "attack"])
    axes[0].bar(binary_counts.index.astype(str), binary_counts.to_numpy(), color=["#4C78A8", "#E45756"], label="Connections")
    axes[0].set_xlabel("Held-out class")
    axes[0].set_ylabel("Number of connections")
    axes[0].set_title("Normal vs attack (label held out)")
    axes[0].legend()
    axes[1].barh(top_labels.index.astype(str), top_labels.to_numpy(), color="#54A24B", label="Connections")
    axes[1].set_xlabel("Number of connections")
    axes[1].set_ylabel("Raw label")
    axes[1].set_title("Most common raw labels")
    axes[1].legend()
    finish_plot(fig, "label_counts")
    n_attack = int((binary_name == "attack").sum())
    n_normal = int((binary_name == "normal").sum())
    print(f"Normal: {n_normal:,}")
    print(f"Unusual: {n_attack:,}")
    if missing_cells:
        print(f"Missing values: {missing_cells:,}")
    else:
        print("Missing values: none")

    explore_numeric = df.reindex(columns=KEY_FEATURES).apply(pd.to_numeric, errors="coerce")

    plot_plan = [
        ("duration", False),
        ("src_bytes", True),
        ("dst_bytes", True),
        ("count", True),
        ("serror_rate", False),
        ("srv_count", False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
    for ax, (col, use_log) in zip(axes.ravel(), plot_plan):
        values = explore_numeric[col].dropna().to_numpy()
        if use_log:
            values = np.log1p(np.clip(values, a_min=0, a_max=None))
            xlabel = f"log1p({col})"
        else:
            xlabel = col
        ax.hist(values, bins=40, color="#4C78A8", edgecolor="white", label="Connections")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Connections")
        ax.set_title(col)
        ax.legend(fontsize=8)
    fig.suptitle("Distributions of key traffic features", fontsize=14, fontweight="bold")
    finish_plot(fig, "feature_distributions")

    corr = explore_numeric.corr()
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, square=True, cbar_kws={"label": "Pearson correlation"})
    ax.set_xlabel("Feature")
    ax.set_ylabel("Feature")
    ax.set_title("Correlation of selected traffic features")
    finish_plot(fig, "feature_correlation")

    state["df"] = df
    state["dataset_source"] = dataset_source
    return state


def step_02_preprocess(state):
    require_state(state, "df")
    df = state["df"]
    print("Step 2: Clean data")
    y_true = to_binary_attack(df["label"])
    attack_names = df["label"].astype(str).str.strip().to_numpy()

    X_scaled, feature_names, raw_numeric, _scaler = preprocess_features(df)
    assert X_scaled.shape[0] == len(y_true)
    assert "label" not in feature_names
    assert "difficulty" not in feature_names
    print("The model did not use the label.")

    state["y_true"] = y_true
    state["attack_names"] = attack_names
    state["X_scaled"] = X_scaled
    state["feature_names"] = feature_names
    state["raw_numeric"] = raw_numeric
    return state


def step_03_pca(state):
    require_state(state, "X_scaled", "y_true")
    print("Step 3: PCA")
    X_scaled = state["X_scaled"]
    y_true = state["y_true"]

    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(X_scaled)
    cumulative = np.cumsum(pca_full.explained_variance_ratio_)
    cutoff_index = int(np.searchsorted(cumulative, PCA_VARIANCE, side="left"))
    cutoff_index = min(cutoff_index, len(cumulative) - 1)
    n_components = cutoff_index + 1

    print(f"PCA reduced {X_scaled.shape[1]} columns to {n_components} columns.")
    print(f"Information kept: {cumulative[n_components - 1]:.0%}")

    show_n = min(20, len(pca_full.explained_variance_ratio_))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].bar(
        np.arange(1, show_n + 1),
        pca_full.explained_variance_ratio_[:show_n],
        color="#4C78A8",
        label="Explained variance",
    )
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Explained variance ratio")
    axes[0].set_title(f"Scree plot (first {show_n} components)")
    axes[0].legend()
    axes[1].plot(np.arange(1, len(cumulative) + 1), cumulative, color="#4C78A8", label="Cumulative variance")
    axes[1].axhline(PCA_VARIANCE, color="#E45756", linestyle="--", label=f"{PCA_VARIANCE:.0%} target")
    axes[1].axvline(n_components, color="black", linestyle=":", label=f"Selected = {n_components}")
    axes[1].set_xlabel("Number of components")
    axes[1].set_ylabel("Cumulative explained variance")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Choosing the PCA cutoff")
    axes[1].legend()
    finish_plot(fig, "pca_variance")

    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    if X_pca.shape[1] == 1:
        X_2d = np.column_stack([X_pca[:, 0], np.zeros(len(X_pca))])
    else:
        X_2d = X_pca[:, :2]

    print("All models will use this PCA data.")

    normal_mask = y_true == 0
    attack_mask = y_true == 1
    fig, ax = plt.subplots(figsize=(8.2, 6))
    ax.scatter(X_2d[normal_mask, 0], X_2d[normal_mask, 1], s=10, alpha=0.28, c="#4C78A8", label="Normal")
    ax.scatter(X_2d[attack_mask, 0], X_2d[attack_mask, 1], s=16, alpha=0.75, c="#E45756", label="Attack")
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.set_title("PCA plane coloured by the held-out label (display only)")
    ax.legend(markerscale=1.8)
    finish_plot(fig, "pca_label_scatter")

    state["X_pca"] = X_pca
    state["X_2d"] = X_2d
    state["n_components"] = n_components
    return state


def step_04_kmeans(state):
    require_state(state, "X_pca", "X_2d")
    print("Step 4: K-Means")
    X_pca = state["X_pca"]
    X_2d = state["X_2d"]

    inertias = []
    silhouettes = []
    fitted_kmeans = {}
    for k in K_CANDIDATES:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels_k = model.fit_predict(X_pca)
        inertias.append(model.inertia_)
        silhouettes.append(safe_silhouette(X_pca, labels_k))
        fitted_kmeans[k] = (model, labels_k)

    best_k = K_CANDIDATES[int(np.nanargmax(silhouettes))]
    kmeans, kmeans_labels = fitted_kmeans[best_k]
    print(f"Groups: {best_k}")
    print(f"Score: {max(silhouettes):.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(K_CANDIDATES, inertias, marker="o", color="#4C78A8", label="Inertia")
    axes[0].axvline(best_k, color="black", linestyle=":", label=f"Selected k = {best_k}")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].set_title("K-Means elbow")
    axes[0].legend()
    axes[1].plot(K_CANDIDATES, silhouettes, marker="o", color="#F58518", label="Silhouette")
    axes[1].axvline(best_k, color="black", linestyle=":", label=f"Selected k = {best_k}")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Silhouette score")
    axes[1].set_title("K-Means silhouette")
    axes[1].legend()
    finish_plot(fig, "kmeans_elbow_silhouette")

    kmeans_centers_2d = kmeans.cluster_centers_[:, :2] if X_pca.shape[1] > 1 else np.column_stack(
        [kmeans.cluster_centers_[:, 0], np.zeros(best_k)]
    )
    plot_clusters(
        X_2d, kmeans_labels,
        title=f"K-Means clusters on the PCA plane (k = {best_k})",
        centers_2d=kmeans_centers_2d,
    )

    results = state.get("results", {})
    results["K-Means"] = {
        "labels": kmeans_labels,
        "detail": f"k={best_k}, highest silhouette",
        "n_clusters": int(len(np.unique(kmeans_labels))),
    }
    state["best_k"] = best_k
    state["results"] = results
    return state


def step_05_agglomerative(state):
    require_state(state, "X_pca", "X_2d", "best_k", "results")
    print("Step 5: Agglomerative")
    X_pca = state["X_pca"]
    X_2d = state["X_2d"]
    best_k = state["best_k"]
    results = state["results"]

    dendro_idx = sample_indices(len(X_pca), DENDROGRAM_SAMPLE, RANDOM_STATE)
    Z = linkage(X_pca[dendro_idx], method="ward")
    fig, ax = plt.subplots(figsize=(11, 4.8))
    dendrogram(
        Z, ax=ax, truncate_mode="lastp", p=20, leaf_rotation=90, color_threshold=0.7 * max(Z[:, 2]),
    )
    ax.set_xlabel("Connection (or merged group size, because the tree is truncated)")
    ax.set_ylabel("Ward linkage distance")
    ax.set_title(f"Dendrogram on {len(dendro_idx)} connections (truncated to the last 20 merges)")
    ax.legend(handles=[plt.Line2D([0], [0], color="black", label="Merge height")], loc="upper right")
    finish_plot(fig, "dendrogram")

    link_idx = sample_indices(len(X_pca), LINKAGE_COMPARE_SAMPLE, RANDOM_STATE + 1)
    X_link = X_pca[link_idx]
    linkage_names = ["ward", "average", "complete"]
    linkage_scores = {}

    def smallest_cluster(labels):
        _, counts = np.unique(labels, return_counts=True)
        return int(counts.min())

    usable = {}
    for name in linkage_names:
        labels_link = fit_agglomerative(X_link, n_clusters=best_k, linkage_name=name)
        smallest = smallest_cluster(labels_link)
        linkage_scores[name] = safe_silhouette(X_link, labels_link)
        floor = max(20, int(0.02 * len(labels_link)))
        if smallest >= floor and np.isfinite(linkage_scores[name]):
            usable[name] = linkage_scores[name]

    if usable:
        best_linkage = max(usable, key=usable.get)
    else:
        best_linkage = "ward"

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(list(linkage_scores.keys()), list(linkage_scores.values()), color=["#4C78A8", "#F58518", "#54A24B"], label="Silhouette")
    ax.set_xlabel("Linkage")
    ax.set_ylabel("Silhouette on the comparison sample")
    ax.set_title(f"Linkage comparison at k = {best_k}")
    ax.legend()
    finish_plot(fig, "linkage_comparison")

    n_agg = min(len(X_pca), AGGLOMERATIVE_MAX_ROWS)
    if n_agg < len(X_pca):
        agg_index = sample_indices(len(X_pca), n_agg, RANDOM_STATE + 2)
    else:
        agg_index = np.arange(len(X_pca))

    X_agg = X_pca[agg_index]
    agg_labels = fit_agglomerative(X_agg, n_clusters=best_k, linkage_name=best_linkage)
    final_floor = max(20, int(0.02 * len(X_agg)))
    if smallest_cluster(agg_labels) < final_floor and best_linkage != "ward":
        best_linkage = "ward"
        agg_labels = fit_agglomerative(X_agg, n_clusters=best_k, linkage_name=best_linkage)
    print(f"Groups: {best_k}")
    print(f"Rows used: {len(agg_index):,}")

    agg_centers = np.vstack([X_agg[agg_labels == lab].mean(axis=0) for lab in np.unique(agg_labels)])
    agg_centers_2d = agg_centers[:, :2] if X_agg.shape[1] > 1 else np.column_stack(
        [agg_centers[:, 0], np.zeros(len(agg_centers))]
    )
    plot_clusters(
        X_2d[agg_index], agg_labels,
        title=f"Agglomerative clusters on the PCA plane ({best_linkage}, k = {best_k})",
        centers_2d=agg_centers_2d,
    )

    results["Agglomerative"] = {
        "labels": agg_labels,
        "detail": f"{best_linkage}, k={best_k}, rows={len(agg_index)}",
        "n_clusters": int(len(np.unique(agg_labels))),
        "row_index": agg_index,
    }
    state["results"] = results
    return state


def step_06_gmm(state):
    require_state(state, "X_pca", "X_2d", "results")
    print("Step 6: GMM")
    X_pca = state["X_pca"]
    X_2d = state["X_2d"]
    results = state["results"]

    aic_values = []
    bic_values = []
    gmm_by_k = {}
    for k in K_CANDIDATES:
        gmm_k = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            random_state=RANDOM_STATE,
            n_init=1,
            max_iter=200,
            reg_covar=1e-5,
        )
        gmm_k.fit(X_pca)
        aic_values.append(gmm_k.aic(X_pca))
        bic_values.append(gmm_k.bic(X_pca))
        gmm_by_k[k] = gmm_k

    best_gmm_k = K_CANDIDATES[int(np.argmin(bic_values))]
    gmm = gmm_by_k[best_gmm_k]
    gmm_labels = gmm.predict(X_pca)
    gmm_scores = -gmm.score_samples(X_pca)
    gmm_threshold = float(np.quantile(gmm_scores, 1.0 - CONTAMINATION))
    print(f"Groups: {best_gmm_k}")
    print(f"Unusual flag: {int((gmm_scores >= gmm_threshold).sum()):,} rows")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(K_CANDIDATES, aic_values, marker="o", label="AIC")
    ax.plot(K_CANDIDATES, bic_values, marker="o", label="BIC")
    ax.axvline(best_gmm_k, color="black", linestyle=":", label=f"Selected = {best_gmm_k}")
    ax.set_xlabel("Number of Gaussian components")
    ax.set_ylabel("Information criterion (lower is better)")
    ax.set_title("GMM model selection with AIC and BIC")
    ax.legend()
    finish_plot(fig, "gmm_aic_bic")

    gmm_centers_2d = gmm.means_[:, :2] if X_pca.shape[1] > 1 else np.column_stack(
        [gmm.means_[:, 0], np.zeros(best_gmm_k)]
    )
    plot_clusters(
        X_2d, gmm_labels,
        title=f"GMM hard clusters on the PCA plane ({best_gmm_k} components)",
        centers_2d=gmm_centers_2d,
    )
    plot_score_scatter(
        X_2d, gmm_scores,
        title="GMM anomaly score on the PCA plane (brighter = more unusual)",
        cbar_label="Negative log-likelihood",
    )
    plot_score_histogram(
        gmm_scores, gmm_threshold,
        title=f"GMM anomaly scores (top {CONTAMINATION:.0%} treated as unusual)",
        xlabel="Negative log-likelihood",
    )

    results["GMM"] = {
        "labels": gmm_labels,
        "scores": gmm_scores,
        "detail": f"BIC, {best_gmm_k} components, diag covariance",
        "n_clusters": int(len(np.unique(gmm_labels))),
    }
    state["results"] = results
    return state


def step_07_som(state):
    require_state(state, "X_pca", "X_2d", "results")
    print("Step 7: SOM")
    print("Training the map. Please wait.")
    X_pca = state["X_pca"]
    X_2d = state["X_2d"]
    results = state["results"]

    som = MiniSom(
        SOM_ROWS,
        SOM_COLS,
        X_pca.shape[1],
        sigma=SOM_SIGMA,
        learning_rate=SOM_LEARNING_RATE,
        neighborhood_function="gaussian",
        random_seed=RANDOM_STATE,
    )
    try:
        som.pca_weights_init(X_pca)
    except Exception:
        som.random_weights_init(X_pca)

    som.train_random(X_pca, SOM_ITERATIONS, verbose=False)

    winners = np.array([som.winner(row) for row in X_pca])
    weights = som.get_weights()
    som_qe = np.linalg.norm(X_pca - weights[winners[:, 0], winners[:, 1]], axis=1)
    som_labels = winners[:, 0] * SOM_COLS + winners[:, 1]
    som_threshold = float(np.quantile(som_qe, 1.0 - CONTAMINATION))
    print(f"Unusual flag: {int((som_qe >= som_threshold).sum()):,} rows")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    u_matrix = som.distance_map().T
    hit_map = som.activation_response(X_pca).T
    u_artist = axes[0].imshow(u_matrix, cmap="bone_r", origin="lower")
    u_bar = fig.colorbar(u_artist, ax=axes[0])
    u_bar.set_label("Distance to neighbouring neurons")
    axes[0].set_xlabel("SOM column")
    axes[0].set_ylabel("SOM row")
    axes[0].set_title("U-matrix")
    hit_artist = axes[1].imshow(hit_map, cmap="Blues", origin="lower")
    hit_bar = fig.colorbar(hit_artist, ax=axes[1])
    hit_bar.set_label("Connections (hits)")
    axes[1].set_xlabel("SOM column")
    axes[1].set_ylabel("SOM row")
    axes[1].set_title("Hit map")
    finish_plot(fig, "som_umatrice_hitmap")

    plot_score_scatter(
        X_2d, som_qe,
        title="SOM quantization error on the PCA plane (brighter = more unusual)",
        cbar_label="Quantization error",
    )
    plot_score_histogram(
        som_qe, som_threshold,
        title=f"SOM quantization error (top {CONTAMINATION:.0%} treated as unusual)",
        xlabel="Distance from the winning neuron",
    )

    results["SOM"] = {
        "labels": som_labels,
        "scores": som_qe,
        "detail": f"{SOM_ROWS}x{SOM_COLS} grid, {SOM_ITERATIONS} updates",
        "n_clusters": int(len(np.unique(som_labels))),
    }
    state["results"] = results
    return state


def step_08_patterns(state):
    require_state(state, "results", "raw_numeric", "X_pca", "y_true")
    print("Step 8: Unusual groups")
    results = state["results"]
    raw_numeric = state["raw_numeric"]
    X_pca = state["X_pca"]
    y_true = state["y_true"]
    findings = {}
    profile_features = [col for col in KEY_FEATURES if col in raw_numeric.columns]

    for method in ["K-Means", "Agglomerative", "GMM"]:
        labels = results[method]["labels"]
        X_used, raw_used, _ = rows_for(method, results, X_pca, raw_numeric, y_true)
        plot_cluster_sizes(labels, title=f"{method} cluster sizes")
        means = cluster_means(raw_used, labels, profile_features)
        plot_profile_heatmap(means, title=f"{method} cluster profiles (z-scored feature means)")
        report = unusual_cluster_report(labels, raw_used, profile_features, X_used)
        suspicious_ids = report.loc[report["suspicious"], "cluster"].astype(int).tolist()
        findings[method] = suspicious_ids
        if suspicious_ids:
            ids = ", ".join(str(item) for item in suspicious_ids)
            print(f"{method}: unusual group {ids}")
        else:
            print(f"{method}: no unusual group")

    som_frame = raw_numeric[profile_features].copy()
    som_frame["neuron"] = results["SOM"]["labels"]
    som_frame["quantization_error"] = results["SOM"]["scores"]
    neuron_means = som_frame.groupby("neuron")[profile_features].mean()
    neuron_means.insert(0, "size", som_frame.groupby("neuron").size())
    neuron_means.insert(1, "mean_quantization_error", som_frame.groupby("neuron")["quantization_error"].mean())
    reliable = neuron_means[neuron_means["size"] >= 5]
    if reliable.empty:
        reliable = neuron_means
    top_neurons = reliable.sort_values("mean_quantization_error", ascending=False).head(8)
    findings["SOM"] = [int(ix) for ix in top_neurons.index[:3]]
    print("SOM: unusual map areas found.")
    state["findings"] = findings
    return state


def step_09_evaluation(state):
    require_state(state, "results", "X_pca", "raw_numeric", "y_true", "findings")
    print("Step 9: Result check")
    results = state["results"]
    X_pca = state["X_pca"]
    raw_numeric = state["raw_numeric"]
    y_true = state["y_true"]
    findings = state["findings"]

    internal_rows = []
    for method, payload in results.items():
        X_used, _, _ = rows_for(method, results, X_pca, raw_numeric, y_true)
        scores = internal_metrics(X_used, payload["labels"])
        scores.update({
            "algorithm": method,
            "clusters": payload["n_clusters"],
            "settings": payload["detail"],
        })
        internal_rows.append(scores)

    internal_df = pd.DataFrame(internal_rows).set_index("algorithm")
    internal_df = internal_df[["settings", "clusters", "silhouette", "davies_bouldin", "calinski_harabasz", "singletons_dropped"]]

    plot_df = internal_df.loc[["K-Means", "Agglomerative", "GMM"]]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    metric_specs = [
        ("silhouette", "Silhouette (higher is better)", "#4C78A8"),
        ("davies_bouldin", "Davies-Bouldin (lower is better)", "#F58518"),
        ("calinski_harabasz", "Calinski-Harabasz (higher is better)", "#54A24B"),
    ]
    for ax, (column, title, color) in zip(axes, metric_specs):
        ax.bar(plot_df.index.astype(str), plot_df[column].to_numpy(), color=color, label=column)
        ax.set_xlabel("Algorithm")
        ax.set_ylabel(column)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Internal comparison of the coarse clusterings", fontsize=14, fontweight="bold")
    finish_plot(fig, "internal_metrics")

    external_rows = []
    for method, payload in results.items():
        _, _, y_used = rows_for(method, results, X_pca, raw_numeric, y_true)
        row = external_metrics(y_used, payload["labels"])
        row["algorithm"] = method
        external_rows.append(row)
    external_df = pd.DataFrame(external_rows).set_index("algorithm")
    external_df = external_df[["ARI", "NMI", "Homogeneity", "Completeness", "V-measure", "Purity"]]

    for method in ["K-Means", "Agglomerative", "GMM"]:
        _, _, y_used = rows_for(method, results, X_pca, raw_numeric, y_true)
        plot_attack_share(
            y_used, results[method]["labels"],
            title=f"{method}: normal vs attack inside each cluster",
        )
        print(f"{method} match: {external_df.loc[method, 'ARI']:.3f}")

    detection_rows = []
    score_bundle = {}
    for method in ["GMM", "SOM"]:
        scores = results[method]["scores"]
        row = detection_scores(y_true, scores, CONTAMINATION)
        row["algorithm"] = method
        detection_rows.append(row)
        score_bundle[method] = scores
        print(f"{method}: {row['flagged']:,} unusual rows, score {row['roc_auc']:.3f}")

    detection_df = pd.DataFrame(detection_rows).set_index("algorithm")
    detection_df = detection_df[["threshold", "flagged", "precision", "recall", "f1", "roc_auc"]]

    if len(np.unique(y_true)) > 1:
        fig, ax = plt.subplots(figsize=(6.6, 5.6))
        for method, scores in score_bundle.items():
            fpr, tpr, _ = roc_curve(y_true, scores)
            auc = detection_df.loc[method, "roc_auc"]
            ax.plot(fpr, tpr, linewidth=2, label=f"{method} (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance (AUC = 0.5)")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("ROC curves of the unsupervised anomaly scores")
        ax.legend(loc="lower right")
        finish_plot(fig, "roc_curves")

    state["internal_df"] = internal_df
    state["external_df"] = external_df
    state["detection_df"] = detection_df
    return state


def step_10_conclusion(state):
    require_state(state, "internal_df", "external_df", "detection_df", "results", "y_true", "X_pca", "feature_names", "findings", "dataset_source")
    internal_df = state["internal_df"]
    external_df = state["external_df"]
    detection_df = state["detection_df"]
    results = state["results"]
    y_true = state["y_true"]
    X_pca = state["X_pca"]
    raw_numeric = state["raw_numeric"]
    feature_names = state["feature_names"]
    findings = state["findings"]
    dataset_source = state["dataset_source"]

    print("Step 10: Final result")
    coarse = ["K-Means", "Agglomerative", "GMM"]
    best_sil_name = internal_df.loc[coarse, "silhouette"].idxmax()
    best_auc_name = detection_df["roc_auc"].idxmax()
    print(f"File: {dataset_source}")
    print(f"Rows: {len(y_true):,}")
    print(f"Best grouping: {best_sil_name}")
    print(f"Best unusual score: {best_auc_name}")
    print(f"K-Means match: {external_df.loc['K-Means', 'ARI']:.3f}")

    assert X_pca.shape[0] == len(y_true) == len(results["K-Means"]["labels"]) == len(results["SOM"]["labels"])
    assert "label" not in feature_names and "difficulty" not in feature_names
    print("Check: passed. The label stayed out of the model.")
    return state


STEPS = [
    step_01_load_data,
    step_02_preprocess,
    step_03_pca,
    step_04_kmeans,
    step_05_agglomerative,
    step_06_gmm,
    step_07_som,
    step_08_patterns,
    step_09_evaluation,
    step_10_conclusion,
]
