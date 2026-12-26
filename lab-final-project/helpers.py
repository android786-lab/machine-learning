"""Loading, preprocessing, metrics, and plots for the anomaly-detection lab."""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    completeness_score,
    davies_bouldin_score,
    f1_score,
    homogeneity_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.preprocessing import StandardScaler

from config import (
    CATEGORICAL_FEATURES,
    CONTAMINATION,
    DATA_DIR,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    SILHOUETTE_SAMPLE,
    SMALL_CLUSTER_PERCENT,
)
from runtime import finish_plot

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titleweight"] = "bold"


def resolve_data_dir():
    """Find the project data folder, even if VS Code starts in another directory."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


def list_dataset_files(data_dir):
    """Prefer the official training file, then any other KDD-like text or csv."""
    preferred = [
        "KDDTrain+.txt", "KDDTrain+.csv",
        "KDDTrain+_20Percent.txt", "KDDTrain+_20Percent.csv",
        "KDDTrain.txt", "KDDTrain.csv",
        "KDDTest+.txt", "KDDTest+.csv",
        "KDDTest.txt", "KDDTest.csv",
    ]
    found = []
    for name in preferred:
        path = data_dir / name
        if path.is_file():
            found.append(path)
    seen = {path.resolve() for path in found}
    extras = []
    if data_dir.exists():
        for path in sorted(data_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".csv", ".txt"}:
                continue
            if path.resolve() in seen or path.name.lower().startswith("readme"):
                continue
            extras.append(path)
    return found + extras


def read_nsl_kdd(path):
    """Read an NSL-KDD file with or without a header row.

    Official files are comma-separated and have no header:
    41 features + label + difficulty. A 42-column file (no difficulty) is accepted.
    """
    peek = pd.read_csv(path, header=None, nrows=3, encoding="utf-8-sig")
    n_cols = peek.shape[1]
    first_cell = str(peek.iloc[0, 0]).strip().lower()
    has_header = first_cell in {"duration", "protocol_type"}

    if has_header:
        frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        frame.columns = [str(col).strip().lower() for col in frame.columns]
        frame = frame.rename(columns={
            "class": "label",
            "attack": "label",
            "labels": "label",
            "difficulty_level": "difficulty",
            "level": "difficulty",
        })
    else:
        if n_cols == 43:
            names = FEATURE_COLUMNS + ["label", "difficulty"]
        elif n_cols == 42:
            names = FEATURE_COLUMNS + ["label"]
        else:
            raise ValueError(
                f"Expected 42 or 43 columns, found {n_cols}. "
                "Use KDDTrain+.txt, or a csv whose first column is duration."
            )
        frame = pd.read_csv(path, header=None, names=names, encoding="utf-8-sig", low_memory=False)

    missing = [col for col in FEATURE_COLUMNS + ["label"] if col not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing[:6]}")
    return frame


def generate_synthetic_traffic(n_samples, anomaly_rate, random_state):
    """Build a stand-in dataset with the same columns as NSL-KDD.

    Normal traffic has three everyday patterns (web, DNS, mail). About
    `anomaly_rate` of the rows are unusual: a SYN-flood style pattern
    (many connections, high SYN error, almost no response bytes) and a
    port-scan style pattern (many rejected connections, high REJ rate).
    The label column exists so the evaluation section has an answer key.
    """
    rng = np.random.default_rng(random_state)
    n_anom = int(round(n_samples * anomaly_rate))
    n_anom = min(max(n_anom, 2), n_samples // 2)
    n_norm = n_samples - n_anom
    n_neptune = max(1, int(round(n_anom * 0.60)))
    n_sweep = n_anom - n_neptune
    if n_sweep < 1:
        n_sweep = 1
        n_neptune = n_anom - 1

    counts = {
        "http": int(round(n_norm * 0.60)),
        "dns": int(round(n_norm * 0.25)),
    }
    counts["smtp"] = n_norm - counts["http"] - counts["dns"]
    counts["neptune"] = n_neptune
    counts["portsweep"] = n_sweep
    counts["http"] += n_samples - sum(counts.values())
    if min(counts.values()) < 1:
        raise ValueError(f"SAMPLE_SIZE is too small for the traffic mix: {counts}")

    kinds = np.concatenate([
        np.full(count, name, dtype=object) for name, count in counts.items()
    ])
    kinds = kinds[rng.permutation(n_samples)]
    idx = {name: np.flatnonzero(kinds == name) for name in counts}

    def draw(kind_arrays):
        out = np.empty(n_samples, dtype=float)
        for kind, values in kind_arrays.items():
            if len(values) != len(idx[kind]):
                raise ValueError(f"{kind} produced {len(values)} values for {len(idx[kind])} rows")
            out[idx[kind]] = values
        return out

    def rare_spikes(probability, maximum):
        out = np.zeros(n_samples, dtype=float)
        for kind, rows in idx.items():
            hits = rng.random(len(rows)) < probability.get(kind, 0.0)
            n_hits = int(hits.sum())
            if n_hits:
                out[rows[hits]] = rng.integers(1, maximum + 1, n_hits)
        return out

    duration = draw({
        "http": rng.exponential(2.0, counts["http"]),
        "dns": rng.exponential(0.08, counts["dns"]),
        "smtp": rng.exponential(1.4, counts["smtp"]),
        "neptune": np.zeros(counts["neptune"]),
        "portsweep": rng.exponential(0.15, counts["portsweep"]),
    })
    src_bytes = draw({
        "http": rng.lognormal(6.2, 0.7, counts["http"]),
        "dns": rng.lognormal(3.8, 0.35, counts["dns"]),
        "smtp": rng.lognormal(7.2, 0.6, counts["smtp"]),
        "neptune": rng.uniform(0, 30, counts["neptune"]),
        "portsweep": rng.uniform(0, 60, counts["portsweep"]),
    })
    dst_bytes = draw({
        "http": rng.lognormal(7.6, 0.8, counts["http"]),
        "dns": rng.lognormal(4.4, 0.4, counts["dns"]),
        "smtp": rng.lognormal(6.4, 0.55, counts["smtp"]),
        "neptune": np.zeros(counts["neptune"]),
        "portsweep": rng.uniform(0, 15, counts["portsweep"]),
    })
    count = draw({
        "http": rng.poisson(6, counts["http"]),
        "dns": rng.poisson(16, counts["dns"]),
        "smtp": rng.poisson(4, counts["smtp"]),
        "neptune": rng.poisson(190, counts["neptune"]),
        "portsweep": rng.poisson(70, counts["portsweep"]),
    })
    srv_count = draw({
        "http": rng.poisson(6, counts["http"]),
        "dns": rng.poisson(15, counts["dns"]),
        "smtp": rng.poisson(3, counts["smtp"]),
        "neptune": rng.poisson(10, counts["neptune"]),
        "portsweep": rng.poisson(2, counts["portsweep"]),
    })
    serror_rate = np.clip(draw({
        "http": rng.beta(1.2, 40, counts["http"]),
        "dns": rng.beta(1.1, 45, counts["dns"]),
        "smtp": rng.beta(1.3, 30, counts["smtp"]),
        "neptune": rng.beta(18, 1.6, counts["neptune"]),
        "portsweep": rng.beta(2.0, 6.0, counts["portsweep"]),
    }), 0, 1)
    rerror_rate = np.clip(draw({
        "http": rng.beta(1.2, 35, counts["http"]),
        "dns": rng.beta(1.1, 40, counts["dns"]),
        "smtp": rng.beta(1.4, 25, counts["smtp"]),
        "neptune": rng.beta(1.5, 20, counts["neptune"]),
        "portsweep": rng.beta(14, 1.8, counts["portsweep"]),
    }), 0, 1)
    same_srv_rate = np.clip(draw({
        "http": rng.beta(18, 2, counts["http"]),
        "dns": rng.beta(16, 2, counts["dns"]),
        "smtp": rng.beta(14, 2.5, counts["smtp"]),
        "neptune": rng.beta(3, 4, counts["neptune"]),
        "portsweep": rng.beta(1.5, 8, counts["portsweep"]),
    }), 0, 1)
    diff_srv_rate = np.clip(1 - same_srv_rate + rng.normal(0, 0.02, n_samples), 0, 1)
    srv_diff_host_rate = np.clip(draw({
        "http": rng.beta(2, 8, counts["http"]),
        "dns": rng.beta(4, 6, counts["dns"]),
        "smtp": rng.beta(2, 10, counts["smtp"]),
        "neptune": rng.beta(2, 10, counts["neptune"]),
        "portsweep": rng.beta(8, 2, counts["portsweep"]),
    }), 0, 1)
    dst_host_count = np.clip(draw({
        "http": rng.normal(140, 30, counts["http"]),
        "dns": rng.normal(220, 20, counts["dns"]),
        "smtp": rng.normal(90, 25, counts["smtp"]),
        "neptune": rng.normal(250, 5, counts["neptune"]),
        "portsweep": rng.normal(230, 15, counts["portsweep"]),
    }), 0, 255)
    dst_host_srv_count = np.clip(draw({
        "http": rng.normal(180, 25, counts["http"]),
        "dns": rng.normal(200, 20, counts["dns"]),
        "smtp": rng.normal(70, 20, counts["smtp"]),
        "neptune": rng.normal(20, 8, counts["neptune"]),
        "portsweep": rng.normal(8, 4, counts["portsweep"]),
    }), 0, 255)
    dst_host_same_srv_rate = np.clip(draw({
        "http": rng.beta(16, 2, counts["http"]),
        "dns": rng.beta(14, 2, counts["dns"]),
        "smtp": rng.beta(10, 3, counts["smtp"]),
        "neptune": rng.beta(2, 8, counts["neptune"]),
        "portsweep": rng.beta(1.4, 8, counts["portsweep"]),
    }), 0, 1)
    dst_host_diff_srv_rate = np.clip(1 - dst_host_same_srv_rate + rng.normal(0, 0.02, n_samples), 0, 1)
    dst_host_same_src_port_rate = np.clip(draw({
        "http": rng.beta(2, 10, counts["http"]),
        "dns": rng.beta(3, 8, counts["dns"]),
        "smtp": rng.beta(2, 8, counts["smtp"]),
        "neptune": rng.beta(2, 12, counts["neptune"]),
        "portsweep": rng.beta(6, 3, counts["portsweep"]),
    }), 0, 1)
    dst_host_srv_diff_host_rate = np.clip(draw({
        "http": rng.beta(2, 12, counts["http"]),
        "dns": rng.beta(3, 8, counts["dns"]),
        "smtp": rng.beta(2, 10, counts["smtp"]),
        "neptune": rng.beta(2, 8, counts["neptune"]),
        "portsweep": rng.beta(7, 2, counts["portsweep"]),
    }), 0, 1)

    # Error rates on the same service / same host track the connection-level rates.
    srv_serror_rate = np.clip(serror_rate + rng.normal(0, 0.03, n_samples), 0, 1)
    srv_rerror_rate = np.clip(rerror_rate + rng.normal(0, 0.03, n_samples), 0, 1)
    dst_host_serror_rate = np.clip(serror_rate + rng.normal(0, 0.04, n_samples), 0, 1)
    dst_host_srv_serror_rate = np.clip(srv_serror_rate + rng.normal(0, 0.03, n_samples), 0, 1)
    dst_host_rerror_rate = np.clip(rerror_rate + rng.normal(0, 0.04, n_samples), 0, 1)
    dst_host_srv_rerror_rate = np.clip(srv_rerror_rate + rng.normal(0, 0.03, n_samples), 0, 1)

    logged_in = draw({
        "http": (rng.random(counts["http"]) < 0.86).astype(float),
        "dns": np.zeros(counts["dns"]),
        "smtp": (rng.random(counts["smtp"]) < 0.35).astype(float),
        "neptune": np.zeros(counts["neptune"]),
        "portsweep": np.zeros(counts["portsweep"]),
    })
    is_guest_login = rare_spikes(
        {"http": 0.02, "dns": 0.0, "smtp": 0.04, "neptune": 0.0, "portsweep": 0.01}, 1
    )
    # These two are constant in real NSL-KDD. Leaving them constant shows the
    # preprocessing step that drops features with no variance.
    num_outbound_cmds = np.zeros(n_samples)
    is_host_login = np.zeros(n_samples)
    land = rare_spikes(
        {"http": 0.002, "dns": 0.0, "smtp": 0.002, "neptune": 0.01, "portsweep": 0.015}, 1
    )
    wrong_fragment = rare_spikes(
        {"http": 0.002, "dns": 0.001, "smtp": 0.001, "neptune": 0.02, "portsweep": 0.01}, 3
    )
    urgent = rare_spikes(
        {"http": 0.004, "dns": 0.0, "smtp": 0.01, "neptune": 0.0, "portsweep": 0.02}, 2
    )
    hot = rare_spikes(
        {"http": 0.05, "dns": 0.0, "smtp": 0.03, "neptune": 0.01, "portsweep": 0.08}, 5
    )
    num_failed_logins = rare_spikes(
        {"http": 0.01, "dns": 0.0, "smtp": 0.03, "neptune": 0.02, "portsweep": 0.12}, 4
    )
    num_compromised = rare_spikes(
        {"http": 0.005, "dns": 0.0, "smtp": 0.01, "neptune": 0.04, "portsweep": 0.05}, 4
    )
    root_shell = rare_spikes(
        {"http": 0.002, "dns": 0.0, "smtp": 0.004, "neptune": 0.01, "portsweep": 0.03}, 1
    )
    su_attempted = rare_spikes(
        {"http": 0.002, "dns": 0.0, "smtp": 0.006, "neptune": 0.01, "portsweep": 0.02}, 2
    )
    num_root = rare_spikes(
        {"http": 0.003, "dns": 0.0, "smtp": 0.005, "neptune": 0.02, "portsweep": 0.03}, 5
    )
    num_file_creations = rare_spikes(
        {"http": 0.004, "dns": 0.0, "smtp": 0.01, "neptune": 0.01, "portsweep": 0.02}, 4
    )
    num_shells = rare_spikes(
        {"http": 0.002, "dns": 0.0, "smtp": 0.004, "neptune": 0.01, "portsweep": 0.02}, 2
    )
    num_access_files = rare_spikes(
        {"http": 0.004, "dns": 0.0, "smtp": 0.008, "neptune": 0.01, "portsweep": 0.03}, 3
    )

    protocol = np.empty(n_samples, dtype=object)
    protocol[idx["http"]] = "tcp"
    protocol[idx["dns"]] = "udp"
    protocol[idx["smtp"]] = "tcp"
    protocol[idx["neptune"]] = "tcp"
    protocol[idx["portsweep"]] = "tcp"
    icmp_n = max(1, len(idx["portsweep"]) // 10)
    protocol[idx["portsweep"][:icmp_n]] = "icmp"

    service = np.empty(n_samples, dtype=object)
    service[idx["http"]] = rng.choice(["http", "ftp_data"], size=counts["http"], p=[0.92, 0.08])
    service[idx["dns"]] = "domain_u"
    service[idx["smtp"]] = rng.choice(["smtp", "ftp"], size=counts["smtp"], p=[0.88, 0.12])
    service[idx["neptune"]] = rng.choice(["private", "other"], size=counts["neptune"], p=[0.82, 0.18])
    service[idx["portsweep"]] = rng.choice(
        ["other", "telnet", "private"], size=counts["portsweep"], p=[0.55, 0.25, 0.20]
    )

    flag = np.empty(n_samples, dtype=object)
    flag[idx["http"]] = rng.choice(["SF", "REJ", "RSTO"], size=counts["http"], p=[0.94, 0.04, 0.02])
    flag[idx["dns"]] = rng.choice(["SF", "REJ"], size=counts["dns"], p=[0.97, 0.03])
    flag[idx["smtp"]] = rng.choice(["SF", "S0", "REJ"], size=counts["smtp"], p=[0.90, 0.04, 0.06])
    flag[idx["neptune"]] = rng.choice(["S0", "REJ"], size=counts["neptune"], p=[0.93, 0.07])
    flag[idx["portsweep"]] = rng.choice(["REJ", "RSTR", "SF"], size=counts["portsweep"], p=[0.72, 0.18, 0.10])

    label = np.full(n_samples, "normal", dtype=object)
    label[idx["neptune"]] = "neptune"
    label[idx["portsweep"]] = "portsweep"

    frame = pd.DataFrame({
        "duration": duration,
        "protocol_type": protocol,
        "service": service,
        "flag": flag,
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "land": land,
        "wrong_fragment": wrong_fragment,
        "urgent": urgent,
        "hot": hot,
        "num_failed_logins": num_failed_logins,
        "logged_in": logged_in,
        "num_compromised": num_compromised,
        "root_shell": root_shell,
        "su_attempted": su_attempted,
        "num_root": num_root,
        "num_file_creations": num_file_creations,
        "num_shells": num_shells,
        "num_access_files": num_access_files,
        "num_outbound_cmds": num_outbound_cmds,
        "is_host_login": is_host_login,
        "is_guest_login": is_guest_login,
        "count": count,
        "srv_count": srv_count,
        "serror_rate": serror_rate,
        "srv_serror_rate": srv_serror_rate,
        "rerror_rate": rerror_rate,
        "srv_rerror_rate": srv_rerror_rate,
        "same_srv_rate": same_srv_rate,
        "diff_srv_rate": diff_srv_rate,
        "srv_diff_host_rate": srv_diff_host_rate,
        "dst_host_count": dst_host_count,
        "dst_host_srv_count": dst_host_srv_count,
        "dst_host_same_srv_rate": dst_host_same_srv_rate,
        "dst_host_diff_srv_rate": dst_host_diff_srv_rate,
        "dst_host_same_src_port_rate": dst_host_same_src_port_rate,
        "dst_host_srv_diff_host_rate": dst_host_srv_diff_host_rate,
        "dst_host_serror_rate": dst_host_serror_rate,
        "dst_host_srv_serror_rate": dst_host_srv_serror_rate,
        "dst_host_rerror_rate": dst_host_rerror_rate,
        "dst_host_srv_rerror_rate": dst_host_srv_rerror_rate,
        "label": label,
        "difficulty": rng.integers(0, 21, n_samples),
    })
    # Shuffle is already applied through `kinds`. Reset the index for a clean frame.
    return frame.reset_index(drop=True)


def load_traffic_data(data_dir, sample_size, random_state):
    """Load the first readable NSL-KDD file, else synthesize one."""
    for path in list_dataset_files(data_dir):
        try:
            frame = read_nsl_kdd(path)
        except Exception:
            print(f"Skipped {path.name}: file format is not valid.")
            continue
        if len(frame) > sample_size:
            frame = frame.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
            print(f"File: {path.name}")
            print(f"Rows used: {sample_size:,}")
        else:
            frame = frame.reset_index(drop=True)
            print(f"File: {path.name}")
            print(f"Rows: {len(frame):,}")
        return frame, path.name

    print("No file found in the data folder.")
    print("Using sample data instead.")
    frame = generate_synthetic_traffic(sample_size, CONTAMINATION, random_state)
    return frame, "synthetic"


def to_binary_attack(labels):
    """Map labels to 0 = normal, 1 = attack. Numeric 0 stays normal."""
    if pd.api.types.is_numeric_dtype(labels):
        return (labels.astype(float).to_numpy() != 0).astype(int)
    cleaned = labels.astype(str).str.strip().str.lower().str.rstrip(".")
    return (cleaned != "normal").astype(int).to_numpy()


def preprocess_features(frame):
    """One-hot encode categories and standardise. The label never enters this function's output.

    Returns the scaled matrix, the column names, and the original numeric
    columns (filled, unscaled) so cluster profiles stay in real units.
    """
    model_frame = frame.drop(columns=[col for col in ("label", "difficulty") if col in frame.columns])
    model_frame = model_frame.reset_index(drop=True)

    for col in CATEGORICAL_FEATURES:
        model_frame[col] = (
            model_frame[col].astype(str).str.strip().str.lower().replace({"": "unknown", "nan": "unknown"})
        )

    numeric_cols = [col for col in model_frame.columns if col not in CATEGORICAL_FEATURES]
    numeric = model_frame[numeric_cols].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    numeric = numeric.fillna(numeric.median(numeric_only=True)).fillna(0.0)

    constant_cols = [col for col in numeric.columns if numeric[col].nunique(dropna=False) <= 1]
    if constant_cols:
        numeric = numeric.drop(columns=constant_cols)

    encoded = pd.get_dummies(model_frame[CATEGORICAL_FEATURES], columns=CATEGORICAL_FEATURES)
    encoded = encoded.astype(float)
    features = pd.concat([numeric.reset_index(drop=True), encoded.reset_index(drop=True)], axis=1)
    features.columns = features.columns.astype(str)

    held_out = {"label", "difficulty"}
    leaked = held_out.intersection(features.columns)
    if leaked:
        raise RuntimeError(f"Label columns reached the feature matrix: {leaked}")

    scaler = StandardScaler()
    # Fit on features only. There is no y argument on purpose.
    X_scaled = scaler.fit_transform(features)
    if not np.isfinite(X_scaled).all():
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    print("Label removed. Features scaled.")
    return X_scaled, features.columns.tolist(), numeric.reset_index(drop=True), scaler


def sample_indices(n_rows, size, random_state):
    size = min(int(size), int(n_rows))
    rng = np.random.default_rng(random_state)
    return np.sort(rng.choice(n_rows, size=size, replace=False))


def fit_agglomerative(X, n_clusters, linkage_name):
    """Fit agglomerative clustering. Handles the sklearn metric/affinity rename."""
    common = dict(n_clusters=int(n_clusters), linkage=linkage_name)
    try:
        model = AgglomerativeClustering(metric="euclidean", **common)
    except TypeError:
        model = AgglomerativeClustering(affinity="euclidean", **common)
    return model.fit_predict(X)


def _drop_singletons(X, labels):
    labels = np.asarray(labels)
    values, counts = np.unique(labels, return_counts=True)
    keep = values[counts >= 2]
    mask = np.isin(labels, keep)
    return X[mask], labels[mask], int((~mask).sum())


def safe_silhouette(X, labels):
    """Silhouette on a reproducible subsample, ignoring clusters of size 1."""
    X_use, labels_use, _ = _drop_singletons(X, labels)
    if len(labels_use) > SILHOUETTE_SAMPLE:
        chosen = sample_indices(len(labels_use), SILHOUETTE_SAMPLE, RANDOM_STATE)
        X_use, labels_use = X_use[chosen], labels_use[chosen]
        X_use, labels_use, _ = _drop_singletons(X_use, labels_use)
    if len(labels_use) < 3 or len(np.unique(labels_use)) < 2:
        return np.nan
    try:
        return float(silhouette_score(X_use, labels_use))
    except ValueError:
        return np.nan


def internal_metrics(X, labels):
    """Silhouette (higher), Davies-Bouldin (lower), Calinski-Harabasz (higher)."""
    X_use, labels_use, dropped = _drop_singletons(X, labels)
    scores = {
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
        "singletons_dropped": dropped,
    }
    if len(labels_use) < 3 or len(np.unique(labels_use)) < 2:
        return scores
    scores["silhouette"] = safe_silhouette(X, labels)
    try:
        scores["davies_bouldin"] = float(davies_bouldin_score(X_use, labels_use))
    except ValueError:
        scores["davies_bouldin"] = np.nan
    try:
        scores["calinski_harabasz"] = float(calinski_harabasz_score(X_use, labels_use))
    except ValueError:
        scores["calinski_harabasz"] = np.nan
    return scores


def purity_score(y_true, labels):
    y_true = np.asarray(y_true).astype(int)
    labels = np.asarray(labels)
    majority = 0
    for lab in np.unique(labels):
        subset = y_true[labels == lab]
        if len(subset):
            majority += np.bincount(subset, minlength=2).max()
    return float(majority / len(y_true))


def external_metrics(y_true, labels):
    """Agreement between a clustering and the held-out binary label."""
    y_true = np.asarray(y_true).astype(int)
    labels = np.asarray(labels)
    return {
        "ARI": float(adjusted_rand_score(y_true, labels)),
        "NMI": float(normalized_mutual_info_score(y_true, labels)),
        "Homogeneity": float(homogeneity_score(y_true, labels)),
        "Completeness": float(completeness_score(y_true, labels)),
        "V-measure": float(v_measure_score(y_true, labels)),
        "Purity": float(purity_score(y_true, labels)),
    }


def composition_table(y_true, labels):
    frame = pd.DataFrame({
        "cluster": np.asarray(labels),
        "attack": np.asarray(y_true).astype(int),
    })
    grouped = frame.groupby("cluster")["attack"].agg(size="count", attack_rate="mean")
    grouped["normal_percent"] = (1 - grouped["attack_rate"]) * 100
    grouped["attack_percent"] = grouped["attack_rate"] * 100
    return grouped.sort_index()


def detection_scores(y_true, scores, contamination):
    """Precision/recall at a label-free threshold, plus threshold-free ROC-AUC."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    threshold = float(np.quantile(scores, 1.0 - contamination))
    predicted = (scores >= threshold).astype(int)
    result = {
        "threshold": threshold,
        "flagged": int(predicted.sum()),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": np.nan,
    }
    if len(np.unique(y_true)) > 1 and np.isfinite(scores).all():
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
    return result


def cluster_means(raw_numeric, labels, features):
    features = [col for col in features if col in raw_numeric.columns]
    frame = raw_numeric[features].copy()
    frame["cluster"] = np.asarray(labels)
    return frame.groupby("cluster").mean().sort_index()


def zscore_across_clusters(means):
    std = means.std(axis=0, ddof=0).replace(0, 1.0)
    return (means - means.mean(axis=0)) / std


def unusual_cluster_report(labels, raw_numeric, features, X_pca, small_percent=SMALL_CLUSTER_PERCENT):
    """Flag small clusters and clusters whose centre sits far from the cloud.

    This uses geometry only. The label is not an argument.
    """
    labels = np.asarray(labels)
    features = [col for col in features if col in raw_numeric.columns]
    n_rows = len(labels)
    global_mean = X_pca.mean(axis=0)
    rows = []
    for lab in np.unique(labels):
        mask = labels == lab
        centroid = X_pca[mask].mean(axis=0)
        distance = float(np.linalg.norm(centroid - global_mean))
        means = raw_numeric.iloc[np.flatnonzero(mask)][features].mean()
        rows.append({
            "cluster": int(lab),
            "size": int(mask.sum()),
            "percent": 100.0 * mask.sum() / n_rows,
            "distance_from_center": distance,
            **{f"mean_{col}": float(means[col]) for col in features},
        })
    report = pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)
    dist_std = float(report["distance_from_center"].std(ddof=0))
    if not np.isfinite(dist_std):
        dist_std = 0.0
    dist_cut = float(report["distance_from_center"].mean() + dist_std)
    report["suspicious"] = (report["percent"] <= small_percent) | (
        report["distance_from_center"] >= dist_cut
    )
    if bool(report["suspicious"].all()) and len(report) > 1:
        report["suspicious"] = False
        keep = report["distance_from_center"].nlargest(min(2, len(report))).index
        report.loc[keep, "suspicious"] = True
    return report


def profile_comment(means, cluster_id):
    z = zscore_across_clusters(means)
    if cluster_id not in z.index:
        # groupby may keep numpy integer labels
        matches = [ix for ix in z.index if int(ix) == int(cluster_id)]
        if not matches:
            return ""
        cluster_id = matches[0]
    ordered = z.loc[cluster_id].sort_values()
    low = ", ".join(f"{name} ({value:+.2f})" for name, value in ordered.head(2).items())
    high = ", ".join(f"{name} ({value:+.2f})" for name, value in ordered.tail(2).items())
    return f"low on {low}; high on {high}"


def plot_clusters(X_2d, labels, title, centers_2d=None):
    labels = np.asarray(labels)
    unique = np.unique(labels)
    fig, ax = plt.subplots(figsize=(8.2, 6))
    cmap = plt.get_cmap("tab10" if len(unique) <= 10 else "tab20")
    for i, lab in enumerate(unique):
        mask = labels == lab
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            s=12, alpha=0.55, color=cmap(i % cmap.N),
            label=f"Cluster {lab}",
        )
    if centers_2d is not None:
        ax.scatter(
            centers_2d[:, 0], centers_2d[:, 1],
            c="black", marker="X", s=140, linewidths=0.6, label="Centre",
        )
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.set_title(title)
    if len(unique) <= 10:
        ax.legend(markerscale=1.6, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    elif centers_2d is not None:
        ax.legend(loc="best")
    fig.tight_layout()
    finish_plot(fig, title)


def plot_score_scatter(X_2d, scores, title, cbar_label):
    fig, ax = plt.subplots(figsize=(8.2, 6))
    artist = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=scores, cmap="magma", s=12, alpha=0.75)
    colorbar = fig.colorbar(artist, ax=ax)
    colorbar.set_label(cbar_label)
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.set_title(title)
    # The colour bar is the legend for a continuous score.
    fig.tight_layout()
    finish_plot(fig, title)


def plot_score_histogram(scores, threshold, title, xlabel):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.hist(scores, bins=40, color="#4C78A8", edgecolor="white", label="Connections")
    ax.axvline(threshold, color="#E45756", linestyle="--", linewidth=2, label=f"Threshold ({threshold:.3f})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of connections")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    finish_plot(fig, title)


def plot_profile_heatmap(means, title):
    z = zscore_across_clusters(means)
    fig_w = max(9, 0.55 * z.shape[1] + 3)
    fig_h = max(3.6, 0.48 * z.shape[0] + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        z, cmap="vlag", center=0, annot=True, fmt=".2f", linewidths=0.4, ax=ax,
        cbar_kws={"label": "Z-score across clusters"},
    )
    ax.set_xlabel("Traffic feature")
    ax.set_ylabel("Cluster")
    ax.set_title(title)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    finish_plot(fig, title)


def plot_cluster_sizes(labels, title):
    counts = pd.Series(np.asarray(labels)).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(counts.index.astype(str), counts.to_numpy(), color="#4C78A8", label="Connections")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Number of connections")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    finish_plot(fig, title)


def plot_attack_share(y_true, labels, title, max_clusters=12):
    comp = composition_table(y_true, labels).sort_values("size", ascending=False)
    hidden = max(0, len(comp) - max_clusters)
    comp = comp.head(max_clusters).sort_index()
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(len(comp))
    normal = comp["normal_percent"].to_numpy()
    attack = comp["attack_percent"].to_numpy()
    ax.bar(x, normal, color="#4C78A8", label="Normal")
    ax.bar(x, attack, bottom=normal, color="#E45756", label="Attack")
    ax.set_xticks(x)
    ax.set_xticklabels([str(ix) for ix in comp.index])
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Percent of the cluster")
    ax.set_ylim(0, 100)
    ax.set_title(title if hidden == 0 else f"{title} (largest {max_clusters} clusters)")
    ax.legend()
    fig.tight_layout()
    finish_plot(fig, title)
    return composition_table(y_true, labels)


def rows_for(method, results, X_pca, raw_numeric, y_true):
    """Return the feature matrix, raw features, and held-out labels aligned with a model's rows."""
    index = results[method].get("row_index")
    if index is None:
        return X_pca, raw_numeric, y_true
    index = np.asarray(index)
    raw = raw_numeric.iloc[index].reset_index(drop=True)
    return X_pca[index], raw, y_true[index]


def describe_auc(auc):
    if pd.isna(auc):
        return "unavailable because the sample contains one class"
    if auc >= 0.90:
        return "strong ranking of attacks above normal traffic"
    if auc >= 0.75:
        return "useful ranking, with some overlap"
    if auc >= 0.60:
        return "weak ranking"
    return "almost no ranking (close to chance)"
