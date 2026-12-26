"""Demo settings. Change SAMPLE_SIZE here if you want a larger run."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
FIGURE_DIR = PROJECT_ROOT / "figures"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
STATE_PATH = OUTPUT_DIR / "state.pkl"

RANDOM_STATE = 42
SAMPLE_SIZE = 10000
CONTAMINATION = 0.05
PCA_VARIANCE = 0.95
K_CANDIDATES = list(range(2, 9))
DENDROGRAM_SAMPLE = 250
LINKAGE_COMPARE_SAMPLE = 2000
SILHOUETTE_SAMPLE = 2500
SOM_ROWS = 15
SOM_COLS = 15
SOM_SIGMA = 2.5
SOM_LEARNING_RATE = 0.5
SOM_ITERATIONS = 12000
SMALL_CLUSTER_PERCENT = 5.0
AGGLOMERATIVE_MAX_ROWS = 4000

FEATURE_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]
KEY_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "same_srv_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_serror_rate",
]

assert len(FEATURE_COLUMNS) == 41, "NSL-KDD must expose 41 traffic features."
assert not set(CATEGORICAL_FEATURES) - set(FEATURE_COLUMNS)
