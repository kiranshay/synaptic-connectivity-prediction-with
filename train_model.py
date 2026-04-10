"""
Train a binary classifier for synaptic connectivity prediction.

Generates synthetic neural networks with biologically-informed connectivity
rules, extracts pairwise features, and trains GradientBoosting / RandomForest /
LogisticRegression models. Saves the best model and evaluation metrics.
"""

import os
import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score
)
from sklearn.model_selection import cross_val_score

np.random.seed(42)

# ---------------------------------------------------------------------------
# 1. Generate synthetic neural networks
# ---------------------------------------------------------------------------

# Cell-type connection-rate lambdas (distance decay constants in microns)
LAMBDA = {
    ("E", "E"): 120,
    ("E", "I"): 100,
    ("I", "E"): 90,
    ("I", "I"): 80,
}

# Base connection probabilities at zero distance (cell-type specific rates)
BASE_RATE = {
    ("E", "E"): 0.15,
    ("E", "I"): 0.25,
    ("I", "E"): 0.30,
    ("I", "I"): 0.10,
}


def generate_network(n_neurons=None):
    """Generate one synthetic neural network with 10-30 neurons."""
    if n_neurons is None:
        n_neurons = np.random.randint(10, 31)

    # Random 3D positions in a 500 um cube
    positions = np.random.rand(n_neurons, 3) * 500.0

    # Cell types: 70% excitatory, 30% inhibitory
    cell_types = np.random.choice(
        ["E", "I"], size=n_neurons, p=[0.7, 0.3]
    )

    # Morphological features
    soma_size = np.where(
        cell_types == "E",
        15 + np.random.rand(n_neurons) * 10,
        10 + np.random.rand(n_neurons) * 5,
    )
    dendritic_reach = np.where(
        cell_types == "E",
        200 + np.random.rand(n_neurons) * 150,
        100 + np.random.rand(n_neurons) * 100,
    )
    axon_length = np.where(
        cell_types == "E",
        500 + np.random.rand(n_neurons) * 300,
        300 + np.random.rand(n_neurons) * 200,
    )
    n_branch_points = np.where(
        cell_types == "E",
        (20 + np.random.rand(n_neurons) * 30).astype(int),
        (15 + np.random.rand(n_neurons) * 20).astype(int),
    )

    # Cortical depth (z-coordinate normalized to [0, 1])
    cortical_depth = positions[:, 2] / 500.0

    return {
        "n": n_neurons,
        "positions": positions,
        "cell_types": cell_types,
        "soma_size": soma_size,
        "dendritic_reach": dendritic_reach,
        "axon_length": axon_length,
        "n_branch_points": n_branch_points,
        "cortical_depth": cortical_depth,
    }


def ground_truth_connections(net):
    """Compute ground-truth connectivity following neuroscience rules."""
    n = net["n"]
    labels = np.zeros((n, n), dtype=int)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ct_pre = net["cell_types"][i]
            ct_post = net["cell_types"][j]
            pair = (ct_pre, ct_post)

            dist = np.linalg.norm(net["positions"][i] - net["positions"][j])

            # Morphological constraint: axon must reach post-synaptic soma
            if dist > net["axon_length"][i]:
                continue
            # Dendrite of post must overlap with pre axon range
            if dist > net["axon_length"][i] + net["dendritic_reach"][j]:
                continue

            # Distance-dependent probability
            lam = LAMBDA[pair]
            p_dist = np.exp(-dist / lam)

            # Scale by cell-type base rate
            p = BASE_RATE[pair] * p_dist

            # Boost slightly if dendritic spheres overlap
            overlap = (
                net["dendritic_reach"][i] + net["dendritic_reach"][j] - dist
            )
            if overlap > 0:
                p *= 1.3

            labels[i, j] = int(np.random.rand() < p)

    return labels


# ---------------------------------------------------------------------------
# 2. Extract pairwise features
# ---------------------------------------------------------------------------

def extract_pair_features(net, labels):
    """Extract features for every ordered neuron pair in a network."""
    n = net["n"]
    rows = []
    targets = []

    # Compute max distance for normalization within network
    all_dists = []
    for i in range(n):
        for j in range(n):
            if i != j:
                all_dists.append(
                    np.linalg.norm(net["positions"][i] - net["positions"][j])
                )
    max_dist = max(all_dists) if all_dists else 1.0

    for i in range(n):
        for j in range(n):
            if i == j:
                continue

            dist = np.linalg.norm(net["positions"][i] - net["positions"][j])
            norm_dist = dist / max_dist

            # Dendritic overlap score
            overlap = max(
                0.0,
                net["dendritic_reach"][i] + net["dendritic_reach"][j] - dist,
            )
            max_possible_overlap = (
                net["dendritic_reach"][i] + net["dendritic_reach"][j]
            )
            overlap_score = overlap / max_possible_overlap if max_possible_overlap > 0 else 0.0

            # Axonal reach factor
            axon_reach_factor = 1.0 if net["axon_length"][i] >= dist else (
                net["axon_length"][i] / (dist + 1e-6)
            )

            # Cell type one-hot (EE, EI, IE, II)
            ct_pre = net["cell_types"][i]
            ct_post = net["cell_types"][j]
            ee = float(ct_pre == "E" and ct_post == "E")
            ei = float(ct_pre == "E" and ct_post == "I")
            ie = float(ct_pre == "I" and ct_post == "E")
            ii = float(ct_pre == "I" and ct_post == "I")

            # Relative cortical depth difference
            depth_diff = net["cortical_depth"][i] - net["cortical_depth"][j]

            rows.append([
                norm_dist,
                overlap_score,
                axon_reach_factor,
                ee, ei, ie, ii,
                depth_diff,
            ])
            targets.append(labels[i, j])

    return np.array(rows), np.array(targets)


FEATURE_NAMES = [
    "Euclidean Distance",
    "Dendritic Overlap",
    "Axonal Reach",
    "Type: E→E",
    "Type: E→I",
    "Type: I→E",
    "Type: I→I",
    "Cortical Depth Diff",
]


# ---------------------------------------------------------------------------
# 3. Build dataset from many networks
# ---------------------------------------------------------------------------

print("Generating 200 synthetic neural networks ...")
N_NETWORKS = 200
N_TRAIN = 170  # first 170 for training, last 30 held out

all_X, all_y = [], []
network_ids = []  # which network each sample comes from

for net_idx in range(N_NETWORKS):
    net = generate_network()
    labels = ground_truth_connections(net)
    X_net, y_net = extract_pair_features(net, labels)
    all_X.append(X_net)
    all_y.append(y_net)
    network_ids.extend([net_idx] * len(y_net))

all_X = np.vstack(all_X)
all_y = np.concatenate(all_y)
network_ids = np.array(network_ids)

# Split by network (not by sample) to avoid leakage
train_mask = network_ids < N_TRAIN
test_mask = network_ids >= N_TRAIN

X_train, y_train = all_X[train_mask], all_y[train_mask]
X_test, y_test = all_X[test_mask], all_y[test_mask]

print(f"  Train samples: {len(X_train):,}  (pos rate: {y_train.mean():.3f})")
print(f"  Test  samples: {len(X_test):,}  (pos rate: {y_test.mean():.3f})")

# ---------------------------------------------------------------------------
# 4. Scale features
# ---------------------------------------------------------------------------

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# 5. Train models
# ---------------------------------------------------------------------------

print("\nTraining GradientBoosting ...")
gb = GradientBoostingClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    random_state=42,
)
gb.fit(X_train_s, y_train)

print("Training RandomForest ...")
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42,
    n_jobs=-1,
)
rf.fit(X_train_s, y_train)

print("Training LogisticRegression ...")
lr = LogisticRegression(
    max_iter=1000,
    random_state=42,
)
lr.fit(X_train_s, y_train)

# ---------------------------------------------------------------------------
# 6. Evaluate on held-out networks
# ---------------------------------------------------------------------------

def evaluate(model, X, y, name):
    proba = model.predict_proba(X)[:, 1]
    preds = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y, proba)
    prec = precision_score(y, preds, zero_division=0)
    rec = recall_score(y, preds, zero_division=0)
    f1 = f1_score(y, preds, zero_division=0)
    print(f"  {name:25s}  AUC={auc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}")
    return {"auc": auc, "precision": prec, "recall": rec, "f1": f1}


print("\n=== Held-out network evaluation ===")
gb_metrics = evaluate(gb, X_test_s, y_test, "GradientBoosting")
rf_metrics = evaluate(rf, X_test_s, y_test, "RandomForest")
lr_metrics = evaluate(lr, X_test_s, y_test, "LogisticRegression")

# Cross-val AUC on training data for model comparison chart
print("\nCross-validation AUC on training set ...")
gb_cv = cross_val_score(gb, X_train_s, y_train, cv=5, scoring="roc_auc")
rf_cv = cross_val_score(rf, X_train_s, y_train, cv=5, scoring="roc_auc")
lr_cv = cross_val_score(lr, X_train_s, y_train, cv=5, scoring="roc_auc")
print(f"  GradientBoosting CV AUC: {gb_cv.mean():.4f} +/- {gb_cv.std():.4f}")
print(f"  RandomForest     CV AUC: {rf_cv.mean():.4f} +/- {rf_cv.std():.4f}")
print(f"  LogisticRegress  CV AUC: {lr_cv.mean():.4f} +/- {lr_cv.std():.4f}")

# ---------------------------------------------------------------------------
# 7. Save artifacts
# ---------------------------------------------------------------------------

# Feature importances from GradientBoosting
importances = dict(zip(FEATURE_NAMES, gb.feature_importances_))

eval_metrics = {
    "gb": gb_metrics,
    "rf": rf_metrics,
    "lr": lr_metrics,
    "gb_cv_auc_mean": float(gb_cv.mean()),
    "gb_cv_auc_std": float(gb_cv.std()),
    "rf_cv_auc_mean": float(rf_cv.mean()),
    "rf_cv_auc_std": float(rf_cv.std()),
    "lr_cv_auc_mean": float(lr_cv.mean()),
    "lr_cv_auc_std": float(lr_cv.std()),
    "feature_importances": importances,
    "feature_names": FEATURE_NAMES,
}

out_dir = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(out_dir, exist_ok=True)

model_path = os.path.join(out_dir, "connectivity_model.pkl")
metrics_path = os.path.join(out_dir, "eval_metrics.pkl")

joblib.dump({"model": gb, "scaler": scaler}, model_path)
joblib.dump(eval_metrics, metrics_path)

print(f"\nSaved model  -> {model_path}")
print(f"Saved metrics -> {metrics_path}")
print("Done.")
