"""Network intrusion detection on NSL-KDD.

Binary classification: normal traffic (0) vs attack traffic (1).
Trains on KDDTrain+ and evaluates on the official KDDTest+ split,
which contains attack types not seen in training.
"""
import json
import urllib.request
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/"
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]
CATEGORICAL = ["protocol_type", "service", "flag"]


def load(name: str) -> pd.DataFrame:
    path = Path(__file__).parent / "data" / name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(BASE + name.replace("+", "%2B"), path)
    df = pd.read_csv(path, names=COLUMNS, header=None)
    df["target"] = (df["label"] != "normal").astype(int)
    return df


def main() -> None:
    train = load("KDDTrain+.txt")
    test = load("KDDTest+.txt")
    features = [c for c in COLUMNS if c not in ("label", "difficulty")]
    numeric = [c for c in features if c not in CATEGORICAL]
    preprocess = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), numeric),
    ])
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    }
    results = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocess), ("model", model)])
        pipe.fit(train[features], train["target"])
        pred = pipe.predict(test[features])
        results[name] = {
            "accuracy": round(float(accuracy_score(test["target"], pred)), 4),
            "precision_attack": round(float(precision_score(test["target"], pred)), 4),
            "recall_attack": round(float(recall_score(test["target"], pred)), 4),
            "f1_attack": round(float(f1_score(test["target"], pred)), 4),
            "confusion_matrix": confusion_matrix(test["target"], pred).tolist(),
        }
        print(name)
        print(classification_report(test["target"], pred, target_names=["normal", "attack"]))
        if name == "random_forest":
            joblib.dump(pipe, Path(__file__).parent / "intrusion_detection_model.joblib")
            encoded = pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(CATEGORICAL).tolist()
            importances = sorted(
                zip(encoded + numeric, pipe.named_steps["model"].feature_importances_),
                key=lambda x: x[1], reverse=True,
            )[:10]
            results[name]["top_features"] = [[f, round(float(v), 4)] for f, v in importances]
    # Held-out evaluation within KDDTrain+: known attack types in both splits.
    x_tr, x_te, y_tr, y_te = train_test_split(
        train[features], train["target"], test_size=0.2, random_state=42, stratify=train["target"])
    heldout = Pipeline([("prep", preprocess), ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))])
    heldout.fit(x_tr, y_tr)
    held_pred = heldout.predict(x_te)
    results["random_forest_heldout_known_attacks"] = {
        "test_rows": len(x_te),
        "accuracy": round(float(accuracy_score(y_te, held_pred)), 4),
        "precision_attack": round(float(precision_score(y_te, held_pred)), 4),
        "recall_attack": round(float(recall_score(y_te, held_pred)), 4),
        "f1_attack": round(float(f1_score(y_te, held_pred)), 4),
    }
    results["dataset"] = {"train_rows": len(train), "test_rows": len(test),
                          "train_attack_share": round(float(train["target"].mean()), 4),
                          "test_attack_share": round(float(test["target"].mean()), 4)}
    (Path(__file__).parent / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
