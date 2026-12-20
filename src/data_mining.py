"""
Data Mining & Knowledge Discovery (KDD) Engine for Plant Nutrient Deficiency Analysis.

Implements:
1. Automated Feature Engineering: Extracts 17 numerical color, spectral vegetation index,
   and spatial texture attributes from foliar imagery into structured tabular records.
2. Supervised Data Mining Classifiers: Decision Tree (CART + IF-THEN rules), Random Forest,
   K-Nearest Neighbors (KNN), Gaussian Naive Bayes, and Support Vector Machine (SVM).
3. Unsupervised Data Mining: PCA dimensionality reduction, K-Means clustering (Elbow,
   Silhouette Score, Cluster Purity), and Isolation Forest outlier detection.
4. Association Rule Mining: Empirical Support, Confidence, and Lift mining on
   discretized foliar attributes.
"""

from pathlib import Path
from typing import Dict, List, Tuple, Any
import json
import time
import numpy as np
import pandas as pd
import cv2
from PIL import Image

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    silhouette_score,
)
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

BASE_DIR = Path(__file__).resolve().parent.parent
TABULAR_DATASET_PATH = BASE_DIR / "data" / "foliar_data_mining_dataset.csv"
CNN_BENCHMARK_PATH = BASE_DIR / "models" / "data_mining_cnn_benchmark.json"


def load_cnn_benchmark(path: Path = CNN_BENCHMARK_PATH) -> Dict[str, Any]:
    """Loads pre-evaluated MobileNetV2 benchmark metrics on the same 581 test images."""
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

FEATURE_COLUMNS: List[str] = [
    "mean_r",
    "mean_g",
    "mean_b",
    "std_r",
    "std_g",
    "std_b",
    "mean_hue",
    "mean_saturation",
    "mean_value",
    "excess_green_index",
    "green_yellow_ratio",
    "foliar_green_pct",
    "chlorosis_yellow_pct",
    "necrosis_brown_pct",
    "laplacian_sharpness",
    "sobel_edge_density",
    "intensity_entropy",
]


def extract_image_features(image_input: Any) -> Dict[str, float]:
    """
    Extracts 17 interpretable Data Mining features from a leaf image.
    Returns normalized numeric attributes covering RGB stats, HSV stats,
    vegetation indices, chlorosis/necrosis ratios, and spatial texture.
    """
    if isinstance(image_input, (str, Path)):
        img_pil = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img_pil = image_input.convert("RGB")
    else:
        img_pil = Image.open(image_input).convert("RGB")

    # Standardize analysis resolution for consistent tabular attribute extraction
    img_resized = img_pil.resize((224, 224), Image.Resampling.BILINEAR)
    rgb = np.asarray(img_resized, dtype=np.float32)

    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    mean_r = float(np.mean(r))
    mean_g = float(np.mean(g))
    mean_b = float(np.mean(b))
    std_r = float(np.std(r))
    std_g = float(np.std(g))
    std_b = float(np.std(b))

    # OpenCV HSV space: H in [0, 179], S in [0, 255], V in [0, 255]
    rgb_u8 = rgb.astype(np.uint8)
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    mean_hue = float(np.mean(h))
    mean_saturation = float(np.mean(s))
    mean_value = float(np.mean(v))

    # Spectral / Botanical Indices
    total_rgb = r + g + b + 1e-6
    exg = (2.0 * g - r - b) / total_rgb
    excess_green_index = float(np.mean(exg))

    total_px = float(h.size)
    # Healthy foliar green pixels (OpenCV H ~ 36..92, moderate saturation & value)
    green_mask = (h >= 36) & (h <= 92) & (s >= 35) & (v >= 35)
    # Chlorotic yellow pixels (OpenCV H ~ 16..35)
    yellow_mask = (h >= 16) & (h < 36) & (s >= 40) & (v >= 45)
    # Necrotic brown / scorch pixels (OpenCV H ~ 5..18 or dark desaturated spots)
    brown_mask = (h >= 4) & (h < 16) & (s >= 35) & (v >= 25) & (v <= 185)

    foliar_green_pct = float(np.sum(green_mask) / total_px * 100.0)
    chlorosis_yellow_pct = float(np.sum(yellow_mask) / total_px * 100.0)
    necrosis_brown_pct = float(np.sum(brown_mask) / total_px * 100.0)
    green_yellow_ratio = float((foliar_green_pct + 0.5) / (chlorosis_yellow_pct + 0.5))

    # Texture & Edge Attributes
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    laplacian_sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(gx * gx + gy * gy)
    sobel_edge_density = float(np.mean(sobel_mag))

    # Shannon Entropy of grayscale histogram
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    probs = hist / (hist.sum() + 1e-12)
    nz = probs[probs > 0]
    intensity_entropy = float(-np.sum(nz * np.log2(nz)))

    return {
        "mean_r": round(mean_r, 3),
        "mean_g": round(mean_g, 3),
        "mean_b": round(mean_b, 3),
        "std_r": round(std_r, 3),
        "std_g": round(std_g, 3),
        "std_b": round(std_b, 3),
        "mean_hue": round(mean_hue, 3),
        "mean_saturation": round(mean_saturation, 3),
        "mean_value": round(mean_value, 3),
        "excess_green_index": round(excess_green_index, 4),
        "green_yellow_ratio": round(green_yellow_ratio, 4),
        "foliar_green_pct": round(foliar_green_pct, 3),
        "chlorosis_yellow_pct": round(chlorosis_yellow_pct, 3),
        "necrosis_brown_pct": round(necrosis_brown_pct, 3),
        "laplacian_sharpness": round(laplacian_sharpness, 2),
        "sobel_edge_density": round(sobel_edge_density, 3),
        "intensity_entropy": round(intensity_entropy, 4),
    }


def build_tabular_dataset_from_folders(
    processed_dir: Path, output_csv: Path = TABULAR_DATASET_PATH
) -> pd.DataFrame:
    """
    Walks data/processed/{train,val,test}/{class_name} and builds a clean,
    structured CSV dataset ready for Data Mining algorithms.
    """
    records = []
    for split in ["train", "val", "test"]:
        split_dir = processed_dir / split
        if not split_dir.exists():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            cls_name = cls_dir.name
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                try:
                    feats = extract_image_features(img_path)
                    feats["filename"] = img_path.name
                    feats["split"] = split
                    feats["target_class"] = cls_name
                    records.append(feats)
                except Exception:
                    continue

    df = pd.DataFrame(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


def load_tabular_dataset(csv_path: Path = TABULAR_DATASET_PATH) -> pd.DataFrame:
    """Loads the structured foliar Data Mining dataset."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Tabular Data Mining dataset not found at {csv_path}")
    return pd.read_csv(csv_path)


def train_and_evaluate_dm_suite(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Trains and evaluates 5 classical Data Mining classifiers on train/test splits:
    - Decision Tree (CART)
    - Random Forest (Ensemble)
    - K-Nearest Neighbors (KNN)
    - Gaussian Naive Bayes
    - Support Vector Machine (RBF)
    Returns metrics table, fitted models, scaler, label encoder, confusion matrices,
    feature importances, and human-readable CART IF-THEN rules.
    """
    train_df = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["target_class"])
    y_test = le.transform(test_df["target_class"])
    class_names = list(le.classes_)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[FEATURE_COLUMNS].values)
    X_test = scaler.transform(test_df[FEATURE_COLUMNS].values)

    models_spec = {
        "Random Forest": ("Ensemble", RandomForestClassifier(n_estimators=160, random_state=42, n_jobs=-1)),
        "Decision Tree (CART)": ("Tree-Based", DecisionTreeClassifier(max_depth=7, min_samples_leaf=5, random_state=42)),
        "SVM (RBF Kernel)": ("Kernel", CalibratedClassifierCV(SVC(C=3.0, kernel="rbf", random_state=42), cv=3, ensemble=False)),
        "K-Nearest Neighbors (k=5)": ("Instance-Based", KNeighborsClassifier(n_neighbors=5, weights="distance")),
        "Gaussian Naive Bayes": ("Probabilistic", GaussianNB()),
    }

    results_rows = []
    fitted_models = {}
    confusion_matrices = {}

    for name, (category, clf) in models_spec.items():
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        fit_time = time.perf_counter() - t0

        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        results_rows.append({
            "Algorithm": name,
            "Category": category,
            "Test Accuracy": round(acc * 100.0, 2),
            "Macro Precision": round(prec * 100.0, 2),
            "Macro Recall": round(rec * 100.0, 2),
            "Macro F1-Score": round(f1 * 100.0, 2),
            "Train Time (s)": round(fit_time, 3),
        })
        fitted_models[name] = clf
        confusion_matrices[name] = confusion_matrix(y_test, y_pred)

    # Feature importance from Random Forest (Gini Impurity Reduction)
    rf = fitted_models["Random Forest"]
    feat_imp_df = pd.DataFrame({
        "Feature": FEATURE_COLUMNS,
        "Gini Importance": np.round(rf.feature_importances_, 4),
    }).sort_values("Gini Importance", ascending=False).reset_index(drop=True)

    # Extract readable Decision Tree Rules (top 4 levels for clarity)
    dt_rules_model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=15, random_state=42)
    dt_rules_model.fit(train_df[FEATURE_COLUMNS].values, y_train)
    tree_rules_text = export_text(
        dt_rules_model,
        feature_names=FEATURE_COLUMNS,
        class_names=class_names,
        decimals=2,
    )

    # Fit Isolation Forest for Outlier / Anomaly Detection
    plant_mask = train_df["target_class"] != "Irrelevant_Non_Plant"
    iso_forest = IsolationForest(contamination=0.08, random_state=42)
    iso_forest.fit(X_train[plant_mask])

    test_scores = iso_forest.decision_function(X_test)
    test_is_inlier = iso_forest.predict(X_test) == 1
    non_plant_mask = test_df["target_class"] == "Irrelevant_Non_Plant"
    non_plant_flagged_rate = float(np.mean(~test_is_inlier[non_plant_mask])) if np.any(non_plant_mask) else 0.0
    plant_inlier_rate = float(np.mean(test_is_inlier[~non_plant_mask])) if np.any(~non_plant_mask) else 0.0

    # Fit default PCA (2D) for visualization & live projection
    pca = PCA(n_components=2, random_state=42)
    X_all_scaled = scaler.transform(df[FEATURE_COLUMNS].values)
    pca_coords = pca.fit_transform(X_all_scaled)

    return {
        "metrics_df": pd.DataFrame(results_rows).sort_values("Test Accuracy", ascending=False).reset_index(drop=True),
        "fitted_models": fitted_models,
        "confusion_matrices": confusion_matrices,
        "class_names": class_names,
        "scaler": scaler,
        "label_encoder": le,
        "feature_importance_df": feat_imp_df,
        "decision_tree_rules": tree_rules_text,
        "isolation_forest": iso_forest,
        "outlier_stats": {
            "plant_inlier_rate": round(plant_inlier_rate * 100.0, 2),
            "non_plant_flagged_rate": round(non_plant_flagged_rate * 100.0, 2),
            "mean_plant_score": round(float(np.mean(test_scores[~non_plant_mask])), 4),
            "mean_non_plant_score": round(float(np.mean(test_scores[non_plant_mask])), 4) if np.any(non_plant_mask) else 0.0,
        },
        "pca": pca,
        "pca_coords": pca_coords,
    }


def run_kmeans_analysis(df: pd.DataFrame, scaler: StandardScaler, k: int = 5) -> Dict[str, Any]:
    """
    Runs K-Means clustering on standardized foliar features, computes Elbow
    inertias (k=2..10), Silhouette Score, and cluster-to-class purity.
    """
    X_scaled = scaler.transform(df[FEATURE_COLUMNS].values)

    inertias = []
    for k_val in range(2, 11):
        km_tmp = KMeans(n_clusters=k_val, n_init=10, random_state=42)
        km_tmp.fit(X_scaled)
        inertias.append({"k": k_val, "Inertia (SSE)": round(float(km_tmp.inertia_), 1)})

    km = KMeans(n_clusters=k, n_init=15, random_state=42)
    labels = km.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, labels, sample_size=min(1500, len(X_scaled)), random_state=42))

    # Cluster Purity = sum(max class count per cluster) / N
    contingency = pd.crosstab(pd.Series(labels, name="Cluster"), df["target_class"])
    purity = float(contingency.max(axis=1).sum() / len(df))

    return {
        "kmeans_model": km,
        "cluster_labels": labels,
        "silhouette_score": round(sil, 4),
        "cluster_purity": round(purity * 100.0, 2),
        "elbow_df": pd.DataFrame(inertias),
        "contingency_df": contingency,
    }


def mine_association_rules(
    df: pd.DataFrame,
    min_support: float = 0.02,
    min_confidence: float = 0.40,
    top_n: int = 15,
) -> pd.DataFrame:
    """
    Performs Apriori-style Association Rule Mining on discretized foliar features
    to discover interpretable rules of the form:
        {Symptom / Spectral Itemset} => {Nutrient Class}
    Computes exact Support, Confidence, and Lift over the dataset.
    """
    work = df.copy()
    n_total = float(len(work))

    # Discretize key spectral/botanical features into domain quantile bins
    items = pd.DataFrame(index=work.index)
    items["Greenness=High"] = work["excess_green_index"] >= work["excess_green_index"].quantile(0.67)
    items["Greenness=Low"] = work["excess_green_index"] <= work["excess_green_index"].quantile(0.33)
    items["Chlorosis=High"] = work["chlorosis_yellow_pct"] >= work["chlorosis_yellow_pct"].quantile(0.67)
    items["Chlorosis=Low"] = work["chlorosis_yellow_pct"] <= work["chlorosis_yellow_pct"].quantile(0.33)
    items["Necrosis=High"] = work["necrosis_brown_pct"] >= work["necrosis_brown_pct"].quantile(0.67)
    items["Saturation=Low"] = work["mean_saturation"] <= work["mean_saturation"].quantile(0.33)
    items["Saturation=High"] = work["mean_saturation"] >= work["mean_saturation"].quantile(0.67)
    items["EdgeTexture=High"] = work["sobel_edge_density"] >= work["sobel_edge_density"].quantile(0.67)
    items["Entropy=High"] = work["intensity_entropy"] >= work["intensity_entropy"].quantile(0.67)
    items["Sharpness=Low"] = work["laplacian_sharpness"] <= work["laplacian_sharpness"].quantile(0.33)

    item_names = list(items.columns)
    targets = sorted(work["target_class"].unique())

    rules = []

    # 1-item and 2-item antecedent rules => target_class
    antecedents: List[Tuple[str, ...]] = [(col,) for col in item_names]
    for i in range(len(item_names)):
        for j in range(i + 1, len(item_names)):
            # Skip contradictory pairs of the same attribute
            if item_names[i].split("=")[0] == item_names[j].split("=")[0]:
                continue
            antecedents.append((item_names[i], item_names[j]))

    for ant in antecedents:
        mask_a = items[ant[0]].values
        if len(ant) == 2:
            mask_a = mask_a & items[ant[1]].values
        sup_a = float(np.sum(mask_a)) / n_total
        if sup_a < min_support:
            continue

        for tgt in targets:
            mask_b = (work["target_class"].values == tgt)
            sup_b = float(np.sum(mask_b)) / n_total
            sup_ab = float(np.sum(mask_a & mask_b)) / n_total
            if sup_ab < min_support:
                continue

            conf = sup_ab / (sup_a + 1e-12)
            lift = conf / (sup_b + 1e-12)
            if conf >= min_confidence and lift > 1.05:
                rules.append({
                    "Antecedent (Mined Condition)": " AND ".join(ant),
                    "Consequent (Class)": tgt.replace("_", " "),
                    "Support": round(sup_ab, 4),
                    "Confidence": round(conf * 100.0, 2),
                    "Lift": round(lift, 2),
                })

    if not rules:
        return pd.DataFrame(columns=["Antecedent (Mined Condition)", "Consequent (Class)", "Support", "Confidence", "Lift"])

    rules_df = (
        pd.DataFrame(rules)
        .sort_values(["Lift", "Confidence", "Support"], ascending=[False, False, False])
        .drop_duplicates(subset=["Antecedent (Mined Condition)", "Consequent (Class)"])
        .head(top_n)
        .reset_index(drop=True)
    )
    return rules_df


def mine_single_image_profile(
    image_pil: Image.Image,
    dm_bundle: Dict[str, Any],
    kmeans_model: KMeans,
) -> Dict[str, Any]:
    """
    Extracts structured Data Mining attributes for a single uploaded image and
    returns classical classifier predictions, PCA projection, cluster ID, and
    Isolation Forest normality score.
    """
    feats = extract_image_features(image_pil)
    vec = np.array([[feats[c] for c in FEATURE_COLUMNS]], dtype=np.float64)
    vec_scaled = dm_bundle["scaler"].transform(vec)
    le = dm_bundle["label_encoder"]

    votes = []
    for model_name in ["Random Forest", "Decision Tree (CART)", "SVM (RBF Kernel)", "K-Nearest Neighbors (k=5)", "Gaussian Naive Bayes"]:
        clf = dm_bundle["fitted_models"][model_name]
        pred_idx = int(clf.predict(vec_scaled)[0])
        pred_label = str(le.inverse_transform([pred_idx])[0]).replace("_", " ")
        conf = float(np.max(clf.predict_proba(vec_scaled)[0])) if hasattr(clf, "predict_proba") else 0.0
        votes.append({
            "Classifier": model_name,
            "Prediction": pred_label,
            "Confidence": f"{conf:.1%}" if conf > 0 else "N/A",
        })

    pca_pt = dm_bundle["pca"].transform(vec_scaled)[0]
    cluster_id = int(kmeans_model.predict(vec_scaled)[0])
    anomaly_score = float(dm_bundle["isolation_forest"].decision_function(vec_scaled)[0])
    is_inlier = bool(dm_bundle["isolation_forest"].predict(vec_scaled)[0] == 1)

    return {
        "features": feats,
        "classifier_votes_df": pd.DataFrame(votes),
        "pca_x": round(float(pca_pt[0]), 3),
        "pca_y": round(float(pca_pt[1]), 3),
        "cluster_id": cluster_id,
        "anomaly_score": round(anomaly_score, 4),
        "is_inlier": is_inlier,
    }
