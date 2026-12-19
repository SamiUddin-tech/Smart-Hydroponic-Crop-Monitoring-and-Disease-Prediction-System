"""
hydroponic_ml_project.py
========================
Machine Learning-Based Smart Hydroponic Crop Monitoring and Disease
Prediction System for Pakistan  -  full training & evaluation pipeline.

Course    : Machine Learning for Engineers (MS Artificial Intelligence Engineering (MSAIE), NUTECH)
Student   : Muhammad Sami Uddin Rafay   |   Roll No. F26711003
Instructor: Dr. Ehsan Ullah

Run:
    python hydroponic_ml_project.py                 # everything
    python hydroponic_ml_project.py --skip-images   # sensor models only

Pipeline
    Part 1  Dataset generation (Pakistani sites, 5 crops, hourly sensors)
    Part 2  Exploratory data analysis
    Part 3  Crop-stress classification  (Decision Tree, SVM, Random Forest, XGBoost)
    Part 4  Validation on unseen conditions (leave-one-site-out, new farms)
    Part 5  Yield prediction            (Linear Regression, Random Forest, XGBoost)
    Part 6  6-hour early warning        (LSTM vs Random Forest vs Logistic Regression)
    Part 7  Leaf-disease detection      (MobileNetV2 transfer learning vs HOG+colour SVM)
    Part 8  Remedy recommendation demo and model export

Outputs are written to ./outputs/{data,figures,models,metrics.json}
"""

import argparse
import json
import os
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, XGBRegressor

import hydro_core as hc

warnings.filterwarnings("ignore")
OUT = "outputs"
FIG = os.path.join(OUT, "figures")
MOD = os.path.join(OUT, "models")
DAT = os.path.join(OUT, "data")
for d in (FIG, MOD, DAT):
    os.makedirs(d, exist_ok=True)

SEED = 42
PALETTE = ["#2d6a4f", "#e76f51", "#f4a261", "#457b9d", "#8d5a97",
           "#e9c46a", "#264653", "#bc4749", "#90be6d"]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "font.size": 9.5})
METRICS = {}


def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, f"{name}.png"), dpi=170)
    plt.close()


def short(c):
    return {"High humidity / fungal risk": "High humidity", "Nutrient deficiency (low EC)": "Low EC",
            "Nutrient excess (high EC)": "High EC"}.get(c, c)


# =============================================================================
# PART 1 - DATASET GENERATION
# =============================================================================
def part1_data():
    print("\n=== PART 1: dataset generation ===")
    t0 = time.time()
    df = hc.generate_dataset(n_cycles=240, days=40, seed=SEED, label_noise=0.02)
    print(f"Sensor dataset: {df.shape[0]:,} hourly rows, {df['cycle_id'].nunique()} growing cycles "
          f"({time.time() - t0:.1f}s)")
    # independent "new farms" set: other seed, lower fault rate (different conditions)
    df_new = hc.generate_dataset(n_cycles=60, days=40, seed=2026, label_noise=0.0, fault_scale=1.0)
    df_new["cycle_id"] += 10_000
    # per-cycle yield dataset (more cycles, shorter monitoring is not needed)
    rng = np.random.default_rng(SEED + 1)
    big = hc.generate_dataset(n_cycles=1000, days=40, seed=SEED + 7, label_noise=0.0)
    ydf = hc.cycle_summary(big, rng)
    print(f"Yield dataset: {len(ydf)} growing cycles")

    sensor_cols = ["cycle_id", "crop", "site", "start_month", "month", "day", "hour", "hour_of_day"] \
        + hc.SENSORS + ["fault", "label"]
    df[sensor_cols].to_csv(os.path.join(DAT, "hydroponic_sensor_dataset.csv.gz"), index=False,
                           float_format="%.3f", compression="gzip")
    df[sensor_cols].head(2000).to_csv(os.path.join(DAT, "hydroponic_sensor_sample_2000rows.csv"),
                                      index=False, float_format="%.3f")
    ydf.to_csv(os.path.join(DAT, "hydroponic_yield_dataset.csv"), index=False, float_format="%.4f")
    pd.DataFrame([dict(crop=k, ec_min=v["ec"][0], ec_max=v["ec"][1], ph_min=v["ph"][0], ph_max=v["ph"][1],
                       temp_min=v["temp"][0], temp_max=v["temp"][1], heat_limit=v["heat"],
                       cold_limit=v["cold"], rh_min=v["rh"][0], rh_max=v["rh"][1],
                       fungal_rh=v["fungal_rh"], min_ppfd=v["light"])
                  for k, v in hc.CROPS.items()]).to_csv(os.path.join(DAT, "crop_reference_ranges.csv"), index=False)
    METRICS["dataset"] = dict(rows=int(len(df)), cycles=int(df["cycle_id"].nunique()),
                              new_farm_rows=int(len(df_new)), yield_cycles=int(len(ydf)),
                              label_share=df["label"].value_counts(normalize=True).round(4).to_dict(),
                              fault_share=df["fault"].value_counts(normalize=True).round(4).to_dict())
    return df, df_new, ydf


# =============================================================================
# PART 2 - EXPLORATORY DATA ANALYSIS
# =============================================================================
def part2_eda(df):
    print("\n=== PART 2: EDA ===")
    # class distribution
    vc = df["label"].value_counts().reindex(hc.CLASSES)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh([short(c) for c in vc.index[::-1]], vc.values[::-1], color=PALETTE[0])
    for i, v in enumerate(vc.values[::-1]):
        ax.text(v, i, f" {v / len(df) * 100:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Hourly records")
    ax.set_title("Class distribution of the sensor dataset")
    savefig("fig01_class_distribution")

    # sensor distributions per crop
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6))
    for ax, s in zip(axes.ravel(), hc.SENSORS):
        for i, c in enumerate(hc.CROP_NAMES):
            sns.kdeplot(df.loc[df.crop == c, s].sample(4000, random_state=1), ax=ax, label=c,
                        color=PALETTE[i], lw=1.3, warn_singular=False)
        ax.set_title(f"{s} ({hc.SENSOR_UNITS[s]})")
        ax.set_ylabel("")
    axes[0, 0].legend(fontsize=7)
    savefig("fig02_sensor_distributions")

    # one example cycle
    g = df[df.cycle_id == df.loc[df.label == "Water stress", "cycle_id"].iloc[0]]
    cp = hc.CROPS[g.crop.iloc[0]]
    fig, axes = plt.subplots(5, 1, figsize=(12, 9), sharex=True)
    for ax, (s, rng_) in zip(axes, [("air_temp", cp["temp"]), ("humidity", cp["rh"]), ("ec", cp["ec"]),
                                     ("ph", cp["ph"]), ("flow_rate", (1.0, 2.0))]):
        ax.plot(g.hour / 24, g[s], lw=0.8, color="#264653")
        ax.axhspan(*rng_, color="#90be6d", alpha=0.25, label="crop optimum")
        ax.set_ylabel(s)
    lab = g.label_id.to_numpy()
    for k in range(1, len(hc.CLASSES)):
        m = lab == k
        if m.any():
            axes[-1].scatter(g.hour[m] / 24, np.full(m.sum(), -0.2), s=4, color=PALETTE[k % 9],
                             label=short(hc.CLASSES[k]))
    axes[-1].legend(ncol=9, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.45), frameon=False)
    axes[-1].set_xlabel("Day of monitoring window")
    axes[0].set_title(f"Example monitoring window: {g.crop.iloc[0]} at {g.site.iloc[0]} "
                      f"(start month {g.start_month.iloc[0]}) with detected stress labels")
    axes[0].legend(fontsize=7, loc="upper right")
    savefig("fig03_example_cycle")

    # correlation
    corr = df[hc.SENSORS].sample(30000, random_state=2).corr()
    fig, ax = plt.subplots(figsize=(6.2, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": .7})
    ax.set_title("Correlation between sensor variables")
    savefig("fig04_correlation")

    # fault -> label mapping
    ct = pd.crosstab(df.fault, df.label, normalize="index").reindex(columns=hc.CLASSES)
    ct.columns = [short(c) for c in ct.columns]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.heatmap(ct, annot=True, fmt=".2f", cmap="Greens", ax=ax, cbar=False)
    ax.set_title("Share of hours in each label for every injected fault type")
    ax.set_xlabel("")
    savefig("fig05_fault_vs_label")


# =============================================================================
# PART 3 - CROP STRESS CLASSIFICATION
# =============================================================================
def sample_rows(X, y, n, seed):
    if len(X) <= n:
        return X, y
    idx = pd.Series(y).groupby(y).apply(lambda s: s.sample(min(len(s), max(int(n * len(s) / len(y)), 400)),
                                                            random_state=seed)).index.get_level_values(1)
    return X.loc[idx], y.loc[idx]


def evaluate_clf(name, model, Xtr, ytr, Xte, yte):
    t0 = time.time()
    model.fit(Xtr, ytr)
    tt = time.time() - t0
    t0 = time.time()
    p = model.predict(Xte)
    it = (time.time() - t0) / len(Xte) * 1000
    res = dict(model=name, accuracy=accuracy_score(yte, p),
               precision_macro=precision_score(yte, p, average="macro", zero_division=0),
               recall_macro=recall_score(yte, p, average="macro", zero_division=0),
               f1_macro=f1_score(yte, p, average="macro"), f1_weighted=f1_score(yte, p, average="weighted"),
               train_s=tt, infer_ms_per_1000=it * 1000)
    print(f"  {name:28s} acc={res['accuracy']:.4f}  macroF1={res['f1_macro']:.4f}  train={tt:.1f}s")
    return res, p


def part3_classification(df):
    print("\n=== PART 3: crop-stress classification ===")
    F = hc.build_features(df)
    eng = hc.engineered_feature_names(F)
    y = F["label_id"]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
    tr, te = next(gss.split(F, y, groups=F["cycle_id"]))
    Ftr, Fte = F.iloc[tr], F.iloc[te]
    print(f"Train cycles={Ftr.cycle_id.nunique()} rows={len(Ftr):,} | Test cycles={Fte.cycle_id.nunique()} rows={len(Fte):,}")
    Xtr, ytr = sample_rows(Ftr[eng], Ftr["label_id"], 45000, SEED)
    Xte, yte = Fte[eng], Fte["label_id"]
    Xsv, ysv = sample_rows(Ftr[eng], Ftr["label_id"], 16000, SEED + 1)

    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=14, min_samples_leaf=5, class_weight="balanced", random_state=SEED),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", class_weight="balanced", random_state=SEED)),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=24, min_samples_leaf=2, max_features="sqrt",
                                                class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=250, max_depth=6, learning_rate=0.1, subsample=0.85,
                                 colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=SEED,
                                 eval_metric="mlogloss"),
    }
    results, preds = [], {}
    for name, m in models.items():
        Xa, ya = (Xsv, ysv) if name.startswith("SVM") else (Xtr, ytr)
        if name == "XGBoost":
            w = (1 / ya.value_counts(normalize=True)).reindex(ya).to_numpy()
            t0 = time.time()
            m.fit(Xa, ya, sample_weight=w / w.mean())
            tt = time.time() - t0
            p = m.predict(Xte)
            r = dict(model=name, accuracy=accuracy_score(yte, p),
                     precision_macro=precision_score(yte, p, average="macro", zero_division=0),
                     recall_macro=recall_score(yte, p, average="macro", zero_division=0),
                     f1_macro=f1_score(yte, p, average="macro"), f1_weighted=f1_score(yte, p, average="weighted"),
                     train_s=tt)
            print(f"  {name:28s} acc={r['accuracy']:.4f}  macroF1={r['f1_macro']:.4f}  train={tt:.1f}s")
        else:
            r, p = evaluate_clf(name, m, Xa, ya, Xte, yte)
        r["train_rows"] = int(len(Xa))
        results.append(r)
        preds[name] = p

    # ablation: raw instantaneous features only
    raw = hc.RAW_FEATURES
    r_raw, _ = evaluate_clf("Random Forest (raw sensors only)",
                            RandomForestClassifier(n_estimators=200, max_depth=24, min_samples_leaf=2,
                                                   class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
                            Xtr[raw] if set(raw) <= set(Xtr.columns) else Ftr.loc[Xtr.index, raw], ytr, Fte[raw], yte)
    r_raw["train_rows"] = int(len(Xtr))
    results.append(r_raw)
    res_df = pd.DataFrame(results)
    print(res_df.round(4).to_string(index=False))
    METRICS["classification"] = res_df.round(4).to_dict(orient="records")

    best_name = res_df.iloc[:4].sort_values("f1_macro", ascending=False).iloc[0]["model"]
    METRICS["classification_best"] = best_name
    best = models[best_name]
    pb = preds[best_name]
    rep = classification_report(yte, pb, labels=range(len(hc.CLASSES)), target_names=hc.CLASSES,
                                output_dict=True, zero_division=0)
    METRICS["classification_report_best"] = {k: {m: round(v, 4) for m, v in d.items()} if isinstance(d, dict) else round(d, 4)
                                             for k, d in rep.items()}
    print(classification_report(yte, pb, target_names=hc.CLASSES, digits=3, zero_division=0))

    # figures: comparison bars
    fig, ax = plt.subplots(figsize=(9, 3.8))
    sub = res_df.copy()
    x = np.arange(len(sub))
    for i, (m, col) in enumerate([("accuracy", PALETTE[0]), ("f1_macro", PALETTE[1]), ("recall_macro", PALETTE[3])]):
        b = ax.bar(x + (i - 1) * 0.26, sub[m], 0.26, label=m.replace("_", " "), color=col)
        for bb in b:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.005, f"{bb.get_height():.3f}",
                    ha="center", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" (raw sensors only)", "\n(raw sensors only)") for m in sub.model], fontsize=8)
    ax.set_ylim(0.4, 1.08)
    ax.legend(ncol=3, fontsize=8, loc="lower right")
    ax.set_title("Crop-stress classification on unseen growing cycles")
    savefig("fig06_classifier_comparison")

    # confusion matrix (best)
    cm = confusion_matrix(yte, pb, labels=range(len(hc.CLASSES)), normalize="true")
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Greens", ax=ax, cbar=False,
                xticklabels=[short(c) for c in hc.CLASSES], yticklabels=[short(c) for c in hc.CLASSES])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Normalised confusion matrix - {best_name}")
    plt.xticks(rotation=40, ha="right")
    savefig("fig07_confusion_matrix_best")
    cm_counts = confusion_matrix(yte, pb, labels=range(len(hc.CLASSES)))
    METRICS["confusion_matrix_best_counts"] = cm_counts.tolist()

    # confusion matrix second model for comparison
    other = [m for m in ["Random Forest", "XGBoost"] if m != best_name][0]
    cm2 = confusion_matrix(yte, preds[other], labels=range(len(hc.CLASSES)), normalize="true")
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    sns.heatmap(cm2, annot=True, fmt=".2f", cmap="Blues", ax=ax, cbar=False,
                xticklabels=[short(c) for c in hc.CLASSES], yticklabels=[short(c) for c in hc.CLASSES])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Normalised confusion matrix - {other}")
    plt.xticks(rotation=40, ha="right")
    savefig("fig08_confusion_matrix_second")

    # feature importance (RF)
    rf = models["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=eng).sort_values(ascending=False).head(18)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(imp.index[::-1], imp.values[::-1], color=PALETTE[3])
    ax.set_title("Top-18 features (Random Forest impurity importance)")
    savefig("fig09_feature_importance")
    METRICS["top_features"] = imp.round(4).to_dict()

    joblib.dump(dict(model=best, features=eng, classes=hc.CLASSES, name=best_name),
                os.path.join(MOD, "stress_classifier.joblib"), compress=3)
    joblib.dump(dict(model=rf, features=eng, classes=hc.CLASSES, name="Random Forest"),
                os.path.join(MOD, "stress_classifier_rf.joblib"), compress=3)
    return F, eng, models, best_name, (Ftr, Fte)


# =============================================================================
# PART 4 - VALIDATION ON UNSEEN CONDITIONS
# =============================================================================
def part4_unseen(F, eng, models, best_name, df_new):
    print("\n=== PART 4: unseen conditions ===")
    rows = []
    for site in hc.SITE_NAMES:
        trm, tem = F.site != site, F.site == site
        Xtr, ytr = sample_rows(F.loc[trm, eng], F.loc[trm, "label_id"], 25000, SEED)
        for name in ["Random Forest", "XGBoost"]:
            if name == "Random Forest":
                m = RandomForestClassifier(n_estimators=100, max_depth=24, min_samples_leaf=2, class_weight="balanced_subsample",
                                           n_jobs=-1, random_state=SEED)
                m.fit(Xtr, ytr)
            else:
                m = XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.12, subsample=0.85,
                                  colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=SEED)
                w = (1 / ytr.value_counts(normalize=True)).reindex(ytr).to_numpy()
                m.fit(Xtr, ytr, sample_weight=w / w.mean())
            p = m.predict(F.loc[tem, eng])
            rows.append(dict(held_out_site=site, model=name, accuracy=accuracy_score(F.loc[tem, "label_id"], p),
                             f1_macro=f1_score(F.loc[tem, "label_id"], p, average="macro")))
            print(f"  hold-out {site:20s} {name:14s} acc={rows[-1]['accuracy']:.4f} F1={rows[-1]['f1_macro']:.4f}")
    loso = pd.DataFrame(rows)
    METRICS["leave_one_site_out"] = loso.round(4).to_dict(orient="records")

    # independent new farms (different seed & lower fault rate)
    Fn = hc.build_features(df_new)
    new_rows = []
    for name in ["Random Forest", "XGBoost"]:
        p = models[name].predict(Fn[eng])
        new_rows.append(dict(model=name, accuracy=accuracy_score(Fn.label_id, p),
                             f1_macro=f1_score(Fn.label_id, p, average="macro"),
                             recall_macro=recall_score(Fn.label_id, p, average="macro")))
    METRICS["new_farms_test"] = pd.DataFrame(new_rows).round(4).to_dict(orient="records")
    print(pd.DataFrame(new_rows).round(4).to_string(index=False))

    piv = loso.pivot(index="held_out_site", columns="model", values="f1_macro")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    piv.plot.bar(ax=ax, color=[PALETTE[0], PALETTE[1]], width=0.7)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Macro F1")
    ax.set_xlabel("")
    ax.set_title("Leave-one-site-out validation (site never seen in training)")
    plt.xticks(rotation=0)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=7)
    savefig("fig10_leave_one_site_out")


# =============================================================================
# PART 5 - YIELD PREDICTION
# =============================================================================
YIELD_FEATURES = ["mean_temp", "max_temp", "min_temp", "mean_rh", "mean_ph", "std_ph", "mean_ec", "std_ec",
                  "mean_level", "mean_flow", "dli", "dev_ec_mean", "dev_ph_mean", "dev_temp_mean",
                  "hours_flow_off", "hours_hot", "hours_cold", "hours_humid"] + [f"crop_{c}" for c in hc.CROP_NAMES]


def part5_yield(ydf):
    print("\n=== PART 5: yield prediction ===")
    for c in hc.CROP_NAMES:
        ydf[f"crop_{c}"] = (ydf.crop == c).astype(int)
    X, y = ydf[YIELD_FEATURES], ydf["relative_yield"]
    models = {"Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
              "Random Forest": RandomForestRegressor(n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
              "XGBoost": XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.04, subsample=0.85,
                                      colsample_bytree=0.85, n_jobs=-1, random_state=SEED)}
    kf = KFold(5, shuffle=True, random_state=SEED)
    rows, oof = [], {}
    for name, m in models.items():
        pred = np.zeros(len(y))
        for tr, te in kf.split(X):
            m.fit(X.iloc[tr], y.iloc[tr])
            pred[te] = m.predict(X.iloc[te])
        oof[name] = pred
        # leave-one-site-out
        gk = GroupKFold(n_splits=5)
        pl = np.zeros(len(y))
        for tr, te in gk.split(X, y, groups=ydf.site):
            m.fit(X.iloc[tr], y.iloc[tr])
            pl[te] = m.predict(X.iloc[te])
        rows.append(dict(model=name, rmse=mean_squared_error(y, pred) ** 0.5, mae=mean_absolute_error(y, pred),
                         r2=r2_score(y, pred), rmse_loso=mean_squared_error(y, pl) ** 0.5,
                         mae_loso=mean_absolute_error(y, pl), r2_loso=r2_score(y, pl)))
        print(f"  {name:18s} RMSE={rows[-1]['rmse']:.2f}  MAE={rows[-1]['mae']:.2f}  R2={rows[-1]['r2']:.3f}"
              f" | site-out RMSE={rows[-1]['rmse_loso']:.2f} R2={rows[-1]['r2_loso']:.3f}")
    res = pd.DataFrame(rows)
    METRICS["yield"] = res.round(4).to_dict(orient="records")
    # kg/m2 error for best
    best = res.sort_values("rmse").iloc[0]["model"]
    pot = ydf.crop.map(lambda c: hc.CROPS[c]["potential_kg_m2"])
    METRICS["yield_best"] = best
    METRICS["yield_best_mae_kg_m2"] = round(float(mean_absolute_error(ydf.yield_kg_m2, oof[best] / 100 * pot)), 4)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    for ax, (name, p) in zip(axes, oof.items()):
        ax.scatter(y, p, s=6, alpha=0.45, color=PALETTE[3])
        ax.plot([0, 100], [0, 100], "k--", lw=1)
        r = res.set_index("model").loc[name]
        ax.set_title(f"{name}\nRMSE {r.rmse:.2f} | MAE {r.mae:.2f} | R² {r.r2:.3f}")
        ax.set_xlabel("Actual relative yield (%)")
    axes[0].set_ylabel("Predicted (5-fold CV)")
    savefig("fig11_yield_pred_vs_actual")

    m = models[best]
    m.fit(X, y)
    joblib.dump(dict(model=m, features=YIELD_FEATURES, name=best), os.path.join(MOD, "yield_model.joblib"), compress=3)
    if best != "Linear Regression":
        imp = pd.Series(models["Random Forest"].fit(X, y).feature_importances_, index=YIELD_FEATURES).sort_values().tail(12)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.barh(imp.index, imp.values, color=PALETTE[0])
        ax.set_title("Yield model: most important cycle features (RF)")
        savefig("fig12_yield_importance")


# =============================================================================
# PART 6 - 6-HOUR EARLY WARNING (time series)
# =============================================================================
def make_sequences(F, cycles, per_cycle, seed, L=24, H=6):
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for cid in cycles:
        g = F[F.cycle_id == cid]
        A = hc.seq_matrix(g)
        lab = g.label_id.to_numpy()
        ok = np.where((lab == 0))[0]
        ok = ok[(ok >= L) & (ok < len(lab) - H)]
        if len(ok) == 0:
            continue
        fut = np.array([(lab[t + 1:t + 1 + H] != 0).any() for t in ok])
        pos, neg = ok[fut], ok[~fut]
        k = per_cycle // 2
        pick = np.concatenate([rng.choice(pos, min(len(pos), k), replace=False) if len(pos) else [],
                               rng.choice(neg, min(len(neg), k), replace=False)]).astype(int)
        for t in pick:
            Xs.append(A[t - L + 1:t + 1])
            ys.append(int((lab[t + 1:t + 1 + H] != 0).any()))
    return np.stack(Xs), np.array(ys)


flat = hc.flat_seq


def part6_early_warning(F, splits):
    print("\n=== PART 6: 6-hour early warning ===")
    import tensorflow as tf
    tf.random.set_seed(SEED)
    Ftr, Fte = splits
    Xtr, ytr = make_sequences(F, Ftr.cycle_id.unique(), 60, SEED)
    Xte, yte = make_sequences(F, Fte.cycle_id.unique(), 60, SEED + 1)
    print(f"  sequences train={Xtr.shape}, test={Xte.shape}, positive share={ytr.mean():.2f}")
    res = []
    lr = LogisticRegression(max_iter=2000).fit(flat(Xtr), ytr)
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED).fit(flat(Xtr), ytr)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=Xtr.shape[1:]),
        tf.keras.layers.LSTM(48, return_sequences=True),
        tf.keras.layers.LSTM(24),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")])
    model.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(name="auc")])
    t0 = time.time()
    hist = model.fit(Xtr, ytr, validation_split=0.15, epochs=80, batch_size=128, verbose=0,
                     callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True,
                                                                 monitor="val_auc", mode="max")])
    lstm_t = time.time() - t0
    probs = {"Logistic Regression": lr.predict_proba(flat(Xte))[:, 1],
             "Random Forest": rf.predict_proba(flat(Xte))[:, 1],
             "LSTM": model.predict(Xte, verbose=0).ravel()}
    for name, pr in probs.items():
        p = (pr >= 0.5).astype(int)
        res.append(dict(model=name, auc=roc_auc_score(yte, pr), accuracy=accuracy_score(yte, p),
                        precision=precision_score(yte, p), recall=recall_score(yte, p), f1=f1_score(yte, p)))
        print(f"  {name:20s} AUC={res[-1]['auc']:.4f} F1={res[-1]['f1']:.4f} recall={res[-1]['recall']:.4f}")
    r = pd.DataFrame(res)
    METRICS["early_warning"] = r.round(4).to_dict(orient="records")
    METRICS["early_warning_info"] = dict(train_sequences=int(len(Xtr)), test_sequences=int(len(Xte)),
                                         window_h=24, horizon_h=6, lstm_epochs=len(hist.history["loss"]),
                                         lstm_train_s=round(lstm_t, 1))
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for i, (name, pr) in enumerate(probs.items()):
        fpr, tpr, _ = roc_curve(yte, pr)
        axes[0].plot(fpr, tpr, color=PALETTE[[3, 0, 1][i]], lw=1.6, label=f"{name} (AUC {roc_auc_score(yte, pr):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC - stress onset within the next 6 h")
    axes[0].legend(fontsize=8)
    axes[1].plot(hist.history["auc"], label="train AUC", color=PALETTE[0])
    axes[1].plot(hist.history["val_auc"], label="validation AUC", color=PALETTE[1])
    axes[1].set_xlabel("Epoch")
    axes[1].set_title("LSTM training curve")
    axes[1].legend(fontsize=8)
    savefig("fig13_early_warning")
    model.save(os.path.join(MOD, "early_warning_lstm.keras"))
    joblib.dump(rf, os.path.join(MOD, "early_warning_rf.joblib"), compress=3)


# =============================================================================
# PART 7 - LEAF DISEASE DETECTION (images)
# =============================================================================
def load_leaf_images(root, size=160, per_class=360):
    import cv2
    X, y, paths = [], [], []
    for ci, c in enumerate(hc.DISEASE_CLASSES):
        d = os.path.join(root, c)
        files = sorted(os.listdir(d))[:per_class]
        for f in files:
            im = cv2.imread(os.path.join(d, f))
            if im is None:
                continue
            im = cv2.cvtColor(cv2.resize(im, (size, size)), cv2.COLOR_BGR2RGB)
            X.append(im)
            y.append(ci)
            paths.append(os.path.join(c, f))
    return np.stack(X), np.array(y), paths


def handcrafted(X):
    import cv2
    from skimage.feature import hog
    feats = []
    for im in X:
        hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
        h = [cv2.calcHist([hsv], [i], None, [24], [0, 180 if i == 0 else 256]).ravel() for i in range(3)]
        g = cv2.cvtColor(cv2.resize(im, (96, 96)), cv2.COLOR_RGB2GRAY)
        hg = hog(g, orientations=9, pixels_per_cell=(12, 12), cells_per_block=(2, 2))
        v = np.concatenate([np.concatenate(h) / (im.shape[0] * im.shape[1]), hg])
        feats.append(v)
    return np.array(feats, dtype=np.float32)


def part7_disease(img_root, weights_path=None):
    print("\n=== PART 7: leaf disease detection ===")
    import tensorflow as tf
    from sklearn.model_selection import train_test_split
    tf.random.set_seed(SEED)
    X, y, paths = load_leaf_images(img_root)
    print(f"  images: {X.shape}, classes: {len(hc.DISEASE_CLASSES)}")
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    tr, va = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=SEED)
    res = []

    # (a) classical baseline: colour histogram + HOG -> SVM
    t0 = time.time()
    H = handcrafted(X)
    svm = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=False, random_state=SEED))
    svm.fit(H[np.r_[tr, va]], y[np.r_[tr, va]])
    ps = svm.predict(H[te])
    res.append(dict(model="HOG + colour histogram + SVM", accuracy=accuracy_score(y[te], ps),
                    f1_macro=f1_score(y[te], ps, average="macro"), train_s=time.time() - t0))
    print(f"  SVM baseline acc={res[-1]['accuracy']:.4f}")

    # (b) MobileNetV2 transfer learning (ImageNet weights), light augmentation
    base = tf.keras.applications.MobileNetV2(input_shape=(160, 160, 3), include_top=False,
                                             weights=weights_path if weights_path else "imagenet")
    base.trainable = False
    aug = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal_and_vertical"),
                               tf.keras.layers.RandomRotation(0.08), tf.keras.layers.RandomZoom(0.1)])
    inp = tf.keras.Input((160, 160, 3))
    x = aug(inp)
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(x)   # MobileNetV2 preprocessing: [0,255] -> [-1,1]
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    out = tf.keras.layers.Dense(len(hc.DISEASE_CLASSES), activation="softmax")(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    t0 = time.time()
    h1 = model.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=10, batch_size=32, verbose=2)
    # fine-tune top layers
    base.trainable = True
    for layer in base.layers[:-40]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    cb = [tf.keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", factor=0.5, patience=2, min_lr=1e-6),
          tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)]
    h2 = model.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=14, batch_size=32, verbose=2, callbacks=cb)
    tt = time.time() - t0
    pr = model.predict(X[te], verbose=0)
    pm = pr.argmax(1)
    res.append(dict(model="MobileNetV2 (transfer learning)", accuracy=accuracy_score(y[te], pm),
                    f1_macro=f1_score(y[te], pm, average="macro"), train_s=tt))
    print(f"  MobileNetV2 acc={res[-1]['accuracy']:.4f}")
    METRICS["disease"] = pd.DataFrame(res).round(4).to_dict(orient="records")
    METRICS["disease_info"] = dict(images=int(len(y)), train=int(len(tr)), val=int(len(va)), test=int(len(te)),
                                   classes=hc.DISEASE_CLASSES, image_size=160)
    names = [hc.DISEASE_INFO[c][0].split(" (")[0] for c in hc.DISEASE_CLASSES]
    rep = classification_report(y[te], pm, target_names=names, output_dict=True, zero_division=0)
    METRICS["disease_report_mobilenet"] = {k: {m: round(v, 4) for m, v in d.items()} if isinstance(d, dict) else round(d, 4)
                                           for k, d in rep.items()}

    cm = confusion_matrix(y[te], pm, normalize="true")
    fig, ax = plt.subplots(figsize=(7, 5.6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Greens", cbar=False, ax=ax, xticklabels=names, yticklabels=names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Leaf disease - MobileNetV2 confusion matrix (test set)")
    plt.xticks(rotation=35, ha="right")
    savefig("fig14_disease_confusion")

    acc = h1.history["accuracy"] + h2.history["accuracy"]
    vacc = h1.history["val_accuracy"] + h2.history["val_accuracy"]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(range(1, len(acc) + 1), acc, "o-", ms=3, label="train", color=PALETTE[0])
    ax.plot(range(1, len(acc) + 1), vacc, "o-", ms=3, label="validation", color=PALETTE[1])
    ax.axvline(len(h1.history["accuracy"]) + 0.5, ls="--", color="grey", lw=0.8)
    ax.text(len(h1.history["accuracy"]) + 0.7, min(acc) + 0.02, "fine-tuning", fontsize=8, color="grey")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("MobileNetV2 training history")
    ax.legend()
    savefig("fig15_disease_training")

    # sample predictions grid
    rng = np.random.default_rng(3)
    pick = rng.choice(te, 10, replace=False)
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.4))
    for ax, i in zip(axes.ravel(), pick):
        ax.imshow(X[i])
        ok = pm[list(te).index(i)] == y[i]
        ax.set_title(f"True: {names[y[i]]}\nPred: {names[pm[list(te).index(i)]]} "
                     f"({pr[list(te).index(i)].max() * 100:.0f}%)", fontsize=7.5, color="#2d6a4f" if ok else "#bc4749")
        ax.axis("off")
    plt.suptitle("Sample test predictions (green = correct)", fontweight="bold")
    savefig("fig16_disease_samples")

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    d = pd.DataFrame(res)
    b = ax.bar(["HOG + colour\n+ SVM", "MobileNetV2\n(transfer)"], d.accuracy, color=[PALETTE[3], PALETTE[0]], width=0.5)
    ax.bar_label(b, fmt="%.3f")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Leaf disease classifiers")
    savefig("fig17_disease_comparison")
    model.save(os.path.join(MOD, "leaf_disease_mobilenetv2.keras"))


# =============================================================================
# PART 8 - RECOMMENDATION DEMO
# =============================================================================
def part8_recommendations(F, eng):
    print("\n=== PART 8: remedy recommendations ===")
    bundle = joblib.load(os.path.join(MOD, "stress_classifier.joblib"))
    model = bundle["model"]
    rows = []
    for cls in hc.CLASSES:
        cand = F[(F.label == cls)]
        if len(cand) == 0:
            continue
        r = cand.sample(1, random_state=4).iloc[0]
        pr = model.predict_proba(r[eng].to_frame().T.astype(float))[0]
        pred = hc.CLASSES[int(pr.argmax())]
        reading = {s: r[f"{s}_r3"] if f"{s}_r3" in r else r[s] for s in hc.SENSORS}
        sev, acts, _ = hc.recommend(r.crop, reading, pred, pr.max())
        rows.append(dict(crop=r.crop, site=r.site, actual=cls, predicted=pred, confidence=round(float(pr.max()), 3),
                         severity=sev, ec=round(reading["ec"], 2), ph=round(reading["ph"], 2),
                         temp=round(reading["air_temp"], 1), rh=round(reading["humidity"], 1),
                         top_action=acts[0]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "recommendation_examples.csv"), index=False)
    METRICS["recommendation_examples"] = df.to_dict(orient="records")
    print(df[["crop", "actual", "predicted", "confidence", "top_action"]].to_string(index=False))


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-images", action="store_true")
    ap.add_argument("--img-root", default="data_ext/pv/raw/color")
    ap.add_argument("--weights", default=None, help="optional local MobileNetV2 no-top weights (.h5)")
    ap.add_argument("--only-images", action="store_true", help="run Part 7 only and merge into metrics.json")
    a = ap.parse_args()
    t0 = time.time()
    if a.only_images:
        mp = os.path.join(OUT, "metrics.json")
        if os.path.exists(mp):
            METRICS.update(json.load(open(mp)))
        part7_disease(a.img_root, a.weights)
        with open(mp, "w") as f:
            json.dump(METRICS, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        return
    df, df_new, ydf = part1_data()
    part2_eda(df)
    F, eng, models, best, splits = part3_classification(df)
    part4_unseen(F, eng, models, best, df_new)
    part5_yield(ydf)
    part6_early_warning(F, splits)
    if not a.skip_images and os.path.isdir(a.img_root):
        part7_disease(a.img_root, a.weights)
    part8_recommendations(splits[1], eng)
    # small demo streams for the dashboard (test cycles only)
    demo_ids = splits[1].groupby("crop").cycle_id.first().tolist()
    df[df.cycle_id.isin(demo_ids)][["cycle_id", "crop", "site", "start_month", "month", "day", "hour",
                                     "hour_of_day"] + hc.SENSORS + ["fault", "label"]] \
        .to_csv(os.path.join(DAT, "dashboard_demo_streams.csv"), index=False, float_format="%.3f")
    METRICS["runtime_s"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(METRICS, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nDone in {METRICS['runtime_s']} s. Results in ./{OUT}")


if __name__ == "__main__":
    main()
