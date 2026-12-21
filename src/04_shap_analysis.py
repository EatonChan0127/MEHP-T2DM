import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

warnings.filterwarnings("ignore")

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.weight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["figure.titleweight"] = "bold"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.22
plt.rcParams["grid.linestyle"] = "-"
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"


def main() -> None:
    print("Loading data and model for SHAP analysis...")
    train = pd.read_csv("data/processed/data_train.csv")

    target_col = "label" if "label" in train.columns else train.columns[-1]
    x_train = train.drop(columns=[target_col])

    model = joblib.load("models/best_model.pkl")

    scaler = model.named_steps["scaler"]
    selector = model.named_steps["selector"]
    classifier = model.named_steps["classifier"]

    if not hasattr(classifier, "predict_proba"):
        raise ValueError("SHAP analysis requires a classifier with predict_proba().")

    mask = selector.get_support()
    kept_features = x_train.columns[mask]
    print(f"Features for SHAP ({len(kept_features)}): {list(kept_features)}")

    x_train_scaled = scaler.transform(x_train)
    x_train_selected = selector.transform(x_train_scaled)
    x_train_df = pd.DataFrame(x_train_selected, columns=kept_features)

    if x_train_df.shape[1] == 0:
        raise ValueError("SHAP analysis requires at least one selected feature.")

    print("Calculating SHAP values (KernelExplainer)...")
    background_size = min(15, len(x_train_df))
    if background_size < 1:
        raise ValueError("Cannot build SHAP background from an empty training matrix.")
    background = shap.kmeans(x_train_df, background_size)

    def predict_proba_class1(data):
        return classifier.predict_proba(data)[:, 1]

    explainer = shap.KernelExplainer(predict_proba_class1, background)
    shap_values = explainer.shap_values(x_train_df)

    if isinstance(shap_values, list):
        if len(shap_values) < 2:
            raise ValueError("SHAP returned an unexpected list of length < 2 for binary classification.")
        shap_values_class1 = shap_values[1]
    elif hasattr(shap_values, "shape") and len(shap_values.shape) == 3:
        shap_values_class1 = shap_values[:, :, 1]
    else:
        shap_values_class1 = shap_values

    shap_values_class1 = np.asarray(shap_values_class1)
    if shap_values_class1.ndim != 2:
        raise ValueError(f"Unexpected SHAP array shape: {shap_values_class1.shape}")

    os.makedirs("results", exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)

    # ---- source tables ----
    np.save("results/tables/shap_values_class1.npy", shap_values_class1)
    x_train_df.to_csv("results/tables/shap_transformed_X_train.csv", index=False)
    pd.DataFrame({"feature": kept_features}).to_csv("results/tables/shap_kept_features.csv", index=False)

    shap_matrix_df = pd.DataFrame(shap_values_class1, columns=kept_features)
    shap_matrix_df.to_csv("results/tables/plot_FG_SHAP_Matrix.csv", index=False)

    mean_abs_shap = np.abs(shap_values_class1).mean(axis=0)
    imp_df = pd.DataFrame({"feature": kept_features, "mean_abs_shap": mean_abs_shap}).sort_values(
        "mean_abs_shap", ascending=False
    )
    imp_df.to_csv("results/tables/plot_D_SHAP_Global_Importance.csv", index=False)

    x_train_df.to_csv("results/tables/plot_F_SHAP_Feature_Values.csv", index=False)

    # ---- plot 1: SHAP global importance ----
    plt.figure(figsize=(8.4, max(4.8, 0.44 * len(imp_df))))
    plt.barh(
        imp_df["feature"][::-1],
        imp_df["mean_abs_shap"][::-1],
        color="#3E7CB1",
        edgecolor="white",
        linewidth=0.8,
        height=0.72,
    )
    plt.xlabel("Mean |SHAP value|")
    plt.ylabel("")
    plt.title("SHAP Global Importance", pad=12)
    plt.grid(axis="x", alpha=0.22)
    plt.tight_layout()
    plt.savefig("results/plot_D_SHAP_Global_Importance.png", dpi=400)
    plt.savefig("results/plot_D_SHAP_Global_Importance.pdf")
    plt.close()

    # ---- plot 2: SHAP beeswarm ----
    plt.figure(figsize=(9.2, 6.2))
    shap.summary_plot(shap_values_class1, x_train_df, show=False, plot_size=None)
    plt.title("SHAP Summary (Beeswarm)", y=1.04, pad=8)
    plt.tight_layout()
    plt.savefig("results/plot_E_SHAP_Beeswarm.png", dpi=400)
    plt.savefig("results/plot_E_SHAP_Beeswarm.pdf")
    plt.close()

    print("SHAP analysis complete. Generated:")
    print(" - results/plot_D_SHAP_Global_Importance.png")
    print(" - results/plot_E_SHAP_Beeswarm.png")


if __name__ == "__main__":
    main()
