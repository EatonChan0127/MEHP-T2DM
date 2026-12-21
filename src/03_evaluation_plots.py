import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import roc_curve, auc, roc_auc_score
import os
import warnings
import time

warnings.filterwarnings('ignore')

plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['figure.titleweight'] = 'bold'


def bootstrap_auc_ci(y_true, y_score, n_bootstrap=2000, random_seed=42):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    rng = np.random.default_rng(random_seed)

    base_auc = roc_auc_score(y_true, y_score)
    auc_samples = []
    class_indices = [np.flatnonzero(y_true == label) for label in np.unique(y_true)]
    if len(class_indices) != 2 or any(len(indices) == 0 for indices in class_indices):
        raise ValueError("AUC bootstrap requires exactly two non-empty classes.")

    for _ in range(n_bootstrap):
        idx = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in class_indices
        ])
        rng.shuffle(idx)
        y_b = y_true[idx]
        auc_samples.append(roc_auc_score(y_b, y_score[idx]))

    lower = np.percentile(auc_samples, 2.5)
    upper = np.percentile(auc_samples, 97.5)
    return base_auc, lower, upper


def bootstrap_auc_diff_ci(y_true, model_score, feature_score, n_bootstrap=3000, random_seed=42):
    y_true = np.asarray(y_true)
    model_score = np.asarray(model_score)
    feature_score = np.asarray(feature_score)
    rng = np.random.default_rng(random_seed)

    model_auc = roc_auc_score(y_true, model_score)
    feature_auc = roc_auc_score(y_true, feature_score)
    base_diff = model_auc - feature_auc
    diffs = []
    class_indices = [np.flatnonzero(y_true == label) for label in np.unique(y_true)]
    if len(class_indices) != 2 or any(len(indices) == 0 for indices in class_indices):
        raise ValueError("AUC-difference bootstrap requires exactly two non-empty classes.")

    for _ in range(n_bootstrap):
        idx = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in class_indices
        ])
        rng.shuffle(idx)
        y_b = y_true[idx]
        m_auc = roc_auc_score(y_b, model_score[idx])
        f_auc = roc_auc_score(y_b, feature_score[idx])
        diffs.append(m_auc - f_auc)

    diffs = np.array(diffs)
    return {
        'model_auc_valid': model_auc,
        'feature_auc_valid': feature_auc,
        'auc_diff_model_minus_feature': base_diff,
        'auc_diff_ci_lower_95': float(np.percentile(diffs, 2.5)),
        'auc_diff_ci_upper_95': float(np.percentile(diffs, 97.5)),
        'n_bootstrap_valid': int(len(diffs)),
    }

def main():
    t0 = time.time()
    print("Loading data and model...")
    os.makedirs('results/tables', exist_ok=True)

    # Load data
    train = pd.read_csv('data/processed/data_train.csv')
    valid = pd.read_csv('data/processed/data_valid.csv')

    # Export input datasets used by plotting to support result reproducibility.
    train.to_csv('results/tables/source_data_train.csv', index=False)
    valid.to_csv('results/tables/source_data_valid.csv', index=False)
    
    # Prefer an explicit label column when available; fall back to the last column
    # so the script remains compatible with older processed datasets.
    target_col = 'label' if 'label' in train.columns else train.columns[-1]
    valid_target_col = target_col if target_col in valid.columns else valid.columns[-1]
    
    X_train, y_train = train.drop(columns=[target_col]), train[target_col]
    X_valid, y_valid = valid.drop(columns=[valid_target_col]), valid[valid_target_col]
    if list(X_train.columns) != list(X_valid.columns):
        raise ValueError("Training and selection-cohort feature columns are not aligned")
    if set(pd.unique(y_train)) != {0, 1} or set(pd.unique(y_valid)) != {0, 1}:
        raise ValueError("Both cohorts must contain exactly binary labels 0 and 1")
    if not np.isfinite(X_train.to_numpy(dtype=float)).all() or not np.isfinite(X_valid.to_numpy(dtype=float)).all():
        raise ValueError("Expression matrices contain missing or non-finite values")
    
    # Load model
    model = joblib.load('models/best_model.pkl')
    
    # Extract kept features
    selector = model.named_steps['selector']
    mask = selector.get_support()
    all_features = X_train.columns
    kept_features = all_features[mask]
    n_kept = len(kept_features)
    print(f"Kept features ({len(kept_features)}): {list(kept_features)}")
    
    # Calculate probabilities
    if hasattr(model, "predict_proba"):
        y_train_prob = model.predict_proba(X_train)[:, 1]
        y_valid_prob = model.predict_proba(X_valid)[:, 1]
    elif hasattr(model, "decision_function"):
        y_train_prob = model.decision_function(X_train)
        y_valid_prob = model.decision_function(X_valid)
    else:
        raise AttributeError("Loaded model must provide predict_proba or decision_function.")

    # The fitted training AUC is apparent performance; only the external
    # cohort interval is relevant to out-of-sample descriptive performance.
    n_bootstrap_ci = 2000
    train_auc = roc_auc_score(y_train, y_train_prob)
    valid_auc, valid_ci_l, valid_ci_u = bootstrap_auc_ci(
        y_valid.values, y_valid_prob, n_bootstrap=n_bootstrap_ci, random_seed=42
    )

    pd.DataFrame([
        {
            'dataset': 'train_apparent',
            'auc': train_auc,
            'auc_ci_lower_95': np.nan,
            'auc_ci_upper_95': np.nan,
            'n_samples': len(y_train)
        },
        {
            'dataset': 'GSE29221_selection_cohort',
            'auc': valid_auc,
            'auc_ci_lower_95': valid_ci_l,
            'auc_ci_upper_95': valid_ci_u,
            'n_samples': len(y_valid)
        }
    ]).to_csv('results/tables/plot_BC_AUC_CI_Summary.csv', index=False)

    # --- Train ROC ---
    fpr_train, tpr_train, th_train = roc_curve(y_train, y_train_prob)
    auc_train = auc(fpr_train, tpr_train)

    pd.DataFrame({
        'fpr': fpr_train,
        'tpr': tpr_train,
        'threshold': th_train
    }).to_csv('results/tables/plot_B_Train_ROC_Data.csv', index=False)
    
    plt.figure(figsize=(6, 5))
    plt.plot(
        fpr_train,
        tpr_train,
        label=(
            f'Apparent train AUC = {auc_train:.3f}'
        ),
        color='blue'
    )
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve (Train)')
    plt.legend(loc='lower right', prop={'weight': 'bold'})
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plot_B_Train_ROC.png', dpi=300)
    plt.close()
    
    # --- Valid ROC ---
    fpr_valid, tpr_valid, th_valid = roc_curve(y_valid, y_valid_prob)
    auc_valid = auc(fpr_valid, tpr_valid)

    pd.DataFrame({
        'fpr': fpr_valid,
        'tpr': tpr_valid,
        'threshold': th_valid
    }).to_csv('results/tables/plot_C_Valid_ROC_Data.csv', index=False)
    
    plt.figure(figsize=(6, 5))
    plt.plot(
        fpr_valid,
        tpr_valid,
        label=(
            f'Selection-cohort AUC = {auc_valid:.3f} '
            f'(95% CI {valid_ci_l:.3f}-{valid_ci_u:.3f})'
        ),
        color='red'
    )
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve (Selection Cohort)')
    plt.legend(loc='lower right', prop={'weight': 'bold'})
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plot_C_Valid_ROC.png', dpi=300)
    plt.close()
    
    # --- Individual ROC on the selection cohort; direction is learned on train ---
    plt.figure(figsize=(8, 7))
    roc_auc_rows = []
    auc_diff_rows = []
    n_bootstrap_diff = 3000
    for feat in kept_features:
        # Skip constant features; roc_auc_score/roc_curve are undefined when all
        # validation values are identical.
        pred = X_valid[feat].values
        if np.nanstd(pred) == 0 or np.nanstd(X_train[feat].values) == 0 or np.all(pd.isna(pred)):
            roc_auc_rows.append({'feature': feat, 'auc': np.nan, 'inverted_for_auc': False})
            auc_diff_rows.append({
                'feature': feat,
                'model_auc_valid': auc_valid,
                'feature_auc_valid': np.nan,
                'auc_diff_model_minus_feature': np.nan,
                'auc_diff_ci_lower_95': np.nan,
                'auc_diff_ci_upper_95': np.nan,
                'n_bootstrap_valid': 0,
            })
            continue

        train_auc = roc_auc_score(y_train, X_train[feat].values)
        was_inverted = train_auc < 0.5
        if was_inverted:
            pred = -pred
        feat_auc = roc_auc_score(y_valid, pred)
            
        fpr_f, tpr_f, _ = roc_curve(y_valid, pred)
        plt.plot(fpr_f, tpr_f, label=f'{feat} (AUC={feat_auc:.2f})')
        roc_auc_rows.append({'feature': feat, 'auc': feat_auc, 'inverted_for_auc': was_inverted})

        auc_diff_stats = bootstrap_auc_diff_ci(
            y_true=y_valid.values,
            model_score=y_valid_prob,
            feature_score=pred,
            n_bootstrap=n_bootstrap_diff,
            random_seed=42,
        )
        auc_diff_rows.append({
            'feature': feat,
            **auc_diff_stats,
        })
        
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Individual ROC (Selection Cohort; direction learned on train)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small', prop={'weight': 'bold'})
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plot_D_Individual_ROC.png', dpi=300)
    plt.close()

    pd.DataFrame(roc_auc_rows).to_csv('results/tables/plot_D_Individual_ROC_AUC.csv', index=False)
    difference_ci = pd.DataFrame(auc_diff_rows).sort_values(
        by='auc_diff_model_minus_feature', ascending=False
    )
    difference_ci.to_csv('results/tables/plot_D_Model_vs_SingleFeature_AUC_Difference_CI.csv', index=False)
    # Keep the historical filename as a compatibility alias, but write the
    # corrected descriptive interval table rather than stale p-value output.
    difference_ci.to_csv('results/tables/plot_D_Model_vs_SingleFeature_AUC_BootstrapTest.csv', index=False)

    # --- Feature importances ---
    classifier = model.named_steps['classifier']
    importances = None

    if hasattr(classifier, 'coef_'):
        try:
            # Handle possible sparse matrices or 2D arrays
            coefs = classifier.coef_
            if hasattr(coefs, 'toarray'):
                coefs = coefs.toarray()
            importances = np.abs(coefs[0])
        except Exception:
            pass

    if importances is None and hasattr(classifier, 'feature_importances_'):
        try:
            importances = np.abs(classifier.feature_importances_)
        except Exception:
            pass

    if importances is None:
        # Fallback: Permutation Importance
        from sklearn.inspection import permutation_importance
        X_train_transformed = model[:-1].transform(X_train)
        pi = permutation_importance(classifier, X_train_transformed, y_train, n_repeats=5, random_state=42)
        importances = np.abs(pi.importances_mean)

    importances = np.abs(importances)

    # Create dataframe for plotting
    imp_df = pd.DataFrame({'Feature': kept_features, 'Importance': importances})
    imp_df = imp_df.sort_values(by='Importance', ascending=False)
    
    plt.figure(figsize=(8, max(5, int(n_kept * 0.4))))
    ax = sns.barplot(data=imp_df, x='Importance', y='Feature', color='#4f81bd')
    
    # Remove y-axis, top, and right spines
    ax.spines['left'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.set_ylabel('')
    
    plt.title('Feature Importances', pad=20, fontweight='bold')
    plt.xlabel('Feature importance of each gene')
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plot_F_Feature_Importances.png', dpi=300)
    plt.close()

    imp_df.to_csv('results/tables/plot_F_Feature_Importances_Data.csv', index=False)

    # Reproducibility metadata for key bootstrap settings.
    runtime = time.time() - t0
    pd.DataFrame([
        {
            'script': '03_evaluation_plots.py',
            'runtime_seconds': runtime,
            'target_column': target_col,
            'n_train_samples': len(y_train),
            'n_valid_samples': len(y_valid),
            'n_input_features': len(all_features),
            'n_kept_features': n_kept,
            'bootstrap_n_auc_ci_external_selection_cohort': n_bootstrap_ci,
            'bootstrap_n_auc_diff_test': n_bootstrap_diff,
            'random_seed': 42,
        }
    ]).to_csv('results/tables/plot_M_Reproducibility_Metadata.csv', index=False)

    print("All plots generated and saved.")

if __name__ == '__main__':
    main()
