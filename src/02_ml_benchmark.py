from sklearn.base import clone
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression, Lasso, RidgeClassifier, SGDClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.feature_selection import SelectFromModel, RFE, SelectKBest, f_classif, mutual_info_classif
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
import os
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['figure.titleweight'] = 'bold'

def get_selectors():
    return {
        'Lasso': SelectFromModel(LogisticRegression(penalty='l1', solver='liblinear', random_state=42)),
        'Enet 0.2': SelectFromModel(SGDClassifier(penalty='elasticnet', l1_ratio=0.2, random_state=42)),
        'Enet 0.5': SelectFromModel(SGDClassifier(penalty='elasticnet', l1_ratio=0.5, random_state=42)),
        'Enet 0.8': SelectFromModel(SGDClassifier(penalty='elasticnet', l1_ratio=0.8, random_state=42)),
        'Ridge': SelectFromModel(RidgeClassifier(random_state=42)),
        'RFE (StepGLM)': RFE(estimator=LogisticRegression(random_state=42), n_features_to_select=10),
        'RF Importance': SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42)),
        'GBM Importance': SelectFromModel(GradientBoostingClassifier(random_state=42)),
        'ExtraTrees': SelectFromModel(ExtraTreesClassifier(random_state=42)),
        'ANOVA': SelectKBest(f_classif, k=10),
        'Mutual Info': SelectKBest(mutual_info_classif, k=10),
        'AdaBoost Importance': SelectFromModel(AdaBoostClassifier(random_state=42))
    }

def get_classifiers():
    return {
        'Logistic Regression': LogisticRegression(random_state=42),
        'SVM': SVC(probability=True, random_state=42),
        'Naive Bayes': GaussianNB(),
        'Random Forest': RandomForestClassifier(random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
        'LightGBM': LGBMClassifier(random_state=42, verbosity=-1, n_jobs=1),
        'KNN': KNeighborsClassifier(),
        'MLP': MLPClassifier(random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Extra Trees': ExtraTreesClassifier(random_state=42),
        'AdaBoost': AdaBoostClassifier(random_state=42),
        'GBM': GradientBoostingClassifier(random_state=42),
        'LDA': LinearDiscriminantAnalysis(),
        'QDA': QuadraticDiscriminantAnalysis()
    }

def process_labels(y):
    if y.dtype == object or y.dtype.name == 'category':
        try:
            return y.map({'Normal': 0, 'Diabetic': 1}).astype(int)
        except:
            return pd.to_numeric(y)
    return y

def main():
    os.makedirs('results/tables', exist_ok=True)

    # Load data
    train = pd.read_csv('data/processed/data_train.csv')
    valid = pd.read_csv('data/processed/data_valid.csv')
    
    # Assuming 'Label' is the target column
    target_col = 'Label' if 'Label' in train.columns else train.columns[-1]
    
    X_train, y_train = train.drop(columns=[target_col]), train[target_col]
    X_valid, y_valid = valid.drop(columns=[target_col]), valid[target_col]

    if list(X_train.columns) != list(X_valid.columns):
        raise ValueError("Training and selection-cohort feature columns are not aligned")
    
    y_train = process_labels(y_train)
    y_valid = process_labels(y_valid)
    if set(pd.unique(y_train)) != {0, 1} or set(pd.unique(y_valid)) != {0, 1}:
        raise ValueError("Both cohorts must contain exactly binary labels 0 and 1")
        
    selectors = get_selectors()
    classifiers = get_classifiers()
    
    results = []
    best_auc = 0
    best_model = None
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for sel_name, selector in selectors.items():
        for clf_name, classifier in classifiers.items():
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('selector', selector),
                ('classifier', classifier)
            ])
            
            # Train and evaluate AUC using CV
            try:
                cv_auc = np.mean(cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='roc_auc'))
                
                # Fit and predict on validation
                pipeline.fit(X_train, y_train)
                # handle classifiers without predict_proba if any
                if hasattr(classifier, "predict_proba"):
                    y_pred = pipeline.predict_proba(X_valid)[:, 1]
                    y_train_pred = pipeline.predict_proba(X_train)[:, 1]
                else:
                    y_pred = pipeline.decision_function(X_valid)
                    y_train_pred = pipeline.decision_function(X_train)
                    
                test_auc = roc_auc_score(y_valid, y_pred)
                train_auc = roc_auc_score(y_train, y_train_pred)
                
                results.append({
                    'Combination': f"{sel_name} + {clf_name}",
                    'Selector': sel_name,
                    'Classifier': clf_name,
                    'CV AUC': cv_auc,
                    'Train AUC': train_auc,
                    'Valid AUC': test_auc,
                    'Average AUC': (train_auc + test_auc) / 2,
                    'Test AUC': test_auc
                })
                
                # Check for best model by validation AUC
                if test_auc > best_auc:
                    best_auc = test_auc
                    best_model = clone(pipeline)
                    best_model.fit(X_train, y_train)
                    best_model_name = f"{sel_name} + {clf_name}"
                    
            except Exception as e:
                print(f"Skipping {sel_name} + {clf_name} due to error: {e}")

    results_df = pd.DataFrame(results)
    results_df.to_csv('results/tables/plot_A_Benchmark_Combinations.csv', index=False)
    
    # Save best model
    joblib.dump(best_model, 'models/best_model.pkl')
    print(f"Best model saved: {best_model_name} with Test AUC: {best_auc:.4f}")
    
    # Create Heatmap
    results_df = results_df.sort_values(by='Average AUC', ascending=False).reset_index(drop=True)
    results_df[['Combination', 'Train AUC', 'Valid AUC', 'Average AUC']].to_csv(
        'results/tables/plot_A_Heatmap_Data.csv', index=False
    )
    pd.DataFrame([
        {
            'best_model': best_model_name,
            'best_valid_auc': best_auc,
            'selection_rule': 'highest AUC on GSE29221 selection cohort after 167-pipeline benchmark',
            'interpretation': 'exploratory selection-cohort performance; not independent confirmatory validation',
        }
    ]).to_csv('results/tables/plot_A_Best_Model.csv', index=False)
    
    # Plotting
    fig = plt.figure(figsize=(10, 36))
    gs = GridSpec(1, 2, width_ratios=[1.2, 1], wspace=0.1)

    ax_heat = fig.add_subplot(gs[0])
    ax_bar = fig.add_subplot(gs[1])

    # Heatmap
    heatmap_data = results_df[['Train AUC', 'Valid AUC']]
    heatmap_data.index = results_df['Combination']

    sns.heatmap(heatmap_data, annot=True, fmt=".3f", cmap='RdBu_r', vmin=0.4, vmax=1.0,
                linecolor='white', linewidths=0.5, cbar=False, ax=ax_heat, annot_kws={"size": 8, "weight": "bold"})
    ax_heat.set_ylabel('')
    ax_heat.tick_params(axis='y', rotation=0, labelsize=9)
    ax_heat.tick_params(axis='x', labelsize=9)
    for lbl in ax_heat.get_xticklabels() + ax_heat.get_yticklabels():
        lbl.set_fontweight('bold')

    # Barplot
    y_pos = np.arange(len(results_df)) + 0.5
    avg_auc = results_df['Average AUC'].values
    
    ax_bar.barh(y_pos, avg_auc, color='steelblue', align='center', height=0.6)

    # Text inside bars
    for i, val in enumerate(avg_auc):
        ax_bar.text(val - 0.01, y_pos[i], f'{val:.3f}', ha='right', va='center', color='white', fontsize=8, fontweight='bold')

    # Align axes perfectly
    ax_bar.set_ylim(ax_heat.get_ylim())

    # Hide y-axis of barplot
    ax_bar.set_yticks([])
    ax_bar.spines['left'].set_visible(False)
    ax_bar.spines['right'].set_visible(False)
    ax_bar.spines['top'].set_visible(False)
    ax_bar.set_xlabel('Average AUC')

    # Save
    plt.tight_layout()
    plt.savefig('results/plot_A_Heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved plot to plot_A_Heatmap.png")

if __name__ == '__main__':
    try:
        main()
    except FileNotFoundError:
        print("Waiting for data files.")
