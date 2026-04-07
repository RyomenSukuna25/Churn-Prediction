# src/visualize.py
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, roc_curve
)
import os

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
OUT = 'outputs'
os.makedirs(OUT, exist_ok=True)


def plot_eda(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle('EDA — Telco Customer Churn', fontsize=16, fontweight='bold')

    # Churn balance
    ax = axes[0, 0]
    counts = df['Churn'].value_counts()
    ax.bar(['Retained', 'Churned'], counts.values,
           color=['#2ecc71', '#e74c3c'], edgecolor='white', linewidth=1.5)
    ax.set_title('Churn Distribution', fontweight='bold')
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, f'{v} ({v/len(df):.0%})', ha='center', fontsize=10)

    # Tenure
    ax = axes[0, 1]
    for label, color, name in [(0,'#2ecc71','Retained'),(1,'#e74c3c','Churned')]:
        df[df['Churn']==label]['tenure'].hist(ax=ax, alpha=0.65, bins=20,
                                              color=color, label=name)
    ax.set_title('Tenure by Churn', fontweight='bold')
    ax.set_xlabel('Tenure (months)')
    ax.legend()

    # Monthly charges
    ax = axes[0, 2]
    sns.boxplot(x='Churn', y='MonthlyCharges', data=df, ax=ax,
                palette=['#2ecc71', '#e74c3c'])
    ax.set_xticklabels(['Retained', 'Churned'])
    ax.set_title('Monthly Charges vs Churn', fontweight='bold')

    # Contract type
    ax = axes[1, 0]
    ct = pd.crosstab(df['Contract'], df['Churn'], normalize='index') * 100
    ct.plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c'], edgecolor='white')
    ax.set_title('Churn Rate by Contract Type', fontweight='bold')
    ax.set_ylabel('%')
    ax.set_xticklabels(ct.index, rotation=20)
    ax.legend(['Retained', 'Churned'])

    # Correlation heatmap
    ax = axes[1, 1]
    num_cols = df.select_dtypes(include='number').columns.tolist()
    corr = df[num_cols].corr()
    sns.heatmap(corr[['Churn']].sort_values('Churn', ascending=False),
                annot=True, fmt='.2f', cmap='RdYlGn', ax=ax,
                linewidths=0.5, cbar_kws={"shrink": 0.8})
    ax.set_title('Correlation with Churn', fontweight='bold')

    # Senior citizen churn
    ax = axes[1, 2]
    sc = df.groupby('SeniorCitizen')['Churn'].mean() * 100
    ax.bar(['Non-Senior', 'Senior'], sc.values,
           color=['#3498db', '#e67e22'], edgecolor='white')
    ax.set_title('Churn Rate: Senior vs Non-Senior', fontweight='bold')
    ax.set_ylabel('Churn %')
    for i, v in enumerate(sc.values):
        ax.text(i, v + 0.5, f'{v:.1f}%', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{OUT}/eda_analysis.png', dpi=130, bbox_inches='tight')
    plt.show()
    print(f"  Saved → {OUT}/eda_analysis.png")


def plot_evaluation(results, y_test, best_name):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle(f'Model Evaluation  |  Best: {best_name}',
                 fontsize=14, fontweight='bold')
    best = results[best_name]

    # Confusion matrix
    cm = confusion_matrix(y_test, best['pred'])
    ConfusionMatrixDisplay(cm, display_labels=['Retained','Churned']).plot(
        ax=axes[0], cmap='Blues', colorbar=False)
    axes[0].set_title('Confusion Matrix', fontweight='bold')

    # ROC curves
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res['prob'])
        axes[1].plot(fpr, tpr, lw=2, label=f"{name} ({res['auc']:.3f})")
    axes[1].plot([0,1],[0,1],'k--', lw=1)
    axes[1].set_xlabel('FPR'); axes[1].set_ylabel('TPR')
    axes[1].set_title('ROC Curve Comparison', fontweight='bold')
    axes[1].legend(fontsize=8)

    # Feature importance
    rf = results['Random Forest']['model']
    import pandas as pd, numpy as np
    fi = pd.Series(rf.feature_importances_,
                   index=rf.feature_names_in_
                   if hasattr(rf, 'feature_names_in_') else range(len(rf.feature_importances_))
                   ).sort_values(ascending=True).tail(12)
    colors = ['#e74c3c' if v > fi.median() else '#3498db' for v in fi.values]
    fi.plot(kind='barh', ax=axes[2], color=colors)
    axes[2].set_title('Top Feature Importances (RF)', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{OUT}/model_evaluation.png', dpi=130, bbox_inches='tight')
    plt.show()
    print(f"  Saved → {OUT}/model_evaluation.png")


def plot_comparison(results, tuned_auc):
    fig, ax = plt.subplots(figsize=(8, 4))
    names  = list(results.keys()) + ['RF Tuned']
    aucs   = [results[n]['auc'] for n in results] + [tuned_auc]
    colors = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6']
    bars = ax.bar(names, aucs, color=colors, edgecolor='white', linewidth=1.5)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel('ROC-AUC Score')
    ax.set_title('Model Performance Comparison', fontweight='bold', fontsize=13)
    for bar, val in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/model_comparison.png', dpi=130, bbox_inches='tight')
    plt.show()
    print(f"  Saved → {OUT}/model_comparison.png")
