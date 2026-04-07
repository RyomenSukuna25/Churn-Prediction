# main.py  —  run this to execute the full pipeline
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from src.preprocess import load_data, encode_features, get_splits
from src.train      import train_all, tune_random_forest, save_model
from src.visualize  import plot_eda, plot_evaluation, plot_comparison

DATA_PATH = 'data/WA_Fn-UseC_-Telco-Customer-Churn.csv'

print("=" * 60)
print("  CUSTOMER CHURN PREDICTION — Telco Dataset")
print("=" * 60)

# 1. Load & preview
df_raw = load_data(DATA_PATH)
print(f"\n[1] Loaded  : {df_raw.shape[0]} rows × {df_raw.shape[1]} cols")
print(f"    Churn   : {df_raw['Churn'].mean():.1%}")
print(df_raw.head(3).to_string())

# 2. EDA
print("\n[2] EDA plots...")
plot_eda(df_raw)

# 3. Encode + split
df_enc = encode_features(df_raw)
X_train, X_test, y_train, y_test = get_splits(df_enc)
print(f"\n[3] Train: {len(X_train)} | Test: {len(X_test)}")

# 4. Train
print("\n[4] Training models...")
results = train_all(X_train, y_train, X_test, y_test)

best_name = max(results, key=lambda k: results[k]['auc'])
print(f"\n  ✓ Best: {best_name}  AUC={results[best_name]['auc']:.4f}")

# 5. Evaluation plots
print("\n[5] Evaluation plots...")
plot_evaluation(results, y_test, best_name)

# 6. Tune
print("\n[6] Tuning Random Forest...")
tuned_model, tuned_auc = tune_random_forest(X_train, y_train, X_test, y_test)

# 7. Comparison
print("\n[7] Comparison chart...")
plot_comparison(results, tuned_auc)

# 8. Save best model
save_model(tuned_model, 'models/best_rf_model.pkl')

print("\n" + "=" * 60)
print("  DONE! Check outputs/ for all charts.")
print("=" * 60)
