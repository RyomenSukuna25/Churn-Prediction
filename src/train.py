# src/train.py
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import joblib, os


MODELS = {
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000, random_state=42))
    ]),
    'Random Forest': RandomForestClassifier(
        n_estimators=150, max_depth=8, random_state=42, n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.1, max_depth=4, random_state=42
    ),
}


def train_all(X_train, y_train, X_test, y_test):
    results = {}
    print(f"\n{'Model':<25} {'Accuracy':>9} {'ROC-AUC':>9} {'CV-AUC':>9}")
    print("-" * 55)
    for name, model in MODELS.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        cv  = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc').mean()
        results[name] = dict(model=model, pred=y_pred, prob=y_prob,
                             acc=acc, auc=auc, cv=cv)
        print(f"  {name:<23} {acc:>8.2%} {auc:>9.4f} {cv:>9.4f}")
    return results


def tune_random_forest(X_train, y_train, X_test, y_test):
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [6, 10],
        'min_samples_split': [2, 5],
    }
    gs = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid, cv=3, scoring='roc_auc', n_jobs=-1
    )
    gs.fit(X_train, y_train)
    tuned_auc = roc_auc_score(y_test, gs.best_estimator_.predict_proba(X_test)[:, 1])
    print(f"\n  Best params : {gs.best_params_}")
    print(f"  Tuned AUC   : {tuned_auc:.4f}")
    return gs.best_estimator_, tuned_auc


def save_model(model, path='models/best_model.pkl'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"\n  Model saved → {path}")
