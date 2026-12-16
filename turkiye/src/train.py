import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from preprocess import ROOT, build_preprocessor, load_data

REPORT = ROOT / "report"
SCORING = "neg_root_mean_squared_error"
MODELS = {
    "Ridge": (Ridge(solver="lsqr"), {"alpha": [0.1, 1, 10, 50, 100]}),
    "Random Forest": (RandomForestRegressor(random_state=42), {
        "n_estimators": [30, 60], "max_depth": [10, 16, 20],
        "min_samples_leaf": [1, 2, 4]}),
    "XGBoost": (XGBRegressor(random_state=42, n_jobs=1), {
        "n_estimators": [200, 400], "max_depth": [3, 5, 7],
        "learning_rate": [0.03, 0.05, 0.1]}),
}


def train():
    (REPORT / "figures").mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = train_test_split(
        *load_data(), test_size=0.2, random_state=42)
    rows, fitted, params = [], {}, {}
    for name, (model, space) in MODELS.items():
        estimator = TransformedTargetRegressor(
            regressor=Pipeline([("prep", build_preprocessor()), ("model", model)]),
            func=np.log1p, inverse_func=np.expm1)
        before = -cross_val_score(estimator, X_train, y_train, cv=5,
                                  scoring=SCORING, n_jobs=4).mean()
        grid = {"regressor__model__" + k: v for k, v in space.items()}
        search = RandomizedSearchCV(estimator, grid, n_iter=5,
                                    cv=5, scoring=SCORING, random_state=42,
                                    n_jobs=4, error_score="raise")
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        params[name] = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
        rows.append({"Model": name, "CV RMSE (önce)": before,
                     "CV RMSE (sonra)": -search.best_score_})
        print(rows[-1], params[name], flush=True)

    # Test kümesine bakmadan seçimi tamamla.
    rows.sort(key=lambda row: row["CV RMSE (sonra)"])
    best = fitted[rows[0]["Model"]]
    for row in rows:
        pred = fitted[row["Model"]].predict(X_test)
        row.update({"Test RMSE": root_mean_squared_error(y_test, pred),
                    "Test MAE": mean_absolute_error(y_test, pred),
                    "Test R2": r2_score(y_test, pred)})
    pd.DataFrame(rows).to_csv(REPORT / "results.csv", index=False)
    (REPORT / "params.json").write_text(json.dumps(params, indent=2))
    joblib.dump(best, ROOT / "models/best_model.joblib", compress=3)
    print(len(y_train),len(y_test))
    pred = best.predict(X_test)
    pd.DataFrame({"actual": y_test, "prediction": pred}).to_csv(REPORT / "errors.csv",index=False)
    import matplotlib.pyplot as plt
    from sklearn.inspection import permutation_importance
    fig, axes = plt.subplots(1, 2, figsize=(11,4))
    axes[0].scatter(y_test/1e6,pred/1e6,s=5,alpha=.4)
    axes[0].plot([0,100],[0,100],"--")
    axes[0].set(xlabel="İlan (milyon TL)", ylabel="Tahmin (milyon TL)")
    imp = permutation_importance(best,X_test,y_test,n_repeats=3,random_state=42,scoring=SCORING)
    pd.Series(imp.importances_mean/1e6,index=X_test.columns).sort_values().plot.barh(ax=axes[1])
    axes[1].set_xlabel("RMSE artışı (milyon TL)")
    fig.tight_layout()
    fig.savefig(REPORT/"figures/model.png")


if __name__ == "__main__":
    train()
