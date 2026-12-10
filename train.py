"""Train and compare many models. Usage: python train.py global_fuel_prices_2020_2026.csv"""
import sys, joblib, numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
    GradientBoostingRegressor, HistGradientBoostingRegressor, AdaBoostRegressor)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

FUELS = ["petrol", "diesel", "lpg"]
HORIZONS = [1, 2, 4, 8]  # weeks ahead

def features(df, fuel):
    df = df.sort_values(["country", "date"]).copy()
    p, g = f"{fuel}_usd_liter", df.groupby("country")
    X = pd.DataFrame(index=df.index)
    X["price"] = df[p]
    X["brent"] = df["brent_crude_usd"]
    X["tax"] = df["tax_percentage"]
    for k in [1, 2, 4, 8, 12]:
        X[f"chg_{k}"] = g[p].pct_change(k) * 100
        X[f"brent_chg_{k}"] = g["brent_crude_usd"].pct_change(k) * 100
    X["vs_avg12"] = (df[p] / g[p].transform(lambda s: s.rolling(12).mean()) - 1) * 100
    X["week"] = df["date"].dt.isocalendar().week.astype(int)
    for c in ["region", "income_level", "subsidy_level"]:
        X[c] = df[c].astype("category").cat.codes
    return df, X.replace([np.inf, -np.inf], np.nan)

def models():
    s = lambda m: make_pipeline(StandardScaler(), m)
    return {
        "No change (baseline)": DummyRegressor(strategy="constant", constant=0),
        "Linear": s(LinearRegression()), "Ridge": s(Ridge(10)),
        "Lasso": s(Lasso(0.01)), "ElasticNet": s(ElasticNet(0.01)),
        "Huber": s(HuberRegressor(max_iter=500)),
        "KNN": s(KNeighborsRegressor(25)), "SVR": s(SVR(C=2)),
        "Decision tree": DecisionTreeRegressor(max_depth=6),
        "Random forest": RandomForestRegressor(60, min_samples_leaf=20, n_jobs=-1, random_state=0),
        "Extra trees": ExtraTreesRegressor(60, min_samples_leaf=20, n_jobs=-1, random_state=0),
        "AdaBoost": AdaBoostRegressor(random_state=0),
        "Gradient boosting": GradientBoostingRegressor(random_state=0),
        "Hist gradient boosting": HistGradientBoostingRegressor(random_state=0),
        "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=4),
        "LightGBM": LGBMRegressor(n_estimators=300, learning_rate=0.03, verbose=-1),
        "Neural net (MLP)": s(MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True, random_state=0)),
    }

def score(y, pred):
    return {"MAE": np.mean(np.abs(y - pred)),
            "RMSE": np.sqrt(np.mean((y - pred) ** 2)),
            "Direction %": np.mean(np.sign(y) == np.sign(pred)) * 100}

def main(path):
    raw = pd.read_csv(path, parse_dates=["date"])
    bundle, rows = {}, []
    for fuel in FUELS:
        df, X = features(raw, fuel)
        g = df.groupby("country")
        for h in HORIZONS:
            col = f"{fuel}_usd_liter"
            y = (g[col].shift(-h) / df[col] - 1) * 100
            end = g["date"].shift(-h)  # date the answer becomes known
            ok = X.notna().all(axis=1) & y.notna()
            dates = np.sort(df.loc[ok, "date"].unique())
            v, t = dates[-52], dates[-26]
            tr = ok & (end < v)
            va = ok & (df["date"] >= v) & (end < t)
            te = ok & (df["date"] >= t)
            res = {}
            for name, m in models().items():
                fit = X[tr]
                if name == "SVR":  # SVR is too slow on all rows
                    fit = fit.sample(min(5000, len(fit)), random_state=0)
                m.fit(fit, y[fit.index])
                val = score(y[va], m.predict(X[va]))
                test = score(y[te], m.predict(X[te]))
                res[name] = (val["MAE"], test)
                rows.append({"fuel": fuel, "weeks": h, "model": name,
                             "val MAE": val["MAE"], **test})
                print(fuel, h, name, round(val["MAE"], 3))
            best = min(res, key=lambda n: res[n][0])  # chosen on validation, not test
            final = clone(models()[best])
            fit = X[ok]
            if best == "SVR":
                fit = fit.sample(min(5000, len(fit)), random_state=0)
            final.fit(fit, y[fit.index])
            bundle[(fuel, h)] = {"model": final, "name": best, "test": res[best][1],
                                 "baseline": res["No change (baseline)"][1]}
    joblib.dump(bundle, "models.joblib", compress=("xz", 3))
    pd.DataFrame(rows).to_csv("leaderboard.csv", index=False)

if __name__ == "__main__":
    main(sys.argv[1])