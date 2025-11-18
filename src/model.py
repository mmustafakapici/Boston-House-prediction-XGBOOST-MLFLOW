import xgboost as xgb
from xgboost.callback import EarlyStopping

def train_xgboost(X_train, X_val, y_train, y_val, feature_names):
    """
    XGBoost modelini callback API ile eğitir.
    """
    print("🚀 Model eğitimi başlatılıyor...")

    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=list(feature_names))
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=list(feature_names))

    params = {
        "objective": "reg:squarederror",
        "eval_metric": ["rmse"],
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.9,
        "colsample_bytree": 0.8,
        "tree_method": "hist",
        "reg_lambda": 1.0,
        "random_state": 42,
    }

    early_stop = EarlyStopping(rounds=50, metric_name="rmse", data_name="validation", save_best=True)

    booster = xgb.train(
        params=params,
        dtrain=dtrain,
        evals=[(dtrain, "train"), (dval, "validation")],
        num_boost_round=1000,
        callbacks=[early_stop],
        verbose_eval=100,
    )

    print(f"✅ Eğitim tamamlandı. En iyi iterasyon: {booster.best_iteration}")
    return booster
