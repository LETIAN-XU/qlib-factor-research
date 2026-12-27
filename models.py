import qlib
from qlib.constant import REG_CN
from qlib.utils import init_instance_by_config
from qlib.contrib.eva.alpha import calc_ic
def train_lgb(dataset, valid_df):
    """训练LightGBM"""
    print("\n[1.1] 训练LightGBM...")

    lgb_param_grid = [
        {"learning_rate": 0.1, "num_leaves": 31, "max_depth": 6},
        {"learning_rate": 0.05, "num_leaves": 63, "max_depth": 8},
    ]

    best_lgb_ic = -1
    best_lgb_params = None
    best_lgb_model = None

    for i, params in enumerate(lgb_param_grid):
        print(f"    配置 {i+1}/{len(lgb_param_grid)}: lr={params['learning_rate']}, leaves={params['num_leaves']}")

        lgb_config = {
            "class": "LGBModel",
            "module_path": "qlib.contrib.model.gbdt",
            "kwargs": {
                "loss": "mse",
                "learning_rate": params["learning_rate"],
                "num_leaves": params["num_leaves"],
                "max_depth": params["max_depth"],
                "colsample_bytree": 0.8,
                "subsample": 0.8,
                "lambda_l1": 100,
                "lambda_l2": 500,
                "num_threads": 4,
                "verbose": 0,
            },
        }

        model = init_instance_by_config(lgb_config)
        model.fit(dataset)

        pred_valid = model.predict(dataset, segment="valid")
        label_valid = valid_df['LABEL0']

        ic, ric = calc_ic(pred_valid, label_valid)
        valid_ic = ic.mean()
        print(f"      验证集IC: {valid_ic:.4f}")

        if valid_ic > best_lgb_ic:
            best_lgb_ic = valid_ic
            best_lgb_params = params.copy()
            best_lgb_model = model

    print(f"    LightGBM 最佳IC: {best_lgb_ic:.4f}")
    return best_lgb_model, best_lgb_params, best_lgb_ic


def train_xgb(dataset, valid_df):
    """训练XGBoost"""
    print("\n[1.2] 训练XGBoost...")

    xgb_param_grid = [
        {"learning_rate": 0.1, "max_depth": 6},
        {"learning_rate": 0.05, "max_depth": 8},
    ]

    best_xgb_ic = -1
    best_xgb_params = None
    best_xgb_model = None

    for i, params in enumerate(xgb_param_grid):
        print(f"    配置 {i+1}/{len(xgb_param_grid)}: lr={params['learning_rate']}, depth={params['max_depth']}")

        xgb_config = {
            "class": "XGBModel",
            "module_path": "qlib.contrib.model.xgboost",
            "kwargs": {
                "loss": "mse",
                "learning_rate": params["learning_rate"],
                "max_depth": params["max_depth"],
                "colsample_bytree": 0.8,
                "subsample": 0.8,
                "reg_alpha": 100,
                "reg_lambda": 500,
                "n_jobs": 4,
                "verbosity": 0,
            },
        }

        model = init_instance_by_config(xgb_config)
        model.fit(dataset)

        pred_valid = model.predict(dataset, segment="valid")
        label_valid = valid_df['LABEL0']

        ic, ric = calc_ic(pred_valid, label_valid)
        valid_ic = ic.mean()
        print(f"      验证集IC: {valid_ic:.4f}")

        if valid_ic > best_xgb_ic:
            best_xgb_ic = valid_ic
            best_xgb_params = params.copy()
            best_xgb_model = model

    print(f"    XGBoost 最佳IC: {best_xgb_ic:.4f}")
    return best_xgb_model, best_xgb_params, best_xgb_ic


