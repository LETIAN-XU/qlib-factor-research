"""Run against a locally supplied Qlib daily data provider."""
import config
import qlib
from qlib.constant import REG_CN
from qlib.contrib.data.handler import Alpha158
from qlib.data.dataset import DatasetH
from models import train_lgb, train_xgb
from backtest import run_backtest

def main():
    if not config.DATA_DIR.exists():
        raise SystemExit("Supply a Qlib provider at qlib_data/cn_data first.")
    qlib.init(provider_uri=config.PROVIDER_URI, region=REG_CN)
    segments = dict(train=(config.TRAIN_START,config.TRAIN_END),
                    valid=(config.VALID_START,config.VALID_END),
                    test=(config.TEST_START,config.TEST_END))
    handler = Alpha158(instruments=config.MARKET_TRAIN, start_time=config.TRAIN_START,
                       end_time=config.END_TIME,fit_start_time=config.TRAIN_START,
                       fit_end_time=config.TRAIN_END)
    ds = DatasetH(handler=handler,segments=segments)
    valid = ds.prepare("valid",col_set="label")
    if "LABEL0" not in valid.columns:
        valid = valid["label"]
    for name, fit in [("LightGBM",train_lgb),("XGBoost",train_xgb)]:
        model, params, ic = fit(ds,valid)
        print(name,params,ic)
        run_backtest(model,name,ds)

if __name__ == "__main__":
    main()
