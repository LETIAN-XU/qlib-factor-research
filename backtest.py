RUN_MODELS = ["XGBoost"]

import config
import qlib
from qlib.constant import REG_CN
from qlib.utils import init_instance_by_config, flatten_dict
from qlib.workflow import R
from qlib.workflow.record_temp import SignalRecord, SigAnaRecord, PortAnaRecord
def run_backtest(model, model_name, dataset):
    """执行单个模型的回测"""
    print(f"\n{'='*50}")
    print(f"模型: {model_name}")
    print(f"{'='*50}")

    # 配置回测参数
    port_analysis_config = {
        "executor": {
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {
                "time_per_step": "day",
                "generate_portfolio_metrics": True,
                "verbose": False,
            },
        },
        "strategy": {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy.signal_strategy",
            "kwargs": {
                "topk": 50,
                "n_drop": 5,
            },
        },
        "backtest": {
            "start_time": config.TEST_START,
            "end_time": config.TEST_END,
            "account": 100000000,
            "benchmark": config.BENCHMARK,
            "exchange_kwargs": {
                "freq": "day",
                "limit_threshold": 0.095,
                "deal_price": "close",
                "open_cost": 0.0005,
                "close_cost": 0.0015,
                "min_cost": 5,
                "trade_unit": 100,
            },
        },
    }

    print(f"    回测时间: {config.TEST_START} ~ {config.TEST_END}")
    print(f"    持仓数量: 50, 每日淘汰: 5")

    with R.start(experiment_name=f"L4_backtest_{model_name}"):
        R.log_params(**flatten_dict({"dataset": "Alpha158", "model": model_name}))

        # 生成信号
        print("    [1] 生成预测信号...")
        sig_rec = SignalRecord(model, dataset, R.get_recorder())
        sig_rec.generate()

        # 信号分析
        print("    [2] 信号分析 (IC分析)...")
        sigAna_rec = SigAnaRecord(R.get_recorder())
        sigAna_rec.generate()

        # 回测
        print("    [3] 组合分析 (回测)...")
        pa_rec = PortAnaRecord(R.get_recorder(), port_analysis_config, "day")
        pa_rec.generate()

    print(f"    {model_name} 回测完成!")
    return model_name
