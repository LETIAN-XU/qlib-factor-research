from pathlib import Path

# 数据路径配置（本地数据）
DATA_DIR = Path(__file__).parent / "qlib_data" / "cn_data"
PROVIDER_URI = str(DATA_DIR)

# ========== 方案B：标准配置 ==========
# 训练集：csi100 (246只) - 蓝筹高质量
MARKET_TRAIN = "csi100"

# 验证集：csi300 (820只) - 大盘+中盘
MARKET_VALID = "csi300"

# 测试集：csi500 (2017只) - 更广泛验证
MARKET_TEST = "csi500"

# 全市场：all (3875只) - 鲁棒性验证
MARKET_ALL = "all"

# 默认使用训练集股票池
MARKET = MARKET_TRAIN

# 基准
BENCHMARK = "SH000300"

# ========== 时间配置 ==========
# 数据总时间范围
START_TIME = "2015-01-01"
END_TIME = "2020-09-25"  # 数据最后日期

# 因子预筛选期（全市场）
FACTOR_START = "2008-01-01"
FACTOR_END = "2014-12-31"

# 训练期
TRAIN_START = "2008-01-01"
TRAIN_END = "2014-12-31"

# 验证期
VALID_START = "2015-01-01"
VALID_END = "2016-12-31"

# 测试期
TEST_START = "2017-01-01"
TEST_END = "2020-09-24"  # 闭区间，回测时需减1天避免边界越界

# 鲁棒性验证期
ROBUST_START = "2020-01-01"
ROBUST_END = "2020-09-25"