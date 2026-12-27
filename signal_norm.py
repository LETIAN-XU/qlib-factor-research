"""
L2 Alpha因子计算 + 信号标准化模块

基于论文《Alpha Mining vs Deep Learning》的流水线第一阶段

功能：
1. 截面rank标准化：使用Qlib内置CSRankNorm
2. 截面zscore标准化：使用Qlib内置CSZScoreNorm
3. 因子中性化：剔除市值/行业/Beta暴露
4. IC监控：计算因子IC，低于阈值自动退役
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from typing import Optional, List, Dict

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
import qlib
from qlib.constant import REG_CN
from qlib.data import D
from qlib.contrib.eva.alpha import calc_ic

# 使用Qlib内置的Processor
from qlib.data.dataset.processor import Processor, CSRankNorm, CSZScoreNorm


class FactorNeutralizer(Processor):
    """
    因子中性化处理器
    剔除共同因子暴露（市场、市值、行业、Beta等）
    """

    def __init__(
        self,
        fields_group: str = "因子",
        neutralize_factors: List[str] = None,
    ):
        """
        Parameters:
        -----------
        fields_group: str
            要中性化的因子组
        neutralize_factors: List[str]
            中性化因子列表，如 ["ln_mcap", "beta", "industry"]
        """
        self.fields_group = fields_group
        self.neutralize_factors = neutralize_factors or ["ln_mcap", "beta"]

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        对因子做中性化处理

        对市值、Beta等因子做回归，取残差作为中性化后的因子
        """
        # 获取要中性化的列
        if isinstance(self.fields_group, list):
            cols = self.fields_group
        else:
            cols = [c for c in df.columns if self.fields_group in c]

        # 获取中性化因子数据
        neutralize_data = self._get_neutralize_factors(df)

        if neutralize_data is None or neutralize_data.empty:
            return df

        # 按datetime分组处理
        for datetime in df.index.get_level_values("datetime").unique():
            dt_mask = df.index.get_level_values("datetime") == datetime

            # 获取该日期的因子值
            factor_values = df.loc[dt_mask, cols].values

            # 获取该日期的中性化因子
            neutral_factors = neutralize_data.loc[dt_mask].values

            # 去除NaN后做回归
            valid_mask = ~np.isnan(factor_values).any(axis=1) & ~np.isnan(neutral_factors).any(axis=1)

            if valid_mask.sum() < 10:
                continue

            X_valid = neutral_factors[valid_mask]
            y_valid = factor_values[valid_mask]

            try:
                # 对每个因子列做回归
                for i, col in enumerate(cols):
                    y_col = y_valid[:, i]
                    model = LinearRegression()
                    model.fit(X_valid, y_col)
                    y_pred = model.predict(X_valid)
                    residuals = y_col - y_pred

                    # 放回原位置
                    df.loc[dt_mask, col] = np.where(valid_mask, residuals, np.nan)
            except Exception:
                continue

        return df

    def _get_neutralize_factors(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """
        获取中性化因子数据（市值、Beta等）

        这里需要根据实际情况获取或构建
        """
        # 简化版本：如果没有中性化因子数据，返回None
        return None


class ICMonitorProcessor(Processor):
    """
    IC监控处理器
    计算并记录因子的IC表现，低于阈值时标记为低效
    """

    def __init__(
        self,
        fields_group: str = "因子",
        ic_threshold: float = 0.02,
        window: int = 20,
    ):
        self.fields_group = fields_group
        self.ic_threshold = ic_threshold
        self.window = window
        self.ic_history: Dict[str, list] = {}

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算IC并监控"""
        if isinstance(self.fields_group, list):
            cols = self.fields_group
        else:
            cols = [c for c in df.columns if self.fields_group in c]

        for col in cols:
            if col not in self.ic_history:
                self.ic_history[col] = []

            # 计算截面IC
            ic_values = df.groupby("datetime").apply(
                lambda x: x[col].corr(x["label"]) if "label" in x.columns else np.nan
            ).dropna()

            self.ic_history[col].extend(ic_values.tolist())

            # 保留最近window个
            if len(self.ic_history[col]) > self.window:
                self.ic_history[col] = self.ic_history[col][-self.window:]

        return df

    def get_effective_factors(self) -> List[str]:
        """获取当前有效的因子列表"""
        effective = []
        for col, history in self.ic_history.items():
            if len(history) >= 5:
                recent_mean = np.mean(history[-self.window:])
                if recent_mean > self.ic_threshold:
                    effective.append(col)
        return effective


class SignalNormalizer:
    """
    信号标准化器
    整合Qlib内置Processor和自定义中性化

    功能：
    1. 截面rank标准化（使用Qlib CSRankNorm）
    2. 截面z-score标准化（使用Qlib CSZScoreNorm）
    3. 因子中性化（FactorNeutralizer）
    4. IC监控（ICMonitorProcessor）
    """

    def __init__(
        self,
        normalize_method: str = "rank",
        neutralize_factors: List[str] = None,
        ic_threshold: float = 0.02,
    ):
        self.normalize_method = normalize_method
        self.neutralize_factors = neutralize_factors or []

        # 创建Qlib内置Processor
        if normalize_method == "rank":
            self.normalize_processor = CSRankNorm()
        elif normalize_method == "zscore":
            self.normalize_processor = CSZScoreNorm()
        else:
            raise ValueError(f"Unknown normalize method: {normalize_method}")

        # 中性化Processor
        self.neutralize_processor = FactorNeutralizer(
            neutralize_factors=neutralize_factors
        )

        # IC监控Processor
        self.ic_monitor = ICMonitorProcessor(ic_threshold=ic_threshold)

    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """执行标准化（使用Qlib内置CSRankNorm/CSZScoreNorm）"""
        return self.normalize_processor(df.copy())

    def neutralize(self, df: pd.DataFrame) -> pd.DataFrame:
        """执行中性化"""
        return self.neutralize_processor(df.copy())

    def monitor_ic(self, df: pd.DataFrame) -> pd.DataFrame:
        """监控IC"""
        return self.ic_monitor(df.copy())

    def get_effective_factors(self) -> List[str]:
        """获取有效因子"""
        return self.ic_monitor.get_effective_factors()


def rank_normalize(df: pd.DataFrame, fields_group: str = None) -> pd.DataFrame:
    """
    截面rank标准化
    使用Qlib内置 CSRankNorm

    Parameters:
    -----------
    df: pd.DataFrame
        因子数据，index为(datetime, instrument)，columns为因子名
    fields_group: str
        要标准化的因子组

    Returns:
    --------
    pd.DataFrame: 标准化后的因子
    """
    processor = CSRankNorm(fields_group=fields_group)
    return processor(df.copy())


def zscore_normalize(df: pd.DataFrame, fields_group: str = None) -> pd.DataFrame:
    """
    截面z-score标准化
    使用Qlib内置 CSZScoreNorm

    Returns:
    --------
    pd.DataFrame: 标准化后的因子
    """
    processor = CSZScoreNorm(fields_group=fields_group)
    return processor(df.copy())


def get_example_data():
    """获取示例数据用于测试"""
    qlib.init(provider_uri=config.PROVIDER_URI, region=REG_CN)

    instruments = D.instruments(config.MARKET_TRAIN)
    fields = ["$close"]

    data = D.features(
        instruments,
        fields,
        start_time=config.TRAIN_START,
        end_time=config.TRAIN_END,
    )

    return data


if __name__ == "__main__":
    print("=" * 60)
    print("L2 信号标准化模块 - 使用Qlib内置Processor")
    print("=" * 60)

    # 加载示例数据
    print("\n[1] 加载示例数据...")
    data = get_example_data()
    print(f"    数据形状: {data.shape}")
    print(f"    列名: {data.columns.tolist()}")

    # 测试CSRankNorm
    print("\n[2] 测试截面Rank标准化 (CSRankNorm)...")
    processor = CSRankNorm()
    result = processor(data.copy())
    print(f"    结果形状: {result.shape}")
    print(f"    结果范围: [{result.min().min():.2f}, {result.max().max():.2f}]")

    # 测试CSZScoreNorm
    print("\n[3] 测试截面ZScore标准化 (CSZScoreNorm)...")
    processor = CSZScoreNorm()
    result = processor(data.copy())
    print(f"    结果形状: {result.shape}")
    print(f"    结果均值: {result.mean().mean():.4f}")
    print(f"    结果标准差: {result.std().mean():.4f}")

    print("\n" + "=" * 60)
    print("L2 信号标准化模块测试完成")
    print("=" * 60)