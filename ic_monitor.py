"""
IC监控与报告模块
用于监控因子IC表现，实现自动退役机制
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class FactorICRecord:
    """因子IC记录"""
    factor_name: str
    ic_mean: float
    icir: float
    half_life: int
    is_effective: bool
    ic_series: pd.Series


class ICReporter:
    """
    IC监控器
    功能：
    1. 记录多个因子的IC表现
    2. 监控IC半衰期
    3. 自动标记低效因子
    4. 生成IC报告
    """

    def __init__(
        self,
        ic_threshold: float = 0.02,
        icir_threshold: float = 0.3,
        half_life_threshold: int = 60,
    ):
        """
        Parameters:
        -----------
        ic_threshold: float
            IC均值阈值，低于此值标记为低效
        icir_threshold: float
            ICIR阈值，低于此值标记为不稳定
        half_life_threshold: int
            半衰期阈值，低于此值标记为快速衰减
        """
        self.ic_threshold = ic_threshold
        self.icir_threshold = icir_threshold
        self.half_life_threshold = half_life_threshold

        self.records: Dict[str, FactorICRecord] = {}

    def add_factor(
        self,
        factor_name: str,
        ic_series: pd.Series,
        ric_series: Optional[pd.Series] = None,
    ):
        """
        添加因子IC记录

        Parameters:
        -----------
        factor_name: str
            因子名称
        ic_series: pd.Series
            IC时间序列
        ric_series: pd.Series, optional
            排名IC时间序列
        """
        ic_mean = ic_series.mean()
        ic_std = ic_series.std()
        icir = ic_mean / ic_std if ic_std > 0 else 0

        # 计算半衰期
        half_life = self._calc_half_life(ic_series)

        # 判断有效性
        is_effective = (
            ic_mean > self.ic_threshold and
            icir > self.icir_threshold and
            half_life > self.half_life_threshold
        )

        self.records[factor_name] = FactorICRecord(
            factor_name=factor_name,
            ic_mean=ic_mean,
            icir=icir,
            half_life=half_life,
            is_effective=is_effective,
            ic_series=ic_series,
        )

    def _calc_half_life(self, ic_series: pd.Series) -> int:
        """
        计算IC半衰期
        """
        if len(ic_series) < 2:
            return float('inf')

        ic_abs = ic_series.abs()
        initial_ic = ic_abs.iloc[0]

        if initial_ic == 0:
            return 0

        half_ic = initial_ic / 2

        for i in range(1, len(ic_abs)):
            if ic_abs.iloc[i] < half_ic:
                return i

        return len(ic_series)

    def get_effective_factors(self) -> List[str]:
        """
        获取有效因子列表
        """
        return [
            name for name, record in self.records.items()
            if record.is_effective
        ]

    def get_ineffective_factors(self) -> List[str]:
        """
        获取低效因子列表
        """
        return [
            name for name, record in self.records.items()
            if not record.is_effective
        ]

    def auto_retire(self) -> List[str]:
        """
        自动退役低效因子
        返回退役的因子列表
        """
        return self.get_ineffective_factors()

    def generate_report(self) -> pd.DataFrame:
        """
        生成IC报告DataFrame
        """
        if not self.records:
            return pd.DataFrame()

        records = []
        for name, record in self.records.items():
            records.append({
                "factor_name": name,
                "ic_mean": record.ic_mean,
                "icir": record.icir,
                "half_life": record.half_life,
                "is_effective": record.is_effective,
                "status": "active" if record.is_effective else "retired",
            })

        df = pd.DataFrame(records)
        df = df.sort_values("ic_mean", ascending=False)

        return df

    def print_report(self):
        """
        打印IC报告
        """
        df = self.generate_report()

        print("\n" + "=" * 80)
        print("IC 监控报告")
        print("=" * 80)

        print(f"\n阈值设置:")
        print(f"  IC阈值: {self.ic_threshold:.4f}")
        print(f"  ICIR阈值: {self.icir_threshold:.4f}")
        print(f"  半衰期阈值: {self.half_life_threshold} 天")

        effective_count = df["is_effective"].sum()
        total_count = len(df)

        print(f"\n因子状态:")
        print(f"  有效因子: {effective_count} / {total_count}")
        print(f"  低效因子: {total_count - effective_count} / {total_count}")

        print("\n详细因子IC:")
        print(df.to_string(index=False))

        print("\n" + "=" * 80)


class ICMonitor:
    """
    实时IC监控器
    用于在因子计算过程中实时监控IC表现
    """

    def __init__(
        self,
        window: int = 20,  # 滚动窗口大小
        ic_threshold: float = 0.02,
    ):
        self.window = window
        self.ic_threshold = ic_threshold
        self.ic_history: List[float] = []

    def update(self, ic_value: float):
        """
        更新IC值
        """
        self.ic_history.append(ic_value)
        if len(self.ic_history) > self.window:
            self.ic_history.pop(0)

    def is_valid(self) -> bool:
        """
        判断当前IC是否有效
        """
        if len(self.ic_history) < 5:  # 至少需要5个数据点
            return True

        recent_ic = np.mean(self.ic_history[-self.window:])
        return recent_ic > self.ic_threshold

    def get_recent_ic_mean(self) -> float:
        """
        获取最近IC均值
        """
        if not self.ic_history:
            return 0.0
        return np.mean(self.ic_history[-self.window:])


if __name__ == "__main__":
    # 测试代码
    print("ICReporter 测试")

    reporter = ICReporter(
        ic_threshold=0.02,
        icir_threshold=0.3,
        half_life_threshold=60,
    )

    # 模拟添加因子IC记录
    import numpy as np

    np.random.seed(42)
    ic_series = pd.Series(
        np.random.randn(100) * 0.03 + 0.05,
        index=pd.date_range("2020-01-01", periods=100)
    )

    reporter.add_factor("factor_1", ic_series)
    reporter.add_factor("factor_2", ic_series * 0.8)
    reporter.add_factor("factor_3", ic_series * 0.3)  # 低效

    reporter.print_report()