"""Offline cross-sectional IC example on synthetic data."""
import numpy as np
import pandas as pd
from ic_monitor import ICReporter

rng = np.random.default_rng(42)
factor = pd.DataFrame(rng.normal(size=(120,100)))
target = .03*factor + rng.normal(size=factor.shape)
report = ICReporter()
for name, x in [('feature',factor),('noise',pd.DataFrame(rng.normal(size=factor.shape)))]:
    report.add_factor(name,x.corrwith(target,axis=1),
                      x.rank(axis=1).corrwith(target.rank(axis=1),axis=1))
print(report.generate_report().to_string(index=False))
