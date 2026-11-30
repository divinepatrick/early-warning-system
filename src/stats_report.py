import numpy as np
import pandas as pd
import statsmodels.api as sm
from config import DATA_FILE, PASS_MARK, REPORT_DIR

PREDICTORS = ["studytime", "failures", "absences", "higher", "famsup", "G1"]

df = pd.read_csv(DATA_FILE, sep=";")
y = (df["G3"] < PASS_MARK).astype(int)
X = pd.get_dummies(df[PREDICTORS], drop_first=True).astype(float)
X = sm.add_constant(X)

res = sm.Logit(y, X).fit(disp=False)
ci = res.conf_int()
table = pd.DataFrame({
    "coef": res.params,
    "odds_ratio": np.exp(res.params),
    "ci_low": np.exp(ci[0]),
    "ci_high": np.exp(ci[1]),
    "p_value": res.pvalues,
}).round(4)

REPORT_DIR.mkdir(exist_ok=True)
table.to_csv(REPORT_DIR / "hypothesis_tests.csv")
print(res.summary())
print(table)