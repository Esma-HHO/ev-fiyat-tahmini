"""Geçmiş dört çeyreğin getirilerinden gelecek h çeyrek toplam log değişimi."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from preprocess import DATA, ROOT


def ratio(prices, h):
    log = np.log(prices)
    features = np.lib.stride_tricks.sliding_window_view(np.diff(log), 4)
    target = log[4+h:] - log[4:-h]
    model = Ridge(alpha=1).fit(features[:-h], target)
    return np.exp(model.predict(features[-1:])[0])


def run():
    series = pd.read_csv(DATA / "turkiye.csv", index_col=0).iloc[:, 0]
    dates = pd.PeriodIndex(series.index, freq="Q")
    assert dates.equals(pd.period_range(dates.min(),dates.max(),freq="Q")) and dates.is_unique and dates[-1] == pd.Period("2026Q2")
    prices = series.to_numpy()
    rows = []
    for h in range(1, 15):
        errors = []
        for t in range(len(prices)-12, len(prices)):
            known = prices[:t-h+1]
            actual = prices[t]/known[-1]
            errors.append([abs(ratio(known,h)/actual-1), abs(1/actual-1)])
        mae, flat = np.mean(errors,axis=0)*100
        rows.append([str(dates[-1]+h), h, ratio(prices,h)*prices[-1]/prices[-2], mae, flat])
    out = pd.DataFrame(rows, columns=["date","h","factor","mape","flat_mape"])
    print(out.round(2))
    out.to_csv(ROOT/"report/forecast.csv",index=False)


if __name__ == "__main__":
    run()
