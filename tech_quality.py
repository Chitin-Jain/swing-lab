"""Technique 9: Quality leaders (monthly). Near 52-week high + 12-month momentum + low volatility."""
import numpy as np
import pandas as pd
from regime import market_up
from tech_momentum import month_end_flags

META = {
    "id": "quality_leaders", "name": "Quality leaders (monthly)", "hold": "M", "max_hold": 45, "stop_atr": 2.5,
    "rules": {
        "entry": "On the last trading day of each month, rank liquid stocks above their 200-day average on three things equally weighted: closeness to the 252-day high, return over months 2 to 12 back, and low 60-day volatility (calm stocks rank higher). Buy the top 10, but only while the average liquid stock is above its own 100-day average. Entry at the next day's open.",
        "exit": "On the last trading day of each month, sell if the stock has dropped out of the top 25. Also sells after 45 trading days.",
        "stop": "2.5 times the 14-day average true range below the entry price.",
    },
}


def signals(P, cfg):
    c, liq = P["close"], P["liquid"]
    hi252 = c.rolling(252, min_periods=200).max()
    mom = c.shift(21) / c.shift(252) - 1
    vol60 = c.pct_change().rolling(60, min_periods=60).std()
    rk = lambda x: x.where(liq).rank(axis=1, pct=True)
    score = (rk(c / hi252) + rk(mom) + rk(-vol60)) / 3
    score = score.where(liq & (c > c.rolling(200, min_periods=200).mean()))
    rank = score.rank(axis=1, ascending=False)
    me = pd.Series(month_end_flags(c.index), index=c.index)
    me_df = pd.DataFrame(np.repeat(me.values[:, None], c.shape[1], axis=1), index=c.index, columns=c.columns)
    up = market_up(P)
    up_df = pd.DataFrame(np.repeat(up.values[:, None], c.shape[1], axis=1), index=c.index, columns=c.columns)
    return {"entry": ((rank <= 10) & me_df & up_df).fillna(False), "score": score,
            "exit": ((~(rank <= 25)) & me_df).fillna(False),
            "picks": picks(P, cfg, score, rank, up, c / hi252, mom, vol60)}


# Measured on this rule's own 281 historical entries (2019-2026): how often price touched entry + k x ATR
# before the 2.5 x ATR stop within 45 trading days. Planning figures, not promises.
TARGET_ATR = 3.0
HIT_RATE = {"2019-23": 51, "2024-26": 42}
MEDIAN_DAYS_TO_TARGET = {"2019-23": 10, "2024-26": 15}


def picks(P, cfg, score, rank, up, prox, mom, vol60):
    """Today's ten best-ranked stocks with price, target, stop and holding window."""
    c, atr = P["close"], P["atr"]
    last = c.index[-1]
    top = rank.iloc[-1].dropna().sort_values().head(10)
    in10 = (rank <= 10)
    days20 = in10.iloc[-20:].sum()                                 # sessions in the top 10 out of the last 20
    def streak(sym):
        n = 0
        for v in in10[sym].values[::-1]:
            if not v:
                break
            n += 1
        return n
    eq = cfg["capital"]
    as_of = pd.Timestamp(last)
    review = as_of + pd.offsets.BMonthEnd(0)                      # last business day of this month
    latest_exit = as_of + pd.Timedelta(days=63)                   # about 45 trading sessions
    rows = []
    for sym, rk in top.items():
        px, a = float(c[sym].iloc[-1]), float(atr[sym].iloc[-1])
        if not np.isfinite(a) or a <= 0:
            continue
        stop, target = px - META["stop_atr"] * a, px + TARGET_ATR * a
        qty = int(min(eq * cfg["risk_pct"] / 100 / (px - stop), eq * cfg["max_position_pct"] / 100 / px))
        rows.append({"rank": int(rk), "symbol": sym, "close": px, "target": target, "stop": stop,
                     "upside_pct": (target / px - 1) * 100, "downside_pct": (stop / px - 1) * 100,
                     "atr_pct": a / px * 100, "from_52w_high_pct": (float(prox[sym].iloc[-1]) - 1) * 100,
                     "ret_12m_pct": float(mom[sym].iloc[-1]) * 100, "vol60_pct": float(vol60[sym].iloc[-1]) * 100,
                     "qty": qty, "days_top10": int(days20[sym]), "streak": streak(sym)})
    rows.sort(key=lambda r: (-r["days_top10"], -r["streak"], r["rank"]))   # steadiest leaders first; still exactly the top 10
    universe = [str(s) for s in rank.iloc[-1].dropna().sort_values().head(30).index]   # for the practice-trade tab
    return {"universe": universe, "market_ok": bool(up.iloc[-1]), "as_of": last, "review_date": review.strftime("%Y-%m-%d"),
            "latest_exit": latest_exit.strftime("%Y-%m-%d"), "max_sessions": META["max_hold"],
            "target_atr": TARGET_ATR, "stop_atr": META["stop_atr"], "hit_rate": HIT_RATE,
            "median_days_to_target": MEDIAN_DAYS_TO_TARGET, "rows": rows}
