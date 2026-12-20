"""wizee610 Confluence Trend v3, Python port for GitHub Actions.

Signal only. On every run it downloads recent candles, replays the whole indicator
over them, and sends any NEW event (entry, TP1/2/3, stop, reversal) to Telegram.
What was already sent is remembered in state.json, which the workflow commits back.

Usage:
    python signals.py            normal run (needs TELEGRAM_TOKEN and TELEGRAM_CHAT_ID)
    python signals.py --dry      print the latest events, send nothing, save nothing
"""
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

DEFAULTS = dict(
    # data
    source="yfinance", ticker="BTC-USD", tf=60, lookback=3000, max_age_bars=3,
    # signals
    mode="Trend flip",            # "Both" | "Trend flip" | "Liquidity sweep"
    min_score=3, one_per=True, cooldown=3, gap_skip=True, crypto=False,
    # trend trail
    atr_len=10, atr_mult=4.0, htf_tf=0,   # htf_tf 0 = 4x chart
    # confluence
    sweep_len=5, ms_len=3, ema_len=50, delta_len=5, vol_len=20, dbl_tol=0.3, dbl_life=30,
    # filters
    use_adx=True, adx_min=19.0, use_late=True, max_dist=3.0, use_huge=True, huge_mult=2.0,
    # risk
    sl_buf=0.15, min_risk=0.5, rr1=1.0, rr2=2.0, rr3=3.0, use_be=True, rev_exit=True,
    use_trail=True, trail_mult=2.0, use_re=True, pb_len=20,
    # support/resistance and higher timeframe lock
    use_sr=True, sr_len=10, sr_dist=1.0, use_lock=True, lock_tf=240,
    # position size
    balance=1000.0, risk_pct=1.0, contract=1.0, fx=1.0,
    # instrument
    tick=0.01, digits=2, usd_base=False,   # usd_base: pair starts with USD (USDJPY etc), so fx = 1/price
)

STATE_FILE = "state.json"


# ───────────────────────── indicators ─────────────────────────
def rma(x, n):
    """Wilder smoothing, seeded with the simple average of the first n values (like Pine)."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    valid = np.where(~np.isnan(x))[0]
    if len(valid) == 0:
        return out
    s = valid[0]
    if s + n > len(x):
        return out
    out[s + n - 1] = x[s:s + n].mean()
    a = 1.0 / n
    for i in range(s + n, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def true_range(h, l, c):
    tr = np.empty(len(h))
    tr[0] = h[0] - l[0]
    pc = c[:-1]
    tr[1:] = np.maximum.reduce([h[1:] - l[1:], np.abs(h[1:] - pc), np.abs(l[1:] - pc)])
    return tr


def atr(h, l, c, n):
    return rma(true_range(h, l, c), n)


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def adx(h, l, c, n=14):
    up = np.diff(h, prepend=np.nan)
    dn = -np.diff(l, prepend=np.nan)
    pdm = np.where(np.isnan(up), np.nan, np.where((up > dn) & (up > 0), up, 0.0))
    mdm = np.where(np.isnan(dn), np.nan, np.where((dn > up) & (dn > 0), dn, 0.0))
    tr = rma(true_range(h, l, c), n)
    plus = pd.Series(100 * rma(pdm, n) / tr).ffill().to_numpy()
    minus = pd.Series(100 * rma(mdm, n) / tr).ffill().to_numpy()
    s = plus + minus
    s = np.where(s == 0, 1.0, s)
    return 100 * rma(np.abs(plus - minus) / s, n)


def trail(h, l, c, n, mult):
    """ATR trail (f_trail in the Pine script). Returns the trail line and direction."""
    a = atr(h, l, c, n)
    N = len(c)
    line = np.full(N, np.nan)
    dr = np.ones(N, int)
    up = dn = np.nan
    d = 1
    for i in range(N):
        if np.isnan(a[i]):
            up = dn = np.nan
            dr[i] = d
            continue
        hl2 = (h[i] + l[i]) / 2.0
        u = hl2 - mult * a[i]
        dd = hl2 + mult * a[i]
        if i > 0 and not np.isnan(up) and c[i - 1] > up:
            u = max(u, up)
        if i > 0 and not np.isnan(dn) and c[i - 1] < dn:
            dd = min(dd, dn)
        if d == 1 and c[i] < u:
            d = -1
        elif d == -1 and c[i] > dd:
            d = 1
        up, dn = u, dd
        line[i] = u if d == 1 else dd
        dr[i] = d
    return line, dr


def htf_dirs(df, minutes, P):
    """Trail direction of the last COMPLETED higher timeframe bar, for every chart bar (no repaint)."""
    ohlc = df[["open", "high", "low", "close"]].resample(f"{int(minutes)}min", origin="epoch").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    _, dr = trail(ohlc["high"].to_numpy(), ohlc["low"].to_numpy(), ohlc["close"].to_numpy(),
                  P["atr_len"], P["atr_mult"])
    pos = ohlc.index.searchsorted(df.index, side="right") - 1
    return np.where(pos >= 1, dr[np.clip(pos - 1, 0, None)], 1)


def pivots(h, l, L):
    """Confirmed pivots: value is reported on the bar that confirms it (L bars after the pivot)."""
    N = len(h)
    ph = np.full(N, np.nan)
    pl = np.full(N, np.nan)
    for i in range(2 * L, N):
        c = i - L
        wh = h[c - L:i + 1]
        if h[c] == wh.max() and (wh == h[c]).sum() == 1:
            ph[i] = h[c]
        wl = l[c - L:i + 1]
        if l[c] == wl.min() and (wl == l[c]).sum() == 1:
            pl[i] = l[c]
    return ph, pl


# ───────────────────────── per bar state ─────────────────────────
def prepare(df, P):
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    v = df["volume"].fillna(0).to_numpy(float)
    N = len(c)
    idx = df.index
    tf = P["tf"]

    A = atr(h, l, c, 14)
    E = ema(c, P["ema_len"])
    PB = ema(c, P["pb_len"])
    AD = adx(h, l, c, 14)
    tl, td = trail(h, l, c, P["atr_len"], P["atr_mult"])

    hdir = htf_dirs(df, P["htf_tf"] or tf * 4, P)
    lock_active = bool(P["use_lock"] and tf < P["lock_tf"])
    ldir = htf_dirs(df, P["lock_tf"], P) if lock_active else np.zeros(N, int)

    sph, spl = pivots(h, l, P["sweep_len"])
    mph, mpl = pivots(h, l, P["ms_len"])
    qh, ql = pivots(h, l, P["sr_len"])

    vavg = pd.Series(v).rolling(P["vol_len"]).mean().to_numpy()
    volok = (vavg > 0) & (v > vavg)

    brk = np.zeros(N, bool)
    if tf < 1440 and not P["crypto"] and N > 1:
        gap = np.diff(idx.asi8) / 1e9
        brk[1:] = gap > tf * 60 + 1800

    sw_up, sw_lo, sr_up, sr_lo = [], [], [], []
    sweepH = np.zeros(N, bool)
    sweepL = np.zeros(N, bool)
    roomU = np.ones(N, bool)
    roomD = np.ones(N, bool)
    ms = np.zeros(N, int)
    delta = np.zeros(N)
    dblT = np.zeros(N, bool)
    dblB = np.zeros(N, bool)

    last_ph = last_pl = np.nan
    ms_t = 0
    d_prev = np.nan
    alpha = 2.0 / (P["delta_len"] + 1.0)
    prev_sph = prev_spl = np.nan
    top_bar = bot_bar = -10 ** 9

    for i in range(N):
        # liquidity sweeps
        hit = False
        for k in range(len(sw_up) - 1, -1, -1):
            lv = sw_up[k]
            if h[i] > lv:
                sw_up.pop(k)
                if o[i] <= lv and c[i] < lv:
                    hit = True
        if not np.isnan(sph[i]):
            sw_up.append(sph[i])
            if len(sw_up) > 50:
                sw_up.pop(0)
        sweepH[i] = hit

        hit = False
        for k in range(len(sw_lo) - 1, -1, -1):
            lv = sw_lo[k]
            if l[i] < lv:
                sw_lo.pop(k)
                if o[i] >= lv and c[i] > lv:
                    hit = True
        if not np.isnan(spl[i]):
            sw_lo.append(spl[i])
            if len(sw_lo) > 50:
                sw_lo.pop(0)
        sweepL[i] = hit

        # market structure
        if not np.isnan(mph[i]):
            last_ph = mph[i]
        if not np.isnan(mpl[i]):
            last_pl = mpl[i]
        if not np.isnan(last_ph) and c[i] > last_ph:
            ms_t = 1
            last_ph = np.nan
        if not np.isnan(last_pl) and c[i] < last_pl:
            ms_t = -1
            last_pl = np.nan
        ms[i] = ms_t

        # delta estimated from where the candle closes in its range
        rng = h[i] - l[i]
        clv = ((c[i] - l[i]) - (h[i] - c[i])) / rng if rng > 0 else 0.0
        x = clv * (v[i] if v[i] > 0 else 1.0)
        d_prev = x if np.isnan(d_prev) else alpha * x + (1 - alpha) * d_prev
        delta[i] = d_prev

        # double top / bottom
        a = A[i]
        if not np.isnan(sph[i]):
            if not np.isnan(prev_sph) and not np.isnan(a) and abs(sph[i] - prev_sph) <= P["dbl_tol"] * a:
                top_bar = i
            prev_sph = sph[i]
        if not np.isnan(spl[i]):
            if not np.isnan(prev_spl) and not np.isnan(a) and abs(spl[i] - prev_spl) <= P["dbl_tol"] * a:
                bot_bar = i
            prev_spl = spl[i]
        dblT[i] = i - top_bar <= P["dbl_life"]
        dblB[i] = i - bot_bar <= P["dbl_life"]

        # support / resistance room
        clear = True
        for k in range(len(sr_up) - 1, -1, -1):
            lv = sr_up[k]
            if c[i] > lv:
                sr_up.pop(k)
            elif abs(lv - c[i]) < P["sr_dist"] * a:
                clear = False
        if not np.isnan(qh[i]):
            sr_up.append(qh[i])
            if len(sr_up) > 30:
                sr_up.pop(0)
        roomU[i] = clear

        clear = True
        for k in range(len(sr_lo) - 1, -1, -1):
            lv = sr_lo[k]
            if c[i] < lv:
                sr_lo.pop(k)
            elif abs(lv - c[i]) < P["sr_dist"] * a:
                clear = False
        if not np.isnan(ql[i]):
            sr_lo.append(ql[i])
            if len(sr_lo) > 30:
                sr_lo.pop(0)
        roomD[i] = clear

    return dict(o=o, h=h, l=l, c=c, idx=idx, A=A, E=E, PB=PB, AD=AD, tl=tl, td=td,
                hdir=hdir, ldir=ldir, lock_active=lock_active, sweepH=sweepH, sweepL=sweepL,
                ms=ms, delta=delta, volok=volok, dblT=dblT, dblB=dblB,
                roomU=roomU, roomD=roomD, brk=brk)


# ───────────────────────── trade engine ─────────────────────────
def run_engine(df, P):
    S = prepare(df, P)
    o, h, l, c, idx = S["o"], S["h"], S["l"], S["c"], S["idx"]
    A, E, PB, AD, tl, td = S["A"], S["E"], S["PB"], S["AD"], S["tl"], S["td"]
    N = len(c)
    tick = P["tick"]
    use_flip = P["mode"] != "Liquidity sweep"
    use_sweep = P["mode"] != "Trend flip"
    rr1, rr2, rr3 = P["rr1"], P["rr2"], P["rr3"]
    ev = []

    def add(kind, i, **kw):
        ev.append(dict(type=kind, i=i, time=idx[i], **kw))

    def rnd(x):
        return round(x / tick) * tick

    def lots_for(dist, price):
        fx = 1.0 / price if P["usd_base"] else P["fx"]
        raw = P["balance"] * P["risk_pct"] / 100.0 / (dist * P["contract"] * fx)
        return math.floor(raw * 100) / 100

    pos = 0
    entry = sl = risk = tp1 = tp2 = tp3 = np.nan
    hits = 0
    banked = 0.0
    entry_bar = -1
    armed = 0
    arm_bar = -1
    re_used = False
    last_entry = -100000
    last_sig = 0

    for i in range(1, N):
        tdir, prev = td[i], td[i - 1]
        if last_sig != 0 and tdir != prev and tdir == -last_sig:
            last_sig = 0
        a = A[i]
        if np.isnan(a) or np.isnan(E[i]):
            continue

        adx_ok = (not P["use_adx"]) or AD[i] >= P["adx_min"]
        dist_ok = (not P["use_late"]) or abs(c[i] - E[i]) <= P["max_dist"] * a
        size_ok = (not P["use_huge"]) or (h[i] - l[i]) <= A[i - 1] * P["huge_mult"]
        hold = P["gap_skip"] and S["brk"][i]
        ready = (adx_ok and dist_ok and size_ok and not hold
                 and i > max(P["ema_len"], P["vol_len"]) and i - last_entry > P["cooldown"])

        sc_l = (int(S["hdir"][i] == 1) + int(S["ms"][i] == 1) + int(c[i] > E[i]) + int(S["delta"][i] > 0)
                + int(S["volok"][i]) + int(S["dblB"][i]))
        sc_s = (int(S["hdir"][i] == -1) + int(S["ms"][i] == -1) + int(c[i] < E[i]) + int(S["delta"][i] < 0)
                + int(S["volok"][i]) + int(S["dblT"][i]))
        allow_l = (not P["use_sr"] or S["roomU"][i]) and (not S["lock_active"] or S["ldir"][i] == 1)
        allow_s = (not P["use_sr"] or S["roomD"][i]) and (not S["lock_active"] or S["ldir"][i] == -1)

        flip_l = tdir == 1 and prev == -1
        flip_s = tdir == -1 and prev == 1
        raw_l = (use_flip and ((tdir == 1) if P["one_per"] else flip_l)) or (use_sweep and S["sweepL"][i])
        raw_s = (use_flip and ((tdir == -1) if P["one_per"] else flip_s)) or (use_sweep and S["sweepH"][i])
        sig_l = (ready and raw_l and not raw_s and sc_l >= P["min_score"] and allow_l
                 and (not P["one_per"] or last_sig != 1))
        sig_s = (ready and raw_s and not raw_l and sc_s >= P["min_score"] and allow_s
                 and (not P["one_per"] or last_sig != -1))

        if pos != 0 and i > entry_bar:
            stop_hit = l[i] <= sl if pos == 1 else h[i] >= sl
            if stop_hit:
                res = banked + (1.0 - hits / 3.0) * pos * (sl - entry) / risk
                if hits >= 2 and P["use_trail"]:
                    kind = "TRAIL"
                elif P["use_be"] and hits > 0:
                    kind = "BE"
                else:
                    kind = "SL"
                add(kind, i, price=sl, result=res)
                if P["use_re"] and not re_used and tdir == pos:
                    armed = pos
                    arm_bar = i
                pos = 0
            else:
                best = h[i] if pos == 1 else l[i]
                if hits == 0 and pos * (best - tp1) >= 0:
                    hits = 1
                    banked += rr1 / 3.0
                    add("TP1", i, price=tp1)
                    if P["use_be"]:
                        sl = entry
                if hits == 1 and pos * (best - tp2) >= 0:
                    hits = 2
                    banked += rr2 / 3.0
                    add("TP2", i, price=tp2)
                if hits == 2 and pos * (best - tp3) >= 0:
                    hits = 3
                    banked += rr3 / 3.0
                    add("TP3", i, price=tp3, result=banked)
                    pos = 0

        if P["use_trail"] and pos != 0 and hits >= 2:
            cand = c[i] - pos * P["trail_mult"] * a
            if pos == 1:
                cand = min(max(cand, tp1), c[i] - tick)
            else:
                cand = max(min(cand, tp1), c[i] + tick)
            cand = rnd(cand)
            sl = max(sl, cand) if pos == 1 else min(sl, cand)

        if tdir != prev:
            re_used = False
            armed = 0

        if P["rev_exit"] and P["one_per"] and P["mode"] == "Trend flip" and pos != 0 \
                and tdir != prev and tdir == -pos:
            res = banked + (1.0 - hits / 3.0) * pos * (c[i] - entry) / risk
            add("FLIP", i, price=c[i], result=res)
            pos = 0

        can_re = ready and pos == 0 and armed != 0 and tdir == armed and i > arm_bar
        re_l = (can_re and armed == 1 and l[i] <= PB[i] and c[i] > PB[i] and c[i] > o[i]
                and sc_l >= P["min_score"] and allow_l)
        re_s = (can_re and armed == -1 and h[i] >= PB[i] and c[i] < PB[i] and c[i] < o[i]
                and sc_s >= P["min_score"] and allow_s)
        want = 1 if sig_l else -1 if sig_s else 1 if re_l else -1 if re_s else 0
        is_re = (not sig_l and not sig_s) and (re_l or re_s)
        can_open = want != 0 and (pos == 0 or (P["rev_exit"] and want != pos))
        if can_open:
            if pos != 0:
                res = banked + (1.0 - hits / 3.0) * pos * (c[i] - entry) / risk
                add("OPPOSITE", i, price=c[i], result=res)

            raw_sl = tl[i]
            if want == 1 and S["sweepL"][i] and use_sweep:
                raw_sl = l[i] - P["sl_buf"] * a
            if want == -1 and S["sweepH"][i] and use_sweep:
                raw_sl = h[i] + P["sl_buf"] * a

            entry = c[i]
            risk = max(want * (c[i] - raw_sl), P["min_risk"] * a, tick)
            risk = max(rnd(risk), tick)
            sl = entry - want * risk
            tp1 = entry + want * risk * rr1
            tp2 = entry + want * risk * rr2
            tp3 = entry + want * risk * rr3
            pos = want
            hits = 0
            banked = 0.0
            entry_bar = i
            armed = 0
            if is_re:
                re_used = True
            last_entry = i
            last_sig = want

            by_sweep = use_sweep and (S["sweepL"][i] if want == 1 else S["sweepH"][i])
            add("BUY" if want == 1 else "SELL", i, entry=entry, sl=sl, tp1=tp1, tp2=tp2, tp3=tp3,
                lots=lots_for(risk, entry), score=sc_l if want == 1 else sc_s, re=is_re, sweep=bool(by_sweep))
    return ev


# ───────────────────────── data ─────────────────────────
def fetch(P):
    tf = int(P["tf"])
    if P["source"] == "kraken":
        base = tf if tf in (1, 5, 15, 30, 60, 240, 1440) else 60
        r = requests.get("https://kraken.com",
                         params={"pair": P["ticker"], "interval": base}, timeout=30)
        r.raise_for_status()
        res = r.json()
        if res.get("error"):
            raise RuntimeError(f"Kraken: {res['error']}")
        key = [k for k in res["result"] if k != "last"][0]
        df = pd.DataFrame(res["result"][key],
                          columns=["t", "open", "high", "low", "close", "vwap", "volume", "n"])
        df.index = pd.to_datetime(df["t"].astype(int), unit="s", utc=True)
        df = df[["open", "high", "low", "close", "volume"]].astype(float)
    else:
        import yfinance as yf
        imap = {1: "1m", 5: "5m", 15: "15m", 30: "30m", 60: "60m", 1440: "1d"}
        pmap = {1: "7d", 5: "60d", 15: "60d", 30: "60d", 60: "730d", 1440: "5y"}
        base = tf if tf in imap else 60
        raw = yf.Ticker(P["ticker"]).history(period=pmap[base], interval=imap[base], auto_adjust=False)
        if raw is None or raw.empty:
            raise RuntimeError(f"No data returned for {P['ticker']}")
        df = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].astype(float)
        df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated()].sort_index().dropna(subset=["open", "high", "low", "close"])
    if base != tf:
        df = df.resample(f"{tf}min", origin="epoch").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna(subset=["open"])
    now = pd.Timestamp.now(tz="UTC")
    df = df[df.index + pd.Timedelta(minutes=tf) <= now]
    return df.iloc[-int(P["lookback"]):]


# ───────────────────────── messages & charts ─────────────────────────
def tf_label(tf):
    if tf % 1440 == 0:
        return f"D{tf // 1440}" if tf > 1440 else "D1"
    if tf % 60 == 0:
        return f"H{tf // 60}"
    return f"M{tf}"


def fmt(ev, name, P):
    d = int(P["digits"])

    def px(x):
        return f"{x:.{d}f}"

    head = f"{name} ({tf_label(P['tf'])})"
    t = ev["type"]
    r = ev.get("result")
    rtxt = f"\nResult: {r:.2f} R" if r is not None else ""
    if t in ("BUY", "SELL"):
        lots = ev["lots"]
        lot_txt = "Below 0.01, skip" if lots < 0.01 else f"{lots:g}"
        return (("🟢 BUY " if t == "BUY" else "🔴 SELL ") + ("RE-ENTRY " if ev["re"] else "")
                + f"{ev['score']}/6: {head}"
                + f"\nTrigger: {'Liquidity sweep' if ev['sweep'] else 'Trend flip'}"
                + f"\nEntry: {px(ev['entry'])}\nSL: {px(ev['sl'])}"
                + f"\nTP1: {px(ev['tp1'])}\nTP2: {px(ev['tp2'])}\nTP3: {px(ev['tp3'])}"
                + f"\nLot size: {lot_txt}")
    if t in ("TP1", "TP2", "TP3"):
        return f"💰 {t} HIT: {head} | Level: {px(ev['price'])}" + (rtxt if t == "TP3" else "")
    if t == "SL":
        return f"🛑 SL HIT: {head} | Price: {px(ev['price'])}{rtxt}"
    if t == "BE":
        return f"🛡 STOPPED AT ENTRY: {head} | Price: {px(ev['price'])}{rtxt}"
      if t == "TRAIL":
        return f"🏁 TRAILING STOP HIT: {head} | Price: {px(ev['price'])}{rtxt}"
    if t == "FLIP":
        return f"🔄 TREND REVERSED: {head}\nClosed at {px(ev['price'])}{rtxt}"
    if t == "OPPOSITE":
        return f"🔁 OPPOSITE SIGNAL, TRADE CLOSED: {head}\nClosed at {px(ev['price'])}{rtxt}"
    return f"{t}: {head}"


def make_chart(df, ev, name, P):
    import mplfinance as mpf
    sub = df.iloc[max(0, ev["i"] - 60):ev["i"] + 1].copy()
    sub.index.name = "Date"
    hlines = dict(
        hlines=[ev["entry"], ev["sl"], ev["tp1"], ev["tp2"], ev["tp3"]],
        colors=["#2196f3", "#f44336", "#4caf50", "#4caf50", "#4caf50"],
        linestyle=["-", "--", ":", ":", ":"],
        linewidths=[1.5, 1.5, 1.2, 1.2, 1.2],
    )
    path = "chart.png"
    mpf.plot(
        sub, type="candle", style="charles",
        title=f"\n{name} ({tf_label(P['tf'])}) - {ev['type']} {ev['score']}/6",
        hlines=hlines, volume=False,
        savefig=dict(fname=path, dpi=130, bbox_inches="tight")
    )
    return path


def send_telegram(text, photo_path=None):
    token = os.environ.get("TELEGRAM_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("[no Telegram secrets set] " + text.replace("\n", " | "))
        return True
    base = "https://api." + "telegram.org/bot" + token
    try:
        if photo_path and os.path.exists(photo_path):
            with open(photo_path, "rb") as img:
                r = requests.post(
                    f"{base}/sendPhoto",
                    data={"chat_id": chat, "caption": text},
                    files={"photo": img},
                    timeout=25
                )
        else:
            r = requests.post(
                f"{base}/sendMessage",
                data={"chat_id": chat, "text": text},
                timeout=20
            )
        if r.status_code != 200:
            print(f"Telegram error {r.status_code}: {r.text[:200]}")
            return False
        return True
    except requests.RequestException as e:
        print(f"Telegram error: {e}")
        return False


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {"sent": {}, "heartbeat": ""}


def main():
    dry = "--dry" in sys.argv
    with open("config.json") as f:
        cfg = json.load(f)
    state = load_state()
    state.setdefault("sent", {})
    failed = False

    for sym in cfg["symbols"]:
        P = {**DEFAULTS, **cfg.get("params", {}), **sym}
        name = P["name"]
        try:
            df = fetch(P)
            if len(df) < 200:
                print(f"{name}: only {len(df)} bars, skipping")
                continue
            events = run_engine(df, P)
        except Exception as e:
            print(f"{name}: failed ({e})")
            failed = True
            continue

        last_i = len(df) - 1
        print(f"{name}: {len(df)} bars, last closed bar {df.index[-1]}, {len(events)} events in window")

        if dry:
            for ev in events[-10:]:
                print(f"  {ev['time']}  age {last_i - ev['i']}  {fmt(ev, name, P).splitlines()[0]}")
            continue

        first_run = name not in state["sent"]
        keys = state["sent"].setdefault(name, [])
        for ev in events:
            key = f"{ev['type']}|{ev['time'].isoformat()}"
            if key in keys:
                continue
            if first_run or last_i - ev["i"] > P["max_age_bars"]:
                keys.append(key)
                continue
            photo = make_chart(df, ev, name, P) if ev["type"] in ("BUY", "SELL") else None
            if send_telegram(fmt(ev, name, P), photo):
                keys.append(key)
            else:
                failed = True
        state["sent"][name] = keys[-300:]
        if first_run:
            print(f"{name}: first run, existing history marked as seen, nothing sent")

    if not dry:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        state["heartbeat"] = today
        with open(STATE_FILE, "w") as f:
            json.dump(state, f, indent=1)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

