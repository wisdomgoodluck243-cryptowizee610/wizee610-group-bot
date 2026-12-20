"""wizee610 Confluence Trend v3, Python port for GitHub Actions."""
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

# ── TELEGRAM CREDENTIALS ─────────────────────────────────────────────────────
BOT_TOKEN = "9031331092:AAFRmWwh-Ll8h9i7x6IRre48ZQ56cSd3HaE"
CHAT_ID = "-5499759757"

DEFAULTS = dict(
    source="yfinance", ticker="BTC-USD", tf=60, lookback=3000, max_age_bars=3,
    mode="Trend flip",
    min_score=3, one_per=True, cooldown=3, gap_skip=True, crypto=False,
    atr_len=10, atr_mult=4.0, htf_tf=0,
    sweep_len=5, ms_len=3, ema_len=50, delta_len=5, vol_len=20, dbl_tol=0.3, dbl_life=30,
    use_adx=True, adx_min=19.0, use_late=True, max_dist=3.0, use_huge=True, huge_mult=2.0,
    sl_buf=0.15, min_risk=0.5, rr1=1.0, rr2=2.0, rr3=3.0, use_be=True, rev_exit=True,
    use_trail=True, trail_mult=2.0, use_re=True, pb_len=20,
    use_sr=True, sr_len=10, sr_dist=1.0, use_lock=True, lock_tf=240,
    balance=1000.0, risk_pct=1.0, contract=1.0, fx=1.0,
    tick=0.01, digits=2, usd_base=False,
)

STATE_FILE = "state.json"


# ───────────────────────── indicators ─────────────────────────
def rma(x, n):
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
    ohlc = df[["open", "high", "low", "close"]].resample(f"{int(minutes)}min", origin="epoch").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    _, dr = trail(ohlc["high"].to_numpy(), ohlc["low"].to_numpy(), ohlc["close"].to_numpy(),
                  P["atr_len"], P["atr_mult"])
    pos = ohlc.index.searchsorted(df.index, side="right") - 1
    return np.where(pos >= 1, dr[np.clip(pos - 1, 0, None)], 1)


def pivots(h, l, L):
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

        rng = h[i] - l[i]
        clv = ((c[i] - l[i]) - (h[i] - c[i])) / rng if rng > 0 else 0.0
        x = clv * (v[i] if v[i] > 0 else 1.0)
        d_prev = x if np.isnan(d_prev) else alpha * x + (1 - alpha) * d_prev
        delta[i] = d_prev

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
