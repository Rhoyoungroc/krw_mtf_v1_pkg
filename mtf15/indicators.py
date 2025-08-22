import pandas as pd, numpy as np
def ema(s: pd.Series, span: int) -> pd.Series: return s.ewm(span=span, adjust=False).mean()
def rma(x: pd.Series, n: int) -> pd.Series: return x.ewm(alpha=1/n, adjust=False).mean()
def true_range(high, low, close):
    prev = close.shift(1)
    return pd.concat([high-low,(high-prev).abs(),(low-prev).abs()],axis=1).max(axis=1)
def atr(h,l,c,n=14): return rma(true_range(h,l,c), n)
def directional_movement(h,l):
    up=h.diff(); down=-l.diff()
    plus=((up>down)&(up>0))*up; minus=((down>up)&(down>0))*down
    return plus.fillna(0), minus.fillna(0)
def adx(h,l,c,n=14):
    tr=true_range(h,l,c); atr_n=rma(tr,n)
    plus_dm,minus_dm=directional_movement(h,l)
    plus_di=100*rma(plus_dm,n)/atr_n; minus_di=100*rma(minus_dm,n)/atr_n
    dx=100*(plus_di-minus_di).abs()/(plus_di+minus_di).replace(0,np.nan)
    return plus_di.fillna(0), minus_di.fillna(0), rma(dx.fillna(0),n).fillna(0)
def rsi(c,n=14):
    d=c.diff(); g=(d.where(d>0,0.0)); lo=(-d.where(d<0,0.0))
    ag=rma(g,n); al=rma(lo,n); rs=ag/al.replace(0,np.nan)
    return (100-(100/(1+rs))).fillna(50)
def macd(c,fast=12,slow=26,sig=9):
    m=ema(c,fast)-ema(c,slow); s=ema(m,sig); return m,s,m-s
def bollinger(c,n=20,n_std=2.0):
    ma=c.rolling(n).mean(); sd=c.rolling(n).std()
    up=ma+n_std*sd; lo=ma-n_std*sd; bw=(up-lo)/ma.replace(0,np.nan)
    return ma,up,lo,bw
def donchian(h,l,n=20): return h.rolling(n).max(), l.rolling(n).min()
def cci(df,n=20):
    tp=(df["high"]+df["low"]+df["close"])/3; sma=tp.rolling(n).mean()
    mad=(tp-sma).abs().rolling(n).mean()
    return ((tp-sma)/(0.015*mad.replace(0,np.nan))).fillna(0)
