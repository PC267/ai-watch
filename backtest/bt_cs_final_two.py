#!/usr/bin/env python3
"""最终两段式：仅其他月加「剔±10%外」，强势月保持不变

对比当前生产 vs 改进后
"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd
BASE='/vol1/1000/docker/ai-watch'
sys.path.insert(0,BASE)
replay=pd.read_pickle(os.path.join(BASE,'results','csma60_replay_800.pkl')); replay['date']=pd.to_datetime(replay['date']); replay['code']=replay['code'].astype(str)
ma=pd.read_pickle(os.path.join(BASE,'results','csma_ma5_10.pkl')); ma['date']=pd.to_datetime(ma['date']); ma['code']=ma['code'].astype(str)
df=replay.merge(ma[['date','code','p_ma5','p_ma10']],on=['date','code'],how='left')
pv=pd.read_pickle(os.path.join(BASE,'results','csma_predvol_800.pkl')); pv['date']=pd.to_datetime(pv['date']); pv['code']=pv['code'].astype(str)
df=df.merge(pv,on=['date','code'],how='left')
FW={"atr_pct":0.30,"rsi14":0.18,"p_ma60":0.20,"ma60_slope":0.12,"vol_ratio":0.12,"ret20":0.08}
NEG=("atr_pct","rsi14","p_ma60","vol_ratio","ret20")
tot=pd.Series(0.0,index=df.index)
for c,w in FW.items():
    v=pd.to_numeric(df[c],errors='coerce'); r=v.groupby(df['date']).rank(pct=True,na_option='keep').fillna(0.5)
    if c in NEG: r=1.0-r
    tot=tot+r*w
df['cs_score']=tot*5.0
df['cs_cut']=df.groupby('date')['cs_score'].transform(lambda s:np.nanquantile(s,0.80))
base=df[df['cs_score']>=df['cs_cut']].copy()
base['month']=base['date'].dt.month
STRONG={2,4,10}

def seg_cur(base):
    """当前生产两段式"""
    st=base[base['month'].isin(STRONG)]; ot=base[~base['month'].isin(STRONG)]
    st=st[st['pred_vol']<3.5]; st=st[~(st['p_ma5'].abs()<=2)]
    ot=ot[ot['pred_vol']<3.5]; ot=ot[~((ot['p_ma5'].abs()<=2)|(ot['p_ma10'].abs()<=2))]
    return pd.concat([st,ot])

def seg_new(base):
    """仅其他月加 剔±10%外；强势月不变"""
    st=base[base['month'].isin(STRONG)]; ot=base[~base['month'].isin(STRONG)]
    st=st[st['pred_vol']<3.5]; st=st[~(st['p_ma5'].abs()<=2)]
    ot=ot[ot['pred_vol']<3.5]; ot=ot[~((ot['p_ma5'].abs()<=2)|(ot['p_ma10'].abs()<=2))]
    ot=ot[(ot['p_ma5'].abs()<=10)&(ot['p_ma10'].abs()<=10)]   # 仅其他月剔±10%外
    return pd.concat([st,ot])

cur=seg_cur(base); new=seg_new(base)

print(f"{'方案':<32}{'信号数':>8}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
print("-"*70)
for label, sub in (("当前生产(两段式)", cur), ("改进:仅其他月剔±10%外", new)):
    print(f"{label:<30}{len(sub):>8}{sub['ret1'].mean():>9.3f}{sub['ret5'].mean():>9.3f}{(sub['ret5']>0).mean()*100:>8.1f}%")

print("\n按年份对比:")
print(f"{'年':<6}{'当前n':>7}{'当前T+5':>9}{'改进n':>7}{'改进T+5':>9}{'差':>8}")
for yr in sorted(cur['date'].dt.year.unique()):
    a=cur[cur['date'].dt.year==yr]; b=new[new['date'].dt.year==yr]
    if len(a)<10: continue
    print(f"{yr:<6}{len(a):>7}{a['ret5'].mean():>9.2f}{len(b):>7}{b['ret5'].mean():>9.2f}{b['ret5'].mean()-a['ret5'].mean():>8.2f}")
