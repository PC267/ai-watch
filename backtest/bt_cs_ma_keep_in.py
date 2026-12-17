#!/usr/bin/env python3
"""截面優選逻辑改为：保留 MA5 或 MA10 在 ±2% 内的标的

对比 全年 / 强势月 / 其他月 三种口径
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
df['cs_score']=tot*5.0; df['final']=df['cs_score']*0.72
df['cs_cut']=df.groupby('date')['cs_score'].transform(lambda s:np.nanquantile(s,0.80))
base=df[df['cs_score']>=df['cs_cut']].copy()
base['month']=base['date'].dt.month

# 保留 MA5 或 MA10 在 ±2% 内
keep_in = base[((base['p_ma5']>=-2)&(base['p_ma5']<=2))|((base['p_ma10']>=-2)&(base['p_ma10']<=2))]
# 对照：保留 MA5 和 MA10 都 >|2% (原逻辑)
keep_out = base[((base['p_ma5']<-2)|(base['p_ma5']>2))&((base['p_ma10']<-2)|(base['p_ma10']>2))]

STRONG={2,4,10}
print(f"截面優選池: {len(base)} 条")
print(f"{'方案':<40}{'信号数':>8}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
print("-"*78)
def ev(label, sub):
    if len(sub)<100:
        print(f"  {label:<38}{len(sub):>8}  样本不足")
        return
    r1=sub['ret1'].mean(); r5=sub['ret5'].mean(); w5=(sub['ret5']>0).mean()*100
    print(f"  {label:<38}{len(sub):>8}{r1:>9.3f}{r5:>9.3f}{w5:>8.1f}%")

ev("A 截面優選原", base)
ev("B 保留MA5或MA10±2%内(全年)", keep_in)
ev("C 保留两者都>|2%(全年,原逻辑)", keep_out)
# 分月
ev("D 保留±2%内(强势月2,4,10)", keep_in[keep_in['month'].isin(STRONG)])
ev("E 保留±2%内(其他月)", keep_in[~keep_in['month'].isin(STRONG)])
ev("F 保留±2%内+振幅<3.5(全年)", keep_in[keep_in['pred_vol']<3.5])
ev("G 保留±2%内+振幅<3.5(强势月)", keep_in[keep_in['month'].isin(STRONG)][keep_in['pred_vol']<3.5])
ev("H 保留±2%内+振幅<3.5(其他月)", keep_in[~keep_in['month'].isin(STRONG)][keep_in['pred_vol']<3.5])
