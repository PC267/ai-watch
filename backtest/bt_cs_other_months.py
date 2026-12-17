#!/usr/bin/env python3
"""除2/4/10月外，各过滤方案对比，找其他月份最优"""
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
other=base[~base['month'].isin([2,4,10])].copy()   # 除2/4/10月

def m5ex(s): return s[~((s['p_ma5']>-2)&(s['p_ma5']<2))]
def m10ex(s): return s[~((s['p_ma10']>-2)&(s['p_ma10']<2))]

print(f"除2/4/10月池: {len(other)} 条 (基准截面優選)")
print(f"{'方案':<46}{'信号数':>8}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
print("-"*82)
def ev(label, sub):
    if len(sub)<100:
        print(f"  {label:<44}{len(sub):>8}  样本不足")
        return
    r1=sub['ret1'].mean(); r5=sub['ret5'].mean(); w5=(sub['ret5']>0).mean()*100
    print(f"  {label:<44}{len(sub):>8}{r1:>9.3f}{r5:>9.3f}{w5:>8.1f}%")

ev("A 截面優選原", other)
ev("B +MA5剔[-2,+2]", m5ex(other))
ev("C +MA10剔[-2,+2]", m10ex(other))
ev("D +MA5&MA10剔", m5ex(m10ex(other)))
ev("E +振幅<3.0", other[other['pred_vol']<3.0])
ev("F +振幅<3.5", other[other['pred_vol']<3.5])
ev("G +MA5剔+振幅<3.0", m5ex(other[other['pred_vol']<3.0]))
ev("H +MA5剔+振幅<3.5", m5ex(other[other['pred_vol']<3.5]))
ev("I +MA5剔+MA10剔+振幅<3.5", m5ex(m10ex(other[other['pred_vol']<3.5])))
ev("J +深跌(p_ma60<-5)", other[other['p_ma60']<-5])
ev("K +MA5剔+振幅<4.0", m5ex(other[other['pred_vol']<4.0]))
ev("L +MA5剔+振幅<3.0+MA60深跌", m5ex(other[(other['pred_vol']<3.0)&(other['p_ma60']<-5)]))
