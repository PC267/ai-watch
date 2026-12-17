#!/usr/bin/env python3
"""MA 过滤方向模拟对比（其他月口径）

原逻辑(其他月): 剔除 MA5 或 MA10 在 ±2% 内的票 → 保留两者都>|2%|
反向逻辑      : 剔除 MA5 或 MA10 在 ±2% 外的票 → 保留两者都在 ±2% 内

模拟对比：截面優選池内各种 MA 过滤组合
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
other=base[~base['month'].isin([2,4,10])].copy()

# 各种 MA 过滤组合（其他月）
both_out = other[((other['p_ma5']<-2)|(other['p_ma5']>2))&((other['p_ma10']<-2)|(other['p_ma10']>2))]  # 两者都>|2% (原逻辑保留)
either_out = other[((other['p_ma5']<-2)|(other['p_ma5']>2))|((other['p_ma10']<-2)|(other['p_ma10']>2))] # 任一>|2%
both_in = other[((other['p_ma5']>=-2)&(other['p_ma5']<=2))&((other['p_ma10']>=-2)&(other['p_ma10']<=2))]  # 两者都±2%内 (反向保留)
either_in = other[((other['p_ma5']>=-2)&(other['p_ma5']<=2))|((other['p_ma10']>=-2)&(other['p_ma10']<=2))] # 任一±2%内 (原逻辑剔除)

print(f"其他月截面優選池: {len(other)} 条")
print(f"{'方案':<44}{'信号数':>8}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
print("-"*82)
def ev(label, sub):
    if len(sub)<100:
        print(f"  {label:<42}{len(sub):>8}  样本不足")
        return
    r1=sub['ret1'].mean(); r5=sub['ret5'].mean(); w5=(sub['ret5']>0).mean()*100
    print(f"  {label:<42}{len(sub):>8}{r1:>9.3f}{r5:>9.3f}{w5:>8.1f}%")

ev("A 截面優選原", other)
ev("B 两者都>|2% (原逻辑保留)", both_out)
ev("C 任一>|2%", either_out)
ev("D 两者都±2%内 (反向)", both_in)
ev("E 任一±2%内 (原逻辑剔除)", either_in)
ev("F 两者都>|2% + 振幅<3.5", both_out[both_out['pred_vol']<3.5])
ev("G 两者都±2%内 + 振幅<3.5", both_in[both_in['pred_vol']<3.5])
