#!/usr/bin/env python3
"""F方案(MA5剔+振幅<3.5) 稳健性测试：剔除强势月后是否还有效"""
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
F=base[~((base['p_ma5']>-2)&(base['p_ma5']<2))&(base['pred_vol']<3.5)].copy()
F['month']=F['date'].dt.month
F['year']=F['date'].dt.year

print(f"F方案 共 {len(F)} 条信号")
print(f"{'场景':<24}{'信号数':>7}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
print("-"*58)
def ev(label, sub):
    if len(sub)<100:
        print(f"  {label:<22}{len(sub):>7}  样本不足")
        return
    r1=sub['ret1'].mean(); r5=sub['ret5'].mean(); w5=(sub['ret5']>0).mean()*100
    print(f"  {label:<22}{len(sub):>7}{r1:>9.3f}{r5:>9.3f}{w5:>8.1f}%")

ev("全部月份(基准)", F)
ev("剔除2,4,10月", F[~F['month'].isin([2,4,10])])
ev("剔除2月", F[F['month']!=2])
ev("只留2,4,10月", F[F['month'].isin([2,4,10])])
ev("剔除2,4,10月+弱月5,8", F[~F['month'].isin([2,4,10,5,8])])
ev("只留强月2,10", F[F['month'].isin([2,10])])

# 按年份看剔除强势月后的表现
print("\n剔除2,4,10月后按年份:")
F2=F[~F['month'].isin([2,4,10])]
for yr,grp in F2.groupby('year'):
    if len(grp)<10: continue
    r5=grp['ret5'].mean(); w5=(grp['ret5']>0).mean()*100
    print(f"  {yr}: 信号{len(grp):>3}条 T+5均收{r5:>6.2f}% 胜率{w5:>5.1f}%")

# 逐月收益明细（全 F）
print("\nF方案逐月 T+5:")
for m,grp in F.groupby('month'):
    r5=grp['ret5'].mean(); w5=(grp['ret5']>0).mean()*100
    print(f"  {m:>2}月: 信号{len(grp):>3}条 T+5{r5:>7.3f}% 胜率{w5:>6.1f}%")
