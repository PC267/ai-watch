#!/usr/bin/env python3
"""截面優選 + MA5剔[-2,+2] + 振幅<3 的信号稀疏性分析"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd
BASE='/vol1/1000/docker/ai-watch'
sys.path.insert(0,BASE)
# 缓存路径（与 bt_cs_ma5_vol.py 一致）

# 复用 M 的缓存
replay=pd.read_pickle(os.path.join(BASE,'results','csma60_replay_800.pkl')); replay['date']=pd.to_datetime(replay['date']); replay['code']=replay['code'].astype(str)
ma=pd.read_pickle(os.path.join(BASE,'results','csma_ma5_10.pkl')); ma['date']=pd.to_datetime(ma['date']); ma['code']=ma['code'].astype(str)
df=replay.merge(ma[['date','code','p_ma5','p_ma10']],on=['date','code'],how='left')
pv=pd.read_pickle(os.path.join(BASE,'results','csma_predvol_800.pkl')); pv['date']=pd.to_datetime(pv['date']); pv['code']=pv['code'].astype(str)
df=df.merge(pv,on=['date','code'],how='left')
# cs_score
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
C=base[~((base['p_ma5']>-2)&(base['p_ma5']<2))&(base['pred_vol']<3.5)].copy()
C['year']=C['date'].dt.year; C['month']=C['date'].dt.month; C['ym']=C['date'].dt.to_period('M')

print(f"F方案(MA5剔+振幅<3.5) 共 {len(C)} 条信号")
print("\n=== 按年份分布 ===")
y=C.groupby('year').agg(n=('date','size'),avg_ret5=('ret5','mean'),win5=('ret5',lambda s:(s>0).mean()*100),ndays=('date','nunique'))
print(y.round(3))
print("\n=== 各年有信号的交易日占比(该年交易日) ===")
for yr,grp in C.groupby('year'):
    total_days=df[df['date'].dt.year==yr]['date'].nunique()
    sig_days=grp['date'].nunique()
    print(f"  {yr}: 信号 {len(grp):>3} 条 / {sig_days} 天 (该年{total_days}交易日, 占比{sig_days/total_days*100:.0f}%)")
print("\n=== 单日信号数分布 ===")
per_day=C.groupby('date').size()
print(f"  单日中位 {per_day.median():.0f}, 均值 {per_day.mean():.1f}, 最多 {per_day.max()}")
print(f"  有信号的天数 {len(per_day)}, 无信号天数 {df['date'].nunique()-len(per_day)}")
print("\n=== 按月份 ===")
m=C.groupby('month').agg(n=('date','size'),avg_ret5=('ret5','mean'),win5=('ret5',lambda s:(s>0).mean()*100))
print(m.round(3))
print("\n=== 收益分布 ===")
print(C['ret5'].describe().round(3))
print(f"\n  ret5>0: {(C['ret5']>0).sum()} ({(C['ret5']>0).mean()*100:.1f}%)")
print(f"  ret5>5%: {(C['ret5']>5).sum()} ({(C['ret5']>5).mean()*100:.1f}%)")
print(f"  ret5<-5%: {(C['ret5']<-5).sum()} ({(C['ret5']<-5).mean()*100:.1f}%)")
print("\n=== 连续密集期(单季>=50条) ===")
q=C.groupby(C['date'].dt.to_period('Q')).size().sort_values(ascending=False).head(10)
print(q)
