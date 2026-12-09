"""中长期反向策略验证（干净版）"""
import sys, os, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
# 项目根（backtest 的上一级），用于导入 engine/ data/ 与访问 results/ logs/
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)   # 同目录脚本互相 import（如 bt_crosssec_oos → bt_crosssec_sweep）
import numpy as np, pandas as pd

PANEL_PKL='/tmp/lt_panel.pkl'
if os.path.exists(PANEL_PKL):
    panel=pd.read_pickle(PANEL_PKL)
    print(f'加载面板 {len(panel)} 行')
else:
    import yaml, time, bisect
    from concurrent.futures import ThreadPoolExecutor
    from data.tdx_local import read_code, list_codes
    from financial_factors import fetch_financial, compute_fin_factors
    def is_stock(c):
        return str(c).zfill(6).startswith(("600","601","603","605","000","001","002","003","300","301","688"))
    allc=[c for c in (list_codes('sh','day')+list_codes('sz','day')) if is_stock(c)]
    step=max(1,len(allc)//250); codes=allc[::step][:250]
    fin=fetch_financial(codes); fin=compute_fin_factors(fin); fin['avail']=pd.to_datetime(fin['announce_time'],errors='coerce')
    def build(code):
        h=read_code(code,'day')
        if h.empty or len(h)<500: return None
        h=h.sort_values('dt').reset_index(drop=True)
        o=h['open'].to_numpy(float); hi=h['high'].to_numpy(float); lo=h['low'].to_numpy(float); c=h['close'].to_numpy(float); n=len(h)
        fsub=fin[fin['code']==code].sort_values('avail')
        if fsub.empty: return None
        avail_dates=fsub['avail'].to_numpy(); fin_scores=fsub['fin_score'].to_numpy(); growth=fsub['g_growth'].to_numpy()
        df=pd.DataFrame({'dt':h['dt'],'open':o,'high':hi,'low':lo,'close':c})
        dfw=df.set_index('dt').resample('W-FRI').agg({'open':'first','high':'max','low':'min','close':'last'}).dropna()
        wc=dfw['close'].to_numpy(float); wh=dfw['high'].to_numpy(float); wl=dfw['low'].to_numpy(float)
        wn=len(dfw); wdates=dfw.index.to_numpy(); rows=[]
        for i in range(60, wn-5):
            c_=wc[i]; ma12=wc[i-12:i].mean(); ma26=wc[i-26:i].mean()
            h52=wh[i-52:i].max(); l52=wl[i-52:i].min()
            pos=(c_-l52)/(h52-l52) if h52>l52 else 0.5
            mom26=(c_/wc[i-26]-1)*100 if wc[i-26]>0 else 0
            dd=(c_/h52-1)*100 if h52>0 else 0
            buy_idx=np.searchsorted(h['dt'], wdates[i])
            if buy_idx+1>=n: continue
            buy=o[buy_idx+1]
            if not np.isfinite(buy) or buy<=0: continue
            fwd20=(c[buy_idx+20]/buy-1)*100 if buy_idx+20<n else np.nan
            fwd60=(c[buy_idx+60]/buy-1)*100 if buy_idx+60<n else np.nan
            p2=bisect.bisect_right(avail_dates, np.datetime64(wdates[i]))-1
            fs=fin_scores[p2] if p2>=0 else np.nan
            gr=growth[p2] if p2>=0 else np.nan
            if not np.isfinite(fs): continue
            rows.append({'date':wdates[i],'code':code,'pos':pos,'mom26':mom26,'dd':dd,'fin_score':fs,'growth':gr,'fwd20':fwd20,'fwd60':fwd60})
        return pd.DataFrame(rows) if rows else None
    parts=[]
    with ThreadPoolExecutor(max_workers=10) as ex:
        for p in ex.map(build,codes):
            if p is not None and not p.empty: parts.append(p)
    panel=pd.concat(parts,ignore_index=True); panel.to_pickle(PANEL_PKL)
    print(f'重建面板 {len(panel)} 行')

for c in ['mom26','pos','dd','fin_score','growth']:
    panel['r_'+c]=panel.groupby('date')[c].rank(pct=True)
panel['inv']=(1-panel['r_mom26'])*0.4+(1-panel['r_pos'])*0.3+(1-panel['r_dd'])*0.3
panel['iq']=panel.groupby('date')['inv'].transform(lambda s: pd.qcut(s.rank(method='first'),5,labels=False,duplicates='drop'))

def ev(sub,label,hd):
    r=sub[f'fwd{hd}'].dropna()
    if len(r)<100: print(f'{label:<24} n={len(r)} 不足'); return
    g,l=r[r>0],r[r<0]; pf=g.mean()/abs(l.mean()) if len(g) and len(l) else 0
    ok='OK' if ((r>0).mean()>=0.5 and r.mean()>0 and pf>1) else 'no'
    print(f'{label:<22} n={len(r):>6} {hd}日胜{(r>0).mean()*100:>5.1f}% 均{r.mean():>+7.3f}% 比{pf:.2f} {ok}')

print('=== 反向买弱5档 60日 ===')
for q in range(5):
    ev(panel[panel['iq']==q],f'反向Q{q}',60)
print('=== 正向追强5档 60日 ===')
for q in range(5):
    ev(panel[panel['iq']==(4-q)],f'正向Q{q}',60)
print('=== 反向+成长 Top20% ===')
panel['combo2']=(1-panel['r_mom26'])*0.35+(1-panel['r_pos'])*0.25+panel['r_growth']*0.4
panel['cq']=panel.groupby('date')['combo2'].transform(lambda s: pd.qcut(s.rank(method='first'),5,labels=False,duplicates='drop'))
ev(panel[panel['cq']>=4],'反向+成长Top20%',60)
ev(panel[panel['cq']>=3],'反向+成长Top40%',60)
