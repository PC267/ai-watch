"""akshare 财务拉取（透视表格式处理）"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
# 项目根（backtest 的上一级），用于导入 engine/ data/ 与访问 results/ logs/
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)   # 同目录脚本互相 import（如 bt_crosssec_oos → bt_crosssec_sweep）
import akshare as ak
import pandas as pd

def fetch_financial_ak(codes, log=print):
    codes = [str(c).zfill(6) for c in codes]
    frames = []
    for i, code in enumerate(codes):
        try:
            df = ak.stock_financial_abstract(symbol=code)
            if df is None or df.empty:
                continue
            # 透视表: 指标行 x 报告期列
            idx = df['指标'].astype(str)
            # 提取所需指标（首个匹配）
            def pick(name):
                m = df[idx.str.strip() == name]
                if m.empty or p not in m.columns:
                    return None
                v = m[p].iloc[0]
                try:
                    return float(v)
                except Exception:
                    return None
            rows = []
            # 报告期列
            periods = [c for c in df.columns if c not in ('选项', '指标')]
            for p in periods:
                rec = {'tag_time': pd.to_datetime(p, errors='coerce')}
                # 净利润
                rec['FN134'] = pick('净利润')
                rec['rev'] = pick('营业总收入')
                rec['FN183'] = pick('营业总收入增长率')
                rec['FN184'] = pick('归属母公司净利润增长率')
                rec['FN197'] = pick('净资产收益率(ROE)')
                rec['FN202'] = pick('毛利率')
                rec['FN199'] = pick('销售净利率')
                rec['FN210'] = pick('资产负债率')
                rec['code'] = code
                if pd.notna(rec['tag_time']):
                    rows.append(rec)
            frames.append(pd.DataFrame(rows))
        except Exception as e:
            if log and i % 20 == 0:
                log(f'  {code} fail: {type(e).__name__}')
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

if __name__ == '__main__':
    fin = fetch_financial_ak(['600519', '000001'])
    print('rows', len(fin))
    if not fin.empty:
        print(fin.sort_values('tag_time').groupby('code').tail(1)[['code','tag_time','FN183','FN184','FN197','FN202','FN210']].to_string())
