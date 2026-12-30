import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
import time
from scipy.optimize import brentq
from valuation import render_valuation

st.set_page_config(page_title='Oracle Global Investor PRO 3', page_icon='📊', layout='wide')
N = float('nan')
def num(x):
    try: return float(x)
    except (ValueError, TypeError): return N
def valid(x): return np.isfinite(num(x))
def div(a,b): return a/b if valid(a) and valid(b) and b != 0 else N
def fmt(x): return f'{x:,.2f}' if valid(x) else 'Няма данни'
API = st.secrets.get('ALPHA_VANTAGE_API_KEY','')
@st.cache_data(ttl=86400,show_spinner=False)
def av(symbol,function,key):
    if not key: return {},'Липсва API ключ'
    time.sleep(1.6)
    try:
        r=requests.get('https://www.alphavantage.co/query',params={'symbol':symbol,'function':function,'apikey':key},timeout=30); r.raise_for_status(); d=r.json()
        for k in ('Information','Note','Error Message'):
            if k in d: return {},str(d[k])
        return d,''
    except Exception as e: return {},str(e)
@st.cache_data(ttl=1800,show_spinner=False)
def prices(s):
    errors=[]
    def clean(h):
        if isinstance(h.columns,pd.MultiIndex): h.columns=h.columns.get_level_values(0)
        cols=['Open','High','Low','Close','Volume']
        if not set(cols).issubset(h.columns): raise ValueError('Липсват OHLCV')
        h=h[cols].apply(pd.to_numeric,errors='coerce').dropna(subset=['Close','High','Low'])
        h.index=pd.to_datetime(h.index,utc=True).tz_convert(None)
        h=h.sort_index(); h=h[~h.index.duplicated(keep='last')]
        if h.empty: raise ValueError('Празна история')
        return h
    for label,fn in [('Yahoo history',lambda:yf.Ticker(s).history(period='5y',auto_adjust=False,raise_errors=True)),('Yahoo download',lambda:yf.download(s,period='5y',auto_adjust=False,progress=False,threads=False))]:
        try: return clean(fn())
        except Exception as e: errors.append(label+': '+type(e).__name__+' '+str(e)[:160])
    # Stooq uses exchange-specific suffixes; do not substitute ADRs.
    suffix={'.DE':'.de','.L':'.uk'}
    base,sep,ext=s.rpartition('.')
    code=base.lower()+suffix.get('.'+ext,'') if sep and '.'+ext in suffix else s.lower()+'.us' if not sep and '=' not in s else None
    if code:
        try:
            from io import StringIO
            r=requests.get('https://stooq.com/q/d/l/',params={'s':code,'i':'d'},timeout=15); r.raise_for_status()
            h=pd.read_csv(StringIO(r.text),parse_dates=['Date']).set_index('Date'); h=clean(h)
            if (pd.Timestamp.now(tz='UTC').tz_localize(None)-h.index[-1]).days>10: raise ValueError('Остарели цени')
            h.attrs['source']='Stooq (провери валутата и корекциите)'; return h.tail(1300)
        except Exception as e: errors.append('Stooq: '+type(e).__name__+' '+str(e)[:160])
    raise ValueError(' | '.join(errors))
@st.cache_data(ttl=1800,show_spinner=False)
def metadata(s):
    try: return yf.Ticker(s).info
    except Exception: return {}

@st.cache_data(ttl=1800,show_spinner=False)
def yahoo_reports(s,currency):
    ticker=yf.Ticker(s)
    mapping=[{'totalRevenue':['Total Revenue'],'netIncome':['Net Income'],'ebit':['EBIT','Operating Income'],'ebitda':['EBITDA'],'grossProfit':['Gross Profit'],'incomeTaxExpense':['Tax Provision'],'incomeBeforeTax':['Pretax Income'],'interestExpense':['Interest Expense'],'sellingGeneralAndAdministrative':['Selling General And Administration']}, {'totalAssets':['Total Assets'],'totalShareholderEquity':['Stockholders Equity'],'totalLiabilities':['Total Liabilities Net Minority Interest'],'totalCurrentAssets':['Current Assets'],'totalCurrentLiabilities':['Current Liabilities'],'retainedEarnings':['Retained Earnings'],'commonStockSharesOutstanding':['Ordinary Shares Number'],'shortLongTermDebtTotal':['Total Debt'],'longTermDebt':['Long Term Debt'],'currentDebt':['Current Debt'],'cashAndCashEquivalentsAtCarryingValue':['Cash And Cash Equivalents'],'currentNetReceivables':['Accounts Receivable','Receivables'],'propertyPlantEquipment':['Net PPE']}, {'operatingCashflow':['Operating Cash Flow'],'capitalExpenditures':['Capital Expenditure'],'depreciationDepletionAndAmortization':['Depreciation And Amortization','Depreciation Amortization Depletion']}]
    result=[]
    for frame,fields in zip([ticker.income_stmt,ticker.balance_sheet,ticker.cashflow],mapping):
        rows={}
        for col in frame.columns:
            date=pd.Timestamp(col).strftime('%Y-%m-%d'); row={'reportedCurrency':currency}
            for key,names in fields.items():
                row[key]=next((num(frame.loc[n,col]) for n in names if n in frame.index and valid(frame.loc[n,col])),N)
            rows[date]=row
        result.append(rows)
    return result
@st.cache_data(ttl=3600,show_spinner=False)
def fx(a,b):
    if not a or not b: return N
    if a==b: return 1.
    if a=='GBp': return .01*fx('GBP',b)
    if b=='GBp': return 100*fx(a,'GBP')
    try: return float(yf.Ticker(a+b+'=X').history(period='5d').Close.dropna().iloc[-1])
    except Exception: return N

def technical(h):
    c=h.Close; v=h.Volume; p=float(c.iloc[-1]); s50=c.rolling(50).mean(); s200=c.rolling(200).mean()
    d=c.diff(); g=d.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); l=(-d.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); rsi=100-100/(1+g/l)
    tr=pd.concat([h.High-h.Low,(h.High-c.shift()).abs(),(h.Low-c.shift()).abs()],axis=1).max(axis=1); atr=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    up=h.High.diff(); down=-h.Low.diff(); plus=100*up.where((up>down)&(up>0),0).ewm(alpha=1/14,adjust=False).mean()/atr; minus=100*down.where((down>up)&(down>0),0).ewm(alpha=1/14,adjust=False).mean()/atr
    adx=(100*(plus-minus).abs()/(plus+minus)).ewm(alpha=1/14,adjust=False).mean()
    macd=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean(); vr=div(v.iloc[-1],v.iloc[-21:-1].mean()) if len(v)>=21 else N
    windows=[]
    for n in range(10,31):
        w=h.iloc[-n-1:-1]
        if len(w)==n:
            hi=w.High.max(); lo=w.Low.min(); width=100*div(hi-lo,lo)
            if valid(width): windows.append((n,width,hi,lo))
    eligible=[w for w in windows if w[1]<=12]; broken=[w for w in eligible if p>w[2]]
    best=min(broken or eligible or windows,key=lambda w:w[1]) if windows else (0,N,N,N)
    return {'Цена':p,'SMA50':s50.iloc[-1],'SMA200':s200.iloc[-1],'SMA200 преди 20 дни':s200.iloc[-21] if len(c)>=220 else N,'RSI':rsi.iloc[-1],'MACD':macd.iloc[-1],'ADX':adx.iloc[-1],'ATR':atr.iloc[-1],'Подкрепа':best[3],'Съпротива':best[2],'Консолидация %':best[1],'Сесии':best[0],'Относителен обем':vr,'Пробив':bool(broken and vr>=1.5) if valid(vr) and windows else None,'Графика':pd.DataFrame({'Цена':c,'SMA50':s50,'SMA200':s200})}

def check(a,op,b):
    if not valid(a) or not valid(b): return None
    return bool({'>':lambda:a>b,'>=':lambda:a>=b,'<=':lambda:a<=b,'<':lambda:a<b}[op]())

def dcf(fcf,shares,g,r,t,years=10):
    if not all(valid(x) for x in (fcf,shares,g,r,t)) or fcf<=0 or shares<=0 or r<=t or g<=-1: return N
    flows=[fcf*(1+g)**i for i in range(1,years+1)]
    return (sum(x/(1+r)**i for i,x in enumerate(flows,1))+flows[-1]*(1+t)/(r-t)/(1+r)**years)/shares

@st.cache_data(ttl=900,show_spinner=False)
def fundamentals(s,p):
    from valuation import sec_data,sec_value
    reports=[]; errors=[]
    for endpoint in ('INCOME_STATEMENT','BALANCE_SHEET','CASH_FLOW'):
        data,error=av(s,endpoint,API) if '.' not in s else ({},'Международен тикер: Yahoo отчети'); reports.append({x['fiscalDateEnding']:x for x in data.get('annualReports',[]) if 'fiscalDateEnding' in x}); errors.extend([error] if error else [])
    m=metadata(s); source='Alpha Vantage'
    if '.' in s or not set(reports[0])&set(reports[1])&set(reports[2]):
        try:
            yr=yahoo_reports(s,m.get('financialCurrency'))
            if set(yr[0])&set(yr[1])&set(yr[2]): reports=yr; source='Yahoo Finance'
        except Exception as e: errors.append('Yahoo отчети: '+type(e).__name__)
    inc,bal,cf=reports; dates=sorted(set(inc)&set(bal)&set(cf),reverse=True); m=metadata(s); currency=m.get('currency'); reportcurrency=inc[dates[0]].get('reportedCurrency') if dates else None; conversion=fx(reportcurrency,currency); usd=fx(currency,'USD')
    f={'Източник':source,'Диагностика':errors,'Валута':currency,'Валута на отчета':reportcurrency,'FX':conversion,'Отчет':dates[0] if dates else 'Няма данни','Beta':num(m.get('beta')),'Капитализация USD':num(m.get('marketCap'))*usd*(.01 if currency=='GBp' else 1) if currency!='GBp' else num(m.get('marketCap'))*fx('GBP','USD'),'Сектор':m.get('sector','')}
    keys=['ROIC %','ROE %','ROA %','PEG (годишен исторически)','EPS CAGR 3г. %','Piotroski F-Score','Beneish M','Altman Z','Нетен дълг/EBITDA','FCF','Акции','Graham Number','Нормализиран FCF','WACC','Цена на дълга','Дълг','Данък','Капитализация','FCFE','FCFF','Парични средства']
    f.update({k:N for k in keys})
    if not dates: return f
    def get(rows,i,k): return num(rows[dates[i]].get(k)) if i<len(dates) else N
    def a(i,k): return get(inc,i,k)
    def b(i,k): return get(bal,i,k)
    def c(i,k): return get(cf,i,k)
    def first(*xs): return next((x for x in xs if valid(x)),N)
    facts=sec_data(s,st.secrets.get('SEC_CONTACT_EMAIL','')) if reportcurrency=='USD' else {}
    def ppe(i): return first(b(i,'propertyPlantEquipment'),b(i,'propertyPlantEquipmentNet'),sec_value(facts,['PropertyPlantAndEquipmentNet'],dates[i]) if i<len(dates) else N)
    def dep(i): return abs(first(a(i,'depreciation'),a(i,'depreciationAndAmortization'),c(i,'depreciationDepletionAndAmortization'),sec_value(facts,['Depreciation','DepreciationDepletionAndAmortization','DepreciationDepletionAndAmortizationPropertyPlantAndEquipment'],dates[i],True) if i<len(dates) else N))
    rev=a(0,'totalRevenue'); net=a(0,'netIncome'); ebit=a(0,'ebit'); assets=b(0,'totalAssets'); equity=b(0,'totalShareholderEquity'); shares=b(0,'commonStockSharesOutstanding'); debt=first(b(0,'shortLongTermDebtTotal'),b(0,'longTermDebt')+b(0,'currentDebt')); cash=b(0,'cashAndCashEquivalentsAtCarryingValue'); ocf=c(0,'operatingCashflow'); capex=abs(c(0,'capitalExpenditures')); free=ocf-capex; tax=div(a(0,'incomeTaxExpense'),a(0,'incomeBeforeTax')); tax=tax if 0<=tax<=1 else N; interest=abs(a(0,'interestExpense')); kd=div(interest,debt); market=div(p,conversion)*shares; eps=div(net,shares); bv=div(equity,shares)
    eps0=div(a(1,'netIncome'),b(1,'commonStockSharesOutstanding')); eps3=div(a(3,'netIncome'),b(3,'commonStockSharesOutstanding')); growth=(eps/eps0-1)*100 if eps>0 and eps0>0 else N; cagr=((eps/eps3)**(1/3)-1)*100 if eps>0 and eps3>0 else N
    avgassets=(assets+b(1,'totalAssets'))/2; avgequity=(equity+b(1,'totalShareholderEquity'))/2; invested=equity+debt-cash; margin=div(a(0,'grossProfit'),rev); margin0=div(a(1,'grossProfit'),a(1,'totalRevenue')); roa=div(net,b(1,'totalAssets')); roa0=div(a(1,'netIncome'),b(2,'totalAssets'))
    pairs=[(roa,'>',0),(ocf,'>',0),(roa,'>',roa0),(ocf,'>',net),(div(b(0,'longTermDebt'),avgassets),'<',div(b(1,'longTermDebt'),(b(1,'totalAssets')+b(2,'totalAssets'))/2)),(div(b(0,'totalCurrentAssets'),b(0,'totalCurrentLiabilities')),'>',div(b(1,'totalCurrentAssets'),b(1,'totalCurrentLiabilities'))),(shares,'<=',b(1,'commonStockSharesOutstanding')),(margin,'>',margin0),(div(rev,b(1,'totalAssets')),'>',div(a(1,'totalRevenue'),b(2,'totalAssets')))]
    pc=[check(*x) for x in pairs]; pi=sum(pc) if None not in pc else N
    rev0=a(1,'totalRevenue'); assets0=b(1,'totalAssets'); pp=ppe(0); pp0=ppe(1); dd=dep(0); dd0=dep(1)
    dsri=div(div(b(0,'currentNetReceivables'),rev),div(b(1,'currentNetReceivables'),rev0)); gmi=div(margin0,margin); aqi=div(1-div(b(0,'totalCurrentAssets')+pp,assets),1-div(b(1,'totalCurrentAssets')+pp0,assets0)); sgi=div(rev,rev0); depi=div(div(dd0,dd0+pp0),div(dd,dd+pp)); sgai=div(div(a(0,'sellingGeneralAndAdministrative'),rev),div(a(1,'sellingGeneralAndAdministrative'),rev0)); lvgi=div(div(b(0,'totalCurrentLiabilities')+b(0,'longTermDebt'),assets),div(b(1,'totalCurrentLiabilities')+b(1,'longTermDebt'),assets0)); tata=div(net-ocf,assets)
    beneish=-4.84+.92*dsri+.528*gmi+.404*aqi+.892*sgi+.115*depi-.172*sgai+4.679*tata-.327*lvgi
    altman=1.2*div(b(0,'totalCurrentAssets')-b(0,'totalCurrentLiabilities'),assets)+1.4*div(b(0,'retainedEarnings'),assets)+3.3*div(ebit,assets)+.6*div(market,b(0,'totalLiabilities'))+div(rev,assets)
    margins=[div(c(i,'operatingCashflow')-abs(c(i,'capitalExpenditures')),a(i,'totalRevenue')) for i in range(min(5,len(dates)))]; margins=[x for x in margins if valid(x)]
    f.update({'ROIC %':100*div(ebit*(1-tax),invested) if invested>0 else N,'ROE %':100*div(net,avgequity) if avgequity>0 else N,'ROA %':100*div(net,avgassets),'PEG (годишен исторически)':div(div(div(p,conversion),eps),growth) if growth>0 and eps>0 else N,'EPS CAGR 3г. %':cagr,'Piotroski F-Score':pi,'Beneish M':beneish,'Altman Z':altman,'Нетен дълг/EBITDA':div(debt-cash,a(0,'ebitda')) if a(0,'ebitda')>0 else N,'FCF':free,'Акции':shares,'Graham Number':np.sqrt(22.5*eps*bv)*conversion if eps>0 and bv>0 else N,'Нормализиран FCF':np.median(margins)*rev if len(margins)>=3 else N,'Цена на дълга':kd,'Дълг':debt,'Данък':tax,'Капитализация':market,'Парични средства':cash,'FCFE':free+c(0,'proceedsFromIssuanceOfLongTermDebtAndCapitalSecuritiesNet')+c(0,'proceedsFromRepaymentsOfShortTermDebt'),'FCFF':free+interest*(1-tax),'Приходи':rev,'Нетна печалба':net,'EPS':eps,'EBIT':ebit,'EBITDA':a(0,'ebitda'),'Брутен марж %':margin*100})
    if not valid(f['Капитализация USD']): f['Капитализация USD']=market*fx(reportcurrency,'USD')
    return f

st.title('Oracle Global Investor PRO 3.1')
with st.sidebar:
    g=st.slider('FCF растеж %',-10,30,8)/100; terminal=st.slider('Терминален растеж %',0.,5.,2.5)/100; rf=st.slider('Безрискова доходност %',0.,10.,4.)/100; erp=st.slider('Рискова премия %',1.,12.,5.)/100; beta_default=st.number_input('Резервна Beta',0.,5.,1.); model=st.radio('DCF модел',['FCF proxy / Ke','FCFF / WACC']); alt=st.selectbox('Altman приложимост',['Неустановена','Приложим','Неприложим']); st.caption('Допусканията са общи за сканираните компании. Altman се настройва според конкретната компания.')

def assess(s):
    h=prices(s)
    if h.empty: raise ValueError('Няма цени')
    t=technical(h); t['Източник на цени']=h.attrs.get('source','Yahoo Finance'); f=fundamentals(s,t['Цена']); beta=f['Beta'] if valid(f['Beta']) else beta_default; ke=rf+beta*erp; debt=f['Дълг']; market=f['Капитализация']; kd=f['Цена на дълга']; tax=f['Данък']; wacc=ke if debt==0 else div(market*ke+debt*kd*(1-tax),market+debt); f['WACC']=wacc*100; f['Ke']=ke*100
    def value(growth):
        if model=='FCFF / WACC':
            enterprise=dcf(f['FCFF'],1,growth,wacc,terminal); return div(enterprise-debt+f['Парични средства'],f['Акции'])*f['FX']
        return dcf(f['FCF'],f['Акции'],growth,ke,terminal)*f['FX']
    fair=value(g); p=t['Цена']; mos=100*(1-div(p,fair)) if fair>0 else N
    checks={'Капитализация USD':check(f['Капитализация USD'],'>=',300e6),'ROIC':check(f['ROIC %'],'>=',12),'ROE':check(f['ROE %'],'>=',15),'PEG':bool(0<f['PEG (годишен исторически)']<=1.5) if valid(f['PEG (годишен исторически)']) else None,'Piotroski':check(f['Piotroski F-Score'],'>=',7),'Нетен дълг/EBITDA':check(f['Нетен дълг/EBITDA'],'<=',2),'FCF':check(f['FCF'],'>',0),'EPS CAGR':check(f['EPS CAGR 3г. %'],'>=',10),'MOS':check(mos,'>=',20),'Beneish':check(f['Beneish M'],'<=',-1.78),'Цена над SMA50':check(p,'>',t['SMA50']),'Цена над SMA200':check(p,'>',t['SMA200']),'SMA50 над SMA200':check(t['SMA50'],'>',t['SMA200']),'Растяща SMA200':check(t['SMA200'],'>',t['SMA200 преди 20 дни']),'RSI':bool(45<=t['RSI']<=70) if valid(t['RSI']) else None,'Консолидация':check(t['Консолидация %'],'<=',12),'Пробив':t['Пробив']}
    if alt!='Неприложим': checks['Altman']=check(f['Altman Z'],'>=',2.99) if alt=='Приложим' else None
    score=100*sum(x is True for x in checks.values())/len(checks); coverage=100*sum(x is not None for x in checks.values())/len(checks)
    return t,f,checks,score,coverage,fair,mos,[value(g-.05),fair,value(g+.05)]

mode=st.radio('Модул',['Анализ','Скенер / TOP 10','Портфолио','Backtesting'],horizontal=True)
if mode=='Анализ':
    s=st.text_input('Тикер','MSFT').strip().upper()
    if st.button('Анализирай'): st.session_state['symbol3']=s
    if 'symbol3' in st.session_state:
        s=st.session_state['symbol3']
        try:
            t,f,checks,score,coverage,fair,mos,scenarios=assess(s); st.header(s); st.caption(t['Източник на цени']); st.metric('Цена',fmt(t['Цена'])); st.metric('Oracle Score',f'{score:.0f}/100' if coverage>=90 else 'Недостатъчни данни'); st.metric('Покритие',f'{coverage:.0f}%'); st.metric('DCF',fmt(fair)); st.metric('Вход с 20% запас',fmt(fair*.8)); st.metric('MOS %',fmt(mos)); st.write('Потвърден кандидат' if score==100 else 'Няма потвърден пълен сигнал'); st.dataframe(pd.DataFrame({'Сценарий':['Песимистичен','Базов','Оптимистичен'],'DCF':scenarios})); st.dataframe(pd.DataFrame({'Критерий':list(checks),'Статус':['Няма данни' if x is None else 'Да' if x else 'Не' for x in checks.values()]})); st.line_chart(t['Графика']); st.dataframe(pd.DataFrame([{'Показател':k,'Стойност':str(v)} for k,v in f.items()])); entry=t['Съпротива']; stop=entry-2*t['ATR']; st.write('Технически вход',fmt(entry),'Стоп',fmt(stop),'Цел 3:1',fmt(entry+3*(entry-stop)))
            if '.' not in s: render_valuation(s,t,f,av,API)
            else: st.info('Старият разширен модул използва Alpha Vantage и не се стартира за международни тикери.')
        except Exception as e: st.error(str(e))
elif mode=='Скенер / TOP 10':
    regions={'САЩ':'MSFT,GOOGL,AMZN,NVDA,MU,V,CME','Европа':'SAP.DE,ASML.AS,ENI.MI,NOVO-B.CO','Азия':'7203.T,000660.KS,005930.KS,9988.HK','Канада':'CSU.TO,ATD.TO,SHOP.TO','Австралия':'BHP.AX,CSL.AX,REA.AX'}; region=st.selectbox('Регион',list(regions)); symbols=st.text_area('Тикери',regions[region]); limit=st.slider('Максимум тикери',1,20,6)
    if st.button('Сканирай'):
        rows=[]; tickers=list(dict.fromkeys(x.strip().upper() for x in symbols.split(',') if x.strip()))[:limit]; progress=st.progress(0)
        for i,s in enumerate(tickers):
            try:
                t,f,ch,score,cov,fair,mos,_=assess(s); rows.append({'Тикер':s,'Цена':t['Цена'],'Валута':f['Валута'],'Score':score if cov>=90 else N,'Покритие %':cov,'DCF':fair,'Вход':fair*.8,'MOS %':mos,'RSI':t['RSI'],'Пълен сигнал':score==100})
            except Exception as e: rows.append({'Тикер':s,'Грешка':str(e)})
            progress.progress((i+1)/len(tickers))
        st.session_state['scan3']=pd.DataFrame(rows)
    if 'scan3' in st.session_state:
        df=st.session_state['scan3']; df=df.sort_values(['Score','Покритие %'],ascending=False) if 'Score' in df else df; st.dataframe(df); st.subheader('TOP 10 (покритие ≥90%)'); st.dataframe(df[df['Score'].notna()].head(10)) if 'Score' in df else st.info('Няма валидни кандидати'); st.download_button('CSV',df.to_csv(index=False),'oracle_scan.csv')
    st.caption('Регионални примерни списъци, не всички световни акции. Alpha Vantage може да ограничи заявките.')
elif mode=='Портфолио':
    upload=st.file_uploader('Възстанови портфолио CSV',type='csv'); initial=pd.read_csv(upload) if upload else pd.DataFrame({'Тикер':['NVDA'],'Брой':[6.],'Покупна цена':[126.]}); portfolio=st.data_editor(initial,num_rows='dynamic'); st.download_button('Запази портфолио CSV',portfolio.to_csv(index=False),'portfolio.csv')
    if st.button('Изчисли'):
        rows=[]
        for _,r in portfolio.iterrows():
            try:
                s=str(r['Тикер']).upper(); p=prices(s).Close.iloc[-1]; curr=metadata(s).get('currency'); qty=float(r['Брой']); cost=float(r['Покупна цена']); rows.append({'Тикер':s,'Цена':p,'Валута':curr,'Стойност EUR':p*qty*fx(curr,'EUR'),'Печалба местна валута':(p-cost)*qty,'Доходност %':100*div(p-cost,cost)})
            except Exception as e: rows.append({'Тикер':r['Тикер'],'Грешка':str(e)})
        df=pd.DataFrame(rows); st.dataframe(df)
        if 'Стойност EUR' in df and df['Стойност EUR'].notna().all(): st.metric('Общо EUR',fmt(df['Стойност EUR'].sum()))
else:
    s=st.text_input('Тикер','MSFT'); fee=st.number_input('Разход на сделка %',0.,5.,.1)/100
    if st.button('Тествай'):
        h=prices(s.upper()); c=h.Close; sma=c.rolling(200).mean(); signal=(c>sma)&(c.rolling(50).mean()>sma); position=signal.shift(1).fillna(False).astype(int); returns=c.pct_change().fillna(0)*position-position.diff().abs().fillna(0)*fee; equity=(1+returns).cumprod(); bench=(1+c.pct_change().fillna(0)).cumprod(); st.line_chart(pd.DataFrame({'Стратегия':equity,'Buy and hold':bench})); st.metric('Доходност %',fmt((equity.iloc[-1]-1)*100)); st.metric('Максимален спад %',fmt((equity/equity.cummax()-1).min()*100)); st.caption('Технически тест close-to-close с позиция от предходната сесия; не е тест на фундаменталния Oracle Score. Не моделира данъци и реално изпълнение.')
st.caption('PRO 3.1 • FCF proxy не е точен FCFE. Разширеният стар модул остава отделна справка. Липсващи данни не са положителни сигнали.')
