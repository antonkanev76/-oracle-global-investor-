import streamlit as st
import pandas as pd
import numpy as np
import requests
import yfinance as yf
import time
import math
from scipy.optimize import brentq

st.set_page_config(
    page_title="Oracle Global Investor PRO",
    page_icon="📊",
    layout="wide"
)

N = float("nan")

def num(x):
    try:
        return float(x)
    except (ValueError, TypeError):
        return N

def div(a, b):
    return a / b if np.isfinite(b) and b != 0 else N

def valid(x):
    return np.isfinite(x)

def fmt(x):
    return f"{x:,.2f}" if valid(x) else "Няма данни"

try:
    API = st.secrets["ALPHA_VANTAGE_API_KEY"]
except Exception:
    API = ""

st.title("📊 Oracle Global Investor PRO")
st.caption("Фундаментален и технически анализ")

@st.cache_data(ttl=86400, show_spinner=False)
def av(symbol, function, key):
    if not key:
        return {}, "Липсва API ключ"
    time.sleep(1.6)
    try:
        r = requests.get(
            "https://www.alphavantage.co/query",
            params={
                "function": function,
                "symbol": symbol,
                "apikey": key
            },
            timeout=30
        )
        r.raise_for_status()
        d = r.json()
        for k in ["Information", "Note", "Error Message"]:
            if k in d:
                return {}, d[k]
        return d, ""
    except Exception as e:
        return {}, type(e).__name__

@st.cache_data(ttl=1800, show_spinner=False)
def prices(symbol):
    return yf.Ticker(symbol).history(
        period="3y", auto_adjust=False
    )

@st.cache_data(ttl=86400, show_spinner=False)
def sec_facts(symbol):
    headers = {
        "User-Agent": "OracleInvestor Research contact@example.com"
    }
    try:
        r = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=headers, timeout=20
        )
        r.raise_for_status()
        companies = r.json()
        cik = next(
            str(v["cik_str"]).zfill(10)
            for v in companies.values()
            if v["ticker"] == symbol
        )
        r = requests.get(
            "https://data.sec.gov/api/xbrl/companyfacts/"
            + "CIK" + cik + ".json",
            headers=headers, timeout=20
        )
        r.raise_for_status()
        return r.json()["facts"]["us-gaap"]
    except Exception:
        return {}

def sec_value(facts, tags, year, duration=False):
    for tag in tags:
        units = facts.get(tag, {}).get("units", {})
        rows = [
            x for u in units.values() for x in u
            if x.get("form") in ["10-K", "10-K/A"]
            and x.get("end", "")[:4] == str(year)
        ]
        if duration:
            rows = [
                x for x in rows if x.get("start")
                and 330 <= (
                    pd.Timestamp(x["end"]) -
                    pd.Timestamp(x["start"])
                ).days <= 400
            ]
        else:
            rows = [x for x in rows if not x.get("start")]
        if rows:
            rows.sort(key=lambda x: (
                x.get("end", ""), x.get("filed", "")
            ))
            return num(rows[-1]["val"])
    return N

def report(d, index=0):
    a = d.get("annualReports", [])
    return a[index] if len(a) > index else {}

def field(d, key):
    return num(d.get(key))

def technical(h):
    c = h["Close"].dropna()
    v = h["Volume"]
    p = float(c.iloc[-1])
    s50 = c.rolling(50).mean()
    s200 = c.rolling(200).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(
        alpha=1/14, adjust=False
    ).mean()
    loss = (-delta.clip(upper=0)).ewm(
        alpha=1/14, adjust=False
    ).mean()
    rsi = 100 - 100/(1 + gain/loss)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()

    tr = pd.concat([
        h["High"] - h["Low"],
        (h["High"] - c.shift()).abs(),
        (h["Low"] - c.shift()).abs()
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    up = h["High"].diff()
    down = -h["Low"].diff()
    plus = up.where((up > down) & (up > 0), 0)
    minus = down.where((down > up) & (down > 0), 0)
    pdi = 100 * plus.ewm(
        alpha=1/14, adjust=False
    ).mean() / atr
    mdi = 100 * minus.ewm(
        alpha=1/14, adjust=False
    ).mean() / atr
    adx = (100 * (pdi-mdi).abs() /
           (pdi+mdi)).ewm(
        alpha=1/14, adjust=False
    ).mean()

    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    upper = mid + 2*sd
    lower = mid - 2*sd

    resistance = h["High"].iloc[-21:-1].max()
    support = h["Low"].iloc[-21:-1].min()
    width = div(resistance-support, support)
    volratio = div(v.iloc[-1], v.iloc[-21:-1].mean())

    return {
        "Цена": p,
        "SMA50": s50.iloc[-1],
        "SMA200": s200.iloc[-1],
        "SMA200 преди 20 дни": (
            s200.iloc[-21] if len(c) >= 220 else N
        ),
        "RSI": rsi.iloc[-1],
        "MACD": macd.iloc[-1],
        "MACD Signal": signal.iloc[-1],
        "ATR": atr.iloc[-1],
        "ADX": adx.iloc[-1],
        "Bollinger Upper": upper.iloc[-1],
        "Bollinger Lower": lower.iloc[-1],
        "Подкрепа": support,
        "Съпротива": resistance,
        "Консолидация %": width*100,
        "Относителен обем": volratio,
        "Пробив": p > resistance and volratio >= 1.5,
        "Графика": pd.DataFrame({
            "Цена": c, "SMA50": s50, "SMA200": s200
        })
    }

def fundamentals(symbol, price):
    income, e1 = av(symbol, "INCOME_STATEMENT", API)
    balance, e2 = av(symbol, "BALANCE_SHEET", API)
    cashflow, e3 = av(symbol, "CASH_FLOW", API)

    a, a0 = report(income), report(income, 1)
    b, b0 = report(balance), report(balance, 1)
    f, f0 = report(cashflow), report(cashflow, 1)

    revenue = field(a, "totalRevenue")
    net = field(a, "netIncome")
    ebit = field(a, "ebit")
    ebitda = field(a, "ebitda")
    assets = field(b, "totalAssets")
    equity = field(b, "totalShareholderEquity")
    liabilities = field(b, "totalLiabilities")
    ca = field(b, "totalCurrentAssets")
    cl = field(b, "totalCurrentLiabilities")
    retained = field(b, "retainedEarnings")
    shares = field(b, "commonStockSharesOutstanding")
    debt = field(b, "shortLongTermDebtTotal")
    cash = field(b, "cashAndCashEquivalentsAtCarryingValue")
    ocf = field(f, "operatingCashflow")
    capex = abs(field(f, "capitalExpenditures"))
    tax = div(field(a, "incomeTaxExpense"),
              field(a, "incomeBeforeTax"))

    source = "Alpha Vantage"
    errors = [x for x in [e1, e2, e3] if x]

    if not valid(revenue) or not valid(assets):
        facts = sec_facts(symbol)
        if facts:
            years = sorted({
                int(x["end"][:4])
                for tag in [
                    "NetIncomeLoss", "Assets"
                ]
                for u in facts.get(tag, {}).get(
                    "units", {}
                ).values()
                for x in u
                if x.get("form") == "10-K"
            }, reverse=True)
            if years:
                y = years[0]
                def sv(tags, dur=False):
                    return sec_value(facts, tags, y, dur)

                def fallback(old, new):
                    return old if valid(old) else new

                revenue = fallback(revenue, sv([
                    "RevenueFromContractWithCustomerExcludingAssessedTax",
                    "Revenues", "SalesRevenueNet"
                ], True))
                net = fallback(net, sv(["NetIncomeLoss"], True))
                assets = fallback(assets, sv(["Assets"]))
                equity = fallback(equity, sv(["StockholdersEquity"]))
                liabilities = fallback(liabilities, sv(["Liabilities"]))
                ca = fallback(ca, sv(["AssetsCurrent"]))
                cl = fallback(cl, sv(["LiabilitiesCurrent"]))
                retained = fallback(retained, sv([
                    "RetainedEarningsAccumulatedDeficit"
                ]))
                ebit = fallback(ebit, sv(["OperatingIncomeLoss"], True))
                cash = fallback(cash, sv([
                    "CashAndCashEquivalentsAtCarryingValue"
                ]))
                shares = fallback(shares, sv([
                    "CommonStockSharesOutstanding"
                ]))
                ocf = fallback(ocf, sv([
                    "NetCashProvidedByUsedInOperatingActivities"
                ], True))
                capex = fallback(capex, abs(sv([
                    "PaymentsToAcquirePropertyPlantAndEquipment"
                ], True)))
                source = "Alpha Vantage / SEC EDGAR"

    fcf = ocf - capex
    marketcap = price * shares
    eps = div(net, shares)
    bvps = div(equity, shares)
    pe = div(price, eps) if eps > 0 else N
    pb = div(price, bvps) if bvps > 0 else N
    ev = marketcap + debt - cash
    old_equity = field(b0, "totalShareholderEquity")
    old_assets = field(b0, "totalAssets")
    avg_equity = (equity + old_equity)/2
    avg_assets = (assets + old_assets)/2
    roe = div(net, avg_equity)*100 if avg_equity > 0 else N
    roa = div(net, avg_assets)*100
    invested = equity + debt - cash
    roic = (
        div(ebit*(1-tax), invested)*100
        if invested > 0 and 0 <= tax <= 1 else N
    )
    old_eps = div(
        field(a0, "netIncome"),
        field(b0, "commonStockSharesOutstanding")
    )
    growth = (
        (eps/old_eps-1)*100
        if eps > 0 and old_eps > 0 else N
    )
    peg = div(pe, growth) if growth > 0 else N

    a3 = report(income, 3)
    b3 = report(balance, 3)
    eps3 = div(
        field(a3, "netIncome"),
        field(b3, "commonStockSharesOutstanding")
    )
    cagr = (
        ((eps/eps3)**(1/3)-1)*100
        if eps > 0 and eps3 > 0 else N
    )

    old_roa = div(field(a0, "netIncome"), old_assets)
    old_debt = field(b0, "longTermDebt")
    long_debt = field(b, "longTermDebt")
    old_margin = div(
        field(a0, "grossProfit"), field(a0, "totalRevenue")
    )
    margin = div(field(a, "grossProfit"), revenue)

    pairs = [
        (div(net, assets), 0, ">"),
        (ocf, 0, ">"),
        (div(net, assets), old_roa, ">"),
        (ocf, net, ">"),
        (div(long_debt, assets),
         div(old_debt, old_assets), "<"),
        (div(ca, cl), div(
            field(b0, "totalCurrentAssets"),
            field(b0, "totalCurrentLiabilities")
        ), ">"),
        (shares, field(b0, "commonStockSharesOutstanding"), "<="),
        (margin, old_margin, ">"),
        (div(revenue, assets),
         div(field(a0, "totalRevenue"), old_assets), ">")
    ]

    fchecks = []
    for x, y, op in pairs:
        if not valid(x) or not valid(y):
            fchecks.append(None)
        else:
            fchecks.append(
                x > y if op == ">" else
                x < y if op == "<" else x <= y
            )

    piotroski = (
        sum(fchecks) if None not in fchecks else N
    )

    altman = (
        1.2*div(ca-cl, assets)
        + 1.4*div(retained, assets)
        + 3.3*div(ebit, assets)
        + 0.6*div(marketcap, liabilities)
        + div(revenue, assets)
    )

    rev0 = field(a0, "totalRevenue")
    receiv = field(b, "currentNetReceivables")
    receiv0 = field(b0, "currentNetReceivables")
    ppe = field(b, "propertyPlantEquipment")
    ppe0 = field(b0, "propertyPlantEquipment")
    dep = field(a, "depreciationAndAmortization")
    dep0 = field(a0, "depreciationAndAmortization")
    sga = field(a, "sellingGeneralAndAdministrative")
    sga0 = field(a0, "sellingGeneralAndAdministrative")
    dsri = div(div(receiv, revenue), div(receiv0, rev0))
    gmi = div(old_margin, margin)
    aqi = div(
        1-div(ca+ppe, assets),
        1-div(field(b0, "totalCurrentAssets")+ppe0, old_assets)
    )
    sgi = div(revenue, rev0)
    depi = div(div(dep0, dep0+ppe0), div(dep, dep+ppe))
    sgai = div(div(sga, revenue), div(sga0, rev0))
    lvgi = div(
        div(cl+long_debt, assets),
        div(field(b0, "totalCurrentLiabilities")+old_debt, old_assets)
    )
    tata = div(net-ocf, assets)
    beneish = (
        -4.84 + .92*dsri + .528*gmi + .404*aqi
        + .892*sgi + .115*depi - .172*sgai
        + 4.679*tata - .327*lvgi
    )

    graham = (
        math.sqrt(22.5*eps*bvps)
        if eps > 0 and bvps > 0 else N
    )

    return {
        "Капитализация": marketcap,
        "Приходи": revenue,
        "Нетна печалба": net,
        "EBIT": ebit,
        "EBITDA": ebitda,
        "EPS": eps,
        "P/E": pe,
        "P/B": pb,
        "PEG (годишен исторически)": peg,
        "ROE %": roe,
        "ROA %": roa,
        "ROIC %": roic,
        "FCF": fcf,
        "FCF Yield %": div(fcf, marketcap)*100,
        "EV/EBITDA": div(ev, ebitda),
        "Нетен дълг/EBITDA": div(debt-cash, ebitda),
        "Дълг/Капитал": div(debt, equity),
        "Current Ratio": div(ca, cl),
        "EPS растеж %": growth,
        "EPS CAGR 3г. %": cagr,
        "Брутен марж %": margin*100,
        "Нетен марж %": div(net, revenue)*100,
        "Оборот на активите": div(revenue, avg_assets),
        "Финансов ливъридж": div(avg_assets, avg_equity),
        "Greenblatt Earnings Yield %": div(ebit, ev)*100,
        "Piotroski F-Score": piotroski,
        "Altman Z": altman,
        "Beneish M": beneish,
        "Graham Number": graham,
        "Акции": shares,
        "Източник": source,
        "Диагностика": errors,
        "Отчет": a.get("fiscalDateEnding", "Неустановен"),
        "Валута на отчета": a.get("reportedCurrency", "Неустановена")
    }

def dcf(fcf, shares, growth, discount, terminal):
    if not all(valid(x) for x in [
        fcf, shares, growth, discount, terminal
    ]):
        return N
    if fcf <= 0 or shares <= 0 or discount <= terminal:
        return N
    flows = [
        fcf*(1+growth)**n for n in range(1, 6)
    ]
    pv = sum(
        x/(1+discount)**n
        for n, x in enumerate(flows, 1)
    )
    tv = flows[-1]*(1+terminal)/(discount-terminal)
    return (pv + tv/(1+discount)**5)/shares

def criterion(x, op, y):
    if not valid(x) or not valid(y):
        return None
    if op == ">":
        return x > y
    if op == ">=":
        return x >= y
    if op == "<=":
        return x <= y
    return x < y

def evaluate(f, t, fair):
    p = t["Цена"]
    mos = (1-div(p, fair))*100 if fair > 0 else N
    checks = {
        "ROIC ≥ 12%": criterion(f["ROIC %"], ">=", 12),
        "ROE ≥ 15%": criterion(f["ROE %"], ">=", 15),
        "Piotroski ≥ 7": criterion(f["Piotroski F-Score"], ">=", 7),
        "Нетен дълг/EBITDA ≤ 2": criterion(
            f["Нетен дълг/EBITDA"], "<=", 2
        ),
        "Положителен FCF": criterion(f["FCF"], ">", 0),
        "EPS CAGR ≥ 10%": criterion(f["EPS CAGR 3г. %"], ">=", 10),
        "DCF запас ≥ 20%": criterion(mos, ">=", 20),
        "Altman ≥ 2.99": criterion(f["Altman Z"], ">=", 2.99),
        "Beneish ≤ -1.78": criterion(f["Beneish M"], "<=", -1.78),
        "Цена над SMA50": criterion(p, ">", t["SMA50"]),
        "Цена над SMA200": criterion(p, ">", t["SMA200"]),
        "SMA50 над SMA200": criterion(t["SMA50"], ">", t["SMA200"]),
        "Растяща SMA200": criterion(
            t["SMA200"], ">", t["SMA200 преди 20 дни"]
        ),
        "RSI 45–70": (
            45 <= t["RSI"] <= 70 if valid(t["RSI"]) else None
        ),
        "Консолидация до 12%": criterion(
            t["Консолидация %"], "<=", 12
        ),
        "Пробив с обем": t["Пробив"]
    }
    peg = f["PEG (годишен исторически)"]
    checks["PEG 0–1.5"] = (
        0 < peg <= 1.5 if valid(peg) else None
    )
    known = sum(x is not None for x in checks.values())
    passed = sum(x is True or x == True for x in checks.values())
    score = 100*passed/len(checks)
    coverage = 100*known/len(checks)
    return checks, score, coverage, mos

with st.sidebar:
    st.header("Настройки на оценката")
    growth = st.slider("FCF растеж %", 0, 30, 8)/100
    discount = st.slider("Цена на собствения капитал %", 5, 25, 10)/100
    terminal = st.slider("Терминален растеж %", 0, 5, 2)/100

    if API:
        st.success("Alpha Vantage ключ: наличен")
    else:
        st.warning("Alpha Vantage ключ: липсва")

mode = st.radio(
    "Модул",
    ["Анализ на акция", "Скенер", "Портфолио"],
    horizontal=True
)

if mode == "Анализ на акция":
    symbol = st.text_input("Тикер", "MSFT").strip().upper()

    if st.button("Анализирай", type="primary"):
        try:
            with st.spinner("Зареждане на финансови данни..."):
                h = prices(symbol)
                if h.empty:
                    st.error("Няма исторически цени.")
                    st.stop()
                t = technical(h)
                f = fundamentals(symbol, t["Цена"])
                st.session_state["analysis"] = (symbol, t, f)
        except Exception as e:
            st.error(str(e))

    if "analysis" in st.session_state:
        symbol, t, f = st.session_state["analysis"]
        p = t["Цена"]
        fair = dcf(
            f["FCF"], f["Акции"],
            growth, discount, terminal
        )
        checks, score, coverage, mos = evaluate(f, t, fair)

        st.header(symbol)
        st.metric("Последна цена", fmt(p))
        st.metric("Oracle Score", f"{score:.0f}/100")
        st.metric("Покритие на критериите", f"{coverage:.0f}%")

        if coverage < 100:
            st.warning("Непълни данни: няма потвърден сигнал.")
        elif score == 100:
            st.success("Кандидат за допълнителен анализ")
        else:
            st.info("Изчакване: не всички критерии са изпълнени.")

        tabs = st.tabs([
            "Оценка", "Фундамент", "Технически",
            "Критерии", "Диагностика"
        ])

        with tabs[0]:
            st.metric("DCF ориентир", fmt(fair))
            st.metric("Вход с 20% запас", fmt(fair*.8))
            st.metric("Запас на сигурност %", fmt(mos))
            st.metric("Graham Number", fmt(f["Graham Number"]))
            st.metric("Технически пробив над", fmt(t["Съпротива"]))
            st.metric("ATR стоп ориентир", fmt(p-2*t["ATR"]))
            st.caption("DCF използва приблизителен FCF към собствения капитал. Провери валутите на цената и отчетите.")

            try:
                reverse = brentq(
                    lambda g: dcf(
                        f["FCF"], f["Акции"],
                        g, discount, terminal
                    )-p, -.5, 1
                )
                st.metric("Reverse DCF растеж %", fmt(reverse*100))
            except Exception:
                st.write("Reverse DCF: недостатъчни данни")

            scenarios = []
            for name, g in [
                ("Песимистичен", max(-.1, growth-.05)),
                ("Базов", growth),
                ("Оптимистичен", growth+.05)
            ]:
                scenarios.append({
                    "Сценарий": name,
                    "DCF": fmt(dcf(
                        f["FCF"], f["Акции"],
                        g, discount, terminal
                    ))
                })
            st.dataframe(pd.DataFrame(scenarios), hide_index=True)

        with tabs[1]:
            st.dataframe(pd.DataFrame([
                {"Показател": k, "Стойност": fmt(v)}
                for k, v in f.items()
                if isinstance(v, (int, float, np.number))
            ]), hide_index=True)

            st.caption("Altman Z е оригиналният модел за публични производствени компании. Не е универсален за банки и REIT.")
            st.caption("PEG използва исторически годишен EPS растеж, а не прогноза.")

        with tabs[2]:
            st.line_chart(t["Графика"])
            st.dataframe(pd.DataFrame([
                {"Показател": k, "Стойност": fmt(v)}
                for k, v in t.items()
                if isinstance(v, (int, float, np.number))
            ]), hide_index=True)

        with tabs[3]:
            for k, v in checks.items():
                st.write(
                    ("⚪ " if v is None else "✅ " if v else "❌ ") + k
                )

        with tabs[4]:
            st.write("Източник:", f["Източник"])
            st.write("Дата на отчета:", f["Отчет"])
            st.write("Валута:", f["Валута на отчета"])
            for error in f["Диагностика"]:
                st.warning(error)

elif mode == "Скенер":
    symbols = st.text_area(
        "Тикери, разделени със запетая",
        "MSFT,GOOGL,AMZN,SAP.DE,ASML.AS,7203.T"
    )
    if st.button("Сканирай"):
        results = []
        tickers = list(dict.fromkeys(
            x.strip().upper() for x in symbols.split(",")
            if x.strip()
        ))[:6]
        progress = st.progress(0)
        for n, symbol in enumerate(tickers):
            try:
                h = prices(symbol)
                if h.empty:
                    raise ValueError("Няма цени")
                t = technical(h)
                f = fundamentals(symbol, t["Цена"])
                fair = dcf(
                    f["FCF"], f["Акции"],
                    growth, discount, terminal
                )
                checks, score, coverage, mos = evaluate(f, t, fair)
                results.append({
                    "Тикер": symbol,
                    "Цена": t["Цена"],
                    "Рейтинг": score,
                    "Покритие %": coverage,
                    "DCF": fair,
                    "Вход": fair*.8,
                    "RSI": t["RSI"],
                    "MOS %": mos
                })
            except Exception:
                results.append({"Тикер": symbol, "Статус": "Няма данни"})
            progress.progress((n+1)/len(tickers))
        df = pd.DataFrame(results)
        if "Рейтинг" in df.columns:
            df = df.sort_values("Рейтинг", ascending=False)
        st.dataframe(df, hide_index=True)
        st.download_button(
            "Експорт CSV", df.to_csv(index=False),
            "oracle_scan.csv"
        )
    st.caption("До 6 тикера на сканиране за ограничаване на API заявките.")

else:
    st.subheader("Моето портфолио")
    portfolio = st.data_editor(
        pd.DataFrame({
            "Тикер": ["NVDA"],
            "Брой": [6.0],
            "Покупна цена": [126.0]
        }),
        num_rows="dynamic",
        key="portfolio"
    )

    if st.button("Изчисли портфолиото"):
        rows = []
        for _, row in portfolio.iterrows():
            try:
                symbol = str(row["Тикер"]).upper()
                h = prices(symbol)
                p = float(h["Close"].iloc[-1])
                qty = float(row["Брой"])
                cost = float(row["Покупна цена"])
                rows.append({
                    "Тикер": symbol,
                    "Цена": p,
                    "Стойност": p*qty,
                    "Печалба": (p-cost)*qty,
                    "Доходност %": div(p-cost, cost)*100
                })
            except Exception:
                rows.append({"Тикер": row["Тикер"], "Статус": "Няма данни"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Стойностите са във валутата на съответната акция. Не се сумират различни валути.")

st.divider()
st.caption(
    "Oracle Global Investor • Alpha Vantage • SEC EDGAR • Yahoo Finance. "
    "Липсващите данни не се заменят с измислени стойности."
)
if mode == "Анализ на акция":
    if "analysis" in st.session_state:
        from valuation import render_valuation
        pro_symbol, pro_t, pro_f = st.session_state["analysis"]
        render_valuation(pro_symbol, pro_t, pro_f, av, API)
        
