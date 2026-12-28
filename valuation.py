import streamlit as st
import pandas as pd
import numpy as np
import requests
from scipy.optimize import brentq

N = float("nan")

def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return N

def valid(x):
    return np.isfinite(x)

def ratio(a, b):
    return a / b if valid(a) and valid(b) and b != 0 else N

def fmt(x):
    return f"{x:,.2f}" if valid(x) else "Няма данни"

def first(*values):
    for value in values:
        v = num(value)
        if valid(v):
            return v
    return N

def annual_map(data):
    return {
        r["fiscalDateEnding"]: r
        for r in data.get("annualReports", [])
        if "fiscalDateEnding" in r
    }

@st.cache_data(ttl=86400, show_spinner=False)
def sec_data(symbol, contact):
    if not contact or "@" not in contact:
        return {}
    headers = {
        "User-Agent": "Oracle Investor " + contact
    }
    try:
        response = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=headers, timeout=20
        )
        response.raise_for_status()
        companies = response.json()
        cik = next(
            str(v["cik_str"]).zfill(10)
            for v in companies.values()
            if v["ticker"] == symbol
        )
        response = requests.get(
            "https://data.sec.gov/api/xbrl/companyfacts/CIK"
            + cik + ".json",
            headers=headers, timeout=20
        )
        response.raise_for_status()
        return response.json()["facts"]["us-gaap"]
    except Exception:
        return {}

def sec_value(facts, tags, date, duration=False):
    for tag in tags:
        units = facts.get(tag, {}).get("units", {})
        rows = []
        for item in units.get("USD", []):
            if item.get("end") != date:
                continue
            if item.get("form") not in ["10-K", "10-K/A"]:
                continue
            if duration:
                if not item.get("start"):
                    continue
                days = (
                    pd.Timestamp(date)
                    - pd.Timestamp(item["start"])
                ).days
                if not 330 <= days <= 400:
                    continue
            elif item.get("start"):
                continue
            rows.append(item)
        if rows:
            rows.sort(key=lambda x: x.get("filed", ""))
            return num(rows[-1]["val"])
    return N

def dcf_value(fcf, shares, growth, rate, terminal, years):
    values = [fcf, shares, growth, rate, terminal]
    if not all(valid(x) for x in values):
        return N
    if fcf <= 0 or shares <= 0:
        return N
    if rate <= terminal or growth <= -1 or rate <= -1:
        return N

    flows = [
        fcf * (1 + growth)**n
        for n in range(1, years + 1)
    ]
    pv = sum(
        x / (1 + rate)**n
        for n, x in enumerate(flows, 1)
    )
    tv = flows[-1] * (1 + terminal) / (rate - terminal)
    return (pv + tv / (1 + rate)**years) / shares

def render_valuation(symbol, t, f, av, api):

    st.header("Разширена оценка PRO 2.1")

    income, e1 = av(symbol, "INCOME_STATEMENT", api)
    balance, e2 = av(symbol, "BALANCE_SHEET", api)
    cashflow, e3 = av(symbol, "CASH_FLOW", api)

    inc = annual_map(income)
    bal = annual_map(balance)
    cf = annual_map(cashflow)

    dates = sorted(
        set(inc) & set(bal) & set(cf),
        reverse=True
    )

    if not dates:
        st.warning("Няма съвпадащи годишни отчети.")
        for error in [e1, e2, e3]:
            if error:
                st.warning(error)
        return

    d = dates[0]
    a = inc[d]
    b = bal[d]
    c = cf[d]

    def get(row, key):
        return num(row.get(key))

    currency = a.get("reportedCurrency", "Неизвестна")

    shares = get(b, "commonStockSharesOutstanding")
    debt = first(
        b.get("shortLongTermDebtTotal"),
        get(b, "longTermDebt") + get(b, "currentDebt")
    )
    cash = get(b, "cashAndCashEquivalentsAtCarryingValue")
    net = get(a, "netIncome")
    ebit = get(a, "ebit")
    revenue = get(a, "totalRevenue")
    ocf = get(c, "operatingCashflow")
    capex = abs(get(c, "capitalExpenditures"))
    fcf = ocf - capex
    price = t["Цена"]

    st.caption(
        "Отчет: " + d + " | Валута: " + currency
    )

    same_currency = st.checkbox(
        "Цената и финансовият отчет са в една валута",
        key="pro_currency"
    )

    try:
        contact = st.secrets.get("SEC_CONTACT_EMAIL", "")
    except Exception:
        contact = ""

    facts = sec_data(symbol, contact) if currency == "USD" else {}

    def ppe_value(date):
        row = bal[date]
        return first(
            row.get("propertyPlantEquipment"),
            row.get("propertyPlantEquipmentNet"),
            sec_value(
                facts,
                ["PropertyPlantAndEquipmentNet"],
                date
            )
        )

    def depreciation(date):
        ir = inc[date]
        cr = cf[date]
        return abs(first(
            ir.get("depreciation"),
            ir.get("depreciationAndAmortization"),
            cr.get("depreciationDepletionAndAmortization"),
            sec_value(
                facts,
                [
                    "Depreciation",
                    "DepreciationDepletionAndAmortization",
                    "DepreciationDepletionAndAmortizationPropertyPlantAndEquipment"
                ],
                date, True
            )
        ))

    history = []

    for date in dates[:5]:
        operating = get(cf[date], "operatingCashflow")
        capital = abs(get(cf[date], "capitalExpenditures"))
        rev = get(inc[date], "totalRevenue")
        history.append({
            "Дата": date,
            "Приходи": rev,
            "Печалба": get(inc[date], "netIncome"),
            "OCF": operating,
            "CAPEX": capital,
            "FCF": operating - capital,
            "FCF марж": ratio(operating-capital, rev)
        })

    df = pd.DataFrame(history)
    margins = df["FCF марж"].dropna()

    normalized = (
        margins.median() * revenue
        if len(margins) >= 3 else N
    )

    tabs = st.tabs([
        "DCF PRO",
        "WACC",
        "Инвеститори",
        "Piotroski",
        "Beneish",
        "История",
        "Технически вход",
        "Диагностика"
    ])

    with tabs[1]:

        st.subheader("Цена на капитала")

        rf = st.slider(
            "Безрискова доходност %",
            0.0, 10.0, 4.0,
            key="pro_rf"
        ) / 100

        beta = st.number_input(
            "Beta",
            0.0, 5.0, 1.0,
            key="pro_beta"
        )

        erp = st.slider(
            "Рискова премия %",
            1.0, 12.0, 5.0,
            key="pro_erp"
        ) / 100

        ke = rf + beta * erp

        interest = abs(get(a, "interestExpense"))
        kd = ratio(interest, debt)

        tax = ratio(
            get(a, "incomeTaxExpense"),
            get(a, "incomeBeforeTax")
        )

        if not valid(tax) or not 0 <= tax <= 1:
            tax = N

        marketcap = price * shares if same_currency else N

        if debt == 0:
            wacc = ke
        elif all(valid(x) for x in [
            marketcap, debt, kd, tax
        ]) and marketcap + debt > 0:
            wacc = (
                marketcap * ke
                + debt * kd * (1-tax)
            ) / (marketcap + debt)
        else:
            wacc = N

        st.metric("Цена на капитала %", fmt(ke*100))
        st.metric("Цена на дълга %", fmt(kd*100))
        st.metric("Ефективен данък %", fmt(tax*100))
        st.metric("WACC %", fmt(wacc*100))

        st.caption(
            "Beta, безрискова доходност и рискова премия "
            "са ръчни допускания. Дългът е по балансова стойност."
        )

    with tabs[0]:

        st.subheader("DCF оценка")

        growth = st.slider(
            "Годишен FCF растеж %",
            -10, 40, 10,
            key="pro_growth"
        ) / 100

        rate = st.slider(
            "Дисконтов процент %",
            5.0, 25.0,
            float(np.clip(ke*100, 5, 25)),
            key="pro_rate"
        ) / 100

        terminal = st.slider(
            "Терминален растеж %",
            0.0, 5.0, 2.5,
            key="pro_terminal"
        ) / 100

        mos = st.slider(
            "Запас на сигурност %",
            0, 50, 20,
            key="pro_mos"
        ) / 100

        st.metric("Годишен FCF, млрд.", fmt(fcf/1e9))
        st.metric("Нормализиран FCF, млрд.", fmt(normalized/1e9))

        rows = []

        for name, g in [
            ("Песимистичен", growth-0.05),
            ("Базов", growth),
            ("Оптимистичен", growth+0.05)
        ]:
            for years in [5, 10]:
                for label, base in [
                    ("Текущ FCF", fcf),
                    ("Нормализиран FCF", normalized)
                ]:
                    fair = dcf_value(
                        base, shares, g, rate,
                        terminal, years
                    )
                    rows.append({
                        "Сценарий": name,
                        "Години": years,
                        "База": label,
                        "DCF": fair,
                        "Вход": fair*(1-mos)
                    })

        st.dataframe(
            pd.DataFrame(rows).round(2),
            hide_index=True
        )

        fair5 = dcf_value(
            fcf, shares, growth, rate, terminal, 5
        )
        fair10 = dcf_value(
            fcf, shares, growth, rate, terminal, 10
        )
        fair_norm = dcf_value(
            normalized, shares, growth, rate, terminal, 10
        )

        st.metric("DCF 5 години", fmt(fair5))
        st.metric("DCF 10 години", fmt(fair10))
        st.metric("DCF нормализиран", fmt(fair_norm))
        st.metric("Фундаментален вход", fmt(fair10*(1-mos)))

        if same_currency and fair10 > 0:
            st.metric(
                "Запас на сигурност %",
                fmt((1-price/fair10)*100)
            )

            try:
                implied = brentq(
                    lambda g: dcf_value(
                        fcf, shares, g, rate,
                        terminal, 10
                    ) - price,
                    -0.5, 1.0
                )
                st.metric(
                    "Reverse DCF растеж %",
                    fmt(implied*100)
                )
            except Exception:
                st.info("Reverse DCF: няма решение.")

        if not same_currency:
            st.info(
                "Потвърди валутата за сравнение "
                "с борсовата цена."
            )

        st.caption(
            "Нормализираният FCF използва медианния "
            "FCF марж за до пет години. "
            "OCF минус CAPEX е приблизителна база, "
            "а не точен FCFE."
        )

    with tabs[2]:

        st.subheader("Бенджамин Греъм")

        eps = ratio(net, shares)
        equity = get(b, "totalShareholderEquity")
        bvps = ratio(equity, shares)

        graham = (
            np.sqrt(22.5*eps*bvps)
            if eps > 0 and bvps > 0 else N
        )

        st.metric("Graham Number", fmt(graham))
        st.metric("Вход по Греъм", fmt(graham*0.8))

        st.subheader("Питър Линч")

        peg = f.get("PEG (годишен исторически)", N)
        g = f.get("EPS CAGR 3г. %", N)

        lynch = eps*g if eps > 0 and g > 0 else N

        st.metric("Исторически PEG", fmt(peg))
        st.metric("Ориентир при PEG = 1", fmt(lynch))

        st.caption(
            "Исторически растеж, не прогноза."
        )

        st.subheader("Уорън Бъфет")

        maintenance = st.slider(
            "Поддържащ CAPEX % от общия",
            0, 100, 70,
            key="pro_maintenance"
        ) / 100

        owner = ocf - capex*maintenance

        st.metric("Owner Earnings, млрд.", fmt(owner/1e9))
        st.metric("Owner Earnings на акция", fmt(ratio(owner, shares)))

        owner_value = dcf_value(
            owner, shares, growth, rate, terminal, 10
        )

        st.metric("Owner Earnings DCF", fmt(owner_value))

        st.caption(
            "Приблизителен модел с ръчно зададен "
            "поддържащ CAPEX."
        )

        st.subheader("Джоел Грийнблат")

        ev = marketcap + debt - cash

        nwc = (
            get(b, "totalCurrentAssets")
            - cash
            - get(b, "totalCurrentLiabilities")
            + get(b, "currentDebt")
        )

        capital = nwc + ppe_value(d)

        st.metric(
            "Earnings Yield %",
            fmt(ratio(ebit, ev)*100)
        )

        st.metric(
            "Return on Capital %",
            fmt(ratio(ebit, capital)*100)
            if capital > 0 else "Неприложим"
        )

        st.subheader("EPV")

        da = depreciation(d)
        epv = N

        if wacc > 0 and valid(tax):
            earnings = (
                ebit*(1-tax)
                + da
                - capex*maintenance
            )
            epv = ratio(
                earnings/wacc-debt+cash,
                shares
            )

        st.metric("EPV без растеж", fmt(epv))

        st.subheader("Сравнение на оценките")

        comparison = pd.DataFrame([
            ["DCF 5 г.", fair5],
            ["DCF 10 г.", fair10],
            ["DCF нормализиран", fair_norm],
            ["Graham Number", graham],
            ["Lynch ориентир", lynch],
            ["Owner Earnings DCF", owner_value],
            ["EPV", epv]
        ], columns=["Метод", "Стойност"])

        st.dataframe(
            comparison.round(2),
            hide_index=True
        )

        st.caption(
            "Методите имат различни допускания "
            "и не са взаимозаменяеми."
        )

    with tabs[3]:

        st.subheader("Piotroski F-Score")

        if len(dates) < 3:
            st.warning("Необходими са три годишни баланса.")
        else:
            a0 = inc[dates[1]]
            b0 = bal[dates[1]]
            b1 = bal[dates[2]]

            assets = get(b, "totalAssets")
            assets0 = get(b0, "totalAssets")
            assets1 = get(b1, "totalAssets")

            roa = ratio(net, assets0)
            roa0 = ratio(get(a0, "netIncome"), assets1)

            avg = (assets+assets0)/2
            avg0 = (assets0+assets1)/2

            rev0 = get(a0, "totalRevenue")

            pairs = [
                ("Положителна ROA", roa, 0, ">"),
                ("Положителен OCF", ocf, 0, ">"),
                ("Подобрение на ROA", roa, roa0, ">"),
                ("OCF над печалбата", ocf, net, ">"),
                ("Намален ливъридж",
                 ratio(get(b, "longTermDebt"), avg),
                 ratio(get(b0, "longTermDebt"), avg0), "<"),
                ("Подобрена ликвидност",
                 ratio(get(b, "totalCurrentAssets"),
                       get(b, "totalCurrentLiabilities")),
                 ratio(get(b0, "totalCurrentAssets"),
                       get(b0, "totalCurrentLiabilities")), ">"),
                ("Без увеличение на броя акции",
                 shares,
                 get(b0, "commonStockSharesOutstanding"), "<="),
                ("Подобрен брутен марж",
                 ratio(get(a, "grossProfit"), revenue),
                 ratio(get(a0, "grossProfit"), rev0), ">"),
                ("Подобрен оборот на активите",
                 ratio(revenue, assets0),
                 ratio(rev0, assets1), ">")
            ]

            score = 0
            known = 0

            for name, x, y, op in pairs:

                if not valid(x) or not valid(y):
                    st.write("⚪ " + name)
                    continue

                known += 1

                passed = (
                    x > y if op == ">" else
                    x < y if op == "<" else
                    x <= y
                )

                score += int(passed)

                st.write(
                    ("✅ " if passed else "❌ ") + name
                )

            if known == 9:
                st.metric("Piotroski F-Score", f"{score}/9")
            else:
                st.warning(
                    f"Непълен резултат: {score} точки "
                    f"от {known} проверени критерия."
                )

            st.caption(
                "Броят акции е приблизителен заместител "
                "на проверката за нови емисии."
            )

    with tabs[4]:

        st.subheader("Beneish M-Score")

        if len(dates) < 2:
            st.warning("Необходими са два годишни отчета.")
        else:
            d0 = dates[1]
            a0 = inc[d0]
            b0 = bal[d0]

            rev = revenue
            rev0 = get(a0, "totalRevenue")

            assets = get(b, "totalAssets")
            assets0 = get(b0, "totalAssets")

            ppe = ppe_value(d)
            ppe0 = ppe_value(d0)

            dep = depreciation(d)
            dep0 = depreciation(d0)

            dsri = ratio(
                ratio(get(b, "currentNetReceivables"), rev),
                ratio(get(b0, "currentNetReceivables"), rev0)
            )

            gmi = ratio(
                ratio(get(a0, "grossProfit"), rev0),
                ratio(get(a, "grossProfit"), rev)
            )

            aqi = ratio(
                1-ratio(
                    get(b, "totalCurrentAssets")+ppe,
                    assets
                ),
                1-ratio(
                    get(b0, "totalCurrentAssets")+ppe0,
                    assets0
                )
            )

            sgi = ratio(rev, rev0)

            depi = ratio(
                ratio(dep0, dep0+ppe0),
                ratio(dep, dep+ppe)
            )

            sgai = ratio(
                ratio(
                    get(a, "sellingGeneralAndAdministrative"),
                    rev
                ),
                ratio(
                    get(a0, "sellingGeneralAndAdministrative"),
                    rev0
                )
            )

            lvgi = ratio(
                ratio(
                    get(b, "totalCurrentLiabilities")
                    + get(b, "longTermDebt"),
                    assets
                ),
                ratio(
                    get(b0, "totalCurrentLiabilities")
                    + get(b0, "longTermDebt"),
                    assets0
                )
            )

            tata = ratio(net-ocf, assets)

            indexes = {
                "DSRI": dsri,
                "GMI": gmi,
                "AQI": aqi,
                "SGI": sgi,
                "DEPI": depi,
                "SGAI": sgai,
                "LVGI": lvgi,
                "TATA": tata
            }

            for name, value in indexes.items():
                st.write(name + ": " + fmt(value))

            missing = [
                k for k, v in indexes.items()
                if not valid(v)
            ]

            if missing:
                st.warning(
                    "Липсват: " + ", ".join(missing)
                )
            else:
                m = (
                    -4.84
                    + .92*dsri
                    + .528*gmi
                    + .404*aqi
                    + .892*sgi
                    + .115*depi
                    - .172*sgai
                    + 4.679*tata
                    - .327*lvgi
                )

                st.metric("Beneish M-Score", fmt(m))

                if m <= -1.78:
                    st.success("Покрива зададения праг.")
                else:
                    st.warning("Не покрива зададения праг.")

            st.caption(
                "Индикатор за риск, не доказателство "
                "за манипулация. Използва приближени "
                "отчетни компоненти."
            )

    with tabs[5]:

        st.subheader("Финансова история")

        st.dataframe(df.round(3), hide_index=True)

        chart = df.set_index("Дата").sort_index()

        st.line_chart(
            chart[["Приходи", "Печалба", "FCF"]] / 1e9
        )

        st.download_button(
            "Експорт на финансовата история",
            df.to_csv(index=False),
            "financial_history.csv",
            key="pro_download"
        )

    with tabs[6]:

        st.subheader("Технически анализ")

        for key in [
            "Цена",
            "SMA50",
            "SMA200",
            "RSI",
            "MACD",
            "ADX",
            "ATR",
            "Подкрепа",
            "Съпротива",
            "Относителен обем"
        ]:
            st.metric(key, fmt(t.get(key, N)))

        close = t["Графика"]["Цена"].dropna()
        volume = t.get("Относителен обем", N)
        candidates = []

        for days in range(10, 31):

            window = close.iloc[-days-1:-1]

            if len(window) != days:
                continue

            high = window.max()
            low = window.min()
            width = ratio(high-low, low)*100

            if valid(width) and width <= 12:

                breakout = (
                    price > high and volume >= 1.5
                    if valid(volume) else None
                )

                candidates.append({
                    "Сесии": days,
                    "Диапазон %": width,
                    "Пробив над": high,
                    "Подкрепа": low,
                    "Потвърден пробив": breakout
                })

        if candidates:
            st.dataframe(
                pd.DataFrame(candidates).round(2),
                hide_index=True
            )
        else:
            st.info("Няма подходяща консолидация.")

        atr = t.get("ATR", N)
        resistance = t.get("Съпротива", N)

        entry = resistance
        stop = entry-2*atr
        risk = entry-stop
        target = entry+3*risk

        st.subheader("План при бъдещ пробив")

        st.metric("Ниво за вход", fmt(entry))
        st.metric("ATR Stop Loss", fmt(stop))
        st.metric("Цел при 3:1", fmt(target))

        st.caption(
            "Условен технически сценарий. "
            "Не е потвърден сигнал за покупка. "
            "Консолидациите са по цени на затваряне."
        )

    with tabs[7]:

        st.subheader("Диагностика на данните")

        st.write("Alpha Vantage:", "Наличен" if api else "Липсва ключ")
        st.write("SEC EDGAR:", "Наличен" if facts else "Няма данни")
        st.write("Валута:", currency)
        st.write("Годишен отчет:", d)
        st.write("Налични общи периоди:", len(dates))

        for date in dates[:2]:
            st.write("Период:", date)
            st.write("PPE:", fmt(ppe_value(date)))
            st.write("Амортизация:", fmt(depreciation(date)))

        for error in [e1, e2, e3]:
            if error:
                st.warning(error)

        if not contact:
            st.info(
                "За резервни SEC данни добави "
                "SEC_CONTACT_EMAIL в Streamlit Secrets."
            )

    st.divider()
    st.caption(
        "Oracle Global Investor PRO 2.1 | "
        "Alpha Vantage / SEC EDGAR / Yahoo Finance"
    )
