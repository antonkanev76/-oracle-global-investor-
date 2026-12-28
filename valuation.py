import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import brentq

N = float("nan")

def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return N

def ratio(a, b):
    return a / b if np.isfinite(b) and b != 0 else N

def fmt(x):
    return f"{x:,.2f}" if np.isfinite(x) else "Няма данни"

def dcf_value(fcf, shares, growth, rate, terminal, years):
    if not all(np.isfinite(x) for x in [
        fcf, shares, growth, rate, terminal
    ]):
        return N
    if fcf <= 0 or shares <= 0 or rate <= terminal:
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

def annual_map(data):
    return {
        r["fiscalDateEnding"]: r
        for r in data.get("annualReports", [])
        if "fiscalDateEnding" in r
    }

def render_valuation(symbol, t, f, av, api):
    st.header("Разширена оценка PRO")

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
        return

    a = inc[dates[0]]
    b = bal[dates[0]]
    c = cf[dates[0]]

    def get(row, key):
        return num(row.get(key))

    shares = get(b, "commonStockSharesOutstanding")
    debt = get(b, "shortLongTermDebtTotal")
    cash = get(b, "cashAndCashEquivalentsAtCarryingValue")
    net = get(a, "netIncome")
    ebit = get(a, "ebit")
    ocf = get(c, "operatingCashflow")
    capex = abs(get(c, "capitalExpenditures"))
    fcf = ocf - capex
    price = t["Цена"]

    currency = a.get("reportedCurrency", "Неизвестна")

    st.caption(
        "Годишен отчет: " + dates[0] +
        " | Валута: " + currency
    )

    same_currency = st.checkbox(
        "Потвърждавам, че цената и отчетът са в една валута",
        key="pro_currency"
    )

    history = []

    for d in dates[:5]:
        operating = get(cf[d], "operatingCashflow")
        capital = abs(get(cf[d], "capitalExpenditures"))
        revenue = get(inc[d], "totalRevenue")
        history.append({
            "Дата": d,
            "Приходи": revenue,
            "Печалба": get(inc[d], "netIncome"),
            "OCF": operating,
            "CAPEX": capital,
            "FCF": operating - capital,
            "FCF марж": ratio(operating-capital, revenue)
        })

    df = pd.DataFrame(history)

    margins = df["FCF марж"].dropna()

    normalized = (
        margins.median() * get(a, "totalRevenue")
        if len(margins) >= 3 else N
    )

    tabs = st.tabs([
        "DCF PRO",
        "WACC",
        "Инвеститори",
        "Piotroski",
        "Beneish",
        "История",
        "Технически вход"
    ])

    with tabs[1]:
        rf = st.slider(
            "Безрискова доходност %", 0.0, 10.0, 4.0,
            key="pro_rf"
        ) / 100

        beta = st.number_input(
            "Beta", 0.0, 5.0, 1.0,
            key="pro_beta"
        )

        erp = st.slider(
            "Пазарна рискова премия %", 1.0, 12.0, 5.0,
            key="pro_erp"
        ) / 100

        ke = rf + beta * erp

        interest = abs(get(a, "interestExpense"))
        kd = ratio(interest, debt)

        tax = ratio(
            get(a, "incomeTaxExpense"),
            get(a, "incomeBeforeTax")
        )

        if not np.isfinite(tax) or not 0 <= tax <= 1:
            tax = N

        marketcap = price * shares if same_currency else N

        if debt == 0:
            wacc = ke
        elif all(np.isfinite(x) for x in [
            marketcap, debt, kd, tax
        ]) and marketcap + debt > 0:
            wacc = (
                marketcap * ke +
                debt * kd * (1-tax)
            ) / (marketcap + debt)
        else:
            wacc = N

        st.metric("Цена на собствения капитал %", fmt(ke*100))
        st.metric("Цена на дълга %", fmt(kd*100))
        st.metric("Ефективен данък %", fmt(tax*100))
        st.metric("WACC %", fmt(wacc*100))

        st.caption(
            "Безрисковата доходност, Beta и рисковата "
            "премия са потребителски допускания. "
            "Дългът е по балансова стойност."
        )

    with tabs[0]:
        growth = st.slider(
            "Годишен FCF растеж %", -10, 40, 10,
            key="pro_growth"
        ) / 100

        rate = st.slider(
            "Дисконтов процент %", 5.0, 25.0,
            float(np.clip(ke*100, 5, 25)),
            key="pro_rate"
        ) / 100

        terminal = st.slider(
            "Терминален растеж %", 0.0, 5.0, 2.5,
            key="pro_terminal"
        ) / 100

        mos = st.slider(
            "Желан запас на сигурност %", 0, 50, 20,
            key="pro_mos"
        ) / 100

        st.metric("Текущ годишен FCF, млрд.", fmt(fcf/1e9))
        st.metric(
            "Нормализиран FCF, млрд.",
            fmt(normalized/1e9)
        )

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
                        "Цена за вход": fair*(1-mos)
                    })

        st.dataframe(
            pd.DataFrame(rows).round(2),
            hide_index=True
        )

        fair = dcf_value(
            fcf, shares, growth, rate, terminal, 10
        )

        st.metric("Базов DCF – 10 г.", fmt(fair))
        st.metric("Фундаментален вход", fmt(fair*(1-mos)))

        if same_currency and fair > 0:
            st.metric(
                "Запас на сигурност %",
                fmt((1-price/fair)*100)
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
                st.info("Няма решение в зададения диапазон.")

        st.caption(
            "Нормализираният FCF използва медианния "
            "FCF марж за до пет години. "
            "OCF минус CAPEX е приближение, "
            "а не точен FCFE. Оценката е сценарий."
        )

    with tabs[2]:
        st.subheader("Греъм")

        st.metric(
            "Graham Number",
            fmt(f.get("Graham Number", N))
        )

        st.subheader("Питър Линч")

        st.metric(
            "Исторически PEG",
            fmt(f.get("PEG (годишен исторически)", N))
        )

        eps = f.get("EPS", N)
        g = f.get("EPS CAGR 3г. %", N)

        lynch = eps*g if eps > 0 and g > 0 else N

        st.metric("Ориентир при PEG = 1", fmt(lynch))
        st.caption("Исторически ориентир, не прогнозна оценка.")

        st.subheader("Уорън Бъфет")

        maintenance = st.slider(
            "Поддържащ CAPEX като % от общия",
            0, 100, 70, key="pro_maintenance"
        ) / 100

        owner = ocf - capex * maintenance

        st.metric("Owner Earnings, млрд.", fmt(owner/1e9))
        st.metric(
            "Owner Earnings на акция",
            fmt(ratio(owner, shares))
        )

        st.caption(
            "Приблизителен модел. Делът на поддържащия "
            "CAPEX е допускане, а не отчетен факт."
        )

        st.subheader("Джоел Грийнблат")

        ev = marketcap + debt - cash

        nwc = (
            get(b, "totalCurrentAssets") - cash -
            get(b, "totalCurrentLiabilities") +
            get(b, "currentDebt")
        )

        capital = nwc + get(b, "propertyPlantEquipment")

        st.metric(
            "Earnings Yield %",
            fmt(ratio(ebit, ev)*100)
        )

        st.metric(
            "Return on Capital %",
            fmt(ratio(ebit, capital)*100)
            if capital > 0 else "Неприложим"
        )

        st.subheader("EPV – стойност без растеж")

        da = get(c, "depreciationDepletionAndAmortization")

        epv = N

        if wacc > 0 and np.isfinite(tax):
            earnings = ebit*(1-tax) + da - capex*maintenance
            epv = ratio(earnings/wacc-debt+cash, shares)

        st.metric("EPV ориентир", fmt(epv))

    with tabs[3]:
        st.subheader("Piotroski – девет критерия")

        if len(dates) < 3:
            st.warning("Необходими са три годишни баланса.")
        else:
            a0 = inc[dates[1]]
            b0 = bal[dates[1]]
            b1 = bal[dates[2]]

            assets = get(b, "totalAssets")
            assets0 = get(b0, "totalAssets")
            assets1 = get(b1, "totalAssets")

            avg = (assets+assets0)/2
            avg0 = (assets0+assets1)/2

            roa = ratio(net, avg)
            roa0 = ratio(get(a0, "netIncome"), avg0)

            rev = get(a, "totalRevenue")
            rev0 = get(a0, "totalRevenue")

            pairs = [
                ("Положителна ROA", roa, 0, ">"),
                ("Положителен OCF", ocf, 0, ">"),
                ("Подобрение на ROA", roa, roa0, ">"),
                ("OCF над печалбата", ocf, net, ">"),
                ("Намаляване на ливъриджа",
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
                 ratio(get(a, "grossProfit"), rev),
                 ratio(get(a0, "grossProfit"), rev0), ">"),
                ("Подобрен оборот на активите",
                 ratio(rev, avg),
                 ratio(rev0, avg0), ">")
            ]

            score = 0
            known = 0

            for name, x, y, op in pairs:
                if not np.isfinite(x) or not np.isfinite(y):
                    st.write("⚪ " + name)
                    continue

                known += 1
                passed = (
                    x > y if op == ">" else
                    x < y if op == "<" else x <= y
                )

                score += int(passed)
                st.write(("✅ " if passed else "❌ ") + name)

            st.metric("Piotroski", f"{score}/9")
            st.write(f"Налични критерии: {known}/9")
            st.caption(
                "Промяната в броя акции е приблизителен "
                "заместител на проверката за емитиране."
            )

    with tabs[4]:
        st.subheader("Beneish – диагностика")

        if len(dates) < 2:
            st.warning("Необходими са два годишни отчета.")
        else:
            a0 = inc[dates[1]]
            b0 = bal[dates[1]]
            c0 = cf[dates[1]]

            rev = get(a, "totalRevenue")
            rev0 = get(a0, "totalRevenue")
            assets = get(b, "totalAssets")
            assets0 = get(b0, "totalAssets")
            ppe = get(b, "propertyPlantEquipment")
            ppe0 = get(b0, "propertyPlantEquipment")

            def depreciation(income_row, cash_row):
                for row, key in [
                    (income_row, "depreciation"),
                    (income_row, "depreciationAndAmortization"),
                    (cash_row, "depreciationDepletionAndAmortization")
                ]:
                    v = get(row, key)
                    if np.isfinite(v):
                        return abs(v)
                return N

            dep = depreciation(a, c)
            dep0 = depreciation(a0, c0)

            dsri = ratio(
                ratio(get(b, "currentNetReceivables"), rev),
                ratio(get(b0, "currentNetReceivables"), rev0)
            )

            gmi = ratio(
                ratio(get(a0, "grossProfit"), rev0),
                ratio(get(a, "grossProfit"), rev)
            )

            aqi = ratio(
                1-ratio(get(b, "totalCurrentAssets")+ppe, assets),
                1-ratio(get(b0, "totalCurrentAssets")+ppe0, assets0)
            )

            sgi = ratio(rev, rev0)

            depi = ratio(
                ratio(dep0, dep0+ppe0),
                ratio(dep, dep+ppe)
            )

            sgai = ratio(
                ratio(get(a, "sellingGeneralAndAdministrative"), rev),
                ratio(get(a0, "sellingGeneralAndAdministrative"), rev0)
            )

            lvgi = ratio(
                ratio(get(b, "totalCurrentLiabilities")+
                      get(b, "longTermDebt"), assets),
                ratio(get(b0, "totalCurrentLiabilities")+
                      get(b0, "longTermDebt"), assets0)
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
                if not np.isfinite(v)
            ]

            if missing:
                st.warning("Липсват: " + ", ".join(missing))
            else:
                m = (
                    -4.84 + .92*dsri + .528*gmi +
                    .404*aqi + .892*sgi + .115*depi -
                    .172*sgai + 4.679*tata - .327*lvgi
                )
                st.metric("Beneish M-Score", fmt(m))
                if m <= -1.78:
                    st.success("Покрива зададения праг.")
                else:
                    st.warning("Не покрива зададения праг.")

            st.caption(
                "Моделът е индикатор за риск, "
                "не доказателство за манипулация."
            )

    with tabs[5]:
        st.subheader("Финансова история")
        st.dataframe(df.round(3), hide_index=True)

        chart = df.set_index("Дата").sort_index()
        st.line_chart(
            chart[["Приходи", "Печалба", "FCF"]] / 1e9
        )

        st.download_button(
            "Изтегли финансовата история",
            df.to_csv(index=False),
            "financial_history.csv",
            key="pro_download"
        )

    with tabs[6]:
        from app_helpers_placeholder import unused
