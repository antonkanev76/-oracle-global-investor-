import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="Oracle Global Investor",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Oracle Global Investor")
st.caption("Фундаментален и технически анализ")

@st.cache_data(ttl=1800)
def load_data(symbol):
    t = yf.Ticker(symbol)
    h = t.history(period="2y")
    try:
        info = t.info
    except Exception:
        info = {}
    return h, info

symbol = st.text_input(
    "Борсов символ", "MSFT"
).strip().upper()

if st.button("Анализирай", type="primary"):
    try:
        h, i = load_data(symbol)
        if h.empty:
            st.error("Няма налични ценови данни.")
            st.stop()

        c = h["Close"]
        price = float(c.iloc[-1])
        sma50 = c.rolling(50).mean()
        sma200 = c.rolling(200).mean()
        delta = c.diff()
        gain = delta.clip(lower=0).ewm(
            alpha=1/14, adjust=False
        ).mean()
        loss = (-delta.clip(upper=0)).ewm(
            alpha=1/14, adjust=False
        ).mean()
        rsi = 100 - 100/(1 + gain/loss)
        macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
        signal = macd.ewm(span=9).mean()

        st.header(i.get("longName", symbol))
        st.metric("Цена", f"{price:.2f} {i.get('currency', '')}")
        st.metric("RSI", f"{rsi.iloc[-1]:.2f}")

        st.line_chart(pd.DataFrame({
            "Цена": c,
            "SMA50": sma50,
            "SMA200": sma200
        }))

        st.subheader("Фундаментални показатели")

        fields = {
            "Капитализация": "marketCap",
            "P/E": "trailingPE",
            "Forward P/E": "forwardPE",
            "PEG": "trailingPegRatio",
            "ROE": "returnOnEquity",
            "ROA": "returnOnAssets",
            "EPS": "trailingEps",
            "P/B": "priceToBook",
            "EV/EBITDA": "enterpriseToEbitda",
            "Свободен паричен поток": "freeCashflow",
            "Общ дълг": "totalDebt",
            "Парични средства": "totalCash",
            "EBITDA": "ebitda"
        }

        rows = []
        for name, key in fields.items():
            value = i.get(key)
            if value is None:
                value = "Няма данни"
            elif key in ["returnOnEquity", "returnOnAssets"]:
                value = f"{value*100:.2f}%"
            elif isinstance(value, (int, float)):
                value = f"{value:,.2f}"
            rows.append([name, str(value)])

        st.dataframe(pd.DataFrame(
            rows, columns=["Показател", "Стойност"]
        ), hide_index=True)

        st.subheader("Технически анализ")
        checks = {
            "Цена над SMA50": price > sma50.iloc[-1],
            "Цена над SMA200": price > sma200.iloc[-1],
            "SMA50 над SMA200": sma50.iloc[-1] > sma200.iloc[-1],
            "Растяща SMA200": sma200.iloc[-1] > sma200.iloc[-21],
            "RSI между 45 и 70": 45 <= rsi.iloc[-1] <= 70,
            "MACD над сигналната линия": macd.iloc[-1] > signal.iloc[-1]
        }

        for name, passed in checks.items():
            st.write(("✅ " if passed else "❌ ") + name)

        score = sum(checks.values()) / len(checks) * 100
        st.metric("Технически рейтинг", f"{score:.0f}/100")

        st.subheader("Оценка по Греъм")
        eps = i.get("trailingEps")
        bv = i.get("bookValue")

        if eps and bv and eps > 0 and bv > 0:
            fair = np.sqrt(22.5 * eps * bv)
            st.metric("Graham Number", f"{fair:.2f}")
            st.metric("Вход с 20% отстъпка", f"{fair*0.8:.2f}")
        else:
            st.warning("Недостатъчни данни за оценка.")

    except Exception as e:
        st.error(f"Грешка при зареждане: {e}")

st.caption("Източник: Yahoo Finance. Данните може да са забавени.")
