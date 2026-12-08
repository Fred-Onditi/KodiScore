import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/score"
STATUS = {"Paid in full": 2, "Partial": 1, "Not paid": 0}

BAND_INFO = {
    "A (safest)":   ("Low risk", "10%",
                     "A steady record over the first six months."),
    "B":            ("Low risk", "7%",
                     "A mostly steady record."),
    "C":            ("Average risk", "18%",
                     "A mixed record, about the same as the overall default rate."),
    "D":            ("Average risk", "18%",
                     "Some late or missed payments. Worth a closer look."),
    "E (riskiest)": ("Higher risk", "38%",
                     "About twice the overall default rate. This tenant would be flagged for review."),
}

st.set_page_config(page_title="KodiScore", page_icon="House", layout="centered")
st.title("KodiScore: Rent History Score")
st.caption("Synthetic-data demo. Not for real credit decisions.")

rent = st.number_input("Monthly rent (KES)", min_value=1000, max_value=200000,
                       value=20000, step=500)

st.subheader("First six months of payments")
status, amount, late = [], [], []

for m in range(1, 7):
    c1, c2, c3 = st.columns(3)
    choice = c1.selectbox(f"Month {m}", list(STATUS), key=f"s{m}")
    code = STATUS[choice]

    if code == 2:                       # full payment: amount is the rent
        paid = float(rent)
    elif code == 1:                     # partial: ask how much
        paid = float(c2.number_input("Amount paid", 0, int(rent), int(rent * 0.6),
                                     step=100, key=f"a{m}"))
    else:                               # nothing paid
        paid = 0.0

    if code == 0:                       # same convention as the dataset: unpaid = 60
        days = 60
    else:
        days = c3.number_input("Days late", 0, 60, 0, key=f"d{m}")

    status.append(code); amount.append(paid); late.append(days)

if st.button("Get my score"):
    payload = {"monthly_rent_kes": float(rent), "status": status,
               "amount_kes": amount, "days_late": late}
    try:
        r = requests.post(API_URL, json=payload, timeout=10)
        r.raise_for_status()
        res = r.json()
    except requests.RequestException as e:
        st.error(f"Could not get a score from the API. Is it running? ({e})")
        st.stop()
    else:
        if res["band"] == "Out of range":
            st.warning(res["note"])
            st.stop()
        score, band = res["rent_score"], res["band"]
        label, rate, advice = BAND_INFO[band]

        st.metric("RentScore", score)
        st.progress(min(max((score - 300) / 550, 0.0), 1.0))
        st.caption("300 = highest risk · 850 = lowest risk")

        st.subheader(f"Band {band}: {label}")
        st.write(f"In the demo data, about **{rate}** of tenants in this band went on to default. {advice}")

        if res.get("reasons"):
            st.subheader("What shaped this score")
            for r in res["reasons"]:
                icon = "🔺" if r["effect"] == "raises risk" else "🔻"
                st.write(f"{icon} **{r['feature']}** = {r['value']} → {r['effect']}")
            st.caption("The model learned these patterns from synthetic data, so some may not "
                       "match real-world intuition.")

        with st.expander("How to read this score"):
            st.markdown(
                "- The score is a rescaled model output, **not** a probability of default.\n"
                "- Bands are five equal groups of tenants ranked by score. The default rates "
                "come from out-of-fold predictions on about 290 synthetic tenants, about 57 per band, "
                "so they are rough. Bands A and B can't be told apart.\n"
                "- The score separates the riskiest and safest tenants but is weak in the middle.\n"
                "- Synthetic data only. Not for real credit decisions."
            )

        with st.expander("Technical details"):
            st.json(res["features"])
            st.caption(f"Raw model output: {res['default_probability']} (not calibrated).")