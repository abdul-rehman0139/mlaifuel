import joblib, pandas as pd, streamlit as st
from train import features, FUELS, HORIZONS

st.set_page_config(page_title="Fuel price forecast", page_icon="⛽", layout="wide")
st.title("Where are fuel prices heading?")

try:
    bundle = joblib.load("models.joblib")
    board = pd.read_csv("leaderboard.csv")
    raw = pd.read_csv("global_fuel_prices_2020_2026.csv", parse_dates=["date"])
except FileNotFoundError as e:
    st.error(f"Missing {e.filename}. Put the CSV here and run train.py first.")
    st.stop()

countries = sorted(raw["country"].unique())
country = st.sidebar.selectbox("Country", countries,
    index=countries.index("Pakistan") if "Pakistan" in countries else 0)
fuel = st.sidebar.radio("Fuel", FUELS, format_func=str.upper)

df, X = features(raw, fuel)
mine = df[df["country"] == country]
last = mine.iloc[-1]
price, when = last[f"{fuel}_usd_liter"], last["date"]
st.caption(f"Latest data: {when:%d %b %Y}. Forecasts count forward from that date.")

points = []
for col, h in zip(st.columns(len(HORIZONS)), HORIZONS):
    b = bundle[(fuel, h)]
    chg = float(b["model"].predict(X.loc[[last.name]])[0])
    new = price * (1 + chg / 100)
    points.append((when + pd.Timedelta(weeks=h), new))
    col.metric(f"In {h} week(s)", f"${new:.3f}/L", f"{chg:+.2f}%", delta_color="inverse")
    col.caption(f"{b['name']}. Typical error ±{b['test']['MAE']:.2f} points")
    if b["test"]["MAE"] >= b["baseline"]["MAE"]:
        col.warning("No better than assuming no change")

history = mine.set_index("date")[f"{fuel}_usd_liter"].tail(104)
future = pd.Series(dict([(when, price)] + points))
st.line_chart(pd.DataFrame({"Actual": history, "Forecast": future}))

st.subheader("Model comparison")
h = st.select_slider("Weeks ahead", HORIZONS)
st.dataframe(board[(board.fuel == fuel) & (board.weeks == h)]
             .sort_values("val MAE").drop(columns=["fuel", "weeks"]), hide_index=True)
