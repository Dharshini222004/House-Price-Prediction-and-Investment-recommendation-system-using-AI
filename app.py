import streamlit as st
import pandas as pd, joblib
from google import genai
from google.genai import types

st.set_page_config(page_title="House Price AI", page_icon="🏠")
model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")
data = pd.read_csv("clean_data.csv")
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


def predict_price(location: str, sqft: float, bath: int, bhk: int) -> dict:
    """Predict the price of a Bangalore house in lakhs (INR)."""
    x = pd.DataFrame([[0] * len(columns)], columns=columns)
    x["total_sqft"], x["bath"], x["bhk"] = sqft, bath, bhk
    col = "location_" + location
    x[col if col in x.columns else "location_other"] = 1
    return {"price_lakhs": round(float(model.predict(x)[0]), 2)}


def area_stats(location: str) -> dict:
    """Get average price stats of a Bangalore area."""
    d = data[data["location"].str.lower() == location.lower()]
    if d.empty:
        return {"error": "Location not found"}
    return {"avg_price_per_sqft": round(d["price_per_sqft"].mean()),
            "avg_price_lakhs": round(d["price"].mean(), 1),
            "listings": len(d)}


def top_areas(n: int) -> dict:
    """List the cheapest Bangalore areas by price per sqft (investment ideas)."""
    g = data[data["location"] != "other"].groupby("location")
    r = g["price_per_sqft"].mean().sort_values().head(n)
    return {"cheapest_areas_per_sqft": r.round().to_dict()}


SYSTEM = ("You are a Bangalore real estate assistant. Use the tools for "
          "prices and area data. Explain simply and give investment advice "
          "with caveats. Prices are in lakhs (INR). You are not a "
          "financial advisor.")

st.title("🏠 House Price Prediction & Investment AI")

with st.sidebar:
    st.header("Quick Predict")
    locs = sorted(data["location"].unique())
    loc = st.selectbox("Location", locs)
    sqft = st.number_input("Total sqft", 300, 10000, 1200)
    bhk = st.number_input("BHK", 1, 10, 2)
    bath = st.number_input("Bathrooms", 1, 10, 2)
    if st.button("Predict"):
        p = predict_price(loc, sqft, bath, bhk)["price_lakhs"]
        st.success(f"Estimated price: ₹{p} lakhs")

if "chat" not in st.session_state:
    st.session_state.chat = client.chats.create(
        model="gemini-4-hydrogen",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            tools=[predict_price, area_stats, top_areas]))
    st.session_state.msgs = []

for m in st.session_state.msgs:
    st.chat_message(m["role"]).write(m["content"])

if prompt := st.chat_input("Ask about prices or investment..."):
    st.session_state.msgs.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)
    reply = st.session_state.chat.send_message(prompt).text
    st.session_state.msgs.append({"role": "assistant", "content": reply})
    st.chat_message("assistant").write(reply)