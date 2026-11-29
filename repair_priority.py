
import streamlit as st
import pandas as pd
import folium
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium

st.set_page_config(
    page_title="Road Repair Priority",
    page_icon="🚧",
    layout="wide"
)

st.title("🚧 Road Damage Repair Priority Dashboard")
st.write("Upload GPS detection records to generate a repair priority report.")

uploaded = st.file_uploader(
    "Upload Detection CSV",
    type=["csv"]
)

if uploaded is None:
    st.info("Please upload a CSV containing latitude, longitude, damage_type and confidence.")
    st.stop()

try:
    df = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Could not read CSV: {e}")
    st.stop()

required = ["latitude", "longitude", "damage_type", "confidence"]
missing = [c for c in required if c not in df.columns]

if missing:
    st.error("Missing columns: " + ", ".join(missing))
    st.stop()

df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")

df = df.dropna(subset=required).copy()
df = df[
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
    & df["confidence"].between(0, 1)
]

if df.empty:
    st.warning("No valid detection records found.")
    st.stop()

# Transparent demo heuristic, not engineering severity assessment
def assign_priority(row):
    damage = str(row["damage_type"]).lower()
    confidence = row["confidence"]

    if "pothole" in damage:
        base = 3
    elif "alligator" in damage:
        base = 3
    elif "longitudinal" in damage or "transverse" in damage:
        base = 2
    else:
        base = 1

    score = base * confidence

    if score >= 2.0:
        return "High"
    elif score >= 1.0:
        return "Medium"
    return "Low"

df["priority"] = df.apply(assign_priority, axis=1)
df["priority_score"] = (
    df["confidence"] *
    df["damage_type"].str.lower().apply(
        lambda x: 3 if "pothole" in x or "alligator" in x
        else 2 if "longitudinal" in x or "transverse" in x
        else 1
    )
)

high = int((df["priority"] == "High").sum())
medium = int((df["priority"] == "Medium").sum())
low = int((df["priority"] == "Low").sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Records", len(df))
c2.metric("High Priority", high)
c3.metric("Medium Priority", medium)
c4.metric("Low Priority", low)

st.subheader("🗺️ Road Damage Hotspot Map")

center = [df["latitude"].mean(), df["longitude"].mean()]
m = folium.Map(location=center, zoom_start=13)

HeatMap(
    df[["latitude", "longitude"]].values.tolist()
).add_to(m)

cluster = MarkerCluster().add_to(m)

colors = {
    "High": "red",
    "Medium": "orange",
    "Low": "green"
}

for _, row in df.iterrows():
    popup = (
        f"Damage: {row['damage_type']}<br>"
        f"Priority: {row['priority']}<br>"
        f"Confidence: {row['confidence']:.2f}"
    )

    folium.Marker(
        [row["latitude"], row["longitude"]],
        popup=popup,
        icon=folium.Icon(
            color=colors[row["priority"]],
            icon="warning-sign"
        )
    ).add_to(cluster)

st_folium(m, width=None, height=500)

st.subheader("📋 Repair Priority Report")
st.dataframe(df, use_container_width=True)

st.download_button(
    "Download Repair Priority Report",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="road_repair_priority_report.csv",
    mime="text/csv"
)

st.caption(
    "Priority is a demo heuristic based on damage class and model confidence. "
    "It is not a verified physical road-severity or engineering assessment."
)
