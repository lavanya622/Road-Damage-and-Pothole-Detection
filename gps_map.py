
import streamlit as st
import pandas as pd
import folium

from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium

st.set_page_config(
    page_title="Road Damage GPS Dashboard",
    page_icon="📍",
    layout="wide"
)

def render_gps_dashboard():

    st.title("📍 Road Damage GPS Hotspot Dashboard")

    st.markdown(
        "Visualize pothole and road damage locations "
        "using GPS coordinates."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload GPS Detection CSV",
        type=["csv"]
    )

    if uploaded_file is None:

        st.info("Upload a GPS CSV file to display road damage locations.")

        sample_data = pd.DataFrame({
            "latitude": [17.3850, 17.3900, 17.4000],
            "longitude": [78.4867, 78.4800, 78.4900],
            "damage_type": [
                "Pothole",
                "Alligator",
                "Pothole"
            ],
            "confidence": [0.90, 0.75, 0.65],
            "timestamp": [
                "2026-11-27 10:00:00",
                "2026-11-27 10:05:00",
                "2026-11-27 10:10:00"
            ],
            "priority": [
                "High",
                "Medium",
                "Low"
            ]
        })

        st.download_button(
            label="Download Sample GPS CSV",
            data=sample_data.to_csv(index=False).encode("utf-8"),
            file_name="sample_gps_data.csv",
            mime="text/csv"
        )

        st.caption(
            "Sample coordinates are illustrative demo data, "
            "not actual detected pothole locations."
        )

        return

    # Read uploaded CSV
    try:
        df = pd.read_csv(uploaded_file)

    except Exception as error:
        st.error(f"CSV reading error: {error}")
        return

    # Validate columns
    required_columns = ["latitude", "longitude"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        st.error(
            f"Missing columns: {', '.join(missing_columns)}"
        )
        return

    # Convert GPS values
    df["latitude"] = pd.to_numeric(
        df["latitude"], errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"], errors="coerce"
    )

    df = df.dropna(
        subset=["latitude", "longitude"]
    ).copy()

    # Validate GPS ranges
    df = df[
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    ]

    if df.empty:
        st.warning("No valid GPS coordinates found.")
        return

    # Add optional columns if missing
    if "damage_type" not in df.columns:
        df["damage_type"] = "Road Damage"

    if "confidence" not in df.columns:
        df["confidence"] = 0.0

    if "priority" not in df.columns:
        df["priority"] = "Unassigned"

    df["priority"] = (
        df["priority"]
        .fillna("Unassigned")
        .astype(str)
        .str.title()
    )

    # Dashboard metrics
    high = int((df["priority"] == "High").sum())
    medium = int((df["priority"] == "Medium").sum())
    low = int((df["priority"] == "Low").sum())

    st.subheader("Damage Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Locations", len(df))
    col2.metric("High Priority", high)
    col3.metric("Medium Priority", medium)
    col4.metric("Low Priority", low)

    st.divider()

    # Create map
    center_lat = df["latitude"].mean()
    center_lon = df["longitude"].mean()

    road_map = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=13,
        control_scale=True
    )

    # Heatmap
    heat_data = df[
        ["latitude", "longitude"]
    ].values.tolist()

    HeatMap(
        heat_data,
        radius=20,
        blur=15
    ).add_to(road_map)

    # Marker cluster
    marker_cluster = MarkerCluster().add_to(road_map)

    priority_colors = {
        "High": "red",
        "Medium": "orange",
        "Low": "green",
        "Unassigned": "blue"
    }

    for _, row in df.iterrows():

        priority = row["priority"]

        popup_text = f"""
        <b>Damage:</b> {row['damage_type']}<br>
        <b>Priority:</b> {priority}<br>
        <b>Confidence:</b> {row['confidence']}<br>
        <b>Latitude:</b> {row['latitude']}<br>
        <b>Longitude:</b> {row['longitude']}
        """

        folium.Marker(
            location=[
                row["latitude"],
                row["longitude"]
            ],
            popup=folium.Popup(
                popup_text,
                max_width=300
            ),
            tooltip=f"{row['damage_type']} - {priority}",
            icon=folium.Icon(
                color=priority_colors.get(
                    priority, "blue"
                ),
                icon="warning-sign"
            )
        ).add_to(marker_cluster)

    st.subheader("🗺️ Road Damage Hotspot Map")

    st_folium(
        road_map,
        width=None,
        height=550,
        key="road_damage_hotspot_map"
    )

    st.divider()

    # Detection records
    st.subheader("Detection Records")

    st.dataframe(
        df,
        use_container_width=True
    )

    # CSV download
    st.download_button(
        label="Download GPS Detection Report",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="road_damage_gps_report.csv",
        mime="text/csv"
    )

    st.caption(
        "Repair priority is read from the uploaded CSV. "
        "It is not independently verified by this dashboard."
    )

# Run dashboard
render_gps_dashboard()