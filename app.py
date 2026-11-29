import os
import tempfile
from pathlib import Path

import cv2
import folium
import numpy as np
import pandas as pd
import streamlit as st
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Road Damage Detection", page_icon="🛣️", layout="wide")
st.markdown("""
<style>
.stApp{background:#0b1220;color:#e5edf7}
[data-testid="stSidebar"]{background:#111c2e}
h1,h2,h3{color:#38bdf8!important}
div[data-testid="stMetric"]{background:#142238;border:1px solid #263b56;padding:12px;border-radius:10px}
</style>
""", unsafe_allow_html=True)

MODEL_PATH = Path(r"C:\Users\guntu\runs\detect\runs\road_damage_fast_v1\weights\best.pt")
IMG_SIZE = 320
DEFAULT_CONF = 0.10
CLASSES = ["Longitudinal", "Transverse", "Other", "Alligator", "Pothole"]

@st.cache_resource
def load_model(path):
    return YOLO(path)

def get_model():
    uploaded = st.session_state.get("model_path")
    path = uploaded if uploaded and os.path.exists(uploaded) else str(MODEL_PATH)
    if os.path.exists(path):
        return load_model(path)
    return None

def header(title, subtitle):
    st.title(title)
    st.caption(subtitle)
    st.divider()

def priority(row):
    damage, conf = str(row["damage_type"]).lower(), float(row["confidence"])
    score = (3 if ("pothole" in damage or "alligator" in damage)
             else 2 if ("longitudinal" in damage or "transverse" in damage)
             else 1) * conf
    return "High" if score >= 2 else "Medium" if score >= 1 else "Low"

def prepare_gps(df):
    required = ["latitude", "longitude", "damage_type", "confidence"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return None, "Missing columns: " + ", ".join(missing)
    df = df.copy()
    for c in ["latitude", "longitude", "confidence"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=required)
    df = df[df.latitude.between(-90, 90) & df.longitude.between(-180, 180)
            & df.confidence.between(0, 1)].copy()
    if df.empty:
        return None, "No valid GPS records in this CSV."
    df["priority"] = df.apply(priority, axis=1)
    return df, None

st.sidebar.title("🛣️ ROAD DAMAGE AI")
page = st.sidebar.radio("NAVIGATION", [
    "Dashboard", "Image Inspection", "Video Inspection",
    "Model Performance", "GPS & Repair Priority", "About System"
])
st.sidebar.divider()
st.sidebar.subheader("Model File")
model_upload = st.sidebar.file_uploader("Upload best.pt if model is not found", type=["pt"])
if model_upload:
    temp_model = Path(tempfile.gettempdir()) / "road_damage_uploaded_best.pt"
    temp_model.write_bytes(model_upload.getvalue())
    st.session_state["model_path"] = str(temp_model)

model = get_model()
if model is None:
    st.sidebar.warning("Model not found. Upload best.pt above.")
else:
    st.sidebar.success("YOLO model loaded")

if page == "Dashboard":
    header("Road Damage Detection Dashboard",
           "Detect and review road damage in images and dashcam videos.")
    a, b, c, d = st.columns(4)
    a.metric("Damage Classes", "5")
    b.metric("Input", "Image / Video")
    c.metric("Inference", "CPU")
    d.metric("Tracking", "ByteTrack")
    st.subheader("Available Modules")
    st.markdown("""
    - **Image Inspection:** upload an image and view YOLO detections.
    - **Video Inspection:** process dashcam footage and download annotated video.
    - **Model Performance:** view the latest validation metrics.
    - **GPS & Repair Priority:** upload GPS CSV, view map and export priority report.
    """)
    st.warning("Academic prototype only. Validation accuracy is low, especially for pothole recall.")

elif page == "Image Inspection":
    header("Image Inspection", "Upload a road image and run YOLO detection.")
    uploaded = st.file_uploader("Choose image", type=["jpg", "jpeg", "png", "bmp"])
    conf = st.slider("Confidence threshold", 0.01, 0.90, DEFAULT_CONF, 0.01)
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", width="stretch")
        if st.button("Run Image Detection", type="primary", disabled=model is None):
            with st.spinner("Detecting road damage..."):
                result = model.predict(np.array(image), imgsz=IMG_SIZE, conf=conf,
                                       device="cpu", verbose=False)[0]
                annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
            st.subheader("Annotated Result")
            st.image(annotated, width="stretch")
            rows = []
            if result.boxes is not None:
                for box in result.boxes:
                    cid = int(box.cls[0].item())
                    rows.append({"Damage Type": model.names.get(cid, str(cid)),
                                 "Confidence": round(float(box.conf[0].item()), 4)})
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            else:
                st.info("No detections at this confidence threshold.")

elif page == "Video Inspection":
    header("Video Inspection", "Process dashcam footage and optionally track detections.")
    uploaded = st.file_uploader("Choose video", type=["mp4", "avi", "mov", "mkv"])
    conf = st.slider("Detection confidence", 0.01, 0.90, DEFAULT_CONF, 0.01, key="vidconf")
    tracking = st.checkbox("Enable ByteTrack tracking", True)
    max_frames = st.number_input("Maximum frames (0 = all)", 0, 10000, 300, 50)
    if uploaded:
        st.video(uploaded)
        if st.button("Process Video", type="primary", disabled=model is None):
            input_path = output_path = None
            cap = writer = None
            try:
                suffix = Path(uploaded.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                    f.write(uploaded.getvalue())
                    input_path = f.name
                cap = cv2.VideoCapture(input_path)
                if not cap.isOpened():
                    st.error("Could not open this video.")
                else:
                    fps = cap.get(cv2.CAP_PROP_FPS) or 20
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    output_path = str(Path(tempfile.gettempdir()) / "road_damage_annotated.mp4")
                    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (width, height))
                    progress, status, preview = st.progress(0), st.empty(), st.empty()
                    count = detections = 0
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        if tracking:
                            result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                                  imgsz=IMG_SIZE, conf=conf, device="cpu",
                                                  verbose=False)[0]
                        else:
                            result = model.predict(frame, imgsz=IMG_SIZE, conf=conf,
                                                   device="cpu", verbose=False)[0]
                        if result.boxes is not None:
                            detections += len(result.boxes)
                        annotated = result.plot()
                        writer.write(annotated)
                        count += 1
                        if count % 10 == 0:
                            preview.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                          caption=f"Frame {count}", width="stretch")
                        if total > 0:
                            progress.progress(min(count / total, 1.0))
                        status.write(f"Processed {count} frames | Detections: {detections}")
                        if max_frames and count >= max_frames:
                            break
                    cap.release()
                    cap = None
                    writer.release()
                    writer = None
                    if os.path.exists(output_path) and os.path.getsize(output_path):
                        st.success(f"Completed: {count} frames, {detections} detections.")
                        st.video(output_path)
                        with open(output_path, "rb") as f:
                            st.download_button("Download Annotated Video", f.read(),
                                               "annotated_road_damage.mp4", "video/mp4")
                    else:
                        st.error("Output video could not be created.")
            except Exception as e:
                st.error(f"Video processing error: {e}")
            finally:
                if cap is not None:
                    cap.release()
                if writer is not None:
                    writer.release()
                if input_path and os.path.exists(input_path):
                    os.remove(input_path)

elif page == "Model Performance":
    header("Model Performance", "Validation results for the latest fine-tuned model.")
    a, b, c, d = st.columns(4)
    a.metric("Precision", "8.91%")
    b.metric("Recall", "7.68%")
    c.metric("mAP50", "2.16%")
    d.metric("mAP50-95", "1.07%")
    metrics = pd.DataFrame({
        "Class": CLASSES,
        "Precision": ["15.10%", "11.00%", "7.53%", "2.33%", "8.57%"],
        "Recall": ["11.00%", "12.80%", "6.83%", "7.42%", "0.31%"]
    })
    st.subheader("Class-wise Precision and Recall")
    st.dataframe(metrics, width="stretch", hide_index=True)
    st.warning("Pothole recall is only 0.31%. The model misses most potholes and is not reliable for real-world use.")

elif page == "GPS & Repair Priority":
    header("GPS Road Damage Intelligence",
           "Upload GPS records to map damage locations and create a demo priority report.")
    st.write("Required CSV columns: `latitude`, `longitude`, `damage_type`, `confidence`.")
    uploaded = st.file_uploader("Upload GPS Detection CSV", type=["csv"], key="gpscsv")
    if uploaded is None:
        st.info("Upload a CSV to display the map.")
        st.caption("Image/video detections do not automatically contain GPS coordinates.")
    else:
        try:
            df, error = prepare_gps(pd.read_csv(uploaded))
            if error:
                st.error(error)
            else:
                a, b, c, d = st.columns(4)
                a.metric("Total Records", len(df))
                b.metric("High Priority", int((df.priority == "High").sum()))
                c.metric("Medium Priority", int((df.priority == "Medium").sum()))
                d.metric("Low Priority", int((df.priority == "Low").sum()))
                center = [df.latitude.mean(), df.longitude.mean()]
                road_map = folium.Map(location=center, zoom_start=13)
                HeatMap(df[["latitude", "longitude"]].values.tolist()).add_to(road_map)
                cluster = MarkerCluster().add_to(road_map)
                colors = {"High": "red", "Medium": "orange", "Low": "green"}
                for _, row in df.iterrows():
                    popup = (f"Damage: {row.damage_type}<br>Priority: {row.priority}"
                             f"<br>Confidence: {row.confidence:.2f}")
                    folium.Marker([row.latitude, row.longitude],
                                  popup=popup,
                                  icon=folium.Icon(color=colors[row.priority],
                                                   icon="warning-sign")).add_to(cluster)
                st.subheader("Road Damage Hotspot Map")
                st_folium(road_map, width=None, height=500, key="roadmap")
                st.subheader("Road Damage Records")
                st.dataframe(df, width="stretch", hide_index=True)
                st.download_button("Download Repair Priority CSV",
                                   df.to_csv(index=False).encode("utf-8"),
                                   "road_repair_priority.csv", "text/csv")
                st.caption("Priority is a demo heuristic based on damage class and confidence, not an engineering assessment. Use verified GPS coordinates.")
        except Exception as e:
            st.error(f"GPS dashboard error: {e}")

elif page == "About System":
    header("About the System", "Project overview, technologies and limitations.")
    st.subheader("Objective")
    st.write("An academic prototype using YOLO to detect road damage in uploaded images and dashcam videos, with a separate GPS CSV map and repair-priority report.")
    st.subheader("Damage Classes")
    st.write(", ".join(CLASSES))
    st.subheader("Technologies")
    st.write("Python, Ultralytics YOLO, PyTorch, OpenCV, Streamlit, Pandas, NumPy, Folium and ByteTrack.")
    st.subheader("Limitations")
    st.markdown("""
    - Validation performance is low, especially pothole recall.
    - GPS mapping needs a separate CSV with real latitude and longitude.
    - GPS is not automatically extracted from video in this version.
    - Repair priority is a simple demonstration rule, not an engineering severity assessment.
    - Tracking IDs have not been independently validated for long-term identity consistency.
    """)
    st.info("This prototype must not be used as the sole basis for real-world road repair or public-safety decisions.")

st.sidebar.divider()
st.sidebar.caption("Road Damage Detection | Academic Prototype")
