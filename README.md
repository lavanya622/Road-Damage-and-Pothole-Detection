# 🚧 Road Damage and Pothole Detection Using Dashcam Video

### AI-Powered Road Damage Detection, Visualization and Repair Priority Analysis

<p align="center">
  A Computer Vision and Deep Learning Project using YOLO, Python, OpenCV and Streamlit
</p>

---

## 📌 Project Overview

Road damage is a major challenge for transportation safety and infrastructure maintenance. Potholes, cracks and other road surface defects can cause accidents, vehicle damage and unsafe driving conditions.

**Road Damage and Pothole Detection Using Dashcam Video** is an AI-based computer vision project developed to identify visible road damage from road images and dashcam videos.

The system uses a YOLO-based object detection model trained and fine-tuned using a prepared split of the RDD2022 (Road Damage Dataset 2022).

An interactive Streamlit web application allows users to upload images and videos, visualize detected damage, inspect model performance, explore GPS-tagged road damage records and view demonstration repair-priority classifications.

The project demonstrates how Artificial Intelligence, Deep Learning and Computer Vision can support road inspection and infrastructure monitoring.

## 🎯 Project Objectives

- Develop an AI-based system to detect road damage.
- Identify potholes and different road crack categories.
- Perform road damage detection on images and dashcam videos.
- Display detected damage using bounding boxes and confidence scores.
- Build an interactive dashboard for road damage inspection.
- Visualize GPS-tagged road damage records on an interactive map.
- Demonstrate repair priority classification.
- Explore the application of computer vision in road maintenance.

## ✨ Key Features

| Feature | Description |
|---|---|
| Image Inspection | Upload road images and detect visible damage |
| Video Inspection | Process dashcam videos and visualize detections |
| YOLO Detection | Predict road damage categories |
| Bounding Boxes | Display detected regions, labels and confidence |
| Confidence Control | Adjust the detection confidence threshold |
| Object Tracking | Optional video tracking where supported |
| Model Performance | Display recorded validation metrics |
| GPS Visualization | Map location-tagged damage records |
| Repair Priority | Demonstrate High, Medium and Low priority levels |
| Streamlit Dashboard | Interactive interface for project modules |

## 🛠️ Technologies and Tools

| Technology | Application |
|---|---|
| Python | Core programming language |
| YOLO / Ultralytics | Road damage object detection |
| PyTorch | Deep learning framework |
| OpenCV | Image and video processing |
| Streamlit | Interactive web application |
| NumPy | Numerical operations |
| Pandas | Data manipulation |
| Folium | Interactive map visualization |
| Streamlit-Folium | Displaying maps in Streamlit |
| RDD2022 | Road damage dataset |

## 🏷️ Road Damage Categories

The model is configured with five detection classes:

| Class ID | Damage Category | Description |
|---|---|---|
| 0 | Longitudinal | Cracks along the direction of the road |
| 1 | Transverse | Cracks across the road surface |
| 2 | Other | Other road damage |
| 3 | Alligator | Interconnected alligator-pattern cracks |
| 4 | Pothole | Potholes on the road surface |

## ⚙️ System Architecture and Workflow

The project follows this processing workflow:

1. **Input:** User uploads a road image or dashcam video.
2. **Model Loading:** The trained YOLO model is loaded.
3. **Preprocessing:** Input images or video frames are prepared for inference.
4. **Object Detection:** The model predicts possible road damage.
5. **Annotation:** Bounding boxes, class labels and confidence scores are generated.
6. **Visualization:** Annotated results are displayed in the Streamlit application.
7. **GPS Analysis:** Separate GPS-tagged records can be visualized on a map.
8. **Repair Priority:** A rule-based module demonstrates damage priority classification.

## 🖥️ Application Modules

The Streamlit application contains the following modules:

### 1. Dashboard

Provides an overview of the road damage detection system and its main functionalities.

**Purpose:**
- Introduce the project.
- Provide access to application modules.
- Present the system overview.


### 2. Image Inspection

Allows users to upload road images and perform road damage detection.

**Functionalities:**
- Upload road images.
- Run YOLO-based object detection.
- Display predicted damage categories.
- Visualize bounding boxes.
- Display prediction confidence scores.
- Adjust the confidence threshold.



### 3. Video Inspection

Allows users to upload dashcam videos and inspect road damage across video frames.

**Functionalities:**
- Upload a supported video.
- Process video frames.
- Detect visible road damage.
- Display annotated video results.
- Download processed output if available in the application.
- Use optional object tracking where supported.



### 4. Model Performance

Displays the recorded validation performance of the trained model.

**Evaluation metrics include:**
- Precision
- Recall
- mAP@0.50
- mAP@0.50:0.95


### 5. GPS & Repair Priority

Provides a demonstration workflow for visualizing GPS-tagged road damage records.

**Functionalities:**
- Read location-tagged damage records from CSV.
- Display latitude and longitude on an interactive map.
- Visualize road damage locations.
- Display indicative repair priority levels.
- Categorize records into High, Medium and Low priority.


**Important:** GPS coordinates are supplied through separate location-tagged data. The current implementation does not automatically extract GPS coordinates from ordinary dashcam video.

### 6. About System

Provides project information, system details and its intended purpose.



---

## 📂 Project Structure

```text
Road-Damage-and-Pothole-Detection/
│
├── app.py
│
├── gps_map.py
│
├── repair_priority.py
│
├── data.yaml
│
├── requirements.txt
│
├── README.md
│
├── .gitignore
│
└── Output_Screenshots/
    ├── dashboard.png
    ├── image-inspection.png
    ├── video-inspection.png
    ├── model-performance.png
    ├── gps-repair-priority.png
    └── about-system.png
```

The `screenshots` folder is intended for actual application screenshots and can be populated after publishing the initial repository.

Training data, virtual environments, generated training runs, personal videos and model weights are not included in the suggested public repository structure.

## 💻 Installation and Setup

### Prerequisites

- Python 3.10 or a compatible Python version.
- pip package manager.
- Git.
- A trained YOLO model weight file (`best.pt`).
- Windows, Linux or macOS.

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Road-Damage-and-Pothole-Detection.git
```

Move into the project directory:

```bash
cd Road-Damage-and-Pothole-Detection
```

Replace `YOUR-USERNAME` with your GitHub username.

### Step 2: Create a Virtual Environment

For Windows PowerShell:

```powershell
python -m venv venv
```

Activate the environment:

```powershell
.\venv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```bat
venv\Scripts\activate.bat
```

For Linux or macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install project dependencies:

```bash
pip install -r requirements.txt
```

### Step 4: Configure the Trained Model

The trained YOLO model file `best.pt` is not included in this repository by default.

Provide the model through the model-upload option in the Streamlit application, if available.

Alternatively, place the model in a local `weights` folder and configure the model path in `app.py` to point to:

```text
weights/best.pt
```

Ensure the configured path matches the model-loading implementation in your application.

## ▶️ Run the Application

After activating the virtual environment and installing the dependencies, execute:

```bash
streamlit run app.py
```

The terminal will display a local application URL, usually:

```text
http://localhost:8501
```

Open the URL in your browser to access the Streamlit application.

To stop the application, press:

```text
Ctrl + C
```

## 🧠 Model Training Configuration

The recorded fine-tuning experiment used the following configuration:

| Parameter | Value |
|---|---|
| Model | YOLO-based object detection |
| Dataset | Prepared RDD2022 split |
| Image Size | 320 |
| Batch Size | 1 |
| Fine-tuning Epochs | 3 |
| Training Fraction | 0.10 |
| Optimizer | AdamW |
| Learning Rate | 0.0003 |
| Device | CPU |

The fine-tuning experiment started from an earlier trained checkpoint.

These settings describe the recorded fine-tuning run, not a recommended final production configuration.

## 📊 Model Evaluation Results

The recorded validation metrics of the fine-tuned model are:

| Metric | Result |
|---|---:|
| Precision | 8.91% |
| Recall | 7.68% |
| mAP@0.50 | 2.16% |
| mAP@0.50:0.95 | 1.07% |

### Class-wise Performance

| Damage Category | Precision | Recall |
|---|---:|---:|
| Longitudinal | 15.10% | 11.00% |
| Transverse | 11.00% | 12.80% |
| Other | 7.53% | 6.83% |
| Alligator | 2.33% | 7.42% |
| Pothole | 8.57% | 0.31% |

### Performance Interpretation

The current model demonstrates limited validation performance.

Pothole recall is particularly low, indicating that many actual potholes may not be detected. Lowering the confidence threshold can produce more candidate detections, but may also increase false positives.

These results are reported transparently to reflect the current experimental status of the project.

The model should not be described as highly accurate or production-ready.

## 🗺️ GPS-Based Road Damage Visualization

The GPS module visualizes road damage records using geographic coordinates provided through a CSV file.

Expected CSV fields:

| Column | Description |
|---|---|
| latitude | Geographic latitude |
| longitude | Geographic longitude |
| damage_type | Road damage category |
| confidence | Optional detection confidence |
| priority | Optional priority information |

The GPS module requires location-tagged input data. Ordinary dashcam video does not automatically provide the coordinates needed by the current implementation.

## 🚦 Repair Priority Classification

The project includes a demonstration repair-priority module.

Damage records are classified into:

- High Priority
- Medium Priority
- Low Priority

The current implementation uses a basic rule-based scoring heuristic based on damage categories.

This classification is intended for demonstration purposes only. It is not a validated engineering assessment of road damage severity and should not be used as the sole basis for real-world maintenance decisions.

## ⚠️ Current Limitations

- Overall validation precision, recall and mAP are low.
- Pothole detection recall requires significant improvement.
- Predictions can vary with lighting, weather, camera angle and video quality.
- Lower confidence thresholds may increase false positives.
- CPU-based video processing can be slow.
- GPS coordinates are not automatically extracted from ordinary dashcam videos.
- Repair priority is based on a simple heuristic.
- The prototype has not been validated for real-world road maintenance deployment.

## 🚀 Future Enhancements

Potential future improvements include:

1. Train the model for more epochs using suitable computational resources.
2. Improve pothole detection with class balancing and additional verified training examples.
3. Experiment with newer YOLO architectures.
4. Improve precision, recall and mAP through systematic model optimization.
5. Add confusion matrix and detailed evaluation visualizations.
6. Integrate synchronized GPS metadata or an external GPS logger.
7. Develop reliable road damage severity estimation.
8. Improve repair-priority recommendations using expert-reviewed data.
9. Add automated tests and improved application error handling.
10. Explore cloud deployment and real-time road monitoring.

## 📚 Dataset and Acknowledgements

This project uses a prepared split of the **RDD2022 (Road Damage Dataset 2022)** for model development.

The dataset is not included in this repository. Refer to the original dataset publication or official hosting source for access, attribution and licensing information.

Before redistributing dataset images, annotations or trained model weights, verify the applicable license and usage conditions.

The project uses the Ultralytics ecosystem for YOLO model training and inference and Streamlit for its application interface.

## 🔒 Disclaimer

This project is developed for educational and research purposes.

It is an experimental computer vision prototype, not a certified road-inspection or infrastructure-maintenance system. Model predictions may be incorrect or incomplete.

Human verification and qualified engineering inspection are required before taking real-world action.

## 👨‍💻 Project Information

**Project Title:** Road Damage and Pothole Detection Using Dashcam Video

**Domain:** Artificial Intelligence, Computer Vision and Deep Learning

**Model:** YOLO-based Object Detection

**Interface:** Streamlit Web Application

**Dataset:** RDD2022 (prepared dataset split)

---

<p align="center">
  <strong>AI-Powered Road Damage Detection and Monitoring</strong>
</p>
