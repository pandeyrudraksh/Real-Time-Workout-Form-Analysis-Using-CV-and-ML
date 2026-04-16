# Real-Time Workout Form Analysis Using Computer Vision and Machine Learning

**A proof of concept showing Bicep Curl Form Analysis using Computer Vision, Hybrid Analysis & Explainable Feedback**

A highly-modular computer vision system that evaluates bicep curl exercise form in real-time. It leverages MediaPipe Pose for feature extraction, geometry-based biomechanical rules, and a trained Machine Learning classifier (Logistic Regression) to provide interpretable, real-time feedback.

---

## Technical Highlights & Updates

Since the initial conception, the project has evolved to include several robust improvements:
1. **Dynamic Arm Detection:** The system automatically discerns whether a user is curling their left or right arm based on visibility confidence, ensuring it doesn't fail if one side of the body is occluded. 
2. **Local Video Bootstrapping:** Replaced external API reliance (YouTube downloads) with a robust, locally curatable dataset generator (`data/videos/`) capable of yielding high-density frames.
3. **Optimized Frame Extraction Pipeline:** Sub-sampled intervals (`FRAME_INTERVAL=3`) process localized keypoints (shoulder, elbow, wrist) across curated positive and negative clips.
4. **Resilient Data Augmentation:** Gaussian noise injection replicates real-world imperfections in the raw dataset, inflating the sample count structurally and combatting bias. 

---

## Architecture Flow

```
Real-Time Workout Form Analysis Using Computer Vision and Machine Learning/
├── modules/
│   ├── pose_module.py          # MediaPipe Pose wrapper with dynamic arm detection
│   ├── feature_module.py       # Computes angles & temporal rolling buffer stats
│   ├── analysis_module.py      # Hybrid rules (geometric constraints + ML)
│   └── feedback_module.py      # Explainable text/color generation 
├── scripts/
│   ├── generate_dataset.py     # Stage 1: Pipeline for extracting raw MP4 frames to CSV
│   └── train_model.py          # Stage 2: Train scikit-learn Logistic Regression
├── main_app.py                 # Stage 3: Real-time OpenCV application
├── data/
│   ├── videos/                 # Source video directory
│   ├── dataset.csv             # Structured pipeline output
│   └── angle_log.csv           # Ongoing temporal execution log (LSTM-ready)
├── models/
│   ├── model.pkl               # Supervised forms classifier 
│   └── scaler.pkl              # Normalization weights
└── outputs/
    ├── accuracy_report.txt     # Test validation metrics
    ├── confusion_matrix.png    # Validation distribution
    ├── feature_importance.png  # ML model feature weights
    └── angle_plot.png          # Runtime elbow tracking visual
```

---

## Core Components Overview

### 1. Computer Vision (Pose Estimation)
The system leverages **MediaPipe Pose (Version 0.10.14)** under the hood. Using CPU-accelerated ML models, it extracts 33 3D body landmarks. The `pose_module.py` intercepts this data, filters specifically for shoulder, elbow, and wrist coordinates relative to frame resolution, and accounts for partial occlusions by assessing MediaPipe's internally assigned confidence metric (`visibility`).

### 2. Feature Engineering & Hybrid Analysis
Elbow flexion angles are computed via trigonomic formulations (`np.arctan2`). We calculate **elbow drift** against the hip landmark to penalize momentum-swinging behaviors. A sliding deque structure buffers a 20-frame (`~1 second`) temporal slice to deduce variance, amplitude, and mean, encapsulating the entire phase of concentric muscular contraction.

### 3. Interpretable Machine Learning
Rather than implementing a black-box convolutional approach on raw pixels, this repository applies classical ML logic. Temporal scalar parameters are normalized via StandardScaler and interpreted by a deterministic Logistic Regression algorithm. This strategy pairs machine predictability with absolute geometric "guardrails", permitting our UI to output literal actionable warnings (e.g., *"Elbow moving forward"*). 

---

## Dataset & Curating Methodology

* "Videos were carefully curated to ensure consistent single-subject motion, removing multi-person frames and instructional segments that do not represent continuous exercise patterns."
* "Frame-based sampling ensures that variation in video duration does not affect model learning, as each frame contributes independently to the dataset."
* "Inclusion of high-speed motion samples improves model robustness by exposing it to non-ideal execution patterns commonly observed in real-world scenarios."

Log outputs conform to a structured timestamp mapping intended to support Recurrent Neural Network (RNN/LSTM) sequential learning configurations in a later release.
