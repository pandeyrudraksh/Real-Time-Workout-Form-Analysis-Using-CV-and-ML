# How to Run: Real-Time Exercise Form Evaluation

This document outlines the step-by-step process required to setup, generate data, train the machine learning model, and launch the real-time bicep curl evaluator OpenCV application on macOS.

## Assumptions
* You are operating on a Unix-based shell (macOS/Terminal).
* You already have Python 3.9+ and `pip` installed.
* Your current working directory is `/Users/rudrakshpandey/.gemini/antigravity/scratch/exercise_form_eval`

---

## Step 1: Install Dependencies
The application requires several major modules including OpenCV, generic NumPy manipulation tools, localized models via scikit-learn, and **specifically MediaPipe version 0.10.14** (to ensure legacy `mp.solutions` API is preserved). 

Run the following command:
```bash
pip3 install -r requirements.txt
```
*(If you encounter MediaPipe execution errors relating to missing "solutions", ensure you execute `pip3 install mediapipe==0.10.14`).*

---

## Step 2: Ensure Videos are Curated
Ensure the `/data/videos` folder contains MP4 video files named with the following prefixes:
- Correct forms: `correct_1.mp4`, `correct_xyz.mp4`
- Incorrect forms: `incorrect_1.mp4`, `incorrect_v2.mp4`

The generation pipeline relies explicitly on parsing this prefix to automatically tag frame intervals with binary labels (`1` for correct, `0` for incorrect).

---

## Step 3: Run Stage 1 — Dataset Generation
To run the automated frame-extraction layer:
```bash
python3 scripts/generate_dataset.py
```
**What happens here:**
* The script loops across all videos, capturing every 3rd frame. 
* MediaPipe scans each frame to establish arm keypoint coordinates. 
* Advanced mathematics execute buffer distributions relative to geometric bounds. 
* The script deposits `dataset.csv` directly into the `/data` directory containing standardized, ML-ready CSV entries (usually ~2500+ records).

---

## Step 4: Run Stage 2 — Model Training
With `dataset.csv` safely available, inject it into the classifier sequence:
```bash
python3 scripts/train_model.py
```
**What happens here:**
* Your shell will load the `data/dataset.csv` rows.
* It initializes a StandardScaler to center distribution properties to an interval of `[-1, 1]` roughly.
* Scikit-Learn will instantiate a Logistic Regression training cycle.
* It will save two binary pickles inside `/models`: `model.pkl` and `scaler.pkl`.
* Diagnostic statistics will dump directly to `/outputs` detailing metrics such as precision, recall, confusion matrix scatter charts, and parameter importance vectors.

---

## Step 5: Run Stage 3 — Real-Time GUI Application
Finally, having proven the model against verification datasets, activate the web camera loop.
```bash
python3 main_app.py
```

**Controls inside the application instance:**
*   `q` — Quit and shutdown the sequence.
*   `s` — Trigger a static screenshot export mapped mapped into `/outputs`.
*   `p` — Dump the tracked angle execution timeline graph to `/outputs`.
*   `r` — Manual reset for the rep counter interface loop.
*   `a` — Toggle computer vision priority between Left vs. Right arm logic.

If at any point the model is confused, the interface UI elements will flip back into a "No pose detected" state — safely reposition yourself inside the camera frame or adjust the lighting environment.
