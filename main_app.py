"""
Real-Time Exercise Form Evaluation — Main Application (Stage 3)

Captures webcam feed, detects pose, evaluates bicep curl form using
hybrid analysis, and provides real-time explainable feedback.

Logs temporal features to angle_log.csv for future LSTM training.

Usage:
    python main_app.py

Controls:
    q     — Quit
    s     — Save screenshot
    p     — Toggle angle plot window
    r     — Reset rep counter
    a     — Switch between left/right arm
"""

import os
import sys
import csv
import time
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from modules.pose_module import PoseDetector
from modules.feature_module import compute_elbow_angle, compute_elbow_drift, RollingBuffer
from modules.analysis_module import FormClassifier, hybrid_analyze
from modules.feedback_module import generate_feedback, format_feedback_text, get_primary_feedback

#  Configuration 

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "model.pkl")
SCALER_PATH = os.path.join(PROJECT_ROOT, "models", "scaler.pkl")
ANGLE_LOG_PATH = os.path.join(PROJECT_ROOT, "data", "angle_log.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
PLOT_PATH = os.path.join(OUTPUT_DIR, "angle_plot.png")

BUFFER_SIZE = 20          # Rolling buffer window
MAX_PLOT_POINTS = 100     # Angle plot history
SCREENSHOT_COUNT = [0]    # Mutable counter for screenshots


class AngleLogger:
    """
    Logs temporal features to CSV for future LSTM training.

    Stores: frame_id, timestamp, angle, elbow_drift, angle_mean,
    angle_std, angle_min, angle_max, angle_delta, predicted_label, confidence
    """

    COLUMNS = [
        'frame_id', 'timestamp', 'angle', 'elbow_drift',
        'angle_mean', 'angle_std', 'angle_min', 'angle_max',
        'angle_delta', 'predicted_label', 'confidence'
    ]

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

        # Write header
        with open(self.path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(self.COLUMNS)

        self.frame_count = 0

    def log(self, angle, drift, buffer_stats, prediction=None, confidence=0.0):
        """Append a row to the angle log."""
        self.frame_count += 1

        row = [
            self.frame_count,
            round(time.time(), 4),
            round(angle, 2),
            round(drift, 4),
            round(buffer_stats.get('mean', 0), 2),
            round(buffer_stats.get('std', 0), 2),
            round(buffer_stats.get('min', 0), 2),
            round(buffer_stats.get('max', 0), 2),
            round(buffer_stats.get('delta', 0), 2),
            prediction if prediction is not None else '',
            round(confidence, 4) if prediction is not None else ''
        ]

        with open(self.path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)


class RepCounter:
    """Counts bicep curl repetitions using angle thresholds."""

    def __init__(self):
        self.count = 0
        self.state = 'down'  # 'down' or 'up'

    def update(self, angle):
        """
        Update rep counter based on current angle.

        State machine:
        - down: waiting for curl up (angle < 50°)
        - up: waiting for extension (angle > 160°)
        """
        if self.state == 'down' and angle < 50:
            self.state = 'up'
        elif self.state == 'up' and angle > 160:
            self.state = 'down'
            self.count += 1

        return self.count

    def reset(self):
        """Reset counter."""
        self.count = 0
        self.state = 'down'


def draw_text_with_background(frame, text, pos, font_scale=0.6,
                                color=(255, 255, 255), bg_color=(0, 0, 0),
                                thickness=1):
    """Draw text with a semi-transparent background for readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos

    # Draw background rectangle
    cv2.rectangle(frame,
                  (x - 2, y - text_h - 5),
                  (x + text_w + 2, y + baseline + 2),
                  bg_color, -1)

    # Draw text
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def draw_angle_display(frame, angle, elbow_pos, frame_w, frame_h):
    """Draw the angle value near the elbow joint."""
    # Convert normalized coordinates to pixel coordinates
    px = int(elbow_pos[0] * frame_w)
    py = int(elbow_pos[1] * frame_h)

    # Offset text slightly from elbow
    text_pos = (px + 15, py - 10)

    # Draw angle with outline for visibility
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = f"{angle:.0f} deg"

    # Black outline
    cv2.putText(frame, text, text_pos, font, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
    # White text
    cv2.putText(frame, text, text_pos, font, 0.7, (255, 255, 255), 1, cv2.LINE_AA)


def draw_feedback_panel(frame, feedback_lines, x=10, y_start=30):
    """Draw feedback messages on the frame."""
    for i, (text, color) in enumerate(feedback_lines):
        y = y_start + i * 30
        draw_text_with_background(frame, text, (x, y),
                                   font_scale=0.6, color=color,
                                   bg_color=(30, 30, 30))


def draw_hud(frame, reps, fps, is_correct, arm_side):
    """Draw heads-up display with reps, FPS, and status."""
    h, w = frame.shape[:2]

    # FPS (bottom-left)
    draw_text_with_background(frame, f"FPS: {fps:.0f}", (10, h - 15),
                               font_scale=0.5, color=(200, 200, 200))

    # Rep counter (top-right)
    draw_text_with_background(frame, f"Reps: {reps}", (w - 120, 30),
                               font_scale=0.7, color=(255, 255, 0),
                               bg_color=(30, 30, 30))

    # Arm indicator
    draw_text_with_background(frame, f"Arm: {arm_side}", (w - 120, 60),
                               font_scale=0.5, color=(200, 200, 200))

    # Form status bar at top
    status_text = "CORRECT FORM" if is_correct else "CHECK FORM"
    status_color = (0, 255, 0) if is_correct else (0, 0, 255)
    bar_color = (0, 100, 0) if is_correct else (0, 0, 100)

    cv2.rectangle(frame, (0, 0), (w, 22), bar_color, -1)
    cv2.putText(frame, status_text, (w // 2 - 80, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2, cv2.LINE_AA)


def save_angle_plot(angle_history, path):
    """Save angle vs time plot."""
    if len(angle_history) < 2:
        return

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(angle_history, color='#3498db', linewidth=1.5)
    ax.axhline(y=160, color='#e74c3c', linestyle='--', alpha=0.7, label='Extension (160°)')
    ax.axhline(y=50, color='#2ecc71', linestyle='--', alpha=0.7, label='Contraction (50°)')
    ax.set_xlabel('Frame')
    ax.set_ylabel('Elbow Angle (°)')
    ax.set_title('Elbow Angle Over Time')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_ylim(0, 190)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()


def main():
    """Main real-time application loop."""
    print("=" * 60)
    print("  STAGE 3: Real-Time Exercise Form Evaluation")
    print("=" * 60)
    print()
    print("  Controls:")
    print("    q — Quit")
    print("    s — Save screenshot")
    print("    p — Save angle plot")
    print("    r — Reset rep counter")
    print("    a — Switch arm (left/right)")
    print()

    # ─── Initialize ─────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    use_right_arm = True
    detector = PoseDetector(use_right_arm=use_right_arm)

    # Load ML model
    classifier = FormClassifier(MODEL_PATH)

    # Load scaler if available
    scaler = None
    if os.path.exists(SCALER_PATH):
        import joblib
        scaler = joblib.load(SCALER_PATH)
        print(f"[INFO] Scaler loaded from {SCALER_PATH}")

    # Initialize components
    angle_buffer = RollingBuffer(max_size=BUFFER_SIZE)
    logger = AngleLogger(ANGLE_LOG_PATH)
    rep_counter = RepCounter()
    angle_history = []

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot access webcam!")
        print("        Make sure your webcam is connected and accessible.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("[INFO] Webcam opened. Starting real-time evaluation...")
    print("[INFO] Press 'q' to quit.\n")

    prev_time = time.time()
    fps = 0.0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to capture frame")
                break

            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Calculate FPS
            current_time = time.time()
            fps = 1.0 / max(current_time - prev_time, 0.001)
            prev_time = current_time

            # ─── Pose Detection ──────────────────────────────────────
            results = detector.detect(frame)
            arm_landmarks = detector.get_arm_landmarks(results)

            if arm_landmarks is not None:
                shoulder, elbow, wrist = arm_landmarks

                # ─── Compute Features ────────────────────────────────
                angle = compute_elbow_angle(shoulder, elbow, wrist)
                hip = detector.get_hip_landmark(results)
                drift = compute_elbow_drift(shoulder, elbow, hip)

                # Update buffer
                angle_buffer.add(angle)
                buffer_stats = angle_buffer.get_stats()

                # Track angle history for plotting
                angle_history.append(angle)
                if len(angle_history) > MAX_PLOT_POINTS:
                    angle_history.pop(0)

                # Update rep counter
                reps = rep_counter.update(angle)

                # ─── Hybrid Analysis ─────────────────────────────────
                # If we have a scaler, scale the features for ML prediction
                if scaler is not None and classifier.model_loaded:
                    features_for_ml = {
                        'angle': angle,
                        'elbow_drift': drift,
                        'angle_mean': buffer_stats['mean'],
                        'angle_std': buffer_stats['std'],
                        'angle_min': buffer_stats['min'],
                        'angle_max': buffer_stats['max'],
                        'angle_delta': buffer_stats['delta'],
                    }
                    # Scale features
                    feature_vector = np.array([[
                        features_for_ml['angle'],
                        features_for_ml['elbow_drift'],
                        features_for_ml['angle_mean'],
                        features_for_ml['angle_std'],
                        features_for_ml['angle_min'],
                        features_for_ml['angle_max'],
                        features_for_ml['angle_delta'],
                    ]])
                    feature_vector_scaled = scaler.transform(feature_vector)

                    # Direct prediction with scaled features
                    ml_pred = int(classifier.model.predict(feature_vector_scaled)[0])
                    ml_conf = float(np.max(classifier.model.predict_proba(feature_vector_scaled)))
                else:
                    ml_pred = None
                    ml_conf = 0.0

                analysis = hybrid_analyze(angle, drift, buffer_stats, classifier=None)
                # Override with scaled ML prediction if available
                if ml_pred is not None:
                    analysis['ml_prediction'] = ml_pred
                    analysis['ml_confidence'] = ml_conf
                    # If geometry didn't find critical issues, use ML
                    critical_issues = {'elbow_drift', 'swinging'}
                    geo_issues = set(analysis['geometry_result'].get('issues', []))
                    if not (geo_issues & critical_issues):
                        analysis['is_correct'] = bool(ml_pred)
                        analysis['source'] = 'ml'

                is_correct = analysis['is_correct']

                # ─── Feedback ────────────────────────────────────────
                feedback_list = generate_feedback(analysis)
                feedback_lines = format_feedback_text(feedback_list)

                # ─── Draw Overlay ────────────────────────────────────
                arm_side = "Right" if use_right_arm else "Left"
                detector.draw_pose(frame, results, color_correct=is_correct)
                draw_angle_display(frame, angle, elbow, w, h)
                draw_feedback_panel(frame, feedback_lines, x=10, y_start=35)
                draw_hud(frame, reps, fps, is_correct, arm_side)

                # ─── Log Data ────────────────────────────────────────
                logger.log(
                    angle=angle,
                    drift=drift,
                    buffer_stats=buffer_stats,
                    prediction=analysis.get('ml_prediction'),
                    confidence=analysis.get('ml_confidence', 0.0)
                )

            else:
                # No pose detected
                draw_text_with_background(frame, "No pose detected — step into frame",
                                           (10, 35), font_scale=0.6,
                                           color=(0, 200, 255))
                arm_side = "Right" if use_right_arm else "Left"
                draw_hud(frame, rep_counter.count, fps, True, arm_side)

            # ─── Display ─────────────────────────────────────────────
            cv2.imshow("Bicep Curl Form Evaluator", frame)

            # ─── Handle Key Presses ──────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print("\n[INFO] Quitting...")
                break
            elif key == ord('s'):
                # Save screenshot
                SCREENSHOT_COUNT[0] += 1
                screenshot_path = os.path.join(
                    OUTPUT_DIR, f"screenshot_{SCREENSHOT_COUNT[0]}.png"
                )
                cv2.imwrite(screenshot_path, frame)
                print(f"[OK] Screenshot saved: {screenshot_path}")
            elif key == ord('p'):
                # Save angle plot
                save_angle_plot(angle_history, PLOT_PATH)
                print(f"[OK] Angle plot saved: {PLOT_PATH}")
            elif key == ord('r'):
                rep_counter.reset()
                print("[OK] Rep counter reset")
            elif key == ord('a'):
                use_right_arm = not use_right_arm
                detector.close()
                detector = PoseDetector(use_right_arm=use_right_arm)
                angle_buffer.clear()
                print(f"[OK] Switched to {'right' if use_right_arm else 'left'} arm")

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        detector.close()

        # Save final angle plot
        if len(angle_history) > 1:
            save_angle_plot(angle_history, PLOT_PATH)
            print(f"[OK] Final angle plot saved: {PLOT_PATH}")

        print(f"[OK] Angle log saved to {ANGLE_LOG_PATH}")
        print(f"[OK] Total frames logged: {logger.frame_count}")
        print(f"[OK] Total reps: {rep_counter.count}")

    print("\n" + "=" * 60)
    print("  Session Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
