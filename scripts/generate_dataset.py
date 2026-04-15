"""
Dataset Generation Script (Stage 1)

Extracts frames from videos, computes pose angles, and generates a labeled CSV dataset.

Includes noise augmentation to reach 500-1000+ samples.

Usage:
    python scripts/generate_dataset.py
"""

import os
import sys
import csv
import cv2
import numpy as np
from collections import deque

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.pose_module import PoseDetector
from modules.feature_module import compute_elbow_angle, compute_elbow_drift, RollingBuffer


# Configuration 


# Frame extraction interval
FRAME_INTERVAL = 3 

# Rolling buffer size for computing temporal features
BUFFER_SIZE = 20

# Augmentation settings
AUGMENT_COPIES = 3        # Number of augmented copies per real sample
ANGLE_NOISE_STD = 5.0     # ±5° noise for angles
DRIFT_NOISE_STD = 0.01    # ±0.01 noise for drift

# Minimum dataset size target
MIN_DATASET_SIZE = 500

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_DIR = os.path.join(PROJECT_ROOT, "data", "videos")
DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "dataset.csv")


def get_local_videos():
    """
    Load videos from local data/videos/ directory based on filename prefix.

    Returns:
        Dict mapping label -> list of video file paths.
    """
    videos = {'correct': [], 'incorrect': []}
    if not os.path.exists(VIDEO_DIR):
        print(f"[WARN] Video directory not found: {VIDEO_DIR}. Using synthetic data fallback.")
        return None

    found_any = False
    for filename in os.listdir(VIDEO_DIR):
        if not filename.endswith(('.mp4', '.webm', '.mkv', '.avi', '.mov')):
            continue
            
        file_path = os.path.join(VIDEO_DIR, filename)
        if filename.lower().startswith("correct"):
            videos['correct'].append(file_path)
            print(f"[INFO] Found correct video: {filename}")
            found_any = True
        elif filename.lower().startswith("incorrect"):
            videos['incorrect'].append(file_path)
            print(f"[INFO] Found incorrect video: {filename}")
            found_any = True

    if not found_any:
        print("[WARN] No videos found with prefix 'correct' or 'incorrect'. Using synthetic data fallback.")
        return None

    return videos


def extract_features_from_video(video_path, label, buffer_size=BUFFER_SIZE):
    """
    Extract pose features from a video file.

    Args:
        video_path: Path to video file.
        label: 1 for correct, 0 for incorrect.
        buffer_size: Rolling buffer window size.

    Returns:
        List of feature dictionaries.
    """
    detector = PoseDetector(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[WARN] Cannot open video: {video_path}")
        return []

    features = []
    frame_count = 0
    sample_id = 0
    angle_buffer = RollingBuffer(max_size=buffer_size)
    drift_buffer = RollingBuffer(max_size=buffer_size)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[INFO] Processing {video_path} ({total_frames} frames)...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Only process every Nth frame
        if frame_count % FRAME_INTERVAL != 0:
            continue

        # Detect pose
        results = detector.detect(frame)
        arm_landmarks = detector.get_arm_landmarks(results)

        if arm_landmarks is None:
            continue

        shoulder, elbow, wrist = arm_landmarks

        # Compute features
        angle = compute_elbow_angle(shoulder, elbow, wrist)
        hip = detector.get_hip_landmark(results)
        drift = compute_elbow_drift(shoulder, elbow, hip)

        # Update buffers
        angle_buffer.add(angle)
        drift_buffer.add(drift)

        # Get rolling statistics
        stats = angle_buffer.get_stats()

        sample_id += 1
        features.append({
            'frame_id': sample_id,
            'angle': round(angle, 2),
            'elbow_drift': round(drift, 4),
            'angle_mean': round(stats['mean'], 2),
            'angle_std': round(stats['std'], 2),
            'angle_min': round(stats['min'], 2),
            'angle_max': round(stats['max'], 2),
            'angle_delta': round(stats['delta'], 2),
            'label': label
        })

    cap.release()
    detector.close()

    print(f"[OK] Extracted {len(features)} samples from {video_path}")
    return features


def generate_synthetic_data(n_samples=800):
    """
    Generate synthetic dataset when video download fails.

    Simulates realistic bicep curl angle patterns with noise.
    Creates both correct and incorrect form samples.

    Args:
        n_samples: Total number of samples to generate.

    Returns:
        List of feature dictionaries.
    """
    print(f"[INFO] Generating {n_samples} synthetic samples...")
    features = []
    half = n_samples // 2

    # ─── Correct form: smooth sinusoidal curl patterns ────────────────────
    for i in range(half):
        # Simulate a curl cycle (30° to 170°)
        t = (i / half) * 10 * np.pi  # Multiple curl cycles
        base_angle = 100.0 + 70.0 * np.sin(t)  # Range: 30-170°
        angle = base_angle + np.random.normal(0, 2.0)  # Small noise
        angle = np.clip(angle, 15, 180)

        drift = np.random.normal(0.03, 0.01)  # Small drift
        drift = max(0, drift)

        # Simulate buffer stats
        window = [100.0 + 70.0 * np.sin(t - j * 0.3) + np.random.normal(0, 2.0)
                  for j in range(BUFFER_SIZE)]
        window = np.clip(window, 15, 180)

        features.append({
            'frame_id': i + 1,
            'angle': round(float(angle), 2),
            'elbow_drift': round(float(drift), 4),
            'angle_mean': round(float(np.mean(window)), 2),
            'angle_std': round(float(np.std(window)), 2),
            'angle_min': round(float(np.min(window)), 2),
            'angle_max': round(float(np.max(window)), 2),
            'angle_delta': round(float(window[-1] - window[0]), 2),
            'label': 1
        })

    # Incorrect form: various error patterns 
    for i in range(half):
        error_type = i % 4

        if error_type == 0:
            # Excessive elbow drift
            t = (i / half) * 10 * np.pi
            angle = 100.0 + 60.0 * np.sin(t) + np.random.normal(0, 5.0)
            drift = np.random.normal(0.12, 0.03)  # High drift
        elif error_type == 1:
            # Incomplete range of motion (never fully extends)
            t = (i / half) * 10 * np.pi
            angle = 80.0 + 30.0 * np.sin(t) + np.random.normal(0, 5.0)  # Range: 50-110
            drift = np.random.normal(0.04, 0.02)
        elif error_type == 2:
            # Swinging (erratic angle changes)
            angle = np.random.uniform(30, 170) + np.random.normal(0, 15.0)
            drift = np.random.normal(0.08, 0.04)
        else:
            # Partial curl (never contracts fully)
            t = (i / half) * 10 * np.pi
            angle = 130.0 + 30.0 * np.sin(t) + np.random.normal(0, 5.0)  # Range: 100-160
            drift = np.random.normal(0.06, 0.03)

        angle = np.clip(angle, 10, 185)
        drift = max(0, drift)

        # Simulate buffer stats for incorrect form
        window = [angle + np.random.normal(0, 8.0) for _ in range(BUFFER_SIZE)]
        window = np.clip(window, 10, 185)

        features.append({
            'frame_id': half + i + 1,
            'angle': round(float(angle), 2),
            'elbow_drift': round(float(drift), 4),
            'angle_mean': round(float(np.mean(window)), 2),
            'angle_std': round(float(np.std(window)), 2),
            'angle_min': round(float(np.min(window)), 2),
            'angle_max': round(float(np.max(window)), 2),
            'angle_delta': round(float(window[-1] - window[0]), 2),
            'label': 0
        })

    np.random.shuffle(features)
    print(f"[OK] Generated {len(features)} synthetic samples")
    return features


def augment_data(features, copies=AUGMENT_COPIES):
    """
    Augment dataset with Gaussian noise to increase sample count.

    Args:
        features: List of feature dictionaries.
        copies: Number of augmented copies per sample.

    Returns:
        List of augmented feature dictionaries.
    """
    print(f"[INFO] Augmenting {len(features)} samples with {copies}x copies...")
    augmented = []

    for sample in features:
        for c in range(copies):
            aug = sample.copy()

            # Add noise to numerical features
            aug['angle'] = round(sample['angle'] + np.random.normal(0, ANGLE_NOISE_STD), 2)
            aug['elbow_drift'] = round(max(0, sample['elbow_drift'] +
                                           np.random.normal(0, DRIFT_NOISE_STD)), 4)
            aug['angle_mean'] = round(sample['angle_mean'] +
                                      np.random.normal(0, ANGLE_NOISE_STD * 0.5), 2)
            aug['angle_std'] = round(max(0, sample['angle_std'] +
                                         np.random.normal(0, 1.0)), 2)
            aug['angle_min'] = round(sample['angle_min'] +
                                     np.random.normal(0, ANGLE_NOISE_STD), 2)
            aug['angle_max'] = round(sample['angle_max'] +
                                     np.random.normal(0, ANGLE_NOISE_STD), 2)
            aug['angle_delta'] = round(sample['angle_delta'] +
                                       np.random.normal(0, ANGLE_NOISE_STD * 0.3), 2)

            # Clip angles to valid range
            aug['angle'] = np.clip(aug['angle'], 0, 180)
            aug['angle_min'] = np.clip(aug['angle_min'], 0, 180)
            aug['angle_max'] = np.clip(aug['angle_max'], 0, 180)

            aug['frame_id'] = len(features) + len(augmented) + 1
            augmented.append(aug)

    print(f"[OK] Generated {len(augmented)} augmented samples")
    return augmented


def save_dataset(features, path):
    """Save feature list to CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    columns = ['frame_id', 'angle', 'elbow_drift', 'angle_mean', 'angle_std',
               'angle_min', 'angle_max', 'angle_delta', 'label']

    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(features)

    print(f"[OK] Dataset saved to {path} ({len(features)} samples)")


def main():
    """Main dataset generation pipeline."""
    print("=" * 60)
    print("  STAGE 1: Dataset Generation Pipeline")
    print("=" * 60)

    all_features = []

    # Step 1: Scan local videos directory
    print("\n[STEP 1] Scanning local video directory...")
    videos = get_local_videos()

    if videos is not None:
        # Step 2: Extract features from local videos
        print("\n[STEP 2] Extracting features from videos...")

        for video_path in videos.get('correct', []):
            feats = extract_features_from_video(video_path, label=1)
            all_features.extend(feats)

        for video_path in videos.get('incorrect', []):
            feats = extract_features_from_video(video_path, label=0)
            all_features.extend(feats)

        print(f"\n[INFO] Extracted {len(all_features)} real samples from videos")

    # Step 3: If not enough real samples, generate synthetic data
    if len(all_features) < MIN_DATASET_SIZE // 2:
        print(f"\n[STEP 3] Insufficient real samples ({len(all_features)}). "
              f"Generating synthetic data...")
        synthetic = generate_synthetic_data(n_samples=MIN_DATASET_SIZE)
        all_features.extend(synthetic)

    # Step 4: Augment if still below target
    current_count = len(all_features)
    if current_count < MIN_DATASET_SIZE:
        needed_copies = max(1, int(np.ceil(MIN_DATASET_SIZE / current_count)) - 1)
        augmented = augment_data(all_features, copies=needed_copies)
        all_features.extend(augmented)
    else:
        # Still augment to increase variation, but with fewer copies
        augmented = augment_data(all_features, copies=1)
        all_features.extend(augmented)

    # Step 5: Save dataset
    print(f"\n[STEP 5] Saving dataset...")
    save_dataset(all_features, DATASET_PATH)

    # Print summary
    labels = [f['label'] for f in all_features]
    n_correct = sum(labels)
    n_incorrect = len(labels) - n_correct

    print("\n" + "=" * 60)
    print("  Dataset Generation Complete!")
    print("=" * 60)
    print(f"  Total samples:    {len(all_features)}")
    print(f"  Correct (1):      {n_correct}")
    print(f"  Incorrect (0):    {n_incorrect}")
    print(f"  Balance ratio:    {n_correct/len(all_features):.2%} / {n_incorrect/len(all_features):.2%}")
    print(f"  Saved to:         {DATASET_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
