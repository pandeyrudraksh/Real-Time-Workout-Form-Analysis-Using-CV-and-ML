"""
Form Analysis Module (Hybrid Approach)
=======================================
Combines geometry-based rules with an ML classifier for
bicep curl form evaluation. Provides both rule-based detection
and learned classification with explainable outputs.
"""

import os
import numpy as np
import joblib


# ─── Geometry-Based Rule Thresholds ───────────────────────────────────────────

FULL_EXTENSION_ANGLE = 160.0    # degrees — arm nearly straight
FULL_CONTRACTION_ANGLE = 50.0   # degrees — arm fully curled
ELBOW_DRIFT_THRESHOLD = 0.08    # normalized — max acceptable horizontal drift
SWING_SPEED_THRESHOLD = 15.0    # degrees/frame — max acceptable angle change rate


def check_full_extension(angle):
    """Check if arm is at full extension (angle > 160°)."""
    return angle > FULL_EXTENSION_ANGLE


def check_full_contraction(angle):
    """Check if arm is at full contraction (angle < 50°)."""
    return angle < FULL_CONTRACTION_ANGLE


def check_elbow_drift(drift):
    """Check if elbow has drifted beyond acceptable threshold."""
    return drift > ELBOW_DRIFT_THRESHOLD


def check_swinging(angle_delta, buffer_size):
    """
    Check if the user is swinging the weight (rapid angle changes).

    Args:
        angle_delta: Change in angle across the rolling buffer window.
        buffer_size: Number of frames in the buffer.

    Returns:
        True if swinging detected.
    """
    if buffer_size == 0:
        return False
    speed = abs(angle_delta) / max(buffer_size, 1)
    return speed > SWING_SPEED_THRESHOLD


def analyze_geometry(angle, drift, buffer_stats=None):
    """
    Apply geometry-based rules to analyze current form.

    Args:
        angle: Current elbow angle in degrees.
        drift: Current elbow drift (normalized).
        buffer_stats: Dictionary from RollingBuffer.get_stats() (optional).

    Returns:
        Dictionary with analysis results:
        - 'issues': list of detected issues
        - 'is_correct': True if no issues detected
        - 'at_extension': True if arm is fully extended
        - 'at_contraction': True if arm is fully contracted
    """
    issues = []

    # Check elbow drift
    if check_elbow_drift(drift):
        issues.append('elbow_drift')

    # Check range of motion using buffer stats
    if buffer_stats and buffer_stats['max'] > 0:
        # If max angle never reaches full extension
        if buffer_stats['max'] < FULL_EXTENSION_ANGLE - 20:
            issues.append('incomplete_extension')

        # If min angle never reaches full contraction
        if buffer_stats['min'] > FULL_CONTRACTION_ANGLE + 20:
            issues.append('incomplete_contraction')

        # Check for swinging
        if check_swinging(buffer_stats['delta'], 20):
            issues.append('swinging')

    return {
        'issues': issues,
        'is_correct': len(issues) == 0,
        'at_extension': check_full_extension(angle),
        'at_contraction': check_full_contraction(angle),
        'angle': angle,
        'drift': drift
    }


class FormClassifier:
    """
    ML-based form classifier using a trained model.
    Works alongside geometry rules for hybrid analysis.
    """

    def __init__(self, model_path=None):
        """
        Args:
            model_path: Path to saved model file (.pkl).
        """
        self.model = None
        self.model_loaded = False
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)

    def load_model(self, path):
        """Load a trained model from disk."""
        try:
            self.model = joblib.load(path)
            self.model_loaded = True
            print(f"[INFO] Model loaded from {path}")
        except Exception as e:
            print(f"[WARN] Failed to load model: {e}")
            self.model_loaded = False

    def predict(self, features):
        """
        Predict form correctness.

        Args:
            features: Dictionary or array with keys:
                angle, elbow_drift, angle_mean, angle_std,
                angle_min, angle_max, angle_delta

        Returns:
            Tuple of (prediction, confidence).
            prediction: 1 = correct, 0 = incorrect.
            confidence: Probability of the predicted class.
        """
        if not self.model_loaded:
            return None, 0.0

        # Build feature vector in the correct order
        if isinstance(features, dict):
            feature_vector = np.array([[
                features.get('angle', 0),
                features.get('elbow_drift', 0),
                features.get('angle_mean', 0),
                features.get('angle_std', 0),
                features.get('angle_min', 0),
                features.get('angle_max', 0),
                features.get('angle_delta', 0),
            ]])
        else:
            feature_vector = np.array(features).reshape(1, -1)

        prediction = self.model.predict(feature_vector)[0]
        confidence = np.max(self.model.predict_proba(feature_vector))

        return int(prediction), float(confidence)


def hybrid_analyze(angle, drift, buffer_stats, classifier=None):
    """
    Perform hybrid analysis combining geometry rules and ML prediction.

    Priority:
    - If geometry detects critical issues → use geometry result
    - Otherwise → use ML prediction (if available)
    - Always provide geometry-based explanation

    Args:
        angle: Current elbow angle.
        drift: Current elbow drift.
        buffer_stats: Rolling buffer statistics dict.
        classifier: FormClassifier instance (optional).

    Returns:
        Dictionary with:
        - 'is_correct': Final determination
        - 'geometry_result': Full geometry analysis
        - 'ml_prediction': ML prediction (if available)
        - 'ml_confidence': ML confidence (if available)
        - 'source': 'geometry' or 'ml' — which determined the result
    """
    # Always run geometry analysis
    geo_result = analyze_geometry(angle, drift, buffer_stats)

    # Build feature dict for ML
    features = {
        'angle': angle,
        'elbow_drift': drift,
        'angle_mean': buffer_stats.get('mean', 0),
        'angle_std': buffer_stats.get('std', 0),
        'angle_min': buffer_stats.get('min', 0),
        'angle_max': buffer_stats.get('max', 0),
        'angle_delta': buffer_stats.get('delta', 0),
    }

    ml_prediction = None
    ml_confidence = 0.0

    if classifier and classifier.model_loaded:
        ml_prediction, ml_confidence = classifier.predict(features)

    # Hybrid decision logic
    # If geometry found critical issues, trust geometry
    critical_issues = {'elbow_drift', 'swinging'}
    has_critical = bool(set(geo_result['issues']) & critical_issues)

    if has_critical:
        is_correct = False
        source = 'geometry'
    elif ml_prediction is not None:
        is_correct = bool(ml_prediction)
        source = 'ml'
    else:
        is_correct = geo_result['is_correct']
        source = 'geometry'

    return {
        'is_correct': is_correct,
        'geometry_result': geo_result,
        'ml_prediction': ml_prediction,
        'ml_confidence': ml_confidence,
        'source': source,
        'features': features
    }
