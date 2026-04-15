"""
Feature Engineering Module
Computes elbow joint angle, elbow drift, and maintains a rolling buffer
of temporal features for real-time analysis and future LSTM training.
"""

import numpy as np
from collections import deque


def calculate_angle(a, b, c):
    """
    Calculate the angle at point b given three points a, b, c.

    Uses arctan2 for robust angle computation.

    Args:
        a: (x, y) tuple — first point (e.g., shoulder).
        b: (x, y) tuple — vertex point (e.g., elbow).
        c: (x, y) tuple — third point (e.g., wrist).

    Returns:
        Angle in degrees [0, 180].
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
              np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360.0 - angle

    return angle


def compute_elbow_angle(shoulder, elbow, wrist):
    """
    Compute the elbow joint angle from shoulder, elbow, wrist coordinates.

    Args:
        shoulder: (x, y) tuple.
        elbow: (x, y) tuple.
        wrist: (x, y) tuple.

    Returns:
        Elbow angle in degrees [0, 180].
    """
    return calculate_angle(shoulder, elbow, wrist)


def compute_elbow_drift(shoulder, elbow, hip=None):
    """
    Compute horizontal displacement of elbow relative to shoulder.

    Measures how much the elbow moves forward/backward during a curl.
    A large drift indicates the user is swinging or using momentum.

    Args:
        shoulder: (x, y) tuple in normalized coordinates.
        elbow: (x, y) tuple in normalized coordinates.
        hip: (x, y) tuple (optional) for reference alignment.

    Returns:
        Drift value (float). Positive = elbow forward of shoulder.
        Value is in normalized coordinate space [0, 1].
    """
    # Horizontal displacement (x-axis drift)
    drift = abs(elbow[0] - shoulder[0])
    return drift


class RollingBuffer:
    """
    Maintains a rolling window of values for temporal feature computation.

    Designed to store angle history for:
    - Real-time analysis (running statistics)
    - Future LSTM training (sequence data)
    """

    def __init__(self, max_size=20):
        """
        Args:
            max_size: Maximum number of values to store (window size).
        """
        self.max_size = max_size
        self._buffer = deque(maxlen=max_size)

    def add(self, value):
        """Append a value to the buffer."""
        self._buffer.append(value)

    def get_buffer(self):
        """Return the current buffer contents as a list."""
        return list(self._buffer)

    def get_stats(self):
        """
        Compute rolling statistics from the buffer.

        Returns:
            Dictionary with keys: mean, std, min, max, delta.
            Returns zeros if buffer is empty.
        """
        if len(self._buffer) == 0:
            return {
                'mean': 0.0,
                'std': 0.0,
                'min': 0.0,
                'max': 0.0,
                'delta': 0.0
            }

        buf = np.array(self._buffer)
        # Delta: difference between last and first value in buffer
        # Captures the direction of movement (curl up vs down)
        delta = buf[-1] - buf[0] if len(buf) > 1 else 0.0

        return {
            'mean': float(np.mean(buf)),
            'std': float(np.std(buf)),
            'min': float(np.min(buf)),
            'max': float(np.max(buf)),
            'delta': float(delta)
        }

    def is_full(self):
        """Check if the buffer has reached its maximum size."""
        return len(self._buffer) >= self.max_size

    def size(self):
        """Return current number of elements in the buffer."""
        return len(self._buffer)

    def clear(self):
        """Clear the buffer."""
        self._buffer.clear()
