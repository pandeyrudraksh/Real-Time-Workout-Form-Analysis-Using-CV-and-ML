"""
Pose Detection Module

Wraps MediaPipe Pose for real-time human pose estimation.
Extracts keypoints (shoulder, elbow, wrist) and draws skeleton overlay.
"""

import cv2
import mediapipe as mp
import numpy as np


class PoseDetector:
    """MediaPipe Pose wrapper for exercise form evaluation."""

    # Landmark indices for arms
    RIGHT_SHOULDER = 12
    RIGHT_ELBOW = 14
    RIGHT_WRIST = 16
    LEFT_SHOULDER = 11
    LEFT_ELBOW = 13
    LEFT_WRIST = 15
    RIGHT_HIP = 24
    LEFT_HIP = 23

    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5,
                 static_image_mode=False, use_right_arm=True):
        """
        Initialize PoseDetector.

        Args:
            min_detection_confidence: Minimum confidence for person detection.
            min_tracking_confidence: Minimum confidence for landmark tracking.
            static_image_mode: If True, treats each image independently (for video frames).
            use_right_arm: If True, track right arm; else left arm.
        """
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=1
        )
        self.use_right_arm = use_right_arm

    def detect(self, frame):
        """
        Run pose detection on a BGR frame.

        Args:
            frame: BGR image (numpy array).

        Returns:
            MediaPipe Pose results object, or None if detection fails.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self.pose.process(rgb_frame)
        rgb_frame.flags.writeable = True
        return results

    def get_arm_landmarks(self, results):
        """
        Extract shoulder, elbow, wrist coordinates by auto-detecting the active arm.

        Args:
            results: MediaPipe Pose results.

        Returns:
            Tuple of (shoulder, elbow, wrist) as (x, y) tuples in normalized coords,
            or None if landmarks not detected.
        """
        if results.pose_landmarks is None:
            return None

        landmarks = results.pose_landmarks.landmark

        # Get right arm landmarks
        r_shoulder = landmarks[self.RIGHT_SHOULDER]
        r_elbow = landmarks[self.RIGHT_ELBOW]
        r_wrist = landmarks[self.RIGHT_WRIST]
        r_vis = (r_shoulder.visibility + r_elbow.visibility + r_wrist.visibility) / 3

        # Get left arm landmarks
        l_shoulder = landmarks[self.LEFT_SHOULDER]
        l_elbow = landmarks[self.LEFT_ELBOW]
        l_wrist = landmarks[self.LEFT_WRIST]
        l_vis = (l_shoulder.visibility + l_elbow.visibility + l_wrist.visibility) / 3

        # Pick the arm with higher visibility
        min_visibility = 0.1  # Lowered threshold to allow more frames
        
        if r_vis >= l_vis and r_vis > min_visibility:
            self.use_right_arm = True
            return ((r_shoulder.x, r_shoulder.y), (r_elbow.x, r_elbow.y), (r_wrist.x, r_wrist.y))
        elif l_vis > min_visibility:
            self.use_right_arm = False
            return ((l_shoulder.x, l_shoulder.y), (l_elbow.x, l_elbow.y), (l_wrist.x, l_wrist.y))

        return None

    def get_hip_landmark(self, results):
        """
        Get hip landmark (same side as tracked arm) for elbow drift calculation.

        Returns:
            (x, y) tuple or None.
        """
        if results.pose_landmarks is None:
            return None

        landmarks = results.pose_landmarks.landmark
        if getattr(self, 'use_right_arm', True):
            hip = landmarks[self.RIGHT_HIP]
        else:
            hip = landmarks[self.LEFT_HIP]

        if hip.visibility < 0.1:
            return None

        return (hip.x, hip.y)

    def draw_pose(self, frame, results, color_correct=True):
        """
        Draw pose skeleton overlay on frame.

        Args:
            frame: BGR image to draw on (modified in-place).
            results: MediaPipe Pose results.
            color_correct: If True, draw in green; else red.

        Returns:
            Modified frame.
        """
        if results.pose_landmarks is None:
            return frame

        # Custom drawing spec based on form correctness
        if color_correct:
            landmark_style = self.mp_drawing.DrawingSpec(
                color=(0, 255, 0), thickness=2, circle_radius=3
            )
            connection_style = self.mp_drawing.DrawingSpec(
                color=(0, 200, 0), thickness=2
            )
        else:
            landmark_style = self.mp_drawing.DrawingSpec(
                color=(0, 0, 255), thickness=2, circle_radius=3
            )
            connection_style = self.mp_drawing.DrawingSpec(
                color=(0, 0, 200), thickness=2
            )

        self.mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=landmark_style,
            connection_drawing_spec=connection_style
        )
        return frame

    def close(self):
        """Release MediaPipe resources."""
        self.pose.close()
