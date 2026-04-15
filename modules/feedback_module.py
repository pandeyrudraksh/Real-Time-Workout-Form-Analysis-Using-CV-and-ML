"""
Explainable Feedback Engine
Generates human-readable feedback directly linked to geometry rules.
No black-box explanations — every message traces back to a specific metric.
"""


# ─── Feedback Message Templates ──────────────────────────────────────────────

FEEDBACK_MESSAGES = {
    # Issue-based feedback (corrective)
    'elbow_drift': {
        'text': "Elbow moving forward — keep your elbow pinned to your side",
        'severity': 'error',
        'metric': 'elbow_drift'
    },
    'incomplete_extension': {
        'text': "Incomplete extension — fully straighten your arm at the bottom",
        'severity': 'warning',
        'metric': 'angle_max'
    },
    'incomplete_contraction': {
        'text': "Incomplete contraction — curl further up to the shoulder",
        'severity': 'warning',
        'metric': 'angle_min'
    },
    'swinging': {
        'text': "Control the movement — avoid swinging the weight",
        'severity': 'error',
        'metric': 'angle_delta'
    },
}

# Positive feedback
POSITIVE_FEEDBACK = [
    {
        'text': "Great form! Keep it up!",
        'severity': 'positive',
        'metric': 'overall'
    },
    {
        'text': "Good range of motion!",
        'severity': 'positive',
        'metric': 'angle_range'
    },
    {
        'text': "Nice controlled movement!",
        'severity': 'positive',
        'metric': 'angle_delta'
    },
]

# Phase-specific messages
PHASE_MESSAGES = {
    'at_extension': {
        'text': "Full extension reached",
        'severity': 'info',
        'metric': 'angle'
    },
    'at_contraction': {
        'text': "Full contraction reached",
        'severity': 'info',
        'metric': 'angle'
    },
}

# Severity → Color mapping (BGR for OpenCV)
SEVERITY_COLORS = {
    'error': (0, 0, 255),       # Red
    'warning': (0, 200, 255),   # Yellow/Orange
    'info': (255, 200, 0),      # Light blue
    'positive': (0, 255, 0),    # Green
}


def generate_feedback(analysis_result):
    """
    Generate human-readable feedback from hybrid analysis result.

    Each feedback item is directly linked to a specific geometry rule
    and metric, ensuring full explainability.

    Args:
        analysis_result: Dictionary from hybrid_analyze() containing:
            - geometry_result: with 'issues', 'at_extension', 'at_contraction'
            - is_correct: overall determination
            - ml_confidence: ML model confidence

    Returns:
        List of feedback dictionaries, each with:
            - 'text': Human-readable message
            - 'severity': 'error', 'warning', 'info', or 'positive'
            - 'metric': The metric this feedback is based on
            - 'color': BGR color tuple for display
    """
    feedback_list = []
    geo = analysis_result.get('geometry_result', {})
    issues = geo.get('issues', [])

    # Add corrective feedback for each detected issue
    for issue in issues:
        if issue in FEEDBACK_MESSAGES:
            msg = FEEDBACK_MESSAGES[issue].copy()
            msg['color'] = SEVERITY_COLORS[msg['severity']]
            feedback_list.append(msg)

    # Add phase information
    if geo.get('at_extension'):
        msg = PHASE_MESSAGES['at_extension'].copy()
        msg['color'] = SEVERITY_COLORS[msg['severity']]
        feedback_list.append(msg)
    elif geo.get('at_contraction'):
        msg = PHASE_MESSAGES['at_contraction'].copy()
        msg['color'] = SEVERITY_COLORS[msg['severity']]
        feedback_list.append(msg)

    # If no issues, provide positive feedback
    if analysis_result.get('is_correct', False) and len(issues) == 0:
        # Pick appropriate positive message
        msg = POSITIVE_FEEDBACK[0].copy()
        msg['color'] = SEVERITY_COLORS[msg['severity']]
        feedback_list.append(msg)

    # If no feedback generated at all, provide a neutral message
    if len(feedback_list) == 0:
        feedback_list.append({
            'text': "Analyzing form...",
            'severity': 'info',
            'metric': 'none',
            'color': SEVERITY_COLORS['info']
        })

    return feedback_list


def get_primary_feedback(feedback_list):
    """
    Get the most important feedback message for display.

    Priority: error > warning > info > positive

    Args:
        feedback_list: List of feedback dicts from generate_feedback().

    Returns:
        Single feedback dict with highest priority.
    """
    priority = {'error': 0, 'warning': 1, 'info': 2, 'positive': 3}

    if not feedback_list:
        return {
            'text': "No pose detected",
            'severity': 'info',
            'metric': 'none',
            'color': SEVERITY_COLORS['info']
        }

    return min(feedback_list, key=lambda x: priority.get(x['severity'], 99))


def format_feedback_text(feedback_list, max_lines=3):
    """
    Format feedback list into display-ready text lines.

    Args:
        feedback_list: List of feedback dicts.
        max_lines: Maximum number of lines to return.

    Returns:
        List of (text, color) tuples.
    """
    # Sort by severity priority
    priority = {'error': 0, 'warning': 1, 'info': 2, 'positive': 3}
    sorted_fb = sorted(feedback_list, key=lambda x: priority.get(x['severity'], 99))

    result = []
    for fb in sorted_fb[:max_lines]:
        result.append((fb['text'], fb['color']))

    return result
