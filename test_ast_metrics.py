import numpy as np
from ast_metrics import extract_function_metrics
from risk_model import LogisticDefectScorer

SAMPLE_CODE = """
def trivial(x):
    return x + 1

def complex_router(items, flag_a, flag_b):
    total = 0
    for item in items:
        if item > 0 and (flag_a or flag_b):
            try:
                if item % 2 == 0:
                    total += item
                else:
                    total -= item
            except ZeroDivisionError:
                total = 0
    return total
"""


def test_complexity_ordering():
    metrics = {m.name: m for m in extract_function_metrics(SAMPLE_CODE)}
    assert metrics["trivial"].cyclomatic == 1
    assert metrics["complex_router"].cyclomatic >= 6
    assert metrics["complex_router"].max_nesting >= 4
    assert metrics["complex_router"].halstead_volume > metrics["trivial"].halstead_volume


def test_logistic_defect_scorer_separates_risky_modules():
    X = np.array([
        [10, 1, 1, 40.0],
        [15, 2, 1, 65.0],
        [12, 1, 0, 30.0],
        [120, 14, 5, 950.0],
        [95, 11, 4, 720.0],
        [150, 18, 6, 1100.0],
    ])
    y = np.array([0, 0, 0, 1, 1, 1])
    clf = LogisticDefectScorer().fit(X, y)
    probs = clf.predict_proba(X)
    assert np.all(probs[:3] < 0.3)
    assert np.all(probs[3:] > 0.7)
