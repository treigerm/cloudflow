"""ISCCP cloud-type classification from cloud-top pressure and optical thickness.

Shared between evaluation (evaluate_flow.py) and preprocessing
(scripts/preprocessing/enrich_tile_csv_l2.py).
"""

import numpy as np

ISCCP_CLASSES = [
    "clear",
    "cirrus",
    "cirrostratus",
    "deep_convection",
    "altocumulus",
    "altostratus",
    "nimbostratus",
    "cumulus",
    "stratocumulus",
    "stratus",
]
ISCCP_CTP_EDGES = np.array([440.0, 680.0])  # hPa
ISCCP_COT_EDGES = np.array([3.6, 23.0])


def isccp_classify(ctp, cot):
    """Per-pixel ISCCP class index (0..9). 0 = clear (NaN in either input)."""
    clear = np.isnan(ctp) | np.isnan(cot)
    ctp_safe = np.where(clear, 0.0, ctp)
    cot_safe = np.where(clear, 0.0, cot)
    ctp_bin = np.digitize(ctp_safe, ISCCP_CTP_EDGES)  # 0 high, 1 mid, 2 low
    cot_bin = np.digitize(cot_safe, ISCCP_COT_EDGES)  # 0 thin, 1 med, 2 thick
    labels = 1 + ctp_bin * 3 + cot_bin
    labels[clear] = 0
    return labels


def isccp_counts_per_image(ctp, cot):
    """Count pixels per ISCCP class for arrays of shape (..., H, W).

    Returns array of shape (..., 10) of int64 counts.
    """
    labels = isccp_classify(ctp, cot)
    n_classes = len(ISCCP_CLASSES)
    lead_shape = labels.shape[:-2]
    flat = labels.reshape(-1, labels.shape[-2] * labels.shape[-1])
    counts = np.zeros((flat.shape[0], n_classes), dtype=np.int64)
    for i in range(flat.shape[0]):
        counts[i] = np.bincount(flat[i].ravel(), minlength=n_classes)
    return counts.reshape(lead_shape + (n_classes,))
