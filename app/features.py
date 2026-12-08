import numpy as np
import pandas as pd

LATE_THRESHOLD = 3

FEATURES = [
    "partial_payment_count_6m", "no_payment_count_6m", "shortfall_rent_months_6m",
    "late_payment_count_6m", "average_days_late_6m", "late_trend_6m", "no_payment_trend_6m",
]

def build_features(status, amount, days_late, monthly_rent):
    """Turn six months of raw history into the model's 7 features.
    status, amount, days_late: shape (n_tenants, 6). monthly_rent: shape (n_tenants,)."""
    status = np.atleast_2d(np.asarray(status))
    amount = np.atleast_2d(np.asarray(amount, dtype=float))
    late = np.atleast_2d(np.asarray(days_late, dtype=float))
    rent = np.atleast_1d(np.asarray(monthly_rent, dtype=float))

    paid = np.isin(status, [1, 2])      # paid in full or partially
    unpaid = status == 0

    def mean_late(window):
        total = np.where(paid[:, window], late[:, window], 0).sum(axis=1)
        n_paid = paid[:, window].sum(axis=1)
        return np.where(n_paid > 0, total / np.maximum(n_paid, 1), 0)

    early, recent, everything = slice(0, 3), slice(3, 6), slice(0, 6)

    out = pd.DataFrame({
        "partial_payment_count_6m": (status == 1).sum(axis=1),
        "no_payment_count_6m": unpaid.sum(axis=1),
        "shortfall_rent_months_6m": np.clip(rent[:, None] - amount, 0, None).sum(axis=1) / rent,
        "late_payment_count_6m": ((late > LATE_THRESHOLD) & paid).sum(axis=1),
        "average_days_late_6m": mean_late(everything),
        "late_trend_6m": mean_late(recent) - mean_late(early),
        "no_payment_trend_6m": unpaid[:, recent].sum(axis=1) - unpaid[:, early].sum(axis=1),
    })
    return out[FEATURES]
