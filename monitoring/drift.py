import numpy as np
from scipy import stats


def psi(expected, actual, eps=1e-6):
    expected = np.asarray(expected, float) + eps
    actual = np.asarray(actual, float) + eps
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_from_reference(ref_feature, values):
    edges = np.asarray(ref_feature["edges"])
    cnt = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)[0]
    return psi(ref_feature["expected"], cnt / max(cnt.sum(), 1))


def drift_report(reference, current_df, ref_sample_df=None, psi_warn=0.1, psi_alert=0.2):
    rows = []
    for f, ref in reference.items():
        if f not in current_df:
            continue
        v = current_df[f].astype(float).values
        row = {"feature": f, "psi": psi_from_reference(ref, v)}
        if ref_sample_df is not None:
            row["ks_pvalue"] = float(stats.ks_2samp(ref_sample_df[f], v).pvalue)
        row["status"] = "ALERT" if row["psi"] > psi_alert else ("warn" if row["psi"] > psi_warn else "ok")
        rows.append(row)
    return rows
