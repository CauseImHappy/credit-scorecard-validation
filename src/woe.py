"""Weight of Evidence (WoE) binning, the standard method for bank scorecards.

For each feature:
  1. Cut it into up to 10 bins (by quantile, or by value for count features).
  2. Merge bins that hold under 2% of borrowers.
  3. Merge neighbouring bins until default rate moves in one direction only
     (monotonic), so the scorecard never gives fewer points for a "better" value.
  4. Missing values get their own bin.

WoE of a bin = ln(share of all good borrowers in the bin / share of all bad borrowers).
Positive WoE = safer than average; negative WoE = riskier than average.
Information Value (IV) sums up how well the feature separates good from bad.
"""
import numpy as np
import pandas as pd

MISSING = "Missing"


def _stats(codes, y, n_bins):
    """Count borrowers and defaulters in each bin."""
    n = np.bincount(codes, minlength=n_bins)
    bad = np.bincount(codes, weights=y, minlength=n_bins)
    return n, bad


def _initial_edges(x, max_bins):
    """Interior cut points. Bins are right-closed: (a, b]."""
    values = np.unique(x)
    if len(values) <= max_bins * 2:          # count-like feature: one bin per value
        cuts = values[:-1]
    else:                                    # continuous feature: quantiles
        cuts = np.unique(np.quantile(x, np.linspace(0, 1, max_bins + 1)[1:-1]))
    return list(cuts)


def _codes(x, cuts):
    return np.searchsorted(np.asarray(cuts), x, side="left")


def _fit_feature(x, y, max_bins, min_share):
    cuts = _initial_edges(x, max_bins)
    total = len(x)
    while cuts:
        n, bad = _stats(_codes(x, cuts), y, len(cuts) + 1)
        rate = bad / np.maximum(n, 1)
        # Step 2: merge the smallest bin if it is too small.
        small = np.where(n / total < min_share)[0]
        if len(small):
            i = small[np.argmin(n[small])]
            if i == 0:
                j = 0
            elif i == len(n) - 1:
                j = i - 1
            else:   # merge with the neighbour whose default rate is closer
                j = i - 1 if abs(rate[i] - rate[i - 1]) <= abs(rate[i] - rate[i + 1]) else i
            cuts.pop(j)
            continue
        # Step 3: enforce one direction of change in default rate.
        diffs = np.diff(rate)
        direction = np.sign(rate[-1] - rate[0]) or 1
        bad_steps = np.where(np.sign(diffs) == -direction)[0]
        if len(bad_steps):
            cuts.pop(bad_steps[0])
            continue
        break
    return cuts


def _bin_labels(cuts):
    edges = [-np.inf] + list(cuts) + [np.inf]
    return [f"({edges[k]:g}, {edges[k + 1]:g}]" for k in range(len(edges) - 1)]


class WoEBinner:
    def __init__(self, max_bins=10, min_share=0.02):
        self.max_bins = max_bins
        self.min_share = min_share

    def fit(self, X: pd.DataFrame, y: pd.Series):
        y = np.asarray(y, dtype=float)
        good_total, bad_total = (y == 0).sum(), (y == 1).sum()
        self.cuts_, self.woe_, rows = {}, {}, []
        for col in X.columns:
            x = X[col].to_numpy(dtype=float)
            present = ~np.isnan(x)
            cuts = _fit_feature(x[present], y[present], self.max_bins, self.min_share)
            labels = _bin_labels(cuts)
            codes = _codes(x[present], cuts)
            n, bad = _stats(codes, y[present], len(labels))
            if (~present).any():
                labels = labels + [MISSING]
                n = np.append(n, (~present).sum())
                bad = np.append(bad, y[~present].sum())
            good = n - bad
            # +0.5 smoothing avoids log(0) in very small bins
            woe = np.log(((good + 0.5) / good_total) / ((bad + 0.5) / bad_total))
            iv = (good / good_total - bad / bad_total) * woe
            self.cuts_[col] = cuts
            self.woe_[col] = dict(zip(labels, woe))
            for lab, ni, bi, wi, ivi in zip(labels, n, bad, woe, iv):
                rows.append({"feature": col, "bin": lab, "n": int(ni),
                             "share": ni / len(x), "default_rate": bi / ni,
                             "woe": wi, "iv": ivi})
        self.table_ = pd.DataFrame(rows)
        self.iv_ = self.table_.groupby("feature")["iv"].sum().sort_values(ascending=False)
        return self

    def bin_labels(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col, cuts in self.cuts_.items():
            x = X[col].to_numpy(dtype=float)
            labels = np.array(_bin_labels(cuts) + [MISSING], dtype=object)
            codes = _codes(np.nan_to_num(x), cuts)
            codes[np.isnan(x)] = len(labels) - 1
            out[col] = labels[codes]
        return pd.DataFrame(out, index=X.index)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Replace each value with the WoE of its bin. A Missing value that never
        appeared in training gets WoE 0 (treated as average risk)."""
        labels = self.bin_labels(X)
        return pd.DataFrame(
            {col: labels[col].map(self.woe_[col]).fillna(0.0).astype(float)
             for col in self.cuts_},
            index=X.index,
        )
