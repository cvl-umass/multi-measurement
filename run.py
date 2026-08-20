"""Run a multi-measurement estimator and report estimates with 95% confidence intervals.

Each estimator treats every class/channel as a separate measurement target and
produces, for a given human-labeling budget, an unbiased estimate of that target's
total count together with a variance estimate. The 95% confidence interval is
reported as  estimate +/- 1.96 * sqrt(var).
"""

import argparse
import numpy as np

from model.coral_counting import CoralCounting
from model.tensor_counting import TensorCounting
from estimators import (
    ISMixRegressionEstimator,
    UniformMCEstimator,
    UniformDifferenceEstimator,
    SubsetEstimator,
)

ESTIMATORS = {
    "ismix": ISMixRegressionEstimator,
    "uniform_mc": UniformMCEstimator,
    "uniform_diff": UniformDifferenceEstimator,
    "subset": SubsetEstimator,
}


def build_model(args):
    if args.dataset == "coral":
        return CoralCounting(seed=args.seed)
    if args.dataset == "tensor":
        if not args.f_path or not args.g_path:
            raise ValueError("--f_path and --g_path are required for --dataset tensor")
        return TensorCounting(args.f_path, args.g_path, seed=args.seed)
    raise ValueError(f"Unknown dataset: {args.dataset}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--estimator", choices=list(ESTIMATORS), default="ismix",
                   help="Which estimator to run.")
    p.add_argument("--dataset", choices=["coral", "tensor"], default="coral",
                   help="'coral' for the Coralscapes dataset, 'tensor' for your own f/g tensors.")
    p.add_argument("--f_path", help="Path to the ground-truth count tensor (dataset=tensor).")
    p.add_argument("--g_path", help="Path to the model-prediction count tensor (dataset=tensor).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=None,
                   help="Number of human labels at which to report estimates "
                        "(default: the last iteration, i.e. the full budget).")
    args = p.parse_args()

    model = build_model(args)
    est = ESTIMATORS[args.estimator](model)
    outputs, counts, vars_list = est.run(seed=args.seed)

    outputs = np.asarray(outputs)       # (iters, num_targets)
    counts = np.asarray(counts)         # (iters,)
    variances = np.asarray(vars_list)   # (iters, num_targets)

    # Select the iteration matching the requested labeling budget.
    if args.budget is None:
        idx = len(counts) - 1
    else:
        idx = min(int(np.searchsorted(counts, args.budget)), len(counts) - 1)

    estimates = outputs[idx]
    ci = 1.96 * np.sqrt(np.clip(variances[idx], 0.0, None))  # 95% CI half-width
    gt = model.ground_truth()

    print(f"\nEstimator: {args.estimator}   dataset: {args.dataset}   "
          f"labels used: {int(counts[idx])} / {model.N}\n")
    print(f"{'target':>6}  {'estimate':>16}  {'95% CI (+/-)':>16}  {'ground truth':>16}")
    print("-" * 60)
    for c in range(len(estimates)):
        print(f"{c:>6}  {estimates[c]:>16.2f}  {ci[c]:>16.2f}  {gt[c]:>16.2f}")


if __name__ == "__main__":
    main()
