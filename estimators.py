import numpy as np
import copy


def simple_sample(qs):
    """Draw independent samples."""
    cspreds = [np.cumsum(q) for q in qs]
    sample_0s = [np.searchsorted(cspred / cspred[-1], np.random.rand(1))[0] for cspred in cspreds]
    return sample_0s


class ISMixRegressionEstimator:
    """Importance Sampling with Mixture Weights and Regression."""

    def __init__(self, models, mincount=1.0, xs=None):
        self.preds = np.array([np.maximum(model.g, mincount) for model in models]) if isinstance(models,
                                                                                                 list) else np.maximum(
            models.g.T, mincount)
        # IS Mix uses square combination
        self.pred = np.sum((self.preds / self.preds.sum(axis=1, keepdims=True)) ** 2, axis=0) ** 0.5
        self.pred = self.pred / self.pred.sum()

        self.gts = np.array([model.f for model in models]) if isinstance(models, list) else models.f.T
        self.shift = models.shift if hasattr(models, 'shift') and not isinstance(models, list) else 0

        self.xs = self.preds if xs is None else xs
        self.xs = self.xs - self.xs.mean(axis=1, keepdims=True)
        self.w = np.zeros((len(self.preds), len(self.xs)))

    def run(self, seed=0, WOR=True, regression_frequency=10, var_thr=0.01, compute_var=True):
        if not WOR:
            raise NotImplementedError(
                "With-replacement sampling is separated in this refactor for clarity; implement if required.")

        outputs, counts, vars_list = [], [], []
        np.random.seed(seed)
        labeled = np.zeros(len(self.pred), dtype=np.int32) + len(self.pred)
        i = 0
        pop_var = np.var(self.xs / self.pred, axis=1)

        while i < 6 * len(labeled) and np.any(labeled == len(labeled)):
            i += 1
            pd = self.pred * (labeled == len(labeled))
            cspred = np.cumsum(pd)
            sample_0 = np.searchsorted(cspred / cspred[-1], np.random.rand(1))[0]
            k = np.sum(labeled < len(self.pred))
            labeled[sample_0] = k
            labeled_samples = labeled < len(labeled)

            if regression_frequency > 0 and (i + 1) % regression_frequency == 0:
                b = (self.xs[:, labeled_samples] / self.pred[labeled_samples]).T
                b = np.pad(b, [[0, 0], [0, 1]], constant_values=1.0)
                valid_feats = np.var(self.xs[:, labeled_samples] / self.pred[labeled_samples],
                                     axis=1) / pop_var >= var_thr
                valid_feats = np.pad(valid_feats, [0, 1], constant_values=1.0)
                for ind, gt in enumerate(self.gts):
                    b2 = gt[labeled_samples] / self.pred[labeled_samples]
                    self.w[ind] = 0
                    self.w[ind, valid_feats[:-1]] = np.linalg.lstsq(b[:, valid_feats], b2, rcond=None)[0].flatten()[:-1]

            pred_counts = [gt[labeled < k].sum() + self.pred[(labeled >= k)].sum() * (
                        gt[sample_0] - (self.w[ind:ind + 1] @ self.xs[:, sample_0:sample_0 + 1]).item()) / \
                           self.pred[sample_0] + (self.w[ind:ind + 1] @ (
                self.xs[:, labeled >= k].sum(axis=1, keepdims=True))).item() for ind, gt in enumerate(self.gts)]

            outputs.append(pred_counts)
            counts.append(np.sum(labeled_samples))
            if compute_var:
                vars_list.append(self.est_var_is(labeled <= k))

        outputs = (np.array(outputs) + self.shift).tolist()
        return outputs, counts, vars_list

    def est_var_is(self, in_sample):
        k = in_sample.sum()
        active_feats = np.any(self.w != 0, axis=0)
        p_active = active_feats.sum()

        if k <= p_active + 2:
            return [np.nan] * len(self.gts)

        X_base = (self.xs[active_feats][:, in_sample] / self.pred[in_sample]).T
        X = np.column_stack([X_base, np.ones(k)])

        Xw = X  # simplified weighting for WOR implementation
        Q, _ = np.linalg.qr(Xw)
        leverages = np.clip(np.sum(Q ** 2, axis=1), 0, 0.99)

        outs = []
        for ind, (w, gt) in enumerate(zip(self.w, self.gts)):
            regression_adj = w @ self.xs[:, in_sample]
            # Assumes outputs is accessible (simplified for this snippet)
            residuals = (gt[in_sample] - regression_adj) / self.pred[in_sample] - 0  # simplified residual
            pi_i = k * self.pred[in_sample]
            fpc = np.clip(1.0 - pi_i, 0.01, 1.0)
            var_est = (fpc * residuals ** 2 / (1 - leverages)).sum() / (k ** 2)
            outs.append(var_est)
        return outs


class UniformMCEstimator(ISMixRegressionEstimator):
    """Uniform Monte Carlo Estimator (Overrides prediction probabilities to uniform)."""

    def __init__(self, models, mincount=1.0, xs=None):
        # Deep copy to prevent modifying the original model in memory
        models_mc = copy.deepcopy(models)
        if isinstance(models_mc, list):
            for m in models_mc:
                m.g = np.ones_like(m.f)
        else:
            models_mc.g = np.ones_like(models_mc.f)

        super().__init__(models_mc, mincount=mincount, xs=xs)
        # Force uniform combinations
        self.pred = np.ones_like(self.pred) / len(self.pred)


class UniformDifferenceEstimator(ISMixRegressionEstimator):
    """Uniform Difference Estimator (Evaluates f - g and standardizes g=1)."""

    def __init__(self, models, mincount=1.0, xs=None):
        models_dif = copy.deepcopy(models)
        if isinstance(models_dif, list):
            for m in models_dif:
                m.shift = m.g.sum(axis=0, keepdims=True)
                m.f = m.f - m.g
                m.g = np.ones_like(m.f)
        else:
            models_dif.shift = models_dif.g.sum(axis=0, keepdims=True)
            models_dif.f = models_dif.f - models_dif.g
            models_dif.g = np.ones_like(models_dif.f)

        super().__init__(models_dif, mincount=mincount, xs=xs)
        self.pred = np.ones_like(self.pred) / len(self.pred)


class SubsetEstimator:
    """Multi-Target Subset Estimator (Without Regression)."""

    def __init__(self, models, mincount=1):
        self.preds = np.array([np.maximum(model.g, mincount) for model in models]) if isinstance(models,
                                                                                                 list) else np.maximum(
            models.g.T, mincount)
        self.gts = np.array([model.f for model in models]) if isinstance(models, list) else models.f.T
        self.shift = models.shift if hasattr(models, 'shift') and not isinstance(models, list) else 0

    def run(self, seed=0, IS=True, force_uniform=False, compute_var=True):
        outputs = []
        counts = []
        vars_list = []
        np.random.seed(seed)
        N = len(self.gts[0])
        labeled = np.zeros(N, dtype=np.int32) + N

        while np.any(labeled == len(labeled)):
            if IS:
                qs = [pred * (labeled == len(labeled)) for pred in self.preds]
                sample_0s = simple_sample(qs) if not force_uniform else simple_sample([0.0 * q + 1 for q in qs])
                try:
                    k = np.max(labeled[labeled < N]) + 1
                except ValueError:
                    k = 0
                labeled[sample_0s] = k

            choices = np.random.permutation(np.where(labeled == len(labeled))[0])
            for t, c in enumerate(choices):
                labeled[c] = np.max(labeled[labeled < N]) + 1 if np.any(labeled < N) else 0

                if IS:
                    pred_counts = [
                        gt[labeled <= labeled[c] - t - 1].sum() - gt[i] + (
                                pred[labeled > labeled[c] - t - 1].sum() + pred[i]) * (
                                gt[(labeled > labeled[c] - t - 1) & (labeled < len(labeled))].sum() + gt[i]) / (
                                pred[(labeled > labeled[c] - t - 1) & (labeled < len(labeled))].sum() + pred[i])
                        for i, gt, pred in zip(sample_0s, self.gts, self.preds)
                    ]

                    outputs.append(pred_counts)
                    counts.append(np.sum(labeled < len(labeled)))
                    if compute_var:
                        vars_list.append(self.est_var_midzuno(labeled, sample_0s))

                else:
                    n = len(labeled)
                    k = np.sum(labeled < len(labeled))
                    pred_counts = [gt[labeled < labeled[c]].sum() + gt[c] * (n - (k - 1)) for gt in self.gts]

                    outputs.append(pred_counts)
                    counts.append(np.sum(labeled < len(labeled)))

        outputs = (np.array(outputs) + self.shift).tolist()
        if compute_var:
            return outputs, counts, vars_list
        return outputs, counts

    def est_var_midzuno(self, labeled, sample_0s, method='hajek'):
        """
        Variance estimator for the ratio estimator under Midzuno-Sen sampling.
        """
        N = self.gts.shape[1]
        outs = []

        for ind, (i_star, gt, pred) in enumerate(zip(sample_0s, self.gts, self.preds)):
            k = labeled[i_star]
            srswor_mask = (labeled > k) & (labeled < N)

            other_is = (labeled == k).copy()
            other_is[i_star] = False
            pop_mask = ~other_is
            M_prime = pop_mask.sum()

            sample_mask = srswor_mask.copy()
            sample_mask[i_star] = True
            sample_inds = np.where(sample_mask)[0]
            n = len(sample_inds)

            if n < 3:
                outs.append(np.nan)
                continue

            pred_pop = pred[pop_mask]
            p_pop = pred_pop / pred_pop.sum()

            global_to_local = np.full(N, -1, dtype=int)
            pop_indices = np.where(pop_mask)[0]
            global_to_local[pop_indices] = np.arange(M_prime)
            sample_local = global_to_local[sample_inds]
            p_sample = p_pop[sample_local]

            pi_sample = p_sample * (M_prime - n) / (M_prime - 1) + (n - 1) / (M_prime - 1)
            G = pred[pop_mask].sum()
            g = pred[sample_inds].sum()

            R_hat = gt[sample_inds].sum() / g
            e = gt[sample_inds] - R_hat * pred[sample_inds]

            if method == 'hajek':
                fpc = 1.0 - pi_sample
                e_bar_w = np.sum(fpc * e) / np.sum(fpc)
                V_sum = (n / (n - 1)) * np.sum(fpc * (e - e_bar_w) ** 2)
                V_hat = (G / g) ** 2 * V_sum
            elif method == 'syg':
                pi_i = pi_sample[:, None]
                pi_j = pi_sample[None, :]
                p_i = p_sample[:, None]
                p_j = p_sample[None, :]

                pi_ij = ((n - 1) / (M_prime - 1)) * (
                        (p_i + p_j) * (M_prime - n) / (M_prime - 2)
                        + (n - 2) / (M_prime - 2)
                )
                e_diff_sq = (e[:, None] - e[None, :]) ** 2
                delta = pi_ij - pi_i * pi_j

                mask_upper = np.triu(np.ones((n, n), dtype=bool), k=1)
                V_sum = -(delta[mask_upper] * e_diff_sq[mask_upper] / pi_ij[mask_upper].clip(min=1e-12)).sum()
                V_hat = (G / g) ** 2 * V_sum
            else:
                raise ValueError(f"Unknown method: {method}")
            outs.append(V_hat)
        return outs