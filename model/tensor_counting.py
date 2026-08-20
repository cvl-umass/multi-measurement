import numpy as np
import torch

class TensorCounting:
    def __init__(self, f_path, g_path, seed=0):
        self.f = torch.load(f_path, weights_only=False)
        self.f = self.f.numpy() if isinstance(self.f, torch.Tensor) else self.f
        mask = self.f.sum(axis=0) > 0
        self.f = self.f[:, mask]
        self.num_classes = self.f.shape[1]
        self.g = torch.load(g_path, weights_only=False)
        self.g = self.g.numpy() if isinstance(self.g, torch.Tensor) else self.g
        self.g = self.g[:, mask]
        self.t = 0
        self.N = len(self.f)
        self.random_state = np.random.RandomState(seed)
        self.f = self.f.astype(np.float64)
        self.g = self.g.astype(np.float64)

    def evaluate(self, index):
        # return per-class counts for the selected image
        return self.g[index]

    def train(self, mask=None):
        # Placeholder: you can add segmentation model training here if desired
        print(f"Training round {self.t+1} with {mask.sum()} samples (Not Implemented)")
        self.t += 1
        return True

    def ground_truth(self):
        return np.sum(self.f, axis=0)