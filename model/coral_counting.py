from datasets import load_dataset
import numpy as np
import torch
from PIL import Image
import os
from tqdm import tqdm

from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
from torchvision.transforms import functional as F
from torchvision.utils import save_image
from torchvision.transforms import InterpolationMode
from transformers import SegformerFeatureExtractor, SegformerForSemanticSegmentation


def compute_class_pixel_counts(dataset, num_classes=40):
    """
    Compute per-class pixel counts from the segmentation masks.
    Returns an array f of shape (N, num_classes).
    """
    f = np.zeros((len(dataset), num_classes), dtype=np.int64)

    for i, example in tqdm(enumerate(dataset)):
        mask = np.array(example["label"])
        counts = np.bincount(mask.flatten(), minlength=num_classes)
        f[i, :len(counts)] = counts

    return f

class CoralCounting:
    def __init__(self, seed=0, output_dir='finetune/coral', save=False):
        self.output_dir = output_dir
        self.dataset = load_dataset("EPFL-ECEO/coralscapes", split='validation')
        if os.path.exists('coral_gts.npy'):
            self.f = np.load('coral_gts.npy')
        else:
            self.f = compute_class_pixel_counts(self.dataset)
        self.num_classes = self.f.shape[1]
        self.max_round = 7
        self.g = np.ones_like(self.f)

        if os.path.exists('coral_pred.npy'):
            self.g = np.load('coral_pred.npy')
        else:
            self.preprocessor = SegformerImageProcessor.from_pretrained("EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024")
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                "EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024").cuda()
            for i, example in tqdm(enumerate(self.dataset)):
                image = example["image"]
                inputs = self.preprocessor(image, return_tensors="pt")
                inputs = {name: tensor.cuda() for name, tensor in inputs.items()}
                outputs = self.model(**inputs)
                outputs = self.preprocessor.post_process_semantic_segmentation(outputs,
                                                                          target_sizes=[(image.size[1], image.size[0])])
                self.g[i] = np.bincount(outputs[0].cpu().numpy().flatten(), minlength=self.num_classes)
        self.t = 0
        self.N = len(self.f)
        self.random_state = np.random.RandomState(seed)
        self.save = save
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


