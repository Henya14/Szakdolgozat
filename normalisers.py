import torch
from constants import NN_IMAGE_INPUT_SIZE

def normalize_bbox(bbox: torch.Tensor):
    return bbox / NN_IMAGE_INPUT_SIZE

def denormalize_bbox(bbox: torch.Tensor):
    return bbox * NN_IMAGE_INPUT_SIZE