import torch
from constants import NN_IMAGE_INPUT_SIZE

def normalise_bbox(bbox: torch.Tensor):
    return bbox / NN_IMAGE_INPUT_SIZE

def denormalise_bbox(bbox: torch.Tensor):
    return bbox * NN_IMAGE_INPUT_SIZE