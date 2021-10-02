import torch
from Constants import NN_IMAGE_INPUT_HEIGHT

def normalise_bbox(bbox: torch.Tensor):
    return bbox / NN_IMAGE_INPUT_HEIGHT

def denormalise_bbox(bbox: torch.Tensor):
    return bbox * NN_IMAGE_INPUT_HEIGHT