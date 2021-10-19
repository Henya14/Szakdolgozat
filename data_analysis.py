import albumentations as alb
from matplotlib import pyplot as plt
import os
import json

from torch.utils.data.dataloader import DataLoader
from bounding_box_converters import convert_bbox_to_yolo, convert_coco_to_yolo
import constants
from datasources import Datasource
import numpy as np

from mri_dataset import MRIDataset



def plot_yolo_bounding_box_point_distribution(data_loader):
    upper_left_x_coords = []
    upper_left_y_coords = []
    lower_right_x_coords = []
    lower_right_y_coords = []
    for mini_batch_num, data in enumerate(data_loader):
        [x1, y1, x2, y2] = convert_coco_to_yolo(data["boundingbox"][0])
        upper_left_x_coords.append(x1.item())
        upper_left_y_coords.append(y1.item())
        lower_right_x_coords.append(x2.item())
        lower_right_y_coords.append(y2.item())
            
    plt.xlim((0, constants.NN_IMAGE_INPUT_SIZE))
    plt.xlabel("X")
    plt.ylim((constants.NN_IMAGE_INPUT_SIZE, 0))
    plt.ylabel("Y")
    plt.scatter(upper_left_x_coords, upper_left_y_coords, c='C0', label="Balfelső pontok", alpha=0.5)
    plt.scatter(lower_right_x_coords, lower_right_y_coords, c='C1', label="Jobb alsó pontok", alpha=0.5)

    plt.legend()
    plt.show()
    plt.close()

def plot_coco_bounding_box_point_distribution(data_loader):
    x_coords = []
    y_coords = []
    widths = []
    heights = []
    for mini_batch_num, data in enumerate(data_loader):
        [x, y, width, height] = data["boundingbox"][0]
        x_coords.append(x.item())
        y_coords.append(y.item())
        widths.append(width.item())
        heights.append(height.item())
    plt.xlim((0, constants.NN_IMAGE_INPUT_SIZE))
    plt.xlabel("X")
    plt.ylim((constants.NN_IMAGE_INPUT_SIZE, 0))
    plt.ylabel("Y")
    plt.scatter(x_coords, y_coords, label="Balfelső pontok", alpha=0.5)
    plt.legend()
    plt.show()
    plt.close()

    plt.xlabel("Hossz")
    plt.hist(widths, density=True, bins=20, color="C1")
    #plt.plot(widths, heights, alpha=0.7)
    plt.show()
    plt.close()
    
    plt.hist(heights, density=True, bins=20, color="C1")
    plt.xlabel("Magasság")
    plt.show()
    plt.close()

data_loader = DataLoader(MRIDataset(Datasource.STACOM2019, use_augmentation=False, use_normalization=False), batch_size=1)

plot_yolo_bounding_box_point_distribution(data_loader=data_loader)
plot_coco_bounding_box_point_distribution(data_loader=data_loader)
