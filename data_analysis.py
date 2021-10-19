import albumentations as alb
from matplotlib import pyplot as plt
import os
import json

from torch.utils.data.dataloader import DataLoader
from bounding_box_converters import convert_bbox_to_pascal, convert_coco_to_pascal, convert_coco_to_yolo
import constants
from datasources import Datasource
import numpy as np

from mri_dataset import MRIDataset



def plot_pascal_bounding_box_point_distribution(data_loader):
    upper_left_x_coords = []
    upper_left_y_coords = []
    lower_right_x_coords = []
    lower_right_y_coords = []
    for mini_batch_num, data in enumerate(data_loader):
        [x1, y1, x2, y2] = convert_coco_to_pascal(data["boundingbox"][0])
        upper_left_x_coords.append(x1.item())
        upper_left_y_coords.append(y1.item())
        lower_right_x_coords.append(x2.item())
        lower_right_y_coords.append(y2.item())
            
    plt.xlim((0, constants.NN_IMAGE_INPUT_SIZE))
    plt.xlabel("X")
    plt.ylim((constants.NN_IMAGE_INPUT_SIZE, 0))
    plt.ylabel("Y")
    plt.scatter(upper_left_x_coords, upper_left_y_coords, c='C0', label="Bal felső pontok", alpha=0.5)
    plt.scatter(lower_right_x_coords, lower_right_y_coords, c='C1', label="Jobb alsó pontok", alpha=0.5)

    plt.legend()
    plt.show()
    plt.close()

def plot_coco_yolo_bounding_box_distributions(data_loader, should_convert_to_yolo: bool = False):
    x_coords = []
    y_coords = []
    widths = []
    heights = []
    areas = []
    for mini_batch_num, data in enumerate(data_loader):
        bbox = data["boundingbox"][0]
        bbox = convert_coco_to_yolo(bbox) if should_convert_to_yolo else bbox
        [x, y, width, height] = bbox
        x_coords.append(x.item())
        y_coords.append(y.item())
        widths.append(width.item())
        heights.append(height.item())
        areas.append(width.item() * height.item())
    plt.xlim((0, constants.NN_IMAGE_INPUT_SIZE))
    plt.xlabel("X")
    plt.ylim((constants.NN_IMAGE_INPUT_SIZE, 0))
    plt.ylabel("Y")
    plt.scatter(x_coords, y_coords, label="Pontok elhelyezkedése", alpha=0.5)
    plt.legend()
    plt.show()
    plt.close()

    
    plot_hist(widths, "Hossz")
    plot_hist(heights, "Magasság")
    plot_hist(areas, "Terület")
    


def plot_hist(data, label):
    plt.xlabel(label)
    plt.hist(data, density=True, bins=20, color="C1")
    #plt.plot(widths, heights, alpha=0.7)
    plt.show()
    plt.close()

data_loader = DataLoader(MRIDataset(Datasource.STACOM2019, use_augmentation=False, use_normalization=False), batch_size=1)

plot_pascal_bounding_box_point_distribution(data_loader=data_loader)
plot_coco_yolo_bounding_box_distributions(data_loader=data_loader)
plot_coco_yolo_bounding_box_distributions(data_loader=data_loader, should_convert_to_yolo=True)

