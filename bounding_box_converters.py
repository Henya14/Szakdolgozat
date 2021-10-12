def convert_bbox_to_coco(bbox):
    (x, y) = bbox["p0"]
    height = bbox["height"]
    width = bbox["width"]
    return [x, y, width, height]

def convert_coco_to_yolo(coco):
    return [coco[0], coco[1], coco[0] + coco[2], coco[1] + coco[3]]

def convert_bbox_to_yolo(bbox):
    (x, y) = bbox["p0"]
    height = bbox["height"]
    width = bbox["width"]
    return [x, y, x + width, y + height]
def convert_yolo_to_coco(yolo):
    return [yolo[0], yolo[1], yolo[2] - yolo[0], yolo[3] - yolo[1]]

def convert_coco_to_bbox(coco_box, image_location):
    [x, y, width, height] = coco_box
    bbox = {
        "p0": (x, y),
        "width": width,
        "height": height,
        "image_location": image_location
    }
    return bbox