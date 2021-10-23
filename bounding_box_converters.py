def convert_bbox_to_coco(bbox):
    (x, y) = bbox["p0"]
    height = bbox["height"]
    width = bbox["width"]
    return [x, y, width, height]

def convert_coco_to_pascal(coco):
    return [coco[0], coco[1], coco[0] + coco[2], coco[1] + coco[3]]

def convert_coco_to_yolo(coco):
    [x0, y0, width, height] = coco
    width = abs(width)
    height = abs(height)
    return [x0 + width/2, y0 + height /2, width, height]

def convert_yolo_to_coco(yolo):
    [x0, y0, width, height] = yolo
    width = abs(width)
    height = abs(height)
    return [x0 - width/2, y0 - height /2, width, height]

def convert_yolo_to_pascal(yolo):
    [x0, y0, width, height] = yolo
    width = abs(width)
    height = abs(height)
    return [x0 - width/2, y0 - height /2, x0 + width/2, y0 + height /2]

def convert_bbox_to_pascal(bbox):
    (x, y) = bbox["p0"]
    height = bbox["height"]
    width = bbox["width"]
    return [x, y, x + width, y + height]
def convert_pascal_to_coco(pascal):
    return [pascal[0], pascal[1], pascal[2] - pascal[0], pascal[3] - pascal[1]]

def convert_coco_to_bbox(coco_box, image_location):
    [x, y, width, height] = coco_box
    bbox = {
        "p0": (x, y),
        "width": width,
        "height": height,
        "image_location": image_location
    }
    return bbox