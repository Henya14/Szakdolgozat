from typing import List
import torch
from torch.functional import Tensor
EPSILON = 0.000001
COORDINATES_CLOSE_EPSILON = 0.1


def intersection_over_union(bbox_a, bbox_b):
    bbox_a = make_point_closer_to_the_origin_the_first_one(bbox_a)
    bbox_b = make_point_closer_to_the_origin_the_first_one(bbox_b)

    if(is_two_bbox_close(bbox_a, bbox_b)):
        return torch.tensor(1)

    a_x1 = bbox_a[0]
    b_x1 = bbox_b[0]

    (left_bbox, right_bbox) = (bbox_a, bbox_b) if a_x1 < b_x1 else (bbox_b, bbox_a)
    [l_x1, l_y1, l_x2, l_y2] = left_bbox
    (l_width, l_height) = (abs(l_x2 - l_x1), abs(l_y2 - l_y1))

    [r_x1, r_y1, r_x2, r_y2] = right_bbox
    (r_width, r_height) = (abs(r_x2 - r_x1), abs(r_y2 - r_y1))

    intersection = 0
    if(is_bbox_contain_other_bbox(bbox=left_bbox, other_bbox=right_bbox)):
        intersection = get_area_of_bbox(right_bbox)
    else:
        intersection_points = get_intersection_points_of_bboxes(
            left_bbox, right_bbox)

        # if the length of intersection point is not two there is no intersection
        if len(intersection_points) == 0:
            return torch.tensor(0)
        elif len(intersection_points) == 4:
            intersection_points.sort(key=lambda p: p[0])
            [i_1, i_2, i_3, i_4] = intersection_points
            lower_point = i_2 if i_2[1] < i_1[1] else i_1
            upper_point = i_4 if i_3[1] < i_4[1] else i_3
            intersection = get_area_of_bbox([*lower_point, *upper_point])
        elif  len(intersection_points) == 2:
            [i_1, i_2] = intersection_points
            (left_intersection, right_intersection) = (
                i_1, i_2) if i_1[0] < i_2[0] else (i_2, i_1)
            (l_i_x, l_i_y) = left_intersection
            (r_i_x, r_i_y) = right_intersection
            box = []
            if is_number_close_to_equal_to_other(l_i_x, r_i_x):
                (lower_intersection, upper_intersection) = (
                    i_1, i_2) if i_1[1] < i_2[1] else (i_2, i_1)
                if is_number_close_to_equal_to_other(r_x1, l_i_x):
                    box = [lower_intersection[0],
                           lower_intersection[1], l_x2, l_y2]
                else:
                    box = [r_x1, r_y1, upper_intersection[0],
                           upper_intersection[1]]

            elif is_number_close_to_equal_to_other(l_i_y, r_i_y):
                box = []
                if l_y1 < r_y1:

                    box = [r_x1, r_y1, r_i_x, r_i_y]
                else:
                    box = [l_i_x, l_i_y, r_x2, r_y2]

            else:
                box = [l_i_x, l_i_y, r_i_x, r_i_y]
            width = get_width_of_box(box)
            height = get_height_of_box(box)
            intersection = width * height
        else: 
            return torch.tensor(0)

    union = (l_width * l_height) + (r_width * r_height) - intersection

    return (intersection) / (union + EPSILON)


def make_point_closer_to_the_origin_the_first_one(bbox:List[Tensor]):
    [x1, y1, x2, y2] = bbox
    if y1 > y2:
        if x1 > x2:
            return [x2, y2, x1, y1]
        else:
            height = abs(y1 - y2)
            return [x1, y1 - height, x2, y2 + height]
    else:
        if x1 < x2:
            return [x1, y1, x2, y2]
        else:
            width = abs(x1 - x2)
            return [x1 - width, y1, x2 + width, y2]


def get_intersection_points_of_bboxes(bbox_a, bbox_b):
    a_line_segments = get_line_segments_of_bbox(bbox_a)
    b_line_segments = get_line_segments_of_bbox(bbox_b)
    intersection_points = []

    for segment_a in a_line_segments:
        for segment_b in b_line_segments:
            intersection_point = get_intersection_point_of_line_segments(
                segment_a, segment_b)
            if intersection_point:
                intersection_points.append(intersection_point)

    return intersection_points


def get_line_segments_of_bbox(bbox):
    [x1, y1, x2, y2] = bbox
    left_line = [x1, y1, x1, y2]
    bottom_line = [x1, y2, x2, y2]
    right_line = [x2, y1, x2, y2]
    top_line = [x1, y1, x2, y1]
    return [left_line, bottom_line, right_line, top_line]


def get_width_of_box(bbox):
    [x1, _, x2, _] = bbox
    return abs(x1 - x2)


def get_height_of_box(bbox):
    [_, y1, _, y2] = bbox
    height = abs(y1 - y2)
    return height


def get_intersection_point_of_line_segments(line_a, line_b):
    [a_x1, a_y1, a_x2, a_y2] = line_a
    [b_x1, b_y1, b_x2, b_y2] = line_b
    is_a_vertical = is_number_close_to_equal_to_other(a_x1, a_x2)
    is_b_vertical = is_number_close_to_equal_to_other(b_x1, b_x2)

    if is_a_vertical == is_b_vertical:
        return None

    intersection_point = None
    if is_a_vertical:
        intersection_point = (a_x1, b_y1)
        if intersection_point[0] >= b_x2 or intersection_point[0] <= b_x1 or intersection_point[1] <= a_y1 or intersection_point[1] >= a_y2:
            return None
    else:
        intersection_point = (b_x1, a_y1)
        if intersection_point[0] >= a_x2 or intersection_point[0] <= a_x1 or intersection_point[1] <= b_y1 or intersection_point[1] >= b_y2:
            return None
    return intersection_point


def is_number_close_to_equal_to_other(number, other_number):
    return abs(number - other_number) < EPSILON


def is_bbox_contain_other_bbox(bbox, other_bbox) -> bool:
    [x1, y1, x2, y2] = bbox
    [o_x1, o_y1, o_x2, o_y2] = other_bbox
    is_first_point_inside = o_x1 >= x1 and o_x1 <= x2 and o_y1 >= y1 and o_y1 <= y2
    is_second_point_inside = o_x2 >= x1 and o_x2 <= x2 and o_y2 >= y1 and o_y2 <= y2
    return is_first_point_inside and is_second_point_inside


def get_area_of_bbox(bbox):
    [x1, y1, x2, y2] = bbox
    width = abs(x1 - x2)
    height = abs(y1 - y2)
    return width * height


def is_two_bbox_close(bbox_a, bbox_b):
    [a_x1, a_y1, a_x2, a_y2] = bbox_a
    [b_x1, b_y1, b_x2, b_y2] = bbox_b

    return is_two_points_close((a_x1, a_y1), (b_x1, b_y1)) and is_two_points_close((a_x2, a_y2), (b_x2, b_y2))


def is_two_points_close(point_a, point_b):
    (a_x, a_y) = point_a
    (b_x, b_y) = point_b
    x_dist = abs(a_x - b_x)
    y_dist = abs(a_y - b_y)
    return x_dist < COORDINATES_CLOSE_EPSILON and y_dist < COORDINATES_CLOSE_EPSILON


def iou_test():
    Y = [3, 3, 5, 5]
    Y_e = [3.09, 3.09, 5.09, 5.09]
    A = [0, 0, 2, 2]
    B = [0, 6, 2, 8]
    C = [2, 2, 4, 4]
    D = [2, 4, 4, 6]
    E = [4, 2, 6, 4]
    F = [4, 4, 6, 6]
    G = [6, 6, 8, 8]
    H = [6, 0, 8, 2]

    # intersection points on a horizontal line
    I = [2, 2, 6, 4]
    J = [2, 4, 6, 6]

    # intersection points on a vertical line
    K = [2, 2, 4, 6]
    L = [4, 2, 6, 6]

    assert_IOU(Y, A, 0, "A")
    assert_IOU(Y, B, 0, "B")
    assert_IOU(Y, C, 1/7, "C")
    assert_IOU(Y, D, 1/7, "D")
    assert_IOU(Y, E, 1/7, "E")
    assert_IOU(Y, F, 1/7, "F")
    assert_IOU(Y, G, 0, "G")
    assert_IOU(Y, H, 0, "H")
    assert_IOU(Y, I, 2/10, "I")
    assert_IOU(Y, J, 2/10, "J")
    assert_IOU(Y, K, 2/10, "K")
    assert_IOU(Y, L, 2/10, "L")
    assert_IOU(Y, Y, 1, "Y")
    assert_IOU(Y, Y_e, 1, "Y_e")


def assert_IOU(A, B, expected_value, variable_B_name):
    IOU = intersection_over_union(A, B)
    assert abs(
        IOU - expected_value) < 0.00001, f'IOU(Y, {variable_B_name}) expected: {expected_value} actual: {IOU}'


def line_segment_intersection_test():
    line_a = [0, 2, 2, 2]
    line_b = [1, 1, 1, 3]
    line_c = [3, 1, 3, 3]
    line_d = [0, 4, 2, 4]

    assert get_intersection_point_of_line_segments(line_a, line_b) == (1, 2)
    assert get_intersection_point_of_line_segments(line_a, line_c) == None
    assert get_intersection_point_of_line_segments(line_a, line_d) == None

    assert get_intersection_point_of_line_segments(line_b, line_c) == None
    assert get_intersection_point_of_line_segments(line_b, line_d) == None

    assert get_intersection_point_of_line_segments(line_c, line_d) == None


# line_segment_intersection_test()
#iou_test()