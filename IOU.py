epsilon = 0.000001
def intersection_over_union(predicted, expected):
    [p_x1, _, _, _] = predicted
    [e_x1, _, _, _] = expected

    (left_bbox, right_bbox) = (predicted,
                               expected) if p_x1 < e_x1 else (expected, predicted)

    (l_x1, l_y1) = (left_bbox[0], left_bbox[1])
    (l_x2, l_y2) = (left_bbox[2], left_bbox[3])
    (l_width, l_height) = (l_x2 - l_x1, l_y2 - l_y1)

    (r_x1, r_y1) = (right_bbox[0], right_bbox[1])
    (r_x2, r_y2) = (right_bbox[2], right_bbox[3])
    (r_width, r_height) = (r_x2 - r_x1, r_y2 - r_y1)

    intersection = max(max((l_x2 - r_x1), 0) * max(((l_y2 - r_y1) if r_y2 > l_y2 else (
        r_y2 - l_y1)), 0), 0) if r_y2 > l_y1 and r_x1 < l_x2 and r_y1 < l_y2 else 0

    union = (l_width * l_height) + (r_width * r_height) - intersection

    
    return (intersection) / (union + epsilon)

def iou_test():
    Y = [3, 3, 5, 5]
    A = [0, 0, 2, 2]
    B = [0, 6, 2, 8]
    C = [2, 2, 4, 4]
    D = [2, 4, 4, 6]
    E = [4, 2, 6, 4]
    F = [4, 4, 6, 6]
    G = [6, 6, 8, 8]
    H = [6, 0, 8, 2]
    assert intersection_over_union(
        A, Y) == 0, f'A expected: 0 actual: {intersection_over_union(A, Y)}'
    assert intersection_over_union(
        B, Y) == 0, f'B expected: 0 actual: {intersection_over_union(B, Y)}'
    assert abs(intersection_over_union(
        C, Y) - 1/7) < 0.00001, f'C expected: {1/7} actual: {intersection_over_union(C, Y)}'
    assert abs(intersection_over_union(
        D, Y) - 1/7) < 0.00001, f'D expected: {1/7} actual: {intersection_over_union(D, Y)}'
    assert abs(intersection_over_union(
        E, Y) - 1/7) < 0.00001, f'E expected: {1/7} actual: {intersection_over_union(E, Y)}'
    assert abs(intersection_over_union(
        F, Y) - 1/7) < 0.00001, f'F expected: {1/7} actual: {intersection_over_union(F, Y)}'
    assert intersection_over_union(
        G, Y) == 0, f'G expected: 0 actual: {intersection_over_union(G, Y)}'
    assert intersection_over_union(
        H, Y) == 0, f'H expected: 0 actual: {intersection_over_union(H, Y)}'