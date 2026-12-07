import cv2
from traitly.fruit_phenotyping.processing import get_internal_pericarp_contour

def _fill_box(mask, x, y, w, h, expansion=0):
    x0, y0 = max(0, x - expansion), max(0, y - expansion)
    x1, y1 = x + w + expansion, y + h + expansion
    cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)

def draw_detections(
    img_rgb,
    contours,
    fruit_locule_map,
    img_shape,
    contour_color=(0, 255, 0),
    contour_thickness=2,
    locule_color=(255, 0, 255),
    locule_thickness=2,
    pericarp_int_color=(93, 238, 255),
    pericarp_int_thickness=2,
    dilation_factor=None,
):
    """Create an annotated image copy with the detected fruits and their internal regions"""
    out = img_rgb.copy()

    for fruit_id, locule_ids in fruit_locule_map.items():
        cv2.drawContours(out, [contours[fruit_id]], -1, contour_color, contour_thickness)

        if not locule_ids: ## For external analysis will only draw the external fruit contour
            continue

        for loc_id in locule_ids:
            cv2.drawContours(out, [contours[loc_id]], -1, locule_color, locule_thickness)

        internal = get_internal_pericarp_contour(
            locules=locule_ids,
            contours=contours,
            fruit_id=fruit_id,
            img_shape=img_shape,
            dilation_factor=dilation_factor,
        )
        if internal is not None and len(internal) > 0:
            cv2.drawContours(out, [internal], -1, pericarp_int_color, pericarp_int_thickness)

    return out
