import cv2
import numpy as np
import yaml

def load_uniforms(uniforms_path):
    with open(uniforms_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    masks = data.get('employee_hsv_masks', [])
    cap_thr = int(data.get('cap_dark_v_threshold', 60))
    min_black_ratio_top = float(data.get('min_black_ratio_top', 0.55))
    require_both = bool(data.get('require_both_signals', True))
    return masks, cap_thr, min_black_ratio_top, require_both

def hsv_black_ratio(img_bgr, mask_ranges):
    if img_bgr is None or img_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    total = hsv.shape[0] * hsv.shape[1]
    if total == 0:
        return 0.0
    agg = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for r in mask_ranges:
        lower = np.array([r['h_min'], r['s_min'], r['v_min']], dtype=np.uint8)
        upper = np.array([r['h_max'], r['s_max'], r['v_max']], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        agg = cv2.bitwise_or(agg, mask)
    black_pixels = int(np.count_nonzero(agg))
    return black_pixels / float(total)

def crop_upper_half(frame, box, top_ratio=0.5):
    x1, y1, x2, y2 = [int(v) for v in box]
    h = max(1, y2 - y1)
    upper_y2 = y1 + int(h * top_ratio)
    x1 = max(0, x1); y1 = max(0, y1)
    return frame[y1:upper_y2, x1:x2]

def top_darkness_score(frame, box, top_slice_ratio=0.16):
    x1, y1, x2, y2 = [int(v) for v in box]
    h = max(1, y2 - y1)
    top_h = max(1, int(h * top_slice_ratio))
    x1 = max(0, x1); y1 = max(0, y1)
    top_slice = frame[y1:y1+top_h, x1:x2]
    if top_slice.size == 0:
        return 255.0
    gray = cv2.cvtColor(top_slice, cv2.COLOR_BGR2GRAY)
    return float(np.median(gray))

def is_employee_strict(frame, box, hsv_masks, cap_v_thr, min_black_ratio_top, require_both=True):
    upper = crop_upper_half(frame, box, top_ratio=0.55)
    black_ratio = hsv_black_ratio(upper, hsv_masks)
    top_med_v = top_darkness_score(frame, box, top_slice_ratio=0.18)
    black_ok = black_ratio >= min_black_ratio_top
    cap_ok = top_med_v <= cap_v_thr
    return (black_ok and cap_ok) if require_both else (black_ok or cap_ok), {
        'black_ratio': float(black_ratio),
        'top_v_median': float(top_med_v),
        'black_ok': bool(black_ok),
        'cap_ok': bool(cap_ok),
    }
