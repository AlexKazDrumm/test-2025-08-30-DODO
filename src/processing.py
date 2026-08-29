import os, cv2, json, numpy as np, pandas as pd
from ultralytics import YOLO
import supervision as sv
from shapely.geometry import Polygon, Point
from sklearn.cluster import DBSCAN

from .uniforms import load_uniforms, is_employee_strict
from .table_fsm import TableState

def ensure_dirs(out_dir):
    os.makedirs(os.path.join(out_dir, 'events'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'video_out'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'plots'), exist_ok=True)

def extract_first_frame(video_path, out_png):
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if ok:
        cv2.imwrite(out_png, frame)
        return True
    return False

def auto_zones(video_path, model=None, sample_frames=200, step=15, img_size=640, conf=0.35):
    import cv2, numpy as np
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return []

    H, W = frame.shape[:2]

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([5, 40, 60], dtype=np.uint8)
    upper = np.array([30, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cands = []
    min_area = H * W * 0.004
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w == 0 or h == 0:
            continue
        ar = w / h
        if not (0.5 <= ar <= 3.0):
            continue
        padx, pady = int(0.06 * w), int(0.06 * h)
        x0 = max(0, x - padx); y0 = max(0, y - pady)
        x1 = min(W - 1, x + w + padx); y1 = min(H - 1, y + h + pady)
        poly = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        cands.append((area, poly))

    cands.sort(key=lambda t: -t[0])
    polys = [poly for _, poly in cands[:6]]

    if not polys:
        if model is None:
            model = YOLO('yolov8n.pt')
        table_boxes = []
        person_centers = []
        cap = cv2.VideoCapture(video_path)
        idx = 0
        while True and len(table_boxes) < 20 and idx < sample_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step != 0:
                idx += 1; continue
            res = model(frame, imgsz=img_size, conf=conf, verbose=False)[0]
            dets = sv.Detections.from_ultralytics(res)
            if len(dets) > 0:
                for xyxy, cid in zip(dets.xyxy, dets.class_id):
                    if cid == 0:
                        x1,y1,x2,y2 = map(int, xyxy)
                        person_centers.append(((x1+x2)//2, (y1+y2)//2))
                    if cid == 60:
                        table_boxes.append(list(map(float, xyxy)))
            idx += 1
        cap.release()

        if table_boxes:
            arr = np.array(table_boxes)
            areas = (arr[:,2]-arr[:,0])*(arr[:,3]-arr[:,1])
            order = np.argsort(-areas)[:6]
            for i in order:
                x1,y1,x2,y2 = arr[i]
                padx = (x2-x1)*0.08; pady = (y2-y1)*0.08
                polys.append([
                    [int(max(0, x1-padx)), int(max(0, y1-pady))],
                    [int(min(W-1, x2+padx)), int(max(0, y1-pady))],
                    [int(min(W-1, x2+padx)), int(min(H-1, y2+pady))],
                    [int(max(0, x1-padx)), int(min(H-1, y2+pady))],
                ])
        elif len(person_centers) >= 6:
            pts = np.array(person_centers)
            db = DBSCAN(eps=50, min_samples=3).fit(pts)
            labels = db.labels_
            for lbl in set(labels):
                if lbl == -1: continue
                group = pts[labels==lbl]
                x1,y1 = group.min(axis=0); x2,y2 = group.max(axis=0)
                pad = 40
                polys.append([
                    [int(max(0, x1-pad)), int(max(0, y1-pad))],
                    [int(min(W-1, x2+pad)), int(max(0, y1-pad))],
                    [int(min(W-1, x2+pad)), int(min(H-1, y2+pad))],
                    [int(max(0, x1-pad)), int(min(H-1, y2+pad))]
                ])

    return [{'id': f'T{i+1}', 'polygon': p} for i, p in enumerate(polys)]

def process_video(
    video_path,
    zones,
    uniforms_path,
    out_dir,
    render_video=False,
    stride=3,
    imgsz=640,
    conf=0.35,
    device=None,
    progress_cb=None
):
    ensure_dirs(out_dir)
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    model = YOLO('yolov8n.pt')
    if device:
        try: model.to(device)
        except Exception: pass

    byte_tracker = sv.ByteTrack()
    box_annotator = sv.BoundingBoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    hsv_masks, cap_v_thr, min_black_ratio, require_both = load_uniforms(uniforms_path)
    fsm_map = {t['id']: TableState(table_id=t['id']) for t in zones}

    writer = None
    if render_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_path = os.path.join(out_dir, 'video_out', f"{video_name}_out.mp4")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H))
    else:
        out_path = ""

    events_rows = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok: break
        ts = frame_idx / fps
        frame_idx += 1
        if stride > 1 and frame_idx % stride != 0:
            if progress_cb and total_frames:
                pct = min(99, int(100 * frame_idx / total_frames))
                progress_cb(pct)
            continue

        res = model(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
        det = sv.Detections.from_ultralytics(res)
        mask = (det.class_id == 0) & (det.confidence >= conf)
        det = det[mask]

        tracked = byte_tracker.update_with_detections(det)

        boxes_np = np.asarray(getattr(tracked, "xyxy", np.empty((0,4))))
        tids_raw = getattr(tracked, "tracker_id", None)
        if tids_raw is None: tids = [None]*len(boxes_np)
        else:
            tids = list(tids_raw) + [None]*max(0, len(boxes_np)-len(tids_raw))
            tids = tids[:len(boxes_np)]

        id_map = {}
        for i, (box, tid_val) in enumerate(zip(boxes_np, tids)):
            tid = i
            try:
                if tid_val is not None and not (isinstance(tid_val, float) and np.isnan(tid_val)):
                    tid = int(tid_val)
            except Exception:
                pass
            is_emp, emp_det = is_employee_strict(frame, box, hsv_masks, cap_v_thr, min_black_ratio, require_both=require_both)
            id_map[tid] = (box, is_emp, emp_det)

        for t in zones:
            poly = t['polygon']; tid = t['id']
            guest_present = False; employee_near = False
            poly_shape = Polygon(poly)
            for pid, (box, is_emp, emp_det) in id_map.items():
                x1, y1, x2, y2 = [int(v) for v in box]
                cx = (x1 + x2) // 2; cy = (y1 + y2) // 2
                if poly_shape.contains(Point(cx, cy)):
                    if is_emp: employee_near = True
                    else: guest_present = True
            st = fsm_map[tid]
            st.update(os.path.basename(video_path), ts, guest_present, employee_near)
            for ev in st.events[-6:]:
                if abs(ev.ts - ts) < 1e-6:
                    events_rows.append({'video': ev.video,'table_id': ev.table_id,'ts_sec': round(ev.ts, 3),'event': ev.type, **ev.details})

        if progress_cb and total_frames and frame_idx % 10 == 0:
            pct = min(99, int(100 * frame_idx / total_frames))
            progress_cb(pct)

        if writer is not None:
            for t in zones:
                poly = np.array(t['polygon'], dtype=np.int32)
                cv2.polylines(frame, [poly], True, (0,0,255), 2)
                cx = int(np.mean(poly[:,0])); cy = int(np.mean(poly[:,1]))
                cv2.putText(frame, t['id'], (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2, cv2.LINE_AA)

            labels = []; boxes_list = []; tids_list = []; class_ids = []
            for pid, (box, is_emp, emp_det) in id_map.items():
                labels.append(f"#{pid} {'EMP' if is_emp else 'GUEST'}")
                boxes_list.append(box); tids_list.append(int(pid)); class_ids.append(1 if is_emp else 0)
            if boxes_list:
                boxes_np2 = np.asarray(boxes_list, dtype=float)
                dets = sv.Detections(xyxy=boxes_np2, class_id=np.asarray(class_ids, dtype=int), tracker_id=np.asarray(tids_list, dtype=int))
                frame = box_annotator.annotate(frame, dets)
                frame = label_annotator.annotate(frame, dets, labels=labels)
            writer.write(frame)

    cap.release()
    if writer is not None: writer.release()

    events_csv = os.path.join(out_dir, 'events', f'{video_name}_events.csv')
    df = pd.DataFrame(events_rows).sort_values(['ts_sec', 'table_id']) if events_rows else pd.DataFrame(columns=['video','table_id','ts_sec','event'])
    df.to_csv(events_csv, index=False, encoding='utf-8')
    return {'events_csv': events_csv, 'video_out': out_path}