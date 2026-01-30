# limit the number of cpus used by high performance libraries
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from ultralytics import YOLO
import cv2
import numpy as np
import argparse
import shutil
import time
from pathlib import Path
from collections import defaultdict
import torch
import json
from gate_fsm import GateFSM, TrackState


def draw_gate_region(im0, polygon, color, thickness):
    pts = np.array(polygon, np.int32)
    pts = pts.reshape((-1, 1, 2))
    cv2.polylines(im0, [pts], True, color, thickness)


def get_gate_state(frame, polygon_coords):
    """
    水平边缘检测方案，优化了透明门翼识别
    """
    x_coords = [p[0] for p in polygon_coords]
    y_coords = [p[1] for p in polygon_coords]
    x1, y1, x2, y2 = int(min(x_coords)), int(min(y_coords)), int(max(x_coords)), int(max(y_coords))
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0: return False, [], (0, 0)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    edges = cv2.Canny(gray, 30, 80)

    # 霍夫检测：针对透明横杠参数进行微调
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=40, maxLineGap=100)
    gate_is_open = True
    h_lines = []
    if lines is not None:
        for line in lines:
            lx1, ly1, lx2, ly2 = line[0]
            angle = np.abs(np.arctan2(ly2 - ly1, lx2 - lx1) * 180 / np.pi)
            if (angle < 20 or angle > 160) and ly1 > (y2 - y1) * 0.3:
                h_lines.append((lx1, ly1, lx2, ly2))
        if len(h_lines) >= 3:  # 降低判定阈值提升灵敏度
            gate_is_open = False
    return gate_is_open, h_lines, (x1, y1)


class ByteTrackTracker:
    def __init__(self):
        self.track_history = defaultdict(lambda: [])

    def update(self, results):
        outputs = []
        if results[0].boxes is not None and hasattr(results[0].boxes, 'id'):
            boxes = results[0].boxes
            for box_idx in range(len(boxes)):
                box = boxes[box_idx]
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                track_id = int(box.id[0].item()) if box.id is not None else -1
                conf = float(box.conf[0].item())
                cls = int(box.cls[0].item())
                outputs.append([x1, y1, x2, y2, track_id, conf, cls])
        return outputs


def detect(opt):
    out, source = opt.output, opt.source
    model = YOLO(opt.yolo_weights)
    tracker = ByteTrackTracker()
    test_polygon = [(735, 400), (1140, 400), (1140, 1050), (735, 1050)]
    gate_fsm = GateFSM(gate_id="gate_001", polygon_coords=test_polygon)

    # 关键点：确保输出目录无论如何都会创建
    output_dir = Path(out)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(int(source) if source == '0' else source)
    if not cap.isOpened(): return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 计算画面总面积用于占比计算
    total_area = w * h

    vid_writer = None
    if opt.save_vid:
        save_path = str(output_dir / f"result_{Path(source).stem}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        vid_writer = cv2.VideoWriter(save_path, fourcc, fps, (w, h))
        print(f"Saving video to: {save_path}")

    frame_idx = 0
    gate_state_history = []

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1

        raw_gate_open, h_lines, (off_x, off_y) = get_gate_state(frame, test_polygon)
        gate_state_history.append(raw_gate_open)
        if len(gate_state_history) > 5: gate_state_history.pop(0)
        gate_is_open = sum(gate_state_history) > (len(gate_state_history) / 2)

        results = model.track(frame, conf=opt.conf_thres, iou=opt.iou_thres, persist=True, verbose=False)
        outputs = tracker.update(results)

        annotated_frame = frame.copy()
        draw_gate_region(annotated_frame, test_polygon, (255, 255, 0), 2)

        for lx1, ly1, lx2, ly2 in h_lines:
            cv2.line(annotated_frame, (lx1 + off_x, ly1 + off_y), (lx2 + off_x, ly2 + off_y), (255, 255, 0), 3)

        current_tracks = []
        for x1, y1, x2, y2, tid, conf, cls in outputs:
            # --- 新增逻辑：计算人头占比并设置颜色 ---
            bbox_area = (x2 - x1) * (y2 - y1)
            ratio = bbox_area / total_area

            # 如果占比大于阈值则为绿色(0,255,0)，否则为红色(0,0,255)
            box_color = (0, 255, 0) if ratio >= opt.head_ratio_thres else (0, 0, 255)

            cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 2)
            cv2.putText(annotated_frame, f"ID:{tid} R:{ratio:.4f}", (int(x1), int(y1) - 10), 0, 0.6, box_color, 2)
            # ------------------------------------

            current_tracks.append(
                TrackState(track_id=tid, centroid=((x1 + x2) / 2, (y1 + y2) / 2), bbox=(x1, y1, x2, y2)))

        gate_fsm.update(current_tracks, frame_idx, frame_idx / fps)

        state_color = (0, 255, 0) if gate_fsm.state == "IDLE" else (0, 0, 255)
        cv2.putText(annotated_frame, f"FSM: {gate_fsm.state}", (20, 40), 0, 0.8, state_color, 2)
        cv2.putText(annotated_frame, f"Gate: {'OPEN' if gate_is_open else 'CLOSED'}", (20, 80), 0, 0.8, (255, 255, 0),
                    2)

        if opt.show_vid:
            cv2.imshow('Detection', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

        if vid_writer:
            vid_writer.write(annotated_frame)

    cap.release()
    if vid_writer: vid_writer.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--yolo_weights', type=str, default='best.pt')
    parser.add_argument('--source', type=str, default='0')
    parser.add_argument('--output', type=str, default='my_results')
    parser.add_argument('--imgsz', type=int, nargs='+', default=[640])
    parser.add_argument('--conf-thres', type=float, default=0.4)
    parser.add_argument('--iou-thres', type=float, default=0.5)
    # 新增参数：占比阈值，默认设为 0.05
    parser.add_argument('--head-ratio-thres', type=float, default=0.005)
    parser.add_argument('--show-vid', action='store_true')
    parser.add_argument('--save-vid', action='store_true')
    parser.add_argument('--evaluate', action='store_true')
    detect(parser.parse_args())