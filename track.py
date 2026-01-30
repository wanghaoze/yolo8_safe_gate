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
    """绘制闸机ROI区域"""
    pts = np.array(polygon, np.int32)
    pts = pts.reshape((-1, 1, 2))
    cv2.polylines(im0, [pts], True, color, thickness)


def get_gate_state(frame, polygon_coords):
    """
    改进版: 基于水平/横向边缘检测识别闸机开关状态
    """
    x_coords = [p[0] for p in polygon_coords]
    y_coords = [p[1] for p in polygon_coords]
    x1, y1, x2, y2 = int(min(x_coords)), int(min(y_coords)), int(max(x_coords)), int(max(y_coords))
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0: return False, [], (0, 0)

    # 图像增强与边缘提取
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    edges = cv2.Canny(gray, 30, 80)

    # 霍夫直线检测 (针对横杠优化参数)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=20, minLineLength=30, maxLineGap=20)
    gate_is_open = True
    horizontal_lines = []

    if lines is not None:
        for line in lines:
            lx1, ly1, lx2, ly2 = line[0]
            angle = np.abs(np.arctan2(ly2 - ly1, lx2 - lx1) * 180 / np.pi)
            # 筛选水平线 (夹角 < 20度) 并排除ROI顶部的干扰
            if (angle < 20 or angle > 160) and ly1 > (y2 - y1) * 0.3:
                horizontal_lines.append((lx1, ly1, lx2, ly2))

        # 检测到至少一根横向边缘则认为门关着
        if len(horizontal_lines) >= 1:
            gate_is_open = False
    return gate_is_open, horizontal_lines, (x1, y1)


class Tracker:
    """利用YOLOv8内置追踪获取结果"""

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
    out, source, weights = opt.output, opt.source, opt.yolo_weights
    show_vid, save_vid = opt.show_vid, opt.save_vid

    # 初始化模型与追踪
    model = YOLO(weights)
    tracker = Tracker()

    # 初始化 GateFSM
    test_polygon = [(735, 400), (1140, 400), (1140, 1050), (735, 1050)]
    gate_fsm = GateFSM(gate_id="gate_001", polygon_coords=test_polygon)
    all_events = []

    if not os.path.exists(out): os.makedirs(out)

    cap = cv2.VideoCapture(int(source) if source == '0' else source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    vid_writer = None
    if save_vid:
        save_path = str(Path(out) / Path(source).name)
        if not save_path.endswith('.mp4'): save_path += '.mp4'
        vid_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1

        # 1. 识别门开关状态
        gate_is_open, h_lines, (off_x, off_y) = get_gate_state(frame, test_polygon)

        # 2. 目标检测与追踪 (YOLOv8 内置追踪)
        results = model.track(frame, conf=opt.conf_thres, iou=opt.iou_thres, persist=True, verbose=False)
        outputs = tracker.update(results)

        im0 = frame.copy()
        draw_gate_region(im0, test_polygon, (255, 255, 0), 2)

        # 3. 高亮显示识别到的透明门横杠边缘
        for lx1, ly1, lx2, ly2 in h_lines:
            cv2.line(im0, (lx1 + off_x, ly1 + off_y), (lx2 + off_x, ly2 + off_y), (255, 255, 0), 4)

        # 4. 转换并更新追踪状态
        current_tracks = []
        for output in outputs:
            x1, y1, x2, y2, tid, conf, cls = output
            cv2.rectangle(im0, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(im0, f"ID:{tid}", (int(x1), int(y1) - 5), 0, 0.6, (0, 255, 0), 2)

            c_x, c_y = (x1 + x2) / 2, (y1 + y2) / 2
            current_tracks.append(TrackState(track_id=tid, centroid=(c_x, c_y), bbox=(x1, y1, x2, y2)))

        # 5. 更新状态机逻辑
        current_time = frame_idx / fps
        gate_fsm.update(current_tracks, frame_idx, current_time)

        # 实时显示信息
        debug = gate_fsm.get_debug_info()
        cv2.putText(im0, f"Gate: {'OPEN' if gate_is_open else 'CLOSED'}", (20, 40), 0, 0.8, (255, 255, 0), 2)
        cv2.putText(im0, f"Inside: {debug['inside_ids']}", (20, 80), 0, 0.7, (0, 255, 0), 2)

        if show_vid:
            cv2.imshow('Gate Tailgating Detection', im0)
            if cv2.waitKey(1) == ord('q'): break

        if vid_writer:
            vid_writer.write(im0)

    cap.release()
    if vid_writer: vid_writer.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--yolo_weights', type=str, default='yolov8s.pt')
    parser.add_argument('--source', type=str, default='0')
    parser.add_argument('--output', type=str, default='inference/output')
    parser.add_argument('--conf-thres', type=float, default=0.4)
    parser.add_argument('--iou-thres', type=float, default=0.5)
    parser.add_argument('--show-vid', action='store_true')
    parser.add_argument('--save-vid', action='store_true')
    opt = parser.parse_args()
    detect(opt)