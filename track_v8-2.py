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
    """Draw polygon region on frame"""
    pts = np.array(polygon, np.int32)
    pts = pts.reshape((-1, 1, 2))
    cv2.polylines(im0, [pts], True, color, thickness)


def get_gate_state(frame, polygon_coords):
    """
    方案 2 改进版: 基于水平边缘检测识别闸机开关状态
    针对透明门翼的上/下边缘进行锁定
    """
    # 1. 提取矩形区域 (ROI)
    x_coords = [p[0] for p in polygon_coords]
    y_coords = [p[1] for p in polygon_coords]
    x1, y1, x2, y2 = int(min(x_coords)), int(min(y_coords)), int(max(x_coords)), int(max(y_coords))

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        return False, [], (0, 0)

    # 2. 增强对比度并提取边缘
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # 使用自适应均衡化增强透明边缘
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # 降低阈值以捕捉弱边缘
    edges = cv2.Canny(gray, 30, 80)

    # 3. 霍夫直线检测 (调整参数以适应横杠)
    # threshold: 累加器阈值调低; minLineLength: 横杠通常较长
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=140, minLineLength=50, maxLineGap=500)

    gate_is_open = True
    horizontal_lines = []

    if lines is not None:
        for line in lines:
            lx1, ly1, lx2, ly2 = line[0]
            # 4. 角度筛选：计算与水平线的夹角 (0度附近)
            angle = np.abs(np.arctan2(ly2 - ly1, lx2 - lx1) * 180 / np.pi)

            # 筛选水平方向的线 (允许正负20度偏差)
            if angle < 20 or angle > 160:
                # 额外空间约束：通常门翼横杠出现在 ROI 的中段或下段，排除顶部的天花板干扰
                roi_h = y2 - y1
                if ly1 > roi_h * 0.3:
                    horizontal_lines.append((lx1, ly1, lx2, ly2))

        # 判定逻辑：如果检测到显著的水平横线，判定为闸机关闭
        if len(horizontal_lines) >= 4:
            gate_is_open = False

    return gate_is_open, horizontal_lines, (x1, y1)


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
                self.track_history[track_id].append((float(x1), float(y1), float(x2), float(y2)))
        return outputs


def detect(opt):
    out, source = opt.output, opt.source
    yolo_weights, imgsz = opt.yolo_weights, opt.imgsz[0]
    conf_thres, iou_thres = opt.conf_thres, opt.iou_thres
    show_vid, save_vid = opt.show_vid, opt.save_vid

    webcam = source == '0' or source.startswith(('rtsp', 'http'))
    model = YOLO(yolo_weights)
    tracker = ByteTrackTracker()

    # 闸机区域
    test_polygon = [(735, 400), (1140, 400), (1140, 1050), (735, 1050)]
    gate_fsm = GateFSM(gate_id="gate_001", polygon_coords=test_polygon)

    if not opt.evaluate:
        if os.path.exists(out): shutil.rmtree(out)
        os.makedirs(out)

    cap = cv2.VideoCapture(int(source) if source == '0' else source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    vid_writer = None
    if save_vid:
        save_path = str(Path(out) / Path(source).name)
        vid_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1

        # 1. 识别透明门边缘
        gate_is_open, v_lines, (off_x, off_y) = get_gate_state(frame, test_polygon)

        # 2. AI 跟踪 (使用人头检测提升紧凑场景精度)
        results = model.track(frame, conf=conf_thres, iou=iou_thres, persist=True, verbose=False)
        outputs = tracker.update(results)

        annotated_frame = frame.copy()
        draw_gate_region(annotated_frame, test_polygon, color=(255, 255, 0), thickness=2)

        # 3. 高亮透明门边缘 (仅绘制筛选后的核心边缘)
        for lx1, ly1, lx2, ly2 in v_lines:
            # 使用青色高亮，厚度增加以突出显示
            cv2.line(annotated_frame, (lx1 + off_x, ly1 + off_y), (lx2 + off_x, ly2 + off_y), (255, 255, 0), 4)

        current_tracks = []
        for output in outputs:
            x1, y1, x2, y2, track_id, conf, cls = output
            if track_id >= 0:
                cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                c_x, c_y = (x1 + x2) / 2, (y1 + y2) / 2
                current_tracks.append(TrackState(track_id=int(track_id), centroid=(float(c_x), float(c_y)),
                                                 bbox=(float(x1), float(y1), float(x2), float(y2)),
                                                 confidence=float(conf)))

        # 4. 状态更新与可视化
        current_time = frame_idx / fps
        gate_fsm.update(current_tracks, frame_idx, current_time)
        debug_info = gate_fsm.get_debug_info()

        # UI 绘制
        state_color = (0, 255, 0) if gate_fsm.state == "IDLE" else (0, 0, 255)
        cv2.putText(annotated_frame, f"System: {gate_fsm.state}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, state_color,
                    2)

        gate_txt = "Gate: OPEN" if gate_is_open else "Gate: CLOSED"
        cv2.putText(annotated_frame, gate_txt, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.putText(annotated_frame, f"Gate Edges: {len(v_lines)}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2)
        cv2.putText(annotated_frame, f"Inside: {debug_info['inside_ids']}", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 2)

        if show_vid:
            cv2.imshow('Tailgating Detection', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        if save_vid and vid_writer is not None: vid_writer.write(annotated_frame)

    cap.release()
    if vid_writer is not None: vid_writer.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='YOLOv8 + ByteTrack Tailgating Detection')
    parser.add_argument('--yolo_weights', type=str, default='yolov8s.pt', help='YOLOv8 model path')
    parser.add_argument('--source', type=str, default='0', help='video source (0 for webcam, file path, or URL)')
    parser.add_argument('--output', type=str, default='inference/output', help='output folder')
    parser.add_argument('--imgsz', type=int, nargs='+', default=[640], help='inference image size')
    parser.add_argument('--conf-thres', type=float, default=0.4, help='object confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.5, help='IOU threshold for NMS')
    parser.add_argument('--device', type=str, default='', help='CUDA device (e.g., 0,1,2,3 or cpu)')
    parser.add_argument('--show-vid', action='store_true', help='display results')
    parser.add_argument('--save-vid', action='store_true', help='save output video')
    parser.add_argument('--save-txt', action='store_true', help='save MOT format results')
    parser.add_argument('--evaluate', action='store_true', help='evaluation mode')

    opt = parser.parse_args()
    with torch.no_grad(): detect(opt)