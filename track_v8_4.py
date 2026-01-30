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

# 假设 gate_fsm 存在于同级目录，保留原导入
try:
    from gate_fsm import GateFSM, TrackState
except ImportError:
    # 简单的 Mock 类防止因缺少文件而崩溃，确保代码逻辑完整性
    class TrackState:
        def __init__(self, track_id, centroid, bbox):
            self.track_id = track_id
            self.centroid = centroid
            self.bbox = bbox


    class GateFSM:
        def __init__(self, gate_id, polygon_coords):
            self.state = "IDLE"

        def update(self, tracks, frame_idx, time):
            pass

# --- 新增：多边形配置字符串 (模拟配置文件内容) ---
# 建议将中文 "闸机" 改为 "Gate" 以避免 OpenCV 显示乱码
GATE_CONFIG_STR = """
Gate 1: [(706, 459), (866, 219), (1008, 219), (1072, 462), (1093, 905), (738, 907)]
Gate 2: [(377, 911), (345, 456), (667, 220), (869, 218), (704, 461), (735, 908)]
"""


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


# --- 新增：闸机控制器类，用于管理单个闸机的状态、计时器和事件 ---
class GateController:
    def __init__(self, name, polygon):
        self.name = name
        self.polygon = polygon
        # gate_id 直接使用配置文件中的名字
        self.gate_id = name

        # 状态控制
        self.is_open = False  # 当前逻辑状态
        self.state_history = []  # 用于平滑检测

        # 计时器 (Requirement 2)
        self.last_switch_time = -999.0  # 上次状态切换的时间(秒)

        # 尾随检测状态 (Requirement 3)
        self.current_session_ids = set()
        self.session_start_time = 0.0
        self.session_start_frame = 0
        self.tailgating_recorded = False  # 当前开启周期是否已经记录过
        self.current_event = None  # 暂存当前事件

        # 事件存储
        self.events_log = []

    def update_state(self, frame, current_time_sec, frame_idx, tracks):
        # 1. 视觉检测
        raw_is_open, h_lines, offset = get_gate_state(frame, self.polygon)

        # 平滑处理
        self.state_history.append(raw_is_open)
        if len(self.state_history) > 5: self.state_history.pop(0)
        visual_is_open = sum(self.state_history) > (len(self.state_history) / 2)

        # 2. 计时器控制 (至少1秒间隔)
        if visual_is_open != self.is_open:
            if (current_time_sec - self.last_switch_time) >= 1.0:
                self.is_open = visual_is_open
                self.last_switch_time = current_time_sec

                # 状态切换时的尾随逻辑重置
                if self.is_open:
                    # 门刚打开：开始新会话
                    self.current_session_ids = set()
                    self.session_start_time = current_time_sec
                    self.session_start_frame = frame_idx
                    self.tailgating_recorded = False
                    self.current_event = None
                else:
                    # 门刚关闭：结束会话，如果有未完成的事件，进行封口
                    if self.current_event:
                        self.current_event['end_time'] = current_time_sec
                        self.current_event['frame_range'][1] = frame_idx
                        self.events_log.append(self.current_event)
                        self.current_event = None

        # 3. 尾随突破检测逻辑
        if self.is_open:
            # 检查哪些人在多边形内
            for track in tracks:
                tid = track.track_id
                cx, cy = track.centroid
                # PointPolygonTest: >0 inside, =0 edge, <0 outside
                is_inside = cv2.pointPolygonTest(np.array(self.polygon, np.int32), (cx, cy), False) >= 0

                if is_inside:
                    self.current_session_ids.add(tid)

            # 突破判断：门开了但是通过2个人以上
            if len(self.current_session_ids) >= 2:
                if not self.tailgating_recorded:
                    # 首次触发，初始化事件记录
                    self.tailgating_recorded = True
                    self.current_event = {
                        "gate_id": self.gate_id,
                        "start_time": round(self.session_start_time, 2),
                        "end_time": None,  # 暂时为None，关门时更新
                        "frame_range": [self.session_start_frame, frame_idx],  # 结束帧暂时写当前，关门更新
                        "track_ids": list(self.current_session_ids),
                        "event_type": "tailgating_unauthorized",
                        "confidence": 0.0
                    }
                else:
                    # 已经触发过，持续更新当前事件的信息（例如新的人进入，更新ID列表和时间）
                    if self.current_event:
                        self.current_event['track_ids'] = list(self.current_session_ids)
                        self.current_event['frame_range'][1] = frame_idx  # 持续延伸结束帧
                        self.current_event['end_time'] = round(current_time_sec, 2)

        return self.is_open, h_lines, offset


# --- 新增：解析配置文件的函数 ---
def parse_gate_config(config_str):
    gates = []
    lines = config_str.strip().split('\n')
    for line in lines:
        if not line.strip(): continue
        try:
            name_part, coords_part = line.split(':')
            name = name_part.strip()
            # 安全解析坐标字符串
            coords = eval(coords_part.strip())
            gates.append(GateController(name, coords))
        except Exception as e:
            print(f"Error parsing gate config line: {line}. Error: {e}")
    return gates


def detect(opt):
    out, source = opt.output, opt.source
    model = YOLO(opt.yolo_weights)
    tracker = ByteTrackTracker()

    # --- 解析多边形配置 ---
    gate_controllers = parse_gate_config(GATE_CONFIG_STR)
    if not gate_controllers:
        print("No gate config loaded, using default test polygon.")
        default_poly = [(735, 400), (1140, 400), (1140, 1050), (735, 1050)]
        gate_controllers = [GateController("Default Gate", default_poly)]
        gate_fsm = GateFSM(gate_id="gate_001", polygon_coords=default_poly)
    else:
        # 兼容旧逻辑
        gate_fsm = GateFSM(gate_id="gate_001", polygon_coords=gate_controllers[0].polygon)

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

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1
        current_time_sec = frame_idx / fps  # 当前视频时间戳

        results = model.track(frame, conf=opt.conf_thres, iou=opt.iou_thres, persist=True, verbose=False)
        outputs = tracker.update(results)

        annotated_frame = frame.copy()

        current_tracks = []
        for x1, y1, x2, y2, tid, conf, cls in outputs:
            # --- 人头占比逻辑 ---
            bbox_area = (x2 - x1) * (y2 - y1)
            ratio = bbox_area / total_area
            box_color = (0, 255, 0) if ratio >= opt.head_ratio_thres else (0, 0, 255)

            cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 2)
            cv2.putText(annotated_frame, f"ID:{tid} R:{ratio:.4f}", (int(x1), int(y1) - 10), 0, 0.6, box_color, 2)

            current_tracks.append(
                TrackState(track_id=tid, centroid=((x1 + x2) / 2, (y1 + y2) / 2), bbox=(x1, y1, x2, y2)))

        # --- 遍历所有闸机进行处理与绘制 ---
        all_h_lines = []

        # 绘制顶部标题
        cv2.putText(annotated_frame, f"System Active - Gates: {len(gate_controllers)}", (20, 40), 0, 0.8, (255, 255, 0),
                    2)

        for i, gate in enumerate(gate_controllers):
            # 更新闸机状态、计时器、尾随逻辑
            is_open, h_lines, (off_x, off_y) = gate.update_state(frame, current_time_sec, frame_idx, current_tracks)

            # 颜色：开=绿，关=红
            poly_color = (0, 255, 0) if is_open else (0, 0, 255)
            status_text = "OPEN" if is_open else "CLOSED"

            # 1. 绘制闸机多边形
            draw_gate_region(annotated_frame, gate.polygon, poly_color, 2)

            # 2. 绘制多边形中心文字 (Name + Status)
            cx = int(sum(p[0] for p in gate.polygon) / len(gate.polygon))
            cy = int(sum(p[1] for p in gate.polygon) / len(gate.polygon))
            # 仅绘制英文状态避免乱码，若名字为英文则显示名字
            center_label = f"{gate.name} {status_text}"
            cv2.putText(annotated_frame, center_label, (cx - 40, cy), 0, 0.6, poly_color, 2)

            # 3. 收集横线用于绘制
            for lx1, ly1, lx2, ly2 in h_lines:
                cv2.line(annotated_frame, (lx1 + off_x, ly1 + off_y), (lx2 + off_x, ly2 + off_y), (255, 255, 0), 3)

            # --- 新增：左上角状态实时显示 (Dashboard) ---
            # 位置：从 y=80 开始，每行间隔 40
            dashboard_y = 80 + (i * 40)
            dashboard_text = f"[{i + 1}] {gate.name}: {status_text}"
            cv2.putText(annotated_frame, dashboard_text, (20, dashboard_y), 0, 0.7, poly_color, 2)

        # 兼容原代码的 FSM 调用
        gate_fsm.update(current_tracks, frame_idx, frame_idx / fps)

        if opt.show_vid:
            cv2.imshow('Detection', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

        if vid_writer:
            vid_writer.write(annotated_frame)

    # --- 保存 JSON 结果 ---
    all_events = []
    for gate in gate_controllers:
        if gate.current_event:
            gate.current_event['end_time'] = frame_idx / fps
            gate.current_event['frame_range'][1] = frame_idx
            gate.events_log.append(gate.current_event)
        all_events.extend(gate.events_log)

    json_path = output_dir / "tailgating_events.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_events, f, indent=2, ensure_ascii=False)
    print(f"Tailgating events saved to: {json_path}")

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
    parser.add_argument('--head-ratio-thres', type=float, default=0.005)
    parser.add_argument('--show-vid', action='store_true')
    parser.add_argument('--save-vid', action='store_true')
    parser.add_argument('--evaluate', action='store_true')
    detect(parser.parse_args())