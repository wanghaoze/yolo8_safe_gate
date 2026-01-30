#!/usr/bin/env python
"""
YOLOv8 + ByteTrack 使用示例
展示各种典型用例和高级配置
"""

import subprocess
import sys
from pathlib import Path


def run_example(description, cmd):
    """运行示例"""
    print("\n" + "=" * 70)
    print(f"📚 {description}")
    print("=" * 70)
    print(f"命令: {' '.join(cmd)}")
    print("-" * 70)
    response = input("按 Enter 执行，按 Q 跳过... ").strip().lower()
    if response != 'q':
        subprocess.run(cmd)
    print()


def main():
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║         YOLOv8 + ByteTrack 尾随检测系统 - 使用示例                     ║
╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    print("选择要运行的示例:\n")
    
    examples = {
        '1': ('基础用法 - 处理本地视频', [
            sys.executable, 'track_v8.py',
            '--source', '俯视尾随（3人）.mp4',
            '--yolo_weights', 'yolov8s.pt',
            '--save-vid',
            '--output', 'inference/output'
        ]),
        
        '2': ('实时摄像头处理', [
            sys.executable, 'track_v8.py',
            '--source', '0',
            '--show-vid',
            '--yolo_weights', 'yolov8s.pt'
        ]),
        
        '3': ('高精度模式 (缓慢但准确)', [
            sys.executable, 'track_v8.py',
            '--source', '俯视尾随（3人）.mp4',
            '--yolo_weights', 'yolov8m.pt',
            '--imgsz', '800',
            '--conf-thres', '0.45',
            '--iou-thres', '0.45',
            '--save-vid'
        ]),
        
        '4': ('高速模式 (快速但可能不够准确)', [
            sys.executable, 'track_v8.py',
            '--source', '俯视尾随（3人）.mp4',
            '--yolo_weights', 'yolov8n.pt',
            '--imgsz', '480',
            '--conf-thres', '0.35',
            '--save-vid'
        ]),
        
        '5': ('多人密集场景', [
            sys.executable, 'track_v8.py',
            '--source', '俯视尾随（3人）.mp4',
            '--yolo_weights', 'yolov8m.pt',
            '--conf-thres', '0.35',
            '--iou-thres', '0.4',
            '--imgsz', '800',
            '--save-vid',
            '--save-txt'
        ]),
        
        '6': ('保存完整结果 (视频+JSON+TXT)', [
            sys.executable, 'track_v8.py',
            '--source', '俯视尾随（3人）.mp4',
            '--yolo_weights', 'yolov8s.pt',
            '--save-vid',
            '--save-txt',
            '--output', 'inference/output'
        ]),
        
        '7': ('显示实时结果', [
            sys.executable, 'track_v8.py',
            '--source', '俯视尾随（3人）.mp4',
            '--show-vid',
            '--yolo_weights', 'yolov8s.pt'
        ]),
        
        '8': ('快速启动 (推荐用法)', [
            sys.executable, 'quick_start.py',
            '俯视尾随（3人）.mp4',
            '--precision', 'balanced',
            '--show'
        ]),
        
        '9': ('快速启动 - 摄像头', [
            sys.executable, 'quick_start.py',
            '--webcam',
            '--precision', 'balanced'
        ]),
        
        '10': ('快速启动 - 高精度', [
            sys.executable, 'quick_start.py',
            '俯视尾随（3人）.mp4',
            '--precision', 'high'
        ]),
        
        '11': ('快速启动 - 高速', [
            sys.executable, 'quick_start.py',
            '俯视尾随（3人）.mp4',
            '--precision', 'fast'
        ]),
        
        '12': ('调整检测阈值 (减少误检)', [
            sys.executable, 'track_v8.py',
            '--source', '俯视尾随（3人）.mp4',
            '--conf-thres', '0.5',
            '--iou-thres', '0.6',
            '--save-vid'
        ]),
        
        '13': ('使用不同的 YOLOv8 模型', [
            sys.executable, 'track_v8.py',
            '--source', '俯视尾随（3人）.mp4',
            '--yolo_weights', 'yolov8x.pt',
            '--save-vid'
        ]),
    }
    
    for num, (desc, _) in examples.items():
        print(f"  {num}. {desc}")
    
    print(f"  {'Q' if len(examples) == 0 else str(len(examples)+1)}. 退出\n")
    
    choice = input("请选择 (1-13): ").strip()
    
    if choice.lower() == 'q' or choice == '14':
        print("退出")
        return 0
    
    if choice not in examples:
        print("无效选择")
        return 1
    
    description, cmd = examples[choice]
    run_example(description, cmd)
    
    return 0


def print_quick_reference():
    """打印快速参考"""
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║                          快速参考表                                   ║
╚══════════════════════════════════════════════════════════════════════╝

【最常用命令】
  # 处理视频
  python track_v8.py --source video.mp4 --save-vid

  # 实时摄像头
  python track_v8.py --source 0 --show-vid

  # 快速启动 (推荐)
  python quick_start.py video.mp4 --precision balanced

【模型选择】
  yolov8n.pt   ⚡⚡⚡ 最快 (nano - 纳米版)
  yolov8s.pt   ⚡⚡  快速 (small - 推荐) ⭐
  yolov8m.pt   ⚡   平衡 (medium)
  yolov8l.pt   ☆   精准 (large)
  yolov8x.pt   ☆☆  最精准 (xlarge)

【精度/速度模式】
  快速模式:    yolov8n.pt --imgsz 480 --conf 0.35
  平衡模式:    yolov8s.pt --imgsz 640 --conf 0.4  ⭐
  高精度:      yolov8m.pt --imgsz 800 --conf 0.45

【常用参数】
  --source           输入视频/摄像头 (0 为默认摄像头)
  --yolo_weights     YOLOv8 模型路径
  --conf-thres       检测置信度 (0.0-1.0)，默认 0.4
  --iou-thres        NMS IOU 阈值 (0.0-1.0)，默认 0.5
  --imgsz            推理图像尺寸，默认 640
  --show-vid         显示实时结果
  --save-vid         保存输出视频
  --save-txt         保存 MOT 格式结果
  --output           输出文件夹，默认 inference/output

【故障排除】
  检测效果差         → 降低 --conf-thres，增加 --imgsz
  跟踪 ID 跳变       → 降低 --iou-thres，提高 --conf-thres
  处理速度慢         → 使用 yolov8n，降低 --imgsz
  误检太多           → 提高 --conf-thres 和 --iou-thres

【输出文件】
  video.mp4                    处理后的视频
  tailgating_events.json       检测到的尾随事件
  video.txt                    MOT 格式跟踪结果

【更多帮助】
  python track_v8.py --help
  python quick_start.py --help
    """)


if __name__ == '__main__':
    try:
        # print_quick_reference()  # 可选：打印快速参考
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\n中止执行")
        sys.exit(1)
