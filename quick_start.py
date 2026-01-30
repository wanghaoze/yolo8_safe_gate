#!/usr/bin/env python
"""
YOLOv8 + ByteTrack 快速启动脚本
支持常见用例的命令行工具
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_command(cmd):
    """执行命令"""
    print(f"\n▶ 执行: {' '.join(cmd)}\n")
    result = subprocess.run(cmd)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(
        description='YOLOv8 + ByteTrack 快速启动工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
快速用例:
  # 处理视频文件并保存结果
  python quick_start.py video.mp4

  # 实时摄像头处理
  python quick_start.py --webcam

  # 高精度模式
  python quick_start.py video.mp4 --precision high

  # 高速模式
  python quick_start.py video.mp4 --precision fast

  # 自定义参数
  python quick_start.py video.mp4 --yolo yolov8m.pt --conf 0.5 --show
        '''
    )
    
    parser.add_argument('source', nargs='?', default='0', help='视频文件路径或 0 (默认摄像头)')
    parser.add_argument('--webcam', action='store_true', help='使用摄像头输入')
    parser.add_argument('--precision', choices=['fast', 'balanced', 'high'], default='balanced',
                       help='精度/速度平衡')
    parser.add_argument('--yolo', type=str, default='yolov8s.pt', help='YOLOv8 模型')
    parser.add_argument('--conf', type=float, help='检测置信度阈值')
    parser.add_argument('--iou', type=float, help='NMS IOU 阈值')
    parser.add_argument('--output', type=str, default='inference/output', help='输出文件夹')
    parser.add_argument('--show', action='store_true', help='显示实时结果')
    parser.add_argument('--no-save', action='store_true', help='不保存输出视频')
    parser.add_argument('--txt', action='store_true', help='保存 MOT 格式结果')
    parser.add_argument('--device', type=str, help='CUDA 设备 (0,1,2,3 或 cpu)')
    
    args = parser.parse_args()
    
    # 确定输入源
    source = '0' if args.webcam else args.source
    
    # 根据精度预设配置参数
    precision_configs = {
        'fast': {
            'yolo': 'yolov8n.pt',
            'conf': 0.35,
            'iou': 0.55,
            'imgsz': 480
        },
        'balanced': {
            'yolo': 'yolov8s.pt',
            'conf': 0.4,
            'iou': 0.5,
            'imgsz': 640
        },
        'high': {
            'yolo': 'yolov8m.pt',
            'conf': 0.45,
            'iou': 0.45,
            'imgsz': 800
        }
    }
    
    config = precision_configs[args.precision].copy()
    
    # 用户参数覆盖预设
    if args.yolo:
        config['yolo'] = args.yolo
    if args.conf is not None:
        config['conf'] = args.conf
    if args.iou is not None:
        config['iou'] = args.iou
    
    # 构建命令
    cmd = [
        sys.executable, 'track_v8.py',
        '--source', source,
        '--yolo_weights', config['yolo'],
        '--conf-thres', str(config['conf']),
        '--iou-thres', str(config['iou']),
        '--imgsz', str(config['imgsz']),
        '--output', args.output,
    ]
    
    if args.show or args.webcam:
        cmd.append('--show-vid')
    
    if not args.no_save:
        cmd.append('--save-vid')
    
    if args.txt:
        cmd.append('--save-txt')
    
    if args.device:
        cmd.extend(['--device', args.device])
    
    # 显示配置信息
    print("=" * 60)
    print("YOLOv8 + ByteTrack 尾随检测系统")
    print("=" * 60)
    print(f"📹 输入源: {source}")
    print(f"🎯 检测模型: {config['yolo']}")
    print(f"⚡ 精度模式: {args.precision}")
    print(f"📊 置信度: {config['conf']}")
    print(f"🔲 IOU阈值: {config['iou']}")
    print(f"📏 图像尺寸: {config['imgsz']}")
    print(f"💾 输出文件夹: {args.output}")
    if args.show:
        print("👁️ 实时显示: 启用")
    if not args.no_save:
        print("🎬 保存视频: 启用")
    if args.txt:
        print("📝 MOT格式: 启用")
    print("=" * 60)
    
    # 执行
    return run_command(cmd)


if __name__ == '__main__':
    sys.exit(main())
