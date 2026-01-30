import cv2
import numpy as np

# ======================
# 配置
# ======================
input_video = "俯视尾随（3人）.mp4"     # 原视频路径
output_video = "俯视尾随（3人）_rectangle.mp4"   # 输出视频路径

# Test polygon (根据你的视频分辨率自行调整)
test_polygon = [(735, 400), (1140, 400), (1140, 1050), (735, 1050)]

# ======================
# 打开视频
# ======================
cap = cv2.VideoCapture(input_video)
if not cap.isOpened():
    raise RuntimeError("无法打开视频")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# ======================
# 视频写入器
# ======================
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# 多边形格式转换
polygon_np = np.array(test_polygon, dtype=np.int32).reshape((-1, 1, 2))

# ======================
# 逐帧处理
# ======================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 画多边形（红色，线宽 2）
    cv2.polylines(
        frame,
        [polygon_np],
        isClosed=True,
        color=(0, 0, 255),  # BGR -> 红色
        thickness=2
    )

    # 如果你想填充半透明区域，可以用下面这段（可选）
    # overlay = frame.copy()
    # cv2.fillPoly(overlay, [polygon_np], color=(0, 0, 255))
    # alpha = 0.3
    # frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    writer.write(frame)

# ======================
# 释放资源
# ======================
cap.release()
writer.release()

print("处理完成，输出视频：", output_video)
