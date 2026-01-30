import cv2
import os


def save_first_frame(video_path, output_image_path):
    # 1. 加载视频文件
    video = cv2.VideoCapture(video_path)

    # 检查视频是否成功打开
    if not video.isOpened():
        print("错误：无法打开视频文件。")
        return

    # 2. 读取第一帧
    # read() 返回一个布尔值 (success) 和 图像矩阵 (frame)
    success, frame = video.read()

    if success:
        # 3. 保存图像
        cv2.imwrite(output_image_path, frame)
        print(f"成功！第一帧已保存至: {output_image_path}")
    else:
        print("错误：未能读取到视频帧。")

    # 4. 释放资源
    video.release()


# 使用示例
if __name__ == "__main__":
    video_file = "俯视尾随.mp4"  # 你的视频文件名
    output_file = "first_frame.jpg"  # 输出图片文件名

    save_first_frame(video_file, output_file)