import cv2

# 全局变量
polygons = []  # 存储所有完成的多边形
current_points = []  # 存储当前正在绘制的多边形的顶点
temp_img = None  # 用于显示的图像缓存


def draw_callback(event, x, y, flags, param):
    global current_points, temp_img

    if event == cv2.EVENT_LBUTTONDOWN:
        # 左键点击：添加顶点
        current_points.append((x, y))
        print(f"添加点: ({x}, {y})")


def run_annotation(image_path):
    global current_points, polygons, temp_img

    img = cv2.imread(image_path)
    if img is None:
        print("错误：无法加载图像，请检查路径。")
        return

    window_name = "Image Annotator - Click to add points, C to close, S to save & exit"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, draw_callback)

    while True:
        # 每次循环重新绘制，以显示实时连线
        temp_img = img.copy()

        # 1. 绘制已完成的所有多边形（绿色）
        for poly in polygons:
            for i in range(len(poly)):
                cv2.line(temp_img, poly[i], poly[(i + 1) % len(poly)], (0, 255, 0), 2)

        # 2. 绘制当前正在打点的多边形（蓝色）
        if len(current_points) > 0:
            for p in current_points:
                cv2.circle(temp_img, p, 4, (255, 0, 0), -1)
            if len(current_points) > 1:
                for i in range(len(current_points) - 1):
                    cv2.line(temp_img, current_points[i], current_points[i + 1], (255, 0, 0), 2)

        cv2.imshow(window_name, temp_img)
        key = cv2.waitKey(1) & 0xFF

        # 按 'c' 完成当前多边形闭环
        if key == ord('c'):
            if len(current_points) >= 3:
                polygons.append(list(current_points))
                print("\n--- 多边形闭环完成 ---")
                for i, poly in enumerate(polygons):
                    print(f"多边形 {i + 1}: {poly}")
                current_points = []  # 重置当前点集
            else:
                print("提示：至少需要3个点才能组成多边形")

        # 按 's' 结束程序并输出最终结果
        elif key == ord('s'):
            print("\n" + "=" * 30)
            print("最终保存的所有多边形坐标：")
            for poly in polygons:
                print(poly)
            print("=" * 30)
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    # 替换为你刚才保存的第一帧图像路径
    run_annotation("first_frame.jpg")