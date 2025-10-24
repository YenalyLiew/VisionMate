import cv2
from ultralytics import YOLO


def main():
    # 加载预训练的 YOLOv8n 模型
    # 'yolov8n.pt' 是最快但精度稍低的版本，非常适合实时处理
    # 如果你的电脑性能好，也可以尝试 'yolov8s.pt' 或 'yolov8m.pt'
    print("Loading YOLOv8 model...")
    model = YOLO('yolov8n.pt')
    print("Model loaded successfully.")

    # 打开默认摄像头
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    print("Press 'q' to exit.")

    while True:
        # 从摄像头读取一帧
        ret, frame = cap.read()
        if not ret:
            print("Can't receive frame (stream end?). Exiting ...")
            break

        # 使用 YOLO 模型对当前帧进行物体检测
        # stream=True 是一种优化的模式，适用于视频流
        results = model(frame, stream=True)

        # 在帧上绘制检测结果
        for r in results:
            # result.plot() 会返回一个带有检测框和标签的图像
            annotated_frame = r.plot()

            # 显示处理后的帧
            cv2.imshow("Real-time Object Detection", annotated_frame)

        # 按 'q' 键退出循环
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    print("Window closed.")


if __name__ == '__main__':
    main()
