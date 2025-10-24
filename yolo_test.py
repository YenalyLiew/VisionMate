import cv2
from ultralytics import YOLO


def main():
    # Load a pre-trained YOLOv8 model
    # 'yolov8n.pt' is the smallest and fastest version.
    print("Loading YOLOv8 model...")
    model = YOLO('yolov8n.pt')
    print("Model loaded successfully.")

    # URL of a test image
    image_url = 'https://ultralytics.com/images/bus.jpg'

    # Run inference on the test image
    # The model will automatically download the image from the URL
    print(f"Running object detection on image: {image_url}")
    results = model(image_url)
    print("Detection complete.")

    # Process results
    # The result is a list, we take the first element
    result = results[0]

    # The 'plot()' method draws the detection boxes on the image
    # It returns a NumPy array in BGR format (compatible with OpenCV)
    annotated_frame = result.plot()

    # Display the annotated image in a window
    cv2.imshow("YOLOv8 Detection", annotated_frame)

    print("\n--- Detection Results ---")
    # Loop through detected boxes
    for box in result.boxes:
        # Get the class name from the model's names dictionary
        class_name = model.names[int(box.cls[0])]
        confidence = float(box.conf[0])
        print(f"Detected '{class_name}' with confidence {confidence:.2f}")

    print("\nPress any key to exit...")
    # Wait for a key press and then close the window
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print("Window closed.")


if __name__ == '__main__':
    main()
