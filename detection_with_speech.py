import cv2
import easyocr
import numpy as np
import torch
from PIL import Image
from pyttsx3 import speak
from transformers import BlipProcessor, BlipForConditionalGeneration
from ultralytics import YOLO
import time
import threading
import queue

# Add queue for speech tasks
speech_queue = queue.Queue()

# Add queue for OCR tasks
ocr_queue = queue.Queue()

# Add queue for BLIP tasks
blip_queue = queue.Queue()

# Add queue for safety checks
# warning_queue = queue.Queue()
latest_frame = None
frame_lock = threading.Lock()


def speaker_worker():
    """This function runs in a separate thread dedicated to handling speech synthesis."""
    print("Speech thread started, waiting for tasks...")

    while True:
        try:
            text_to_speak = speech_queue.get(timeout=1)  # wait 1 second
            speak(text_to_speak)
            speech_queue.task_done()  # inform the queue that the task is done
        except queue.Empty:
            # queue is empty, continue looping and waiting
            continue


def ocr_worker():
    """This function runs in a separate thread dedicated to handling OCR."""
    print("OCR thread started, waiting for tasks...")
    ocr_reader = easyocr.Reader(['en'])  # Load OCR model in the thread

    while True:
        try:
            frame = ocr_queue.get(timeout=1)
            ocr_results = ocr_reader.readtext(frame, detail=0, paragraph=True)
            if ocr_results:
                full_text = " ".join(ocr_results)
                speech_text = f"The text says: {full_text}"
                print('Recognized text:', full_text)
                speech_queue.put(speech_text)
            else:
                print("No text recognized.")
                speech_queue.put("I did not recognize any text.")
            ocr_queue.task_done()
        except queue.Empty:
            continue


def blip_worker():
    """This function runs in a separate thread dedicated to handling image captioning."""
    print("BLIP thread started, waiting for tasks...")
    blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
    blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")

    while True:
        try:
            frame = blip_queue.get(timeout=1)
            inputs = blip_processor(images=frame, return_tensors="pt")
            # noinspection PyUnresolvedReferences
            out = blip_model.generate(**inputs, max_new_tokens=50)
            caption = blip_processor.decode(out[0], skip_special_tokens=True)
            speech_text = f"The scene looks like: {caption}"
            print('Generated caption:', caption)
            speech_queue.put(speech_text)
            blip_queue.task_done()
        except queue.Empty:
            continue


def safety_check_worker():
    """This function runs in a separate thread dedicated to handling safety checks."""
    global latest_frame
    print("Safety check thread started, waiting for tasks...")

    last_warning_time = time.time()
    warning_interval = 3.0

    midas_model_type = "MiDaS_small"
    midas = torch.hub.load("intel-isl/MiDaS", midas_model_type)
    midas.eval()
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform

    while True:
        frame = None
        with frame_lock:
            if latest_frame is not None:
                frame = latest_frame
                latest_frame = None
        if frame is not None:
            with torch.no_grad():
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                transformed_img = transforms(img)
                predictions = midas(transformed_img)
                predictions = torch.nn.functional.interpolate(
                    predictions.unsqueeze(1), size=img.shape[:2], mode="bicubic", align_corners=False
                ).squeeze()
                depth_map = predictions.cpu().numpy()

            h, w = depth_map.shape

            # Define ROI for obstacle detection
            # 40% width centered, bottom 40% height
            roi_y_start, roi_x_start, roi_x_end = int(h * 0.6), int(w * 0.25), int(w * 0.75)

            danger_zone = depth_map[roi_y_start:, roi_x_start:roi_x_end]
            avg_depth = np.mean(danger_zone)

            # Define threshold for obstacle detection
            obstacle_threshold = 600

            current_time = time.time()

            if avg_depth > obstacle_threshold and (current_time - last_warning_time > warning_interval):
                print(f"Obstacle detected! Sending warning... Avg depth: {avg_depth:.2f}")
                speech_queue.put("Warning, obstacle ahead!")
                last_warning_time = current_time

        else:
            time.sleep(0.01)


def main():
    global latest_frame

    speaker_thread = threading.Thread(target=speaker_worker, daemon=True)
    speaker_thread.start()

    # Start the OCR thread
    ocr_thread = threading.Thread(target=ocr_worker, daemon=True)
    ocr_thread.start()

    # Start the BLIP thread
    blip_thread = threading.Thread(target=blip_worker, daemon=True)
    blip_thread.start()

    # Start the safety check thread
    safety_thread = threading.Thread(target=safety_check_worker, daemon=True)
    safety_thread.start()

    # --- Load the YOLO model ---
    print("Loading YOLOv8 model...")
    model = YOLO('yolov8n.pt')
    print("Model loaded.")

    # --- Open the camera ---
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera.")
        return

    print("\n VisionMate is running...")
    print(" - Realtime object detection is active.")
    print(" - Safety checks are active.")
    print(" - Press 'r' to recognize text in the current frame.")
    print(" - Press 'd' to describe current scene.")
    print(" - Press 'q' to exit.")
    speech_queue.put("System is ready.")

    # --- Setup speech timer ---
    last_speech_time = time.time()
    speech_interval = 5.0  # summarize every 5 seconds
    last_detected_objects = set()

    while True:
        ret, frame = cap.read()
        # frame = cv2.flip(frame, 1) # uncomment to mirror the frame
        if not ret:
            break

        # --- Object detection ---
        results = model(frame, stream=True, verbose=False)

        with frame_lock:
            latest_frame = frame.copy()
        detected_objects = set()

        annotated_frame = frame  # show original frame if no detections
        for r in results:
            annotated_frame = r.plot()
            for box in r.boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                detected_objects.add(class_name)

        # Display processed frame (non-blocking)
        cv2.imshow("VisionMate", annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            print("Recognizing...")
            ocr_queue.put(frame.copy())  # send a copy of the frame to the OCR thread
        elif key == ord('d'):
            print("Describing...")
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            blip_queue.put(pil_image)  # send the PIL image to the BLIP

        # --- Speech logic ---
        current_time = time.time()
        if current_time - last_speech_time > speech_interval:
            if detected_objects and detected_objects != last_detected_objects:
                # Construct the sentence to speak
                object_list_str = ", ".join(sorted(list(detected_objects)))  # sort for stable output
                speech_text = f"I see a {object_list_str}"

                # Put the task into the queue instead of calling say() directly
                # Check if the queue is empty to avoid piling up speech tasks
                if speech_queue.empty():
                    print(f"Added to speech queue: {speech_text}")
                    speech_queue.put(speech_text)

                last_detected_objects = detected_objects

            last_speech_time = current_time  # reset timer regardless of speaking

    # --- Release resources ---
    cap.release()
    cv2.destroyAllWindows()
    print("Program exited.")


if __name__ == '__main__':
    main()
