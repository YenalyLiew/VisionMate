# VisionMate: Real-Time Visual Assistance System

VisionMate is an AI-powered visual assistance application designed to help visually impaired users navigate and
understand their surroundings through real-time object detection, text recognition, scene description, and obstacle
detection.

## Features

- **Real-Time Object Detection**: Uses YOLOv8 to identify and announce objects in the camera view every 5 seconds.
- **Text Recognition**: Press 'r' to perform OCR on the current frame and read aloud any detected text.
- **Scene Description**: Press 'd' to generate and speak a caption of the current scene using BLIP image captioning.
- **Obstacle Detection**: Continuously monitors depth using MiDaS to warn of potential obstacles ahead.
- **Speech Feedback**: All outputs are provided via text-to-speech synthesis in a dedicated thread.

## Technologies Used

- **Python**: Core programming language.
- **OpenCV**: For camera capture and image processing.
- **YOLOv8 (Ultralytics)**: For object detection.
- **EasyOCR**: For optical character recognition.
- **BLIP (Transformers)**: For image captioning.
- **MiDaS (PyTorch)**: For depth estimation and obstacle detection.
- **pyttsx3**: For text-to-speech synthesis.
- **Threading and Queues**: For concurrent processing of tasks.

## Installation

1. Ensure that Python (version 3.7 or higher) is installed on your system.
2. Clone or download the project to a local directory.
3. Install the required dependencies by running `pip install -r requirements.txt`.
4. Make sure your device has a camera and microphone (for audio output).

## Usage

1. Run the script `detection_with_speech.py`: Type `python detection_with_speech.py` in the command line.
2. The system will start the camera and announce that it is ready.
3. View the live video stream in the "VisionMate" window.
4. Press 'r' to recognize text, 'd' to describe the scene, or 'q' to quit.
5. The system automatically detects objects and warns of obstacles ahead.
6. If you encounter any issues, please check your camera permissions and the installation of dependencies.

This project aims to enhance accessibility and independence for visually impaired individuals by leveraging computer
vision and AI technologies.