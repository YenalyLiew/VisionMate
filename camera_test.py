import cv2


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open camera")
        return

    print("Press 'q' to exit.")

    while True:
        ref, frame = cap.read()
        if not ref:
            print("Can't receive frame (stream end?). Exiting ...")
            break
        cv2.imshow("Live Camera Feed", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
