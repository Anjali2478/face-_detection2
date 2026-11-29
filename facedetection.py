import argparse
from pathlib import Path

import cv2


WINDOW_NAME = "OpenCV Face Detection"


def load_face_detector():
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))

    if detector.empty():
        raise RuntimeError(f"Could not load face detector from {cascade_path}")

    return detector


def detect_faces(frame, detector, scale_factor=1.1, min_neighbors=5):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    return detector.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=(30, 30),
    )


def draw_faces(frame, faces):
    for x, y, width, height in faces:
        cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
        cv2.putText(
            frame,
            "Face",
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    return frame


def detect_in_image(image_path, output_path=None):
    detector = load_face_detector()
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    faces = detect_faces(image, detector)
    result = draw_faces(image, faces)
    print(f"Detected {len(faces)} face(s).")

    if output_path:
        cv2.imwrite(str(output_path), result)
        print(f"Saved result to {output_path}")
    else:
        cv2.imshow(WINDOW_NAME, result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def detect_from_camera(camera_index=0):
    detector = load_face_detector()
    capture = cv2.VideoCapture(camera_index)

    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    print("Press 'q' to quit.")

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        faces = detect_faces(frame, detector)
        result = draw_faces(frame, faces)

        cv2.putText(
            result,
            f"Faces: {len(faces)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.imshow(WINDOW_NAME, result)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Face detection using Python and OpenCV.")
    parser.add_argument(
        "--image",
        type=Path,
        help="Path to an image. If omitted, the webcam is used.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output image path when using --image.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index to use for webcam detection. Default: 0.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.image:
        detect_in_image(args.image, args.output)
    else:
        detect_from_camera(args.camera)


if __name__ == "__main__":
    main()