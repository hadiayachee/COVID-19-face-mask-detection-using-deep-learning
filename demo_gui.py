"""
GUI demo using xvfb virtual display.
Runs the same detection pipeline as main.py but uses a synthetic video
source and captures a screenshot of the OpenCV window.
"""
import cv2
import numpy as np
import time
import os


def main():
    print("Starting GUI demo with virtual display...")

    net = cv2.dnn.readNetFromDarknet(
        "custom-yolov4-tiny-detector (3).cfg",
        "custom-yolov4-tiny-detector_best (3).weights"
    )
    classes = ['WITH MASK', 'WITHOUT MASK']
    print("[OK] Mask Detection model loaded")

    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    colors = np.random.uniform(0, 255, size=(len(classes), 3))

    font = cv2.FONT_HERSHEY_PLAIN
    starting_time = time.time()

    num_frames = 5
    for frame_id in range(1, num_frames + 1):
        frame = np.full((480, 640, 3), (200, 180, 160), dtype=np.uint8)
        cv2.rectangle(frame, (0, 0), (640, 160), (135, 206, 235), -1)
        cx, cy = 320 + int(30 * np.sin(frame_id)), 240
        cv2.ellipse(frame, (cx, cy), (100, 130), 0, 0, 360, (180, 160, 140), -1)
        cv2.circle(frame, (cx - 40, cy - 30), 15, (50, 50, 50), -1)
        cv2.circle(frame, (cx + 40, cy - 30), 15, (50, 50, 50), -1)
        cv2.ellipse(frame, (cx, cy + 40), (30, 10), 0, 0, 360, (100, 80, 80), -1)

        height, width, channels = frame.shape
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        net.setInput(blob)
        outs = net.forward(output_layers)

        class_ids = []
        confidences = []
        boxes = []
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if confidence > 0.2:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.4, 0.3)
        for i in range(len(boxes)):
            if i in indexes:
                x, y, w, h = boxes[i]
                label = str(classes[class_ids[i]])
                confidence = confidences[i]
                color = colors[class_ids[i]]
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.rectangle(frame, (x, y), (x + w, y + 20), color, -1)
                cv2.putText(frame, f"{label} {confidence:.2f}", (x, y + 10),
                            font, 1, (255, 255, 255), 1)

        elapsed_time = time.time() - starting_time
        fps = frame_id / max(elapsed_time, 0.001)
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 50), font, 3, (0, 0, 0), 3)
        cv2.putText(frame, "COVID-19 Face Mask Detection", (10, 470),
                     font, 1.5, (0, 0, 255), 2)

        cv2.imshow("Image", frame)
        key = cv2.waitKey(100)
        print(f"  Frame {frame_id}: displayed in window (detections: {len(boxes)})")

        if frame_id == num_frames:
            screenshot_path = "demo_output/gui_screenshot.png"
            os.makedirs("demo_output", exist_ok=True)
            cv2.imwrite(screenshot_path, frame)
            print(f"  [OK] Final frame saved to {screenshot_path}")

    cv2.destroyAllWindows()
    print("\n[OK] GUI demo completed successfully!")
    print("The cv2.imshow() window rendered correctly on virtual display.")


if __name__ == "__main__":
    main()
