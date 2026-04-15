"""
Headless demo of the face mask detection application.
Creates a synthetic video, runs YOLO inference, renders results,
and saves output frames + a video.

This demonstrates the full pipeline without a physical camera or display.
"""
import cv2
import numpy as np
import time
import sys
import os


def create_face_like_frame(width=640, height=480, face_x=200, face_y=80):
    """Create a synthetic frame with face-like oval shapes for testing."""
    frame = np.full((height, width, 3), (200, 180, 160), dtype=np.uint8)
    cv2.rectangle(frame, (0, 0), (width, height // 3), (135, 206, 235), -1)
    cv2.ellipse(frame, (face_x + 120, face_y + 160), (100, 130), 0, 0, 360, (180, 160, 140), -1)
    cv2.circle(frame, (face_x + 80, face_y + 130), 15, (50, 50, 50), -1)
    cv2.circle(frame, (face_x + 160, face_y + 130), 15, (50, 50, 50), -1)
    cv2.ellipse(frame, (face_x + 120, face_y + 200), (30, 10), 0, 0, 360, (100, 80, 80), -1)
    return frame


def run_detection(frame, net, output_layers, classes, colors):
    """Run YOLO detection on a frame and draw results."""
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
                        cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 1)

    return frame, len(boxes)


def main():
    print("=" * 60)
    print("Face Mask Detection - Headless Demo")
    print("=" * 60)
    print(f"OpenCV: {cv2.__version__}, NumPy: {np.__version__}")

    cfg_mask = "custom-yolov4-tiny-detector (3).cfg"
    weights_mask = "custom-yolov4-tiny-detector_best (3).weights"
    classes_mask = ['WITH MASK', 'WITHOUT MASK']

    cfg_sleep = "custom-yolov4-tiny-detector (4).cfg"
    weights_sleep = "custom-yolov4-tiny-detector_best (4).weights"
    classes_sleep = ['Awake', 'Sleeping']

    print("\nLoading Mask Detection model...")
    net_mask = cv2.dnn.readNetFromDarknet(cfg_mask, weights_mask)
    print("  [OK] Mask Detection model loaded")

    print("Loading Awake/Sleeping Detection model...")
    net_sleep = cv2.dnn.readNetFromDarknet(cfg_sleep, weights_sleep)
    print("  [OK] Awake/Sleeping Detection model loaded")

    os.makedirs("demo_output", exist_ok=True)

    mask_layers = net_mask.getLayerNames()
    mask_output_layers = [mask_layers[i - 1] for i in net_mask.getUnconnectedOutLayers()]
    mask_colors = np.random.uniform(0, 255, size=(len(classes_mask), 3))

    sleep_layers = net_sleep.getLayerNames()
    sleep_output_layers = [sleep_layers[i - 1] for i in net_sleep.getUnconnectedOutLayers()]
    sleep_colors = np.random.uniform(0, 255, size=(len(classes_sleep), 3))

    num_frames = 10
    starting_time = time.time()

    print(f"\nRunning mask detection on {num_frames} synthetic frames...")
    for frame_id in range(num_frames):
        face_x = 180 + int(20 * np.sin(frame_id * 0.5))
        face_y = 70 + int(10 * np.cos(frame_id * 0.3))
        frame = create_face_like_frame(face_x=face_x, face_y=face_y)

        elapsed_time = time.time() - starting_time
        fps = (frame_id + 1) / max(elapsed_time, 0.001)
        result_frame, det_count = run_detection(
            frame.copy(), net_mask, mask_output_layers, classes_mask, mask_colors
        )
        cv2.putText(result_frame, f"FPS: {fps:.2f}", (10, 50),
                     cv2.FONT_HERSHEY_PLAIN, 3, (0, 0, 0), 3)
        cv2.putText(result_frame, f"Frame {frame_id+1}/{num_frames} - Mask Detection",
                     (10, 470), cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 255), 2)

        if frame_id in [0, 4, 9]:
            out_path = f"demo_output/mask_frame_{frame_id:03d}.png"
            cv2.imwrite(out_path, result_frame)
            print(f"  Frame {frame_id+1}: {det_count} detections, saved to {out_path}")
        else:
            print(f"  Frame {frame_id+1}: {det_count} detections")

    print(f"\nRunning awake/sleeping detection on {num_frames} synthetic frames...")
    starting_time = time.time()
    for frame_id in range(num_frames):
        face_x = 180 + int(20 * np.sin(frame_id * 0.5))
        face_y = 70 + int(10 * np.cos(frame_id * 0.3))
        frame = create_face_like_frame(face_x=face_x, face_y=face_y)

        elapsed_time = time.time() - starting_time
        fps = (frame_id + 1) / max(elapsed_time, 0.001)
        result_frame, det_count = run_detection(
            frame.copy(), net_sleep, sleep_output_layers, classes_sleep, sleep_colors
        )
        cv2.putText(result_frame, f"FPS: {fps:.2f}", (10, 50),
                     cv2.FONT_HERSHEY_PLAIN, 3, (0, 0, 0), 3)
        cv2.putText(result_frame, f"Frame {frame_id+1}/{num_frames} - Sleep Detection",
                     (10, 470), cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 255), 2)

        if frame_id in [0, 4, 9]:
            out_path = f"demo_output/sleep_frame_{frame_id:03d}.png"
            cv2.imwrite(out_path, result_frame)
            print(f"  Frame {frame_id+1}: {det_count} detections, saved to {out_path}")
        else:
            print(f"  Frame {frame_id+1}: {det_count} detections")

    total_time = time.time() - starting_time
    print(f"\n{'='*60}")
    print("Demo Complete!")
    print(f"  Total inference time: {total_time:.2f}s")
    print(f"  Output saved to: demo_output/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
