"""
Test script to verify YOLOv4-tiny model loading and inference.
Uses a synthetic image instead of a camera feed.
"""
import cv2
import numpy as np
import time
import sys
import os


def test_model(cfg_path, weights_path, classes, description):
    print(f"\n{'='*60}")
    print(f"Testing: {description}")
    print(f"  Config:  {cfg_path}")
    print(f"  Weights: {weights_path}")
    print(f"{'='*60}")

    if not os.path.exists(cfg_path):
        print(f"  ERROR: Config file not found: {cfg_path}")
        return False
    if not os.path.exists(weights_path):
        print(f"  ERROR: Weights file not found: {weights_path}")
        return False

    try:
        net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)
        print("  [OK] Model loaded successfully")
    except Exception as e:
        print(f"  ERROR loading model: {e}")
        return False

    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    print(f"  [OK] Network has {len(layer_names)} layers, {len(output_layers)} output layers")

    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    cv2.rectangle(frame, (200, 100), (440, 400), (0, 255, 0), -1)
    print("  [OK] Synthetic test frame created (640x480)")

    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)

    start = time.time()
    outs = net.forward(output_layers)
    elapsed = time.time() - start
    print(f"  [OK] Inference completed in {elapsed:.3f}s")

    total_detections = 0
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.2:
                total_detections += 1
                label = classes[class_id]
                print(f"       Detection: {label} (confidence: {confidence:.2f})")

    print(f"  [OK] Found {total_detections} detection(s) above 0.2 threshold")

    height, width = frame.shape[:2]
    colors = np.random.uniform(0, 255, size=(len(classes), 3))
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

    if boxes:
        indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.4, 0.3)
        for i in range(len(boxes)):
            if i in indexes:
                x, y, w, h = boxes[i]
                label = str(classes[class_ids[i]])
                color = colors[class_ids[i]]
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, f"{label} {confidences[i]:.2f}", (x, y - 5),
                            cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 1)

    output_path = f"test_output_{description.replace(' ', '_').lower()}.png"
    cv2.imwrite(output_path, frame)
    print(f"  [OK] Output image saved to {output_path}")

    print(f"  PASSED: {description}")
    return True


def main():
    print("COVID-19 Face Mask Detection - Model Verification Test")
    print(f"OpenCV version: {cv2.__version__}")
    print(f"NumPy version: {np.__version__}")

    results = []

    results.append(test_model(
        "custom-yolov4-tiny-detector (3).cfg",
        "custom-yolov4-tiny-detector_best (3).weights",
        ['WITH MASK', 'WITHOUT MASK'],
        "Mask Detection"
    ))

    results.append(test_model(
        "custom-yolov4-tiny-detector (4).cfg",
        "custom-yolov4-tiny-detector_best (4).weights",
        ['Awake', 'Sleeping'],
        "Awake Sleeping Detection"
    ))

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    all_passed = all(results)
    for i, (name, result) in enumerate(zip(
        ["Mask Detection", "Awake/Sleeping Detection"],
        results
    )):
        status = "PASS" if result else "FAIL"
        print(f"  [{status}] {name}")

    if all_passed:
        print("\nAll tests PASSED!")
    else:
        print("\nSome tests FAILED!")
        sys.exit(1)


if __name__ == "__main__":
    main()
