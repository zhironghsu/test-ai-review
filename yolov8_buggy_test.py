"""
YOLOv8 TFLite Detector - INTENTIONALLY BUGGY VERSION FOR TESTING

This file contains intentional bugs for testing the YOLO code review rules.
DO NOT USE IN PRODUCTION.

Expected findings:
- HR-YOLO-1: int8 input overflow (line ~95)
- RA-YOLO-3: Missing monoblock coordinate compensation (line ~130)
"""

import os
import sys
import cv2
import numpy as np

try:
    import tflite_runtime.interpreter as tflite
    Interpreter = tflite.Interpreter
    load_delegate = tflite.load_delegate
except ImportError:
    try:
        import tensorflow.lite as tflite
        Interpreter = tflite.Interpreter
        load_delegate = tflite.load_delegate
    except ImportError:
        print("[ERROR] Please install tflite-runtime or tensorflow.")
        sys.exit(1)


COCO_CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]


class BuggyYOLOv8Detector:
    """
    Intentionally buggy YOLOv8 detector for testing code review rules.
    """

    def __init__(self, model_path, conf_thres=0.5, iou_thres=0.5):
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        # Load TFLite model
        try:
            delegate = load_delegate(
                'libQnnTFLiteDelegate.so',
                options={'backend_type': 'htp'}
            )
            self.interpreter = Interpreter(
                model_path=model_path, experimental_delegates=[delegate]
            )
        except Exception:
            self.interpreter = Interpreter(model_path=model_path)

        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        self.model_h = self.input_details[0]['shape'][1]
        self.model_w = self.input_details[0]['shape'][2]

        self.num_outputs = len(self.output_details)
        if self.num_outputs == 1:
            self.num_anchors = self.output_details[0]['shape'][2]
            self.mode = "monoblock"
        else:
            self.num_anchors = self.output_details[0]['shape'][1]
            self.mode = "tripleblock"

        self.labels = COCO_CLASS_NAMES

    def preprocess(self, frame):
        """Letterbox preprocessing with BUGGY quantization."""
        h, w = frame.shape[:2]
        r = min(self.model_h / h, self.model_w / w)
        new_unpad = (int(round(w * r)), int(round(h * r)))
        dw = (self.model_w - new_unpad[0]) / 2
        dh = (self.model_h - new_unpad[1]) / 2

        if (w, h) != new_unpad:
            frame = cv2.resize(frame, new_unpad, interpolation=cv2.INTER_LINEAR)

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            frame, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )

        image_rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)

        # ============================================================
        # BUG: HR-YOLO-1 - Direct cast to int8 causes overflow!
        # Values > 127 wrap to negative, corrupting input data.
        # ============================================================
        input_dtype = self.input_details[0]['dtype']
        if input_dtype == np.float32:
            input_data = image_rgb.astype(np.float32) / 255.0
        else:
            # BUG: This causes overflow for int8!
            # Pixel value 200 -> becomes -56 (overflow)
            input_data = image_rgb.astype(input_dtype)

        return np.expand_dims(input_data, axis=0), r, (dw, dh)

    def inference(self, blob):
        """Run inference with BUGGY dequantization."""
        self.interpreter.set_tensor(self.input_details[0]['index'], blob)
        self.interpreter.invoke()

        outputs = []
        for i in range(self.num_outputs):
            raw = self.interpreter.get_tensor(self.output_details[i]['index'])
            scale, zp = self.output_details[i]['quantization']

            if scale > 0:
                dequant = (raw.astype(np.float32) - zp) * scale
                # ============================================================
                # BUG: RA-YOLO-3 - Missing coordinate compensation!
                # For monoblock with scale < 0.01, coordinates are normalized
                # [0,1] but post-processor expects pixel-space [0,640].
                # Missing: dequant[:, :4, :] *= self.model_w
                # ============================================================
                outputs.append(dequant)
            else:
                outputs.append(raw.astype(np.float32))

        return outputs

    def postprocess(self, outputs, ratio, pad):
        """Post-process detections."""
        if self.mode == "monoblock":
            return self._process_monoblock(outputs[0], ratio, pad)
        else:
            return self._process_tripleblock(outputs, ratio, pad)

    def _process_monoblock(self, output, ratio, pad):
        """Monoblock post-processing."""
        dw, dh = pad
        output = output[0].T  # [N, 84]

        coords = output[:, :4]
        scores = output[:, 4:]

        class_ids = np.argmax(scores, axis=1)
        confidences = scores[np.arange(len(scores)), class_ids]

        mask = confidences > self.conf_thres
        coords = coords[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        if len(coords) == 0:
            return []

        # BUG: Coordinates are in [0,1] range but we expect pixel coords
        # This will produce tiny/invisible bounding boxes!
        cx, cy, w, h = coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
        x1 = (cx - w / 2 - dw) / ratio
        y1 = (cy - h / 2 - dh) / ratio
        bw = w / ratio
        bh = h / ratio

        boxes = np.stack([x1, y1, bw, bh], axis=1).astype(int).tolist()
        confidences = confidences.tolist()
        class_ids = class_ids.tolist()

        return self._apply_nms(boxes, confidences, class_ids)

    def _process_tripleblock(self, outputs, ratio, pad):
        """Tripleblock post-processing."""
        dw, dh = pad

        raw_boxes = outputs[0][0]
        raw_scores = outputs[1][0]
        raw_ids = outputs[2][0]

        mask = raw_scores > self.conf_thres
        filt_boxes = raw_boxes[mask]
        filt_scores = raw_scores[mask]
        filt_ids = raw_ids[mask]

        if len(filt_boxes) == 0:
            return []

        x1 = (filt_boxes[:, 0] - dw) / ratio
        y1 = (filt_boxes[:, 1] - dh) / ratio
        x2 = (filt_boxes[:, 2] - dw) / ratio
        y2 = (filt_boxes[:, 3] - dh) / ratio

        bw = x2 - x1
        bh = y2 - y1

        boxes = np.stack([x1, y1, bw, bh], axis=1).astype(int).tolist()
        confidences = filt_scores.tolist()
        class_ids = filt_ids.astype(int).tolist()

        return self._apply_nms(boxes, confidences, class_ids)

    def _apply_nms(self, boxes, confs, ids):
        """Apply NMS."""
        if not boxes:
            return []
        indices = cv2.dnn.NMSBoxes(boxes, confs, self.conf_thres, self.iou_thres)
        results = []
        if len(indices) > 0:
            for i in indices.flatten():
                class_id = ids[i]
                label = self.labels[class_id] if class_id < len(self.labels) else f"ID:{class_id}"
                results.append({
                    "box": boxes[i],
                    "conf": confs[i],
                    "class_id": class_id,
                    "label": label,
                })
        return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Buggy YOLOv8 Detector (FOR TESTING ONLY)")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--source", type=str, required=True)
    args = parser.parse_args()

    detector = BuggyYOLOv8Detector(args.model)

    cap = cv2.VideoCapture(args.source)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        blob, ratio, pad = detector.preprocess(frame)
        outputs = detector.inference(blob)
        results = detector.postprocess(outputs, ratio, pad)

        for det in results:
            x, y, w, h = det["box"]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{det['label']} {det['conf']:.2f}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.imshow("Buggy Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
