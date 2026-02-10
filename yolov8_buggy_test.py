"""
YOLOv8 TFLite Detector

Basic YOLOv8 inference using TensorFlow Lite runtime.
Supports both monoblock (1-output) and tripleblock (3-output) models,
with optional QNN delegate acceleration.
"""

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


class YOLOv8Detector:
    """YOLOv8 TFLite detector with letterbox preprocessing and NMS."""

    def __init__(self, model_path, conf_thres=0.5, iou_thres=0.5):
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        # Load TFLite model with optional QNN delegate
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
        """Letterbox resize and prepare input tensor."""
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

        input_dtype = self.input_details[0]['dtype']
        if input_dtype == np.float32:
            input_data = image_rgb.astype(np.float32) / 255.0
        else:
            input_data = image_rgb.astype(input_dtype)

        return np.expand_dims(input_data, axis=0), r, (dw, dh)

    def inference(self, blob):
        """Run model inference and dequantize outputs."""
        self.interpreter.set_tensor(self.input_details[0]['index'], blob)
        self.interpreter.invoke()

        outputs = []
        for i in range(self.num_outputs):
            raw = self.interpreter.get_tensor(self.output_details[i]['index'])
            scale, zp = self.output_details[i]['quantization']

            if scale > 0:
                dequant = (raw.astype(np.float32) - zp) * scale
                outputs.append(dequant)
            else:
                outputs.append(raw.astype(np.float32))

        return outputs

    def postprocess(self, outputs, ratio, pad):
        """Route to monoblock or tripleblock post-processing."""
        if self.mode == "monoblock":
            return self._process_monoblock(outputs[0], ratio, pad)
        else:
            return self._process_tripleblock(outputs, ratio, pad)

    def _process_monoblock(self, output, ratio, pad):
        """Process single-output YOLOv8 detection tensor."""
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
        """Process three-output YOLOv8 detection tensors."""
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
        """Apply non-maximum suppression."""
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
    parser = argparse.ArgumentParser(description="YOLOv8 TFLite Detector")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--source", type=str, required=True)
    args = parser.parse_args()

    detector = YOLOv8Detector(args.model)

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

        cv2.imshow("YOLOv8 Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
