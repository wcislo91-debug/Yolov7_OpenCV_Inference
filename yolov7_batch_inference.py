
import os
import cv2
import time
import yaml

import os, cv2, time, yaml

import os
import cv2
import time
import yaml

class YoloV7BatchInference:
    def __init__(self, nms_threshold, conf_threshold, class_labels, image_path, path_to_cfg, path_to_weights):
        self.nms_threshold = float(nms_threshold)
        self.conf_threshold = float(conf_threshold)
        self.image_path = image_path

        # --- load labels ---
        self.class_labels = self._load_labels(class_labels)

        print(f"[DEBUG] Number of classes loaded: {len(self.class_labels)}")
        print("17..21:", [(i, self.class_labels[i]) for i in range(17, 22)])
        print("first 5:", self.class_labels[:5])

        # --- build net/model ONCE ---
        net = cv2.dnn.readNetFromDarknet(path_to_cfg, path_to_weights)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        self.model = cv2.dnn_DetectionModel(net)

        # Explicit preprocessing params (scale/size/mean/swapRB/crop) [3](https://docs.opencv.org/master/d3/df0/classcv_1_1dnn_1_1Model.html)
        self.model.setInputParams(scale=1/255, size=(640, 640), mean=(0, 0, 0), swapRB=True, crop=False)

        # Reduce duplicates that differ by classId (default is per-class NMS) [1](https://docs.opencv.org/4.x/d3/df1/classcv_1_1dnn_1_1DetectionModel.html)
        self.model.setNmsAcrossClasses(True)



        # --- run batch ---
        for frame_path in self.load_images(image_path):
            img = cv2.imread(frame_path)
            if img is None:
                print(f"[WARN] Failed to read: {frame_path}")
                continue
            self.run_one(img, frame_path)

    def _load_labels(self, class_labels):
        if class_labels.endswith(".yaml") or class_labels.endswith(".yml"):
            with open(class_labels, "r") as f:
                data = yaml.safe_load(f)
            names = data.get("names", {})
            if isinstance(names, dict):
                keys = sorted(names.keys(), key=lambda k: int(k))
                return [names[k] for k in keys]
            elif isinstance(names, list):
                return names
            else:
                raise ValueError("Invalid 'names' format in YAML file.")
        else:
            with open(class_labels, "r") as f:
                return [line.strip() for line in f.readlines()]

    def load_images(self, image_path):
        files = [
            os.path.join(image_path, f)
            for f in sorted(os.listdir(image_path))
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        return files

    def run_one(self, img, frame_path):
        start = time.time()
        classIds, confidences, boxes = self.model.detect(
            img,
            confThreshold=self.conf_threshold,
            nmsThreshold=self.nms_threshold
        )
        dt = time.time() - start
        fps = 1.0 / dt if dt > 0 else 0.0

        out = img.copy()

        if classIds is None or len(classIds) == 0:
            print(f"{os.path.basename(frame_path)}: 0 detections | {dt:.3f}s ({fps:.1f} FPS)")
        else:
            classIds = classIds.flatten()
            confidences = confidences.flatten()

            for cid, conf, box in zip(classIds, confidences, boxes):
                cid = int(cid)
                x, y, w, h = map(int, box)

                if cid < 0 or cid >= len(self.class_labels):
                    name = "UNKNOWN"
                else:
                    name = self.class_labels[cid]

                cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(out, f"{name}: {float(conf):.2f}",
                            (x, max(y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                if len(classIds):
                    ids = classIds.flatten()
                    print("unique classIds:", sorted(set(int(x) for x in ids))[:30])

            print(f"{os.path.basename(frame_path)}: {len(boxes)} detections | {dt:.3f}s ({fps:.1f} FPS)")

        os.makedirs("Images_detected", exist_ok=True)
        out_path = os.path.join("Images_detected", os.path.basename(frame_path))
        cv2.imwrite(out_path, out)
        print(f"Saved: {out_path}")

        # after detection
        


def main():
    nms_threshold = 0.2
    conf_threshold = 0.2
    class_labels = "coco.yaml"
    image_path = "Images/"
    path_to_cfg = "yolov7-tiny.cfg"
    path_to_weights = "yolov7-tiny.weights"

    yolov7_inference = YoloV7BatchInference(nms_threshold, conf_threshold, class_labels, image_path, path_to_cfg, path_to_weights)


if __name__ == "__main__":    
    main()