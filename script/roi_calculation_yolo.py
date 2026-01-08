import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy

from std_msgs.msg import String
from sensor_msgs.msg import Image, CompressedImage
from vision_msgs.msg import Detection2DArray, Detection2D, BoundingBox2D, ObjectHypothesis, ObjectHypothesisWithPose

import ros2_numpy
import cv2
import numpy as np

from ultralytics import YOLO
import torch

class ROICalcYolo(Node):

    def __init__(self):
        super().__init__('roi_calculation_yolo')

        # CHECK GPU AVAILABILITY
        try:
            gpu_available = torch.cuda.is_available() and torch.cuda.device_count() > 0
            self.get_logger().info(f"GPU available")
        except Exception:
            gpu_available = False
            self.get_logger().info(f"GPU NOT available, using CPU")
            self.get_logger().warn(f"WARNING: could be slow during inference")

        # choose device: use GPU index 0 if available, otherwise 'cpu'
        device = 0 if gpu_available else 'cpu'

        # INIT yolo MODEL
        self.detection_model = YOLO("/root/ros2_ws/src/roi_calculation_yolo/dataset/qr_code/runs/detect/train6/weights/best.pt", task = "detect")
        self.detection_model.to(device) # transfer on GPU device if available, else CPU

        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        # subscribe to compressed input
        self.input_img_sub = self.create_subscription(
            CompressedImage,
            '/image_raw/compressed',
            self.listener_callback,
            qos)
        self.input_img_sub  # prevent unused variable warning

        # publish compressed output
        self.output_img_pub = self.create_publisher(
            CompressedImage,
            '/yolo_output/compressed',
            qos)
        self.output_img_pub  # prevent unused variable warning

        # publish detection results
        self.output_detect_pub = self.create_publisher(
            Detection2DArray,
            "/yolo/detections",
            qos)
        self.output_detect_pub # prevent unused variable warning

    def listener_callback(self, msg):
        # decode compressed JPEG/PNG bytes to BGR numpy array
        np_arr = np.frombuffer(msg.data, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return

        # convert BGR -> RGB for YOLO model (if model expects RGB)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if self.output_img_pub.get_subscription_count() or self.output_detect_pub.get_subscription_count():
            img_rgb_resized = cv2.resize(img_rgb, (1920, 1056), interpolation=cv2.INTER_LINEAR)
            
            # NORMAL DETECT MODE: only finds qr codes in the image and return their bounding boxes
            det_results = self.detection_model(img_rgb_resized, imgsz=(1056, 1920), conf=0.8,stream=True)
            det_result = next(det_results)
            
            # TRACKING MODE: it also provides ID for each box and tries to persist the same ID for each box during a video stream
            # det_results = self.detection_model.track(img_rgb_resized, imgsz=(1056, 1920), conf=0.4, persist=True, stream=True)
            # det_result = next(det_results)
            
            # self.get_logger().info(f"is_tracking: {det_result.boxes.is_track}")
            # if det_result.boxes.is_track:
            #     for id in det_result.boxes.id:
            #         self.get_logger().info(f"id: {id}")

            #self.get_logger().info(f"dims: {det_result.orig_shape} {img_rgb_resized.shape} {self.detection_model.transforms}" )
            
            # publish detections array
            detect_array = Detection2DArray()
            detect_array.header.stamp = self.get_clock().now().to_msg()
            detect_array.header.frame_id = "camera_tf_ocv"
            result = det_result
            bbox_array = result.boxes.xywhn.cpu().numpy()
            conf_array = result.boxes.conf.cpu().numpy()

            for (cx, cy, w, h), conf in zip(bbox_array, conf_array):
                detect_msg = Detection2D()
                detect_obj_hyp_msg = ObjectHypothesis()
                bbox_msg = BoundingBox2D()
                
                detect_msg.header.stamp = self.get_clock().now().to_msg()
                detect_msg.header.frame_id = "camera_tf_ocv"
                
                bbox_msg.center.position.x = float(cx)
                bbox_msg.center.position.y = float(cy)
                bbox_msg.size_x = float(w)
                bbox_msg.size_y = float(h)

                detect_obj_hyp_msg.score = float(conf)

                detect_msg.bbox = bbox_msg
                obj_w_pose = ObjectHypothesisWithPose()
                obj_w_pose.hypothesis = detect_obj_hyp_msg
                detect_msg.results.append(obj_w_pose)

                detect_array.detections.append(detect_msg)
            
            self.output_detect_pub.publish(detect_array)

            # det_result[0].plot() returns an annotated image (likely RGB)
            det_annotated = det_result.plot(show=False)
            # ensure annotated image is in BGR for OpenCV encoding
            out_bgr = cv2.cvtColor(det_annotated, cv2.COLOR_RGB2BGR)

            # encode to JPEG bytes
            ok, buf = cv2.imencode('.jpg', out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
            if not ok:
                return

            comp_msg = CompressedImage()
            comp_msg.format = 'jpeg'
            comp_msg.data = np.array(buf).tobytes()
            self.output_img_pub.publish(comp_msg)



def main(args=None):
    rclpy.init(args=args)

    minimal_subscriber = ROICalcYolo()

    rclpy.spin(minimal_subscriber)

    # Destroy the node explicitly
    # (optional - otherwise it will be done automatically
    # when the garbage collector destroys the node object)
    minimal_subscriber.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
