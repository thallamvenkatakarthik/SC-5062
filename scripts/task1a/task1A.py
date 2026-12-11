#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 1A of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          3577
# Author List:      Anudeep, Karthik, Vishwa, Manikanta
# Filename:         task1a.py
# Functions:
#                   calculate_centroid, detect_ores, ore_tf.__init__, ore_tf.depthimagecb,
#                   ore_tf.colorimagecb, ore_tf.caminfocb, ore_tf.process_image, main
# Nodes:
#                   Publishing Topics  - [ /tf ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw,
#                                           /camera/camera/aligned_depth_to_color/image_raw,
#                                           /camera/camera/color/camera_info ]


################### IMPORT MODULES #######################

import rclpy
import sys
import cv2
import math
import tf2_ros
import numpy as np
from rclpy.node import Node
from rclpy.duration import Duration
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import TransformStamped, PointStamped
from sensor_msgs.msg import CameraInfo, Image
from scipy.spatial.transform import Rotation as R

try:
    from tf2_geometry_msgs import do_transform_point
except ImportError:
    do_transform_point = None


##################### TASK CONSTANTS #######################

# Two ores of each type are spawned - six in all - told apart by an id of 1 or 2.
ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']

# The RealSense topics. The depth image is ALIGNED to the colour image.
color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'

# The parent frame every ore transform is published against.
base_frame = 'base_link'

# Azurite = blue, Malachite = green, Vanadinite = red.
# HSV_BOUNDS holds a LIST of (lower, upper) ranges per type so red -- which
# wraps around hue 0/180 -- can be built from two ranges OR'd together.
# Ore package (magenta/purple, Hue ~150) and table/rocks are cleanly filtered out.
HSV_BOUNDS = {
    'azurite_ore': [
        (np.array([90,  60,  20]),  np.array([135, 255, 255])),   # blue
    ],
    'malachite_ore': [
        (np.array([35,  60,  30]),  np.array([85,  255, 255])),   # green
    ],
    'vanadinite_ore': [
        (np.array([0,   70,  30]),  np.array([12,  255, 255])),   # red, low end
        (np.array([168, 70,  30]),  np.array([255, 255, 255])),   # red, high end (wrap)
    ],
}

MIN_CONTOUR_AREA = 120          # drop noise that isn't a real ore face
DEPTH_PATCH_HALF = 4            # median window half-size (pixels) for depth read (9x9 patch)
ORE_HEIGHT_M = 0.0762           # ore collision box height in meters
ORE_HALF_HEIGHT_M = ORE_HEIGHT_M / 2.0  # 0.0381 m correction from top face to center

# ----------------------------- ROI CONSTANTS -----------------------------
# Region of Interest (ROI) for ore table detection in the 640x480 camera frame.
# (x1, y1) is top-left, (x2, y2) is bottom-right.
# Set USE_ROI = True to restrict detections to the specified window.
USE_ROI = True
ROI_X1 = 430
ROI_Y1 = 214
ROI_X2 = 615
ROI_Y2 = 377

# Aliases matching previous task convention (task4c):
tray_x1, tray_y1, tray_x2, tray_y2 = ROI_X1, ROI_Y1, ROI_X2, ROI_Y2
# -------------------------------------------------------------------------


##################### FUNCTION DEFINITIONS #######################

def calculate_centroid(contour):
    '''
    Description:    Reduce a contour to a single centroid pixel, guarding
                    against a degenerate (zero-area) moment.

    Args:
        contour                 (ndarray):  A single OpenCV contour

    Returns:
        (cX, cY)                (tuple):    Integer centroid pixel, or None if degenerate
    '''
    M = cv2.moments(contour)
    if M['m00'] == 0:
        x, y, w, h = cv2.boundingRect(contour)
        return (x + w // 2, y + h // 2)
    cX = int(M['m10'] / M['m00'])
    cY = int(M['m01'] / M['m00'])
    return (cX, cY)


def detect_ores(image, roi=None):
    '''
    Description:    Function to detect the ores present in a colour image frame and
                    return the pixel location and the type of each one found.

    Args:
        image                   (Image):    Input colour image frame received from the camera topic
        roi                     (tuple):    Optional (x1, y1, x2, y2) bounding box to restrict detection

    Returns:
        center_ore_list         (list):     Center pixel (cX, cY) of every ore detected in the frame
        ore_type_list           (list):     Type of each ore detected, taken from 'ore_types'
    '''

    center_ore_list = []
    ore_type_list = []

    r_x1, r_y1, r_x2, r_y2 = roi if roi is not None else (ROI_X1, ROI_Y1, ROI_X2, ROI_Y2)

    # Draw ROI boundary on the debug image
    if USE_ROI or roi is not None:
        cv2.rectangle(image, (r_x1, r_y1), (r_x2, r_y2), (255, 255, 0), 2)
        cv2.putText(image, "ROI", (r_x1 + 10, r_y1 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    kernel = np.ones((5, 5), np.uint8)

    for ore_type, ranges in HSV_BOUNDS.items():
        # OR together every range for this type (red needs two; others need one).
        mask = None
        for lower, upper in ranges:
            part = cv2.inRange(hsv, lower, upper)
            mask = part if mask is None else cv2.bitwise_or(mask, part)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)

            # Check if contour falls within the ROI (same algorithm as task4c)
            if USE_ROI or roi is not None:
                cx_approx, cy_approx = x + w // 2, y + h // 2
                in_roi = (x >= r_x1 and y >= r_y1 and (x + w) <= r_x2 and (y + h) <= r_y2) or \
                         (r_x1 <= cx_approx <= r_x2 and r_y1 <= cy_approx <= r_y2)
                if not in_roi:
                    continue

            if cv2.contourArea(cnt) < MIN_CONTOUR_AREA:
                continue
            centroid = calculate_centroid(cnt)
            if centroid is None:
                continue

            center_ore_list.append(centroid)
            ore_type_list.append(ore_type)

            # Draw visual markers on the debug frame
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(image, centroid, 5, (0, 0, 255), -1)
            cv2.putText(image, ore_type, (centroid[0] - 30, centroid[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    return center_ore_list, ore_type_list


##################### CLASS DEFINITION #######################

class ore_tf(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to detect the ores in the cell and
                    broadcast a transform for each one.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ore_tf
        '''

        super().__init__('ore_tf_publisher')                                            # registering node

        ############ Topic SUBSCRIPTIONS ############

        self.color_cam_sub = self.create_subscription(Image, color_topic, self.colorimagecb, 10)
        self.depth_cam_sub = self.create_subscription(Image, depth_topic, self.depthimagecb, 10)
        self.cam_info_sub = self.create_subscription(CameraInfo, camera_info_topic, self.caminfocb, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        image_processing_rate = 0.2                                                     # rate of time to process image (seconds)
        self.bridge = CvBridge()                                                        # initialise CvBridge object for image conversion
        self.tf_buffer = tf2_ros.buffer.Buffer()                                        # buffer time used for listening transforms
        self.listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.br = tf2_ros.TransformBroadcaster(self)                                    # object as transform broadcaster to send transform wrt some frame_id
        self.timer = self.create_timer(image_processing_rate, self.process_image)       # timer called every 0.2s

        self.cv_image = None                                                            # colour raw image variable
        self.depth_image = None                                                         # depth image variable
        self.cam_info = None                                                            # camera intrinsics variable
        self.optical_frame = None                                                       # optical frame id from depth/camera_info

        # Per-type pixel tracking registry: {ore_type: {1: (u, v), 2: (u, v)}}
        self.ore_registry = {t: {} for t in ore_types}

        # Store resolved transforms: {child_frame_id: (base_x, base_y, base_z)}
        # Broadcast on every timer cycle to guarantee uninterrupted TF publication
        self.resolved_ores = {}


    def depthimagecb(self, data):
        '''
        Description:    Callback function for the aligned depth camera topic.
                        Use this function to receive the depth image and convert it to a CV2 image.

        Args:
            data (Image):    Input depth image frame received from the aligned depth camera topic
        '''
        try:
            depth = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
        except CvBridgeError as e:
            self.get_logger().error(f"Depth image conversion failed: {str(e)}")
            return

        # 16UC1 is millimetres -> convert to metres. 32FC1 is already metres.
        if depth.dtype == np.uint16:
            depth = depth.astype(np.float32) / 1000.0

        self.depth_image = depth
        if data.header.frame_id:
            self.optical_frame = data.header.frame_id


    def colorimagecb(self, data):
        '''
        Description:    Callback function for the colour camera raw topic.
                        Use this function to receive the raw image and convert it to a CV2 image.

        Args:
            data (Image):    Input coloured raw image frame received from the image_raw camera topic
        '''
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f"Color image conversion failed: {str(e)}")


    def caminfocb(self, data):
        '''
        Description:    Callback function for the camera info topic.
                        Use this function to receive the camera's intrinsic parameters.

        Args:
            data (CameraInfo):    Camera calibration published by the camera
        '''
        # k = [fx, 0, cx, 0, fy, cy, 0, 0, 1]
        k = data.k
        self.cam_info = {
            'fx': float(k[0]),
            'fy': float(k[4]),
            'cx': float(k[2]),
            'cy': float(k[5]),
        }
        if self.optical_frame is None and data.header.frame_id:
            self.optical_frame = data.header.frame_id


    def process_image(self):
        '''
        Description:    Timer function used to detect the ores, deproject them,
                        transform to base_link with height correction, match consistent IDs,
                        and broadcast transforms on /tf.
        '''

        # Return early until images and intrinsics are received
        if self.cv_image is None or self.depth_image is None or self.cam_info is None:
            return

        img = self.cv_image.copy()
        center_list, type_list = detect_ores(img)

        fx, fy = self.cam_info['fx'], self.cam_info['fy']
        cx, cy = self.cam_info['cx'], self.cam_info['cy']
        h, w = self.depth_image.shape[:2]

        # Determine optical frame ID
        opt_frame = self.optical_frame if self.optical_frame else 'camera_color_optical_frame'

        # Look up camera-to-base_link transform
        try:
            tf_stamped = self.tf_buffer.lookup_transform(
                base_frame, opt_frame,
                rclpy.time.Time(), timeout=Duration(seconds=0.05))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as e:
            self.get_logger().warn(f"TF lookup failed ({base_frame} -> {opt_frame}): {str(e)}",
                                   throttle_duration_sec=2.0)
            return

        # Prepare transform math
        t_trans = tf_stamped.transform.translation
        t_rot = tf_stamped.transform.rotation
        rot_mat = R.from_quat([t_rot.x, t_rot.y, t_rot.z, t_rot.w])
        trans_vec = np.array([t_trans.x, t_trans.y, t_trans.z])

        # Group detections by ore type
        detections_by_type = {t: [] for t in ore_types}

        for (u, v), ore_type in zip(center_list, type_list):
            if not (0 <= u < w and 0 <= v < h):
                continue

            # Median depth over a small window around the centroid
            y0, y1 = max(0, v - DEPTH_PATCH_HALF), min(h, v + DEPTH_PATCH_HALF + 1)
            x0, x1 = max(0, u - DEPTH_PATCH_HALF), min(w, u + DEPTH_PATCH_HALF + 1)
            patch = self.depth_image[y0:y1, x0:x1]
            valid = patch[np.isfinite(patch) & (patch > 0.1)]
            if valid.size == 0:
                continue
            z = float(np.median(valid))

            # Deproject (u, v, z) into the camera's optical frame
            X_cam = (float(u) - cx) * z / fx
            Y_cam = (float(v) - cy) * z / fy
            Z_cam = z

            # Transform into base_link frame
            p_cam = np.array([X_cam, Y_cam, Z_cam])
            p_base = rot_mat.apply(p_cam) + trans_vec

            # Correct for measured top face -> center of ore
            base_x = float(p_base[0])
            base_y = float(p_base[1])
            base_z = float(p_base[2]) 

            detections_by_type[ore_type].append({
                'pixel': (u, v),
                'base_pos': (base_x, base_y, base_z)
            })

        # Match and assign IDs for each ore type
        # For each ore type: ore_1 is at base_y ~ -0.645 (larger y), ore_2 is at base_y ~ -0.785 (smaller y).
        for ore_type, dets in detections_by_type.items():
            if not dets:
                continue

            reg = self.ore_registry[ore_type]

            if len(dets) >= 2:
                # If we have at least 2 detections
                if not reg:
                    # Initial assignment: sort by base_y descending (larger base_y -> id 1, smaller -> id 2)
                    dets_sorted = sorted(dets, key=lambda d: d['base_pos'][1], reverse=True)
                    reg[1] = dets_sorted[0]['pixel']
                    reg[2] = dets_sorted[1]['pixel']
                    self.resolved_ores[f"{ore_type}_1"] = dets_sorted[0]['base_pos']
                    self.resolved_ores[f"{ore_type}_2"] = dets_sorted[1]['base_pos']
                else:
                    # Registry exists: match by minimum total pixel Euclidean distance
                    p0 = dets[0]['pixel']
                    p1 = dets[1]['pixel']
                    t1 = reg.get(1, p0)
                    t2 = reg.get(2, p1)

                    d_direct = math.hypot(p0[0]-t1[0], p0[1]-t1[1]) + math.hypot(p1[0]-t2[0], p1[1]-t2[1])
                    d_cross  = math.hypot(p0[0]-t2[0], p0[1]-t2[1]) + math.hypot(p1[0]-t1[0], p1[1]-t1[1])

                    if d_direct <= d_cross:
                        reg[1] = p0
                        reg[2] = p1
                        self.resolved_ores[f"{ore_type}_1"] = dets[0]['base_pos']
                        self.resolved_ores[f"{ore_type}_2"] = dets[1]['base_pos']
                    else:
                        reg[1] = p1
                        reg[2] = p0
                        self.resolved_ores[f"{ore_type}_1"] = dets[1]['base_pos']
                        self.resolved_ores[f"{ore_type}_2"] = dets[0]['base_pos']

            elif len(dets) == 1:
                det = dets[0]
                p = det['pixel']
                by = det['base_pos'][1]

                if not reg:
                    # Midpoint between -0.645 and -0.785 is -0.715
                    assigned_id = 1 if by > -0.715 else 2
                    reg[assigned_id] = p
                    self.resolved_ores[f"{ore_type}_{assigned_id}"] = det['base_pos']
                else:
                    # Match to nearest existing registered pixel
                    if 1 in reg and 2 in reg:
                        d1 = math.hypot(p[0]-reg[1][0], p[1]-reg[1][1])
                        d2 = math.hypot(p[0]-reg[2][0], p[1]-reg[2][1])
                        assigned_id = 1 if d1 <= d2 else 2
                    elif 1 in reg:
                        assigned_id = 1 if math.hypot(p[0]-reg[1][0], p[1]-reg[1][1]) < 60 else 2
                    else:
                        assigned_id = 2 if math.hypot(p[0]-reg[2][0], p[1]-reg[2][1]) < 60 else 1

                    reg[assigned_id] = p
                    self.resolved_ores[f"{ore_type}_{assigned_id}"] = det['base_pos']

        # Broadcast every resolved ore on every timer cycle
        now = self.get_clock().now().to_msg()
        for child_frame, (bx, by, bz) in self.resolved_ores.items():
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = base_frame
            t.child_frame_id = child_frame
            t.transform.translation.x = float(bx)
            t.transform.translation.y = float(by)
            t.transform.translation.z = float(bz)
            t.transform.rotation.x = 0.0
            t.transform.rotation.y = 0.0
            t.transform.rotation.z = 0.0
            t.transform.rotation.w = 1.0
            self.br.sendTransform(t)

        cv2.imshow("Ore Detection", img)
        cv2.imwrite('SC#5062_task1A_detection.png', img)
        cv2.waitKey(1)


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the ore_tf
                    class to perform its task
    '''

    rclpy.init(args=sys.argv)                                       # initialisation

    node = rclpy.create_node('ore_tf_process')                      # creating ROS node

    node.get_logger().info('Node created: Ore tf process')          # logging information

    ore_tf_class = ore_tf()                                         # creating a new object for class 'ore_tf'

    rclpy.spin(ore_tf_class)                                        # spinning on the object to make it alive in ROS 2 DDS

    ore_tf_class.destroy_node()                                     # destroy node after spin ends

    rclpy.shutdown()                                                # shutdown process


if __name__ == '__main__':

    main()