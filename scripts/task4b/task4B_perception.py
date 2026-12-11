#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 3B of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          5062
# Author List:      Anudeep, Karthik, Kalesha Shaik, Naveen Pagidela
# Filename:         task4A_perception.py
# Functions:
#                   make_gamma_lut, preprocess_image, calculate_centroid, detect_ores,
#                   top_face_point, contour_depth, detect_package, ore_tf.__init__,
#                   ore_tf.depthimagecb, ore_tf.colorimagecb, ore_tf.caminfocb,
#                   ore_tf.process_image, show_debug_windows, main
# Nodes:
#                   Publishing Topics  - [ /tf ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw,
#                                           /camera/camera/aligned_depth_to_color/image_raw,
#                                           /camera/camera/color/camera_info,
#                                           /task3b/package_removed ]


################### IMPORT MODULES #######################

import rclpy
import signal
import sys
import cv2
import math
import tf2_ros
import numpy as np
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.duration import Duration
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import TransformStamped, PointStamped
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool
from scipy.spatial.transform import Rotation as R

try:
    from tf2_geometry_msgs import do_transform_point
except ImportError:
    do_transform_point = None


##################### TASK CONSTANTS #######################

# Two ores of each type are spawned - six in all - told apart by an id of 1 or 2.
ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']
# Packages are numbered in the order they drop onto the eBot: ore_package_1, ore_package_2.
package_frames = ['ore_package_1', 'ore_package_2']
package_removed_topic = '/task3b/package_removed'     # sent by the arm after each lift

# The RealSense topics. The depth image is ALIGNED to the colour image.
color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'

# The parent frame every ore transform is published against.
base_frame = 'base_link'

# Azurite = blue, Malachite = green, Vanadinite = red.
# HSV_BOUNDS holds a LIST of (lower, upper) ranges per type so red -- which
# wraps around hue 0/180 -- can be built from two ranges OR'd together.
# OpenCV hue range is 0-179.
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
        (np.array([168, 70,  30]),  np.array([179, 255, 255])),   # red, high end (wrap)
    ],
}

PACKAGE_HSV_BOUNDS = [
    (np.array([135, 45, 25]), np.array([179, 255, 255])),
]
PACKAGE_MIN_CONTOUR_AREA = 250
# A package is published only while it is on the eBot beside the arm. The eBot's handover
# pose, map (0.0, 1.9), is (0.60, 0.04) from the arm's base at map (-0.597, 1.865). This
# also keeps a package already lying in the crusher (x = -0.80) from being picked up again.
PACKAGE_SPOT_XY = (0.60, 0.035)
PACKAGE_SPOT_RADIUS_M = 0.45
PACKAGE_Z_RANGE = (-0.30, 0.50)
# After a lift the spot must stay empty this long before the next package is numbered, so
# the package still hanging from the arm is not published as the next one.
PACKAGE_CLEAR_S = 5.0

MIN_CONTOUR_AREA = 120          # drop noise that isn't a real ore face
DEPTH_PATCH_HALF = 4            # median window half-size (pixels) for depth read (9x9 patch)
ORE_HEIGHT_M = 0.0762           # ore collision box height in meters
ORE_HALF_HEIGHT_M = ORE_HEIGHT_M / 2.0  # 0.0381 m correction from top face to center

# ----------------------------- TRACKING CONSTANTS -----------------------------
TRACK_TIMEOUT_S = 1.0           # drop a frame if the ore hasn't been seen for this long
TRACK_GATE_M = 0.15             # max base_link movement between cycles to count as same ore
DEDUP_PIXELS = 25               # detections closer than this (pixels) are the same ore
MAX_ORES_PER_KIND = 4           # ids run 1..MAX_ORES_PER_KIND per kind
# -------------------------------------------------------------------------------

# ----------------------------- ROI CONSTANTS -----------------------------
# Region of Interest (ROI) for ore table detection in the 640x480 camera frame.
# (x1, y1) is top-left, (x2, y2) is bottom-right.
# Set USE_ROI = True to restrict detections to the specified window.
USE_ROI = True
ROI_X1 = 410
ROI_Y1 = 195
ROI_X2 = 630
ROI_Y2 = 415

# Measured from the home-pose camera: real ores on the belt deproject to
# base_link z = -0.066..-0.064; red clutter on the arm body sits at z ~ +0.4,
# the hazard stripe on the ramp at z ~ -0.55, the placement bins at y > 0.
# The pixel ROI alone cannot separate these, so every ore is gated in 3-D too.
ORE_GATE_X = (-0.80, 0.35)
ORE_GATE_Y = (-1.05, -0.40)
ORE_GATE_Z = (-0.11, -0.02)
# An ore at the far end of the belt read 10 cm low (its patch and contour depths came from
# the ground behind it) and was never published. As a last resort every pixel of the
# ore's outline is deprojected with its own depth, and the points at ore-top height on the
# belt (inside the gate) give the position - background pixels simply drop out.
TOP_FACE_MIN_POINTS = 7

# Live debug windows: detections, ore mask and depth. Set False when headless.
SHOW_IMAGE = True
DEPTH_VIEW_MAX_M = 2.0          # depth mapped onto the full colour scale (metres)

# Aliases matching previous task convention (task4c):
tray_x1, tray_y1, tray_x2, tray_y2 = ROI_X1, ROI_Y1, ROI_X2, ROI_Y2
# -------------------------------------------------------------------------

# ----------------------- NEW: PREPROCESSING CONSTANTS -----------------------
# Real-world colour-image preprocessing layer (adapted from the lane detector's
# preprocess_roi). Every enhancement works on the V (brightness) channel only,
# so the hue that the HSV_BOUNDS rely on is never altered.
USE_PREPROCESS = True           # master switch; False = raw image exactly as before
PREP_BLUR_KERNEL = 3            # Gaussian blur size (odd). 1 disables blur. Cuts sensor noise
PREP_LOW_LIGHT_THRESHOLD = 80.0 # mean V inside the ROI below this -> apply gamma brightening
PREP_LOW_LIGHT_GAMMA = 1.70     # gamma > 1 brightens dark pixels
PREP_ENABLE_CLAHE = True        # allow conditional CLAHE on the V channel
PREP_CLAHE_CLIP = 2.0           # CLAHE clip limit
PREP_CLAHE_TILE = 4             # CLAHE tile grid size (tile x tile)
PREP_CLAHE_STD_THRESHOLD = 42.0 # CLAHE only if V std-dev in the ROI is below this (flat/low contrast)
PREP_CLAHE_ILLUM_THRESHOLD = 24.0  # ... or if the coarse 16x8 brightness map varies more than this
PREP_LOG_PERIOD_S = 5.0         # throttle for the preprocessing diagnostic log
# -------------------------------------------------------------------------


##################### FUNCTION DEFINITIONS #######################

def make_gamma_lut(gamma):
    '''
    NEW
    Description:    Build a 256-entry lookup table for gamma correction.
                    gamma > 1 brightens dark pixels (inverse-gamma mapping).

    Args:
        gamma                   (float):    Gamma value (> 1 brightens)

    Returns:
        lut                     (ndarray):  uint8 lookup table of length 256
    '''
    gamma = max(0.1, float(gamma))
    values = np.arange(256, dtype=np.float32) / 255.0
    return np.clip(255.0 * np.power(values, 1.0 / gamma), 0, 255).astype(np.uint8)


# NEW: built once at import so no per-frame cost
_GAMMA_LUT = make_gamma_lut(PREP_LOW_LIGHT_GAMMA)
_CLAHE = cv2.createCLAHE(clipLimit=max(0.1, PREP_CLAHE_CLIP),
                         tileGridSize=(max(2, PREP_CLAHE_TILE), max(2, PREP_CLAHE_TILE)))


def preprocess_image(image):
    '''
    NEW
    Description:    Real-world preprocessing layer for the colour image, run before any
                    colour segmentation. Steps:
                      1. Gaussian blur to suppress sensor noise.
                      2. Measure brightness / contrast / illumination variation of the V
                         channel inside the ROI (the table area), so the arm, ramp and
                         background do not skew the decision.
                      3. Gamma brightening of V only when the scene is dark.
                      4. CLAHE on V only when the scene is flat or unevenly lit.
                    Only V is modified, so hue (what HSV_BOUNDS depend on) is preserved.

    Args:
        image                   (ndarray):  BGR colour image

    Returns:
        enhanced                (ndarray):  BGR image after preprocessing
        stats                   (dict):     brightness, global_std, illumination_variation,
                                            gamma_used, clahe_used
    '''
    stats = {
        'brightness': 0.0,
        'global_std': 0.0,
        'illumination_variation': 0.0,
        'gamma_used': False,
        'clahe_used': False,
    }
    if not USE_PREPROCESS:
        return image, stats

    out = image
    blur = max(1, int(PREP_BLUR_KERNEL))
    if blur % 2 == 0:
        blur += 1
    if blur > 1:
        out = cv2.GaussianBlur(out, (blur, blur), 0)

    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    h_img, s_img, v_img = cv2.split(hsv)

    # Statistics come from the ROI only (falls back to the full frame if the ROI is empty).
    ih, iw = v_img.shape[:2]
    ry1, ry2 = max(0, ROI_Y1), min(ih, ROI_Y2)
    rx1, rx2 = max(0, ROI_X1), min(iw, ROI_X2)
    v_roi = v_img[ry1:ry2, rx1:rx2] if (ry2 > ry1 and rx2 > rx1) else v_img

    mean_brightness = float(np.mean(v_roi))
    global_std = float(np.std(v_roi))
    # Coarse 16x8 brightness map: cheap detector of uneven illumination.
    small = cv2.resize(v_roi, (16, 8), interpolation=cv2.INTER_AREA)
    illumination_variation = float(np.std(small.astype(np.float32)))

    stats['brightness'] = mean_brightness
    stats['global_std'] = global_std
    stats['illumination_variation'] = illumination_variation

    # Conditional gamma brightening (dark scene only).
    if mean_brightness < PREP_LOW_LIGHT_THRESHOLD:
        v_img = cv2.LUT(v_img, _GAMMA_LUT)
        stats['gamma_used'] = True

    # Conditional CLAHE (flat / unevenly lit scene only).
    use_clahe = PREP_ENABLE_CLAHE and (
        global_std < PREP_CLAHE_STD_THRESHOLD
        or illumination_variation > PREP_CLAHE_ILLUM_THRESHOLD)
    if use_clahe:
        v_img = _CLAHE.apply(v_img)
        stats['clahe_used'] = True

    if stats['gamma_used'] or stats['clahe_used']:
        out = cv2.cvtColor(cv2.merge((h_img, s_img, v_img)), cv2.COLOR_HSV2BGR)

    return out, stats


def calculate_centroid(contour):
    '''
    Description:    Reduce a contour to a single centroid pixel, guarding
                    against a degenerate (zero-area) moment.

    Args:
        contour                 (ndarray):  A single OpenCV contour

    Returns:
        (cX, cY)                (tuple):    Integer centroid pixel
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
        contour_list            (list):     The contour of each ore, for reading its depth
    '''

    center_ore_list = []
    ore_type_list = []
    contour_list = []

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
            contour_list.append(cnt)

            # Draw visual markers on the debug frame
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(image, centroid, 5, (0, 0, 255), -1)
            cv2.putText(image, ore_type, (centroid[0] - 30, centroid[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    return center_ore_list, ore_type_list, contour_list


def top_face_point(depth_image, contour, intrinsics, rot_mat, trans_vec):
    '''
    Description:    Deprojects every pixel inside the ore's outline with its own depth and
                    returns the median base_link point of those that fall inside the ore
                    gate (the ore's top face), or None if too few do.

    Args:
        depth_image             (ndarray):  Aligned depth image, metres
        contour                 (ndarray):  The ore's contour in the colour image
        intrinsics              (tuple):    (fx, fy, cx, cy)
        rot_mat                 (Rotation): camera -> base_link rotation
        trans_vec               (ndarray):  camera -> base_link translation

    Returns:
        point                   (ndarray):  (x, y, z) in base_link, or None
    '''
    fx, fy, cx, cy = intrinsics
    mask = np.zeros(depth_image.shape[:2], np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    vs, us = np.nonzero(mask)
    d = depth_image[vs, us].astype(float)
    ok = np.isfinite(d) & (d > 0.1)
    if ok.sum() < TOP_FACE_MIN_POINTS:
        return None
    us, vs, d = us[ok], vs[ok], d[ok]
    cam = np.stack([(us - cx) * d / fx, (vs - cy) * d / fy, d], axis=1)
    pts = rot_mat.apply(cam) + trans_vec
    inside = ((pts[:, 0] >= ORE_GATE_X[0]) & (pts[:, 0] <= ORE_GATE_X[1])
              & (pts[:, 1] >= ORE_GATE_Y[0]) & (pts[:, 1] <= ORE_GATE_Y[1])
              & (pts[:, 2] >= ORE_GATE_Z[0]) & (pts[:, 2] <= ORE_GATE_Z[1]))
    if inside.sum() < TOP_FACE_MIN_POINTS:
        return None
    return np.median(pts[inside], axis=0)


def contour_depth(depth_image, contour):
    '''
    Description:    Median depth over the ore's own pixels. A fixed patch at the centroid
                    spills onto the background for an ore at the belt's edge or end, and
                    its median then lands on the ground behind it.

    Args:
        depth_image             (ndarray):  Aligned depth image, metres
        contour                 (ndarray):  The ore's contour in the colour image

    Returns:
        depth                   (float):    Median depth in metres, or None if no valid pixel
    '''
    mask = np.zeros(depth_image.shape[:2], np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    inner = cv2.erode(mask, np.ones((3, 3), np.uint8))
    for m in (inner, mask):
        vals = depth_image[m > 0]
        vals = vals[np.isfinite(vals) & (vals > 0.1)]
        if vals.size:
            return float(np.median(vals))
    return None


def detect_package(image):
    """Return the centre pixels of all package-coloured blobs, largest first."""

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = None
    for lower, upper in PACKAGE_HSV_BOUNDS:
        part = cv2.inRange(hsv, lower, upper)
        mask = part if mask is None else cv2.bitwise_or(mask, part)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = [c for c in contours if cv2.contourArea(c) >= PACKAGE_MIN_CONTOUR_AREA]
    candidates.sort(key=cv2.contourArea, reverse=True)
    return [calculate_centroid(c) for c in candidates]


def show_debug_windows(clean_image, annotated_image, depth_image, contour_list, package_pixel):
    '''
    Description:    Show the detections, the ore-only mask and the depth image.

    Args:
        clean_image             (ndarray):  Preprocessed BGR image, before any drawing
        annotated_image         (ndarray):  BGR image with the ROI and ore markers drawn
        depth_image             (ndarray):  Aligned depth image, metres
        contour_list            (list):     Contours of the ores to leave unmasked
        package_pixel           (tuple):    Package centre pixel, or None
    '''
    view = annotated_image.copy()
    if package_pixel is not None:
        cv2.circle(view, package_pixel, 5, (255, 0, 255), -1)
        cv2.putText(view, 'ore_package', (package_pixel[0] - 30, package_pixel[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)

    # Black out everything except the confirmed ores
    mask = np.zeros(clean_image.shape[:2], np.uint8)
    cv2.drawContours(mask, contour_list, -1, 255, thickness=cv2.FILLED)

    depth = np.nan_to_num(depth_image, nan=0.0, posinf=0.0, neginf=0.0)
    depth = np.clip(depth / DEPTH_VIEW_MAX_M * 255.0, 0, 255).astype(np.uint8)

    cv2.imshow('ore_detection', view)
    cv2.imshow('ore_mask', cv2.bitwise_and(clean_image, clean_image, mask=mask))
    cv2.imshow('ore_depth', cv2.applyColorMap(depth, cv2.COLORMAP_JET))
    cv2.waitKey(1)                                  # lets OpenCV redraw the windows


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

        # Sim time, like the other three nodes: the arm compares these transform stamps
        # with its own (sim) clock to drop stale ones.
        super().__init__(
            'ore_tf_publisher',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])                                            # registering node

        ############ Topic SUBSCRIPTIONS ############

        self.color_cam_sub = self.create_subscription(Image, color_topic, self.colorimagecb, 10)
        self.depth_cam_sub = self.create_subscription(Image, depth_topic, self.depthimagecb, 10)
        self.cam_info_sub = self.create_subscription(CameraInfo, camera_info_topic, self.caminfocb, 10)

        self.package_removed_sub = self.create_subscription(
            Bool, package_removed_topic, self.packageremovedcb, 10)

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

        # Live tracks: {ore_type: {id: {'pos': (x, y, z), 'pixel': (u, v), 'last': seconds}}}
        # Only ores currently being tracked are broadcast; stale ones time out.
        self.tracks = {t: {} for t in ore_types}
        self.packages_removed = 0           # packages the arm has lifted off the eBot
        self.spot_clearing = False          # True until a lifted package has left the spot
        self.spot_empty_since = None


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


    def packageremovedcb(self, data):
        '''
        Description:    Callback for the arm's notice that it lifted the package off the eBot.

        Args:
            data (Bool):    True when a package has been removed
        '''
        if data.data and not self.spot_clearing:
            self.packages_removed += 1
            self.spot_clearing = True
            self.spot_empty_since = None


    def process_image(self):
        '''
        Description:    Timer function used to detect the ores, deproject them,
                        transform to base_link with height correction, track them with
                        consistent ids, and broadcast transforms on /tf.
        '''

        # Return early until images and intrinsics are received
        if self.cv_image is None or self.depth_image is None or self.cam_info is None:
            return

        img = self.cv_image.copy()

        # UPDATED: run the real-world preprocessing layer (blur + conditional gamma /
        # CLAHE on the V channel) before any colour segmentation.
        img, prep_stats = preprocess_image(img)
        if USE_PREPROCESS:
            self.get_logger().info(
                f"prep: brightness={prep_stats['brightness']:.1f} "
                f"std={prep_stats['global_std']:.1f} "
                f"illum_var={prep_stats['illumination_variation']:.1f} "
                f"gamma={prep_stats['gamma_used']} clahe={prep_stats['clahe_used']}",
                throttle_duration_sec=PREP_LOG_PERIOD_S)

        clean = img.copy()                              # detect_ores draws on img
        center_list, type_list, contour_list = detect_ores(img)
        package_pixels = detect_package(img)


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
            # Keep the windows live; no ore can be confirmed without TF, so the mask is empty
            if SHOW_IMAGE:
                show_debug_windows(clean, img, self.depth_image, [], None)
            return

        # Prepare transform math
        t_trans = tf_stamped.transform.translation
        t_rot = tf_stamped.transform.rotation
        rot_mat = R.from_quat([t_rot.x, t_rot.y, t_rot.z, t_rot.w])
        trans_vec = np.array([t_trans.x, t_trans.y, t_trans.z])

        # Group detections by ore type
        detections_by_type = {t: [] for t in ore_types}

        same_size = self.depth_image.shape[:2] == img.shape[:2]
        ore_contours = []                               # detections that pass the 3-D gate
        for (u, v), ore_type, cnt in zip(center_list, type_list, contour_list):
            if not (0 <= u < w and 0 <= v < h):
                continue

            # The centroid patch is what every successful pick was measured with; the
            # ore's own pixels are only a fallback, for an ore whose patch spills onto
            # the background (they read the top ~2 mm high, which costs magnet contact).
            y0, y1 = max(0, v - DEPTH_PATCH_HALF), min(h, v + DEPTH_PATCH_HALF + 1)
            x0, x1 = max(0, u - DEPTH_PATCH_HALF), min(w, u + DEPTH_PATCH_HALF + 1)
            patch = self.depth_image[y0:y1, x0:x1]
            valid = patch[np.isfinite(patch) & (patch > 0.1)]
            depths = [float(np.median(valid))] if valid.size else []
            if same_size:
                z_contour = contour_depth(self.depth_image, cnt)
                if z_contour is not None:
                    depths.append(z_contour)

            base = None
            for z in depths:
                p_cam = np.array([(float(u) - cx) * z / fx, (float(v) - cy) * z / fy, z])
                cand = rot_mat.apply(p_cam) + trans_vec
                if base is None:
                    base = cand
                if (ORE_GATE_X[0] <= cand[0] <= ORE_GATE_X[1]
                        and ORE_GATE_Y[0] <= cand[1] <= ORE_GATE_Y[1]
                        and ORE_GATE_Z[0] <= cand[2] <= ORE_GATE_Z[1]):
                    base = cand
                    break
            else:
                top = (top_face_point(self.depth_image, cnt, (fx, fy, cx, cy), rot_mat, trans_vec)
                       if same_size else None)
                if top is not None:
                    base = top
                    self.get_logger().info(
                        f'{ore_type} at pixel ({u}, {v}): located from its top-face pixels at '
                        f'({base[0]:.3f}, {base[1]:.3f}, {base[2]:.3f})', throttle_duration_sec=5.0)
                else:
                    if base is not None and -0.30 < base[2] < 0.20 and base[1] < 0.0:
                        self.get_logger().warn(
                            f'{ore_type} at pixel ({u}, {v}) -> base_link '
                            f'({base[0]:.3f}, {base[1]:.3f}, {base[2]:.3f}) is outside the ore gate',
                            throttle_duration_sec=2.0)
                    continue

            ore_contours.append(cnt)
            base_x, base_y, base_z = (float(c) for c in base)

            detections_by_type[ore_type].append({
                'pixel': (u, v),
                'base_pos': (base_x, base_y, base_z)
            })

        # The largest package-coloured blob that is at the handover spot beside the arm
        package_pixel = None
        package_position = None
        for u, v in package_pixels:
            if not (0 <= u < w and 0 <= v < h):
                continue
            y0, y1 = max(0, v - DEPTH_PATCH_HALF), min(h, v + DEPTH_PATCH_HALF + 1)
            x0, x1 = max(0, u - DEPTH_PATCH_HALF), min(w, u + DEPTH_PATCH_HALF + 1)
            patch = self.depth_image[y0:y1, x0:x1]
            valid = patch[np.isfinite(patch) & (patch > 0.1)]
            if not valid.size:
                continue
            z = float(np.median(valid))
            p_cam = np.array([(float(u) - cx) * z / fx, (float(v) - cy) * z / fy, z])
            p_base = rot_mat.apply(p_cam) + trans_vec
            if not PACKAGE_Z_RANGE[0] <= p_base[2] <= PACKAGE_Z_RANGE[1]:
                continue
            off = math.hypot(p_base[0] - PACKAGE_SPOT_XY[0], p_base[1] - PACKAGE_SPOT_XY[1])
            if off > PACKAGE_SPOT_RADIUS_M:
                self.get_logger().info(
                    f'Package colour at ({p_base[0]:.2f}, {p_base[1]:.2f}, {p_base[2]:.2f}) is '
                    f'{off:.2f} m from the handover spot; not published', throttle_duration_sec=5.0)
                continue
            package_pixel = (u, v)
            package_position = tuple(float(c) for c in p_base)
            break

        if self.spot_clearing:
            t_now = self.get_clock().now().nanoseconds / 1e9
            if package_position is not None:
                self.spot_empty_since = None            # the lifted package is still there
            elif self.spot_empty_since is None:
                self.spot_empty_since = t_now
            elif t_now - self.spot_empty_since >= PACKAGE_CLEAR_S:
                self.spot_clearing = False
            package_position = None

        if SHOW_IMAGE:
            show_debug_windows(clean, img, self.depth_image, ore_contours, package_pixel)

        now_s = self.get_clock().now().nanoseconds / 1e9

        for ore_type in ore_types:
            tracks = self.tracks[ore_type]

            # 1. Merge duplicate contours belonging to the same ore
            dets = []
            for d in detections_by_type[ore_type]:
                if all(math.hypot(d['pixel'][0] - e['pixel'][0],
                                  d['pixel'][1] - e['pixel'][1]) > DEDUP_PIXELS
                       for e in dets):
                    dets.append(d)

            # 2. Match detections to existing tracks (closest first, within gate)
            pairs = []
            for i, d in enumerate(dets):
                for tid, tr in tracks.items():
                    dist = math.dist(d['base_pos'], tr['pos'])
                    if dist < TRACK_GATE_M:
                        pairs.append((dist, i, tid))
            pairs.sort()
            used_det, used_id = set(), set()
            for dist, i, tid in pairs:
                if i in used_det or tid in used_id:
                    continue
                used_det.add(i)
                used_id.add(tid)
                tracks[tid].update(pos=dets[i]['base_pos'],
                                   pixel=dets[i]['pixel'], last=now_s)

            # 3. New ores get the lowest free number, starting from 1
            new = [d for i, d in enumerate(dets) if i not in used_det]
            new.sort(key=lambda d: d['base_pos'][1], reverse=True)
            for d in new:
                free = [n for n in range(1, MAX_ORES_PER_KIND + 1) if n not in tracks]
                if not free:
                    break
                tracks[free[0]] = {'pos': d['base_pos'], 'pixel': d['pixel'],
                                   'last': now_s}

            # 4. Forget ores that are no longer seen
            for tid in [k for k, tr in tracks.items()
                        if now_s - tr['last'] > TRACK_TIMEOUT_S]:
                del tracks[tid]

        # Broadcast only ores currently being tracked
        now = self.get_clock().now().to_msg()
        for ore_type in ore_types:
            for tid, tr in self.tracks[ore_type].items():
                bx, by, bz = tr['pos']
                t = TransformStamped()
                t.header.stamp = now
                t.header.frame_id = base_frame
                t.child_frame_id = f"{ore_type}_{tid}"      # e.g. vanadinite_ore_1
                t.transform.translation.x = float(bx)
                t.transform.translation.y = float(by)
                t.transform.translation.z = float(bz)
                t.transform.rotation.x = 0.0
                t.transform.rotation.y = 0.0
                t.transform.rotation.z = 0.0
                t.transform.rotation.w = 1.0
                self.br.sendTransform(t)

        if package_position is not None and self.packages_removed < len(package_frames):
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = base_frame
            t.child_frame_id = package_frames[self.packages_removed]
            t.transform.translation.x = package_position[0]
            t.transform.translation.y = package_position[1]
            t.transform.translation.z = package_position[2]
            t.transform.rotation.w = 1.0
            self.br.sendTransform(t)



##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the ore_tf
                    class to perform its task
    '''

    rclpy.init(args=sys.argv)
    process = rclpy.create_node('ore_tf_process')
    process.get_logger().info('Node created: Ore tf process')
    node = None
    try:
        node = ore_tf()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass                                    # Ctrl+C: exit cleanly (the evaluator waits for it)
    finally:
        # ros2 launch forwards a second SIGINT; ignore it so cleanup finishes.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if node is not None:
            node.destroy_node()
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':

    main()