#!/usr/bin/env python3


"""
*****************************************************************************
*
*               ===============================================
*                  StrataCobot (SC) Theme (eYRC 2026-27)
*               ===============================================
*
*  This script should be used to implement Task 3B of StrataCobot (SC) Theme
*  (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************
"""

# Team ID:      5062
# Author List:  Anudeep, Karthik, Kalesha, Naveen
# Filename:     task4B_manipulation.py
# Functions:    normalise_ore_name, get_waypoint, get_transit_z,
#               quat_to_matrix, tilt_error, plan_transit_route,
#               build_ur_chain, FilteredDerivative, arm_waypoints, main
# Nodes:        Publishing Topics  - [ /delta_twist_cmds, /delta_joint_cmds,
#                                      /task3b/package_removed ]
#               Subscribing Topics - [ /tcp_pose_raw, /joint_states,
#                                      /arm_status, /tf,
#                                      /ur7e/end_effector/force_magnitude ]
#               Service Clients    - [ /magnet, /magnet_status,
#                                      switch_controller,
#                                      unlock_protective_stop ]


# --------------------------------------------------------------------------
# Imports
# --------------------------------------------------------------------------

import rclpy
import signal
import sys
import re  # Ore name normalisation
import math
import numpy as np
import PyKDL as kdl
import tf2_ros  # Ore TF lookups
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float32, Int32
from std_srvs.srv import SetBool, Trigger  # Magnet services

# --------------------------------------------------------------------------
# Task constants
# --------------------------------------------------------------------------

# Tool waypoints in base_link (metres), listed in visiting order. The tool
# must hold each one for at least two seconds. base_link is the UR7e's own
# frame, not the Gazebo world frame, so keep the signs as written.
# Only the Z of waypoint 2 is used (as the transit height); its X/Y are never
# visited.
waypoints = [
    (-0.4085, -0.5379, 0.1967),  # Waypoint 1
    (-0.8000, -0.0005, 0.3967),  # Waypoint 2 (Z only)
    (-0.5730,  0.5380, 0.1967),  # Waypoint 3
    (-0.4097,  0.5380, 0.1967),  # Waypoint 4
    (-0.1163,  0.5380, 0.1967),  # Waypoint 5
]

# Command interfaces. Only one is active at a time; messages sent to the other
# are accepted and ignored.
servo_ns = '/ur_arm_controller'
twist_controller = 'delta_twist_controller'
joint_controller = 'delta_joint_controller'

# The only frame a twist may be stamped with; other frames are rejected, not
# converted. Note that 'base' is base_link rotated by 180 degrees.
base_frame = 'base_link'

# JointJog velocities are matched to these names, in this order.
joint_names = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]

# Command speed limits. The servo reports max_tcp_speed 0.25 m/s,
# max_tcp_rot_speed 0.6 rad/s, max_joint_velocity 0.6 rad/s and
# max_joint_acceleration 0.8 rad/s^2 (`ros2 param get /ur_arm_controller`).
cap_linear_mps = 0.23  # Tool linear speed
cap_angular_rps = 0.55  # Tool angular speed
cap_joint_rps = 0.6  # Per joint, before JOINT_CAP_MARGIN

# Dead-man timeout: the arm stops this long after the last command.
command_timeout_s = 0.15


# --------------------------------------------------------------------------
# Waypoint selection and ore mapping
# --------------------------------------------------------------------------

# 1-based lookup table built from `waypoints`.
WAYPOINT_DICT = {i + 1: xyz for i, xyz in enumerate(waypoints)}

# Waypoint from which ores are picked.
PICKUP_WAYPOINT = 1

# Waypoints that are never a destination (get_waypoint() rejects them).
SKIPPED_WAYPOINTS = frozenset({2})

# Waypoint whose Z is the transit height between pickup and placement.
TRANSIT_WAYPOINT = 2

# Placement waypoint for each ore type.
ORE_TO_WAYPOINT = {
    'vanadinite': 3,
    'malachite': 4,
    'azurite': 5,
}

# Colour to mineral aliases. Perception names its frames after the mineral;
# both 'orange' and 'red' mean vanadinite.
COLOUR_TO_ORE = {
    'orange': 'vanadinite',
    'red': 'vanadinite',
    'green': 'malachite',
    'blue': 'azurite',
}

# Ore TF frames broadcast by the perception node: '<type>_ore_<id>', id 1 to 4.
ORE_FRAME_NAMES = [f'{t}_ore_{i}'
                   for t in ('azurite', 'malachite', 'vanadinite')
                   for i in (1, 2, 3, 4)]

# Maximum number of ores to place. The run also ends when no further ore is
# detected.
EXPECTED_ORE_COUNT = 6
# Package TF frames, handled one at a time in drop order.
PACKAGE_FRAMES = ('ore_package_1', 'ore_package_2')
CRUSHER_HOPPER_XYZ = (-0.80, -0.0005, 0.33)


# --------------------------------------------------------------------------
# Magnet configuration
# --------------------------------------------------------------------------

MAGNET_SERVICE = '/magnet'  # SetBool (true = energise)
MAGNET_STATUS_SERVICE = '/magnet_status'  # Trigger ("on" / "off")

SERVICE_WAIT_TIMEOUT_S = 15.0  # Wait for services to appear
SERVICE_TIMEOUT_S = 3.0  # Response timeout per call
MAGNET_SETTLE_S = 0.3  # Delay before the status check
MAGNET_VERIFY_RETRIES = 5  # Status checks before failing
MAGNET_CMD_RETRIES = 2  # Re-sends of a failed /magnet call


# --------------------------------------------------------------------------
# Pick-and-place tuning
# --------------------------------------------------------------------------

APPROACH_CLEARANCE_M = 0.10  # TUNE: TCP hover height above the ore
MAGNET_CONTACT_OFFSET_Z = 0.0  # TUNE: TCP z minus ore-top z at contact
LEG_HOLD_TIME_S = 0.1  # Hold at approach/lift/transit points
LEG_TIMEOUT_S = 45.0  # A longer leg is a motion failure
LEG_RETRIES = 3  # Retries before declaring a fault
ORE_SETTLE_S = 1.0  # Camera/TF settle time before a scan
REDETECT_RADIUS_M = 0.05  # Detections this close are the same ore
ORE_TF_MAX_AGE_S = 1.0  # Ignore older ore transforms
PACKAGE_STILL_M = 0.01  # Package is still if it moves less
PACKAGE_STILL_S = 1.0  # ... than that for this long
# The package is taken at the first pick decision after it is ready, so that the
# eBot's drive home overlaps the handling of the remaining ores.
PACKAGE_FRESH_S = 2.0  # Maximum age of the last sighting
# Tool force is logged after each lift but never acted on: readings do not
# reliably distinguish a held object from an empty magnet.
FORCE_TOPIC = '/ur7e/end_effector/force_magnitude'
FORCE_MAX_AGE_S = 0.5
SCAN_TIMEOUT_S = 30.0  # Start-up wait for all ores
SWEEP_PERIOD_S = 3.0  # Interval between belt sweeps
MAX_RETRY_SWEEPS = 2  # Re-queues of an ore left on the belt
MAX_ORE_ATTEMPTS = 2  # Attempts per ore before giving up
DUPLICATE_RADIUS_M = 0.03  # Same spot as a placed ore: duplicate
ORE_MAX_REACH_M = 01.0  # Farther ores are unreachable
ORE_Z_RANGE = (-0.12, -0.01)  # Valid ore height (belt z ~ -0.065)
PACKAGE_Z_RANGE = (-0.30, 0.50)  # Valid package height on the eBot
# Maximum radius when rising to transit height: a stretched arm approaches a
# singularity (r = 0.85 m caused an abort; r = 0.80 m is acceptable).
TRANSIT_MAX_RADIUS_M = 0.72
FAULT_RETRY_S = 2.0  # Delay between recovery attempts


# --------------------------------------------------------------------------
# Kinematics configuration
# --------------------------------------------------------------------------

# Standard DH parameters of the UR7e (same arm as the UR5e), one tuple of
# (a [m], alpha [rad], d [m]) per joint; theta is the joint variable. Source:
# universal-robots.com/articles/ur/application-installation/
# dh-parameters-for-calculations-of-kinematics-and-dynamics
DH_A_ALPHA_D = [
    (0.0,      math.pi / 2,  0.1625),  # shoulder_pan_joint
    (-0.425,   0.0,          0.0),  # shoulder_lift_joint
    (-0.3922,  0.0,          0.0),  # elbow_joint
    (0.0,      math.pi / 2,  0.1333),  # wrist_1_joint
    (0.0,     -math.pi / 2,  0.0997),  # wrist_2_joint
    (0.0,      0.0,          0.0996),  # wrist_3_joint
]

# Offset from the wrist_3 flange to the point reported on /tcp_pose_raw. Keep
# zero if that topic reports the bare flange.
TOOL_OFFSET_XYZ = (0.0, 0.0, 0.0)
TOOL_OFFSET_RPY = (0.0, 0.0, 0.0)

# Pick orientation (x, y, z, w), held at every waypoint: tool z-axis pointing
# straight down. Verify against /tcp_pose_raw at the taught pick pose.
PICK_ORIENTATION_QUAT = (1.0, 0.0, 0.0, 0.0)

# Cartesian PD gains.
KD_LIN = 0.15  # [s] On filtered position error rate
KP_ANG = 1.8  # [1/s] On orientation error (rad)
KD_ANG = 0.12  # [s] On filtered orientation error rate
DERIV_FILTER_TAU = 0.08  # [s] D-term low-pass time constant

# Waypoint acceptance and hold.
POS_TOLERANCE_M = 0.006  # Contact and release legs
PASS_TOLERANCE_M = 0.02  # Pass-through legs
# Magnet contact needs a tighter tolerance than other legs to stay within the
# magnet's capture range.
CONTACT_TOLERANCE_M = 0.0015
V_MIN_CONTACT = 0.004  # Creep speed within 6 mm
CONTACT_STALL_S = 0.3  # Blocked-by-ore detection window [s]
CONTACT_STALL_MOVE_M = 0.0003  # Movement below this counts as blocked
ANG_TOLERANCE_RAD = 0.035
HOLD_TIME_S = 0.5  # Hold before a magnet command

# Speed profile: cruise, then brake into the target.
V_CRUISE_MPS = 0.43  # Straight legs
# Arcs between via points. This exceeds the servo's max_tcp_speed (0.25 m/s);
# if the arm stalls, the run falls back to V_FALLBACK_MPS.
V_TRANSIT_MPS = 0.65  # Arcs between via points
V_FALLBACK_MPS = 0.23  # Proven transit speed
# Braking deceleration. The speed is limited to sqrt(2 * A_BRAKE * distance) to
# avoid overshoot under the servo's joint acceleration limit.
A_BRAKE_MPS2 = 0.15
STALL_WINDOW_S = 1.0  # Stall detection window for fast arcs
STALL_MIN_MOVE_M = 0.02  # Minimum movement within that window
KP_APPROACH = 2.5  # [1/s] Final approach gain
V_MIN_APPROACH = 0.015  # Speed floor outside the tolerance

# Singularity handling. The UR shoulder singularity occurs at a TCP radius of
# about 0.133 m from the base z-axis with the tool pointing down.
# Note: KDL's ChainIkSolverVel_pinv returns +100, not a negative code, near a
# singularity, so singularities are detected from the singular values.
SIGMA_DAMP_START = 0.08  # Damping starts below this sigma_min
DLS_LAMBDA_MAX = 0.04  # Maximum damping factor
SIGMA_ABORT = 0.02  # Reject steps below this sigma_min
JOINT_CAP_MARGIN = 0.9  # Keeps joint rates at 0.54 rad/s

# Transit routing: horizontal legs follow an arc around the base rather than a
# straight line that passes close to the base axis.
ROUTE_MIN_RADIUS_M = 0.30  # Minimum via-point radius
ROUTE_STEP_M = 0.08  # Via-point spacing along the arc
VIA_TOLERANCE_M = 0.05  # Switch to the next via point
ROUTE_MIN_SWEEP_RAD = 0.35  # Smaller sweeps go straight
DIAG_LOG_PERIOD_S = 1.0  # Diagnostic log interval per leg

UNLOCK_SERVICE = '/ur_arm_controller/unlock_protective_stop'  # Trigger service

# /arm_status codes at or above this value are latched stops (20 = joint limit,
# 21 = singularity). Lower non-zero codes are warnings.
LATCHING_STATUS_MIN = 20

# True: control only the tool pointing direction, leaving yaw free. Set False
# if the task requires a fixed tool yaw.
FREE_TOOL_YAW = True

# Joint position limits [rad] for the guard and route planner. Verify against
# the URDF.
JOINT_LIMIT_RAD = [2.0 * math.pi, 2.0 * math.pi, 2.7925268, 2.0 * math.pi, 2.0 * math.pi,
                   2.0 * math.pi]
JOINT_LIMIT_MARGIN_RAD = 0.20


# --------------------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------------------

def normalise_ore_name(raw):
    """
    Convert a perception name to a key of ORE_TO_WAYPOINT.

    Args:
        raw (str): TF frame name, mineral or colour, in any capitalisation.

    Returns:
        str: 'vanadinite', 'malachite' or 'azurite', or None if unknown.
    """
    if raw is None:
        return None
    name = str(raw).strip().lower()
    name = re.sub(r'_\d+$', '', name)  # Strip the trailing ore id
    name = re.sub(r'_ore$', '', name)  # Strip the '_ore' suffix
    name = COLOUR_TO_ORE.get(name, name)
    return name if name in ORE_TO_WAYPOINT else None


def get_waypoint(number):
    """
    Return the position of a waypoint the arm is allowed to travel to.

    Args:
        number (int): 1-based waypoint number.

    Returns:
        tuple: Waypoint position in base_link.

    Raises:
        ValueError: If the waypoint is skipped or does not exist.
    """
    if number in SKIPPED_WAYPOINTS:
        raise ValueError(f'Waypoint {number} is skipped in the pick-and-place trajectory')
    if number not in WAYPOINT_DICT:
        raise ValueError(f'Invalid waypoint {number}')
    return WAYPOINT_DICT[number]


def get_transit_z():
    """
    Return the transit height, taken from the Z of TRANSIT_WAYPOINT.

    Returns:
        float: Transit height in base_link.
    """
    return float(WAYPOINT_DICT[TRANSIT_WAYPOINT][2])


def quat_to_matrix(x, y, z, w):
    """Return the 3x3 rotation matrix of a unit quaternion."""
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def tilt_error(z_cur, z_tgt, fallback_axis):
    """
    Return the axis-angle error (base frame) that aligns z_cur with z_tgt.

    The result contains no rotation about the tool axis. fallback_axis is used
    when the two vectors are exactly opposite.
    """
    c = np.cross(z_cur, z_tgt)
    sn, cs = float(np.linalg.norm(c)), float(np.dot(z_cur, z_tgt))
    angle = math.atan2(sn, cs)
    if sn < 1e-6:
        if cs > 0.0:
            return np.zeros(3)
        axis = np.asarray(fallback_axis, float)  # Opposite: any perpendicular
        return angle * axis / np.linalg.norm(axis)
    return angle * c / sn


def plan_transit_route(start, goal, pan_now=None):
    """
    Plan via points that swing around the base from start to goal.

    Points are interpolated in cylindrical coordinates (radius, angle, z) to
    keep the tool away from the shoulder singularity. The shorter direction is
    used unless it would drive shoulder_pan into its limit band.

    Args:
        start (tuple): Start position (x, y, z).
        goal (tuple): Goal position (x, y, z).
        pan_now (float): Current shoulder_pan angle [rad], if known.

    Returns:
        list: Via points; the last one is always exactly `goal`.
    """
    r0, t0 = math.hypot(start[0], start[1]), math.atan2(start[1], start[0])
    r1, t1 = math.hypot(goal[0], goal[1]), math.atan2(goal[1], goal[0])
    d_short = math.atan2(math.sin(t1 - t0), math.cos(t1 - t0))
    if abs(d_short) < ROUTE_MIN_SWEEP_RAD:
        return [tuple(goal)]  # Short move: go straight
    d_long = d_short - math.copysign(2.0 * math.pi, d_short)
    d = d_short
    if pan_now is not None:
        pan_ok = JOINT_LIMIT_RAD[0] - JOINT_LIMIT_MARGIN_RAD - 0.2
        if abs(pan_now + d_short) > pan_ok and abs(pan_now + d_long) <= pan_ok:
            d = d_long

    arc_len = max(abs(r1 - r0), 0.5 * (r0 + r1) * abs(d)) + abs(goal[2] - start[2])
    n = max(2, int(math.ceil(arc_len / ROUTE_STEP_M)))
    pts = []
    for i in range(1, n):
        s = i / n
        r = max(ROUTE_MIN_RADIUS_M, r0 + (r1 - r0) * s)
        th = t0 + d * s
        pts.append((r * math.cos(th), r * math.sin(th), start[2] + (goal[2] - start[2]) * s))
    pts.append(tuple(goal))
    return pts


# --------------------------------------------------------------------------
# KDL chain
# --------------------------------------------------------------------------

def build_ur_chain():
    """
    Build the UR7e KDL chain from the DH table and the tool offset.

    Returns:
        PyKDL.Chain: The kinematic chain.
    """

    chain = kdl.Chain()

    for a, alpha, d in DH_A_ALPHA_D:
        # RotZ supplies theta; the frame supplies the fixed part, giving
        # Rot_z(theta) * Trans_z(d) * Trans_x(a) * Rot_x(alpha).
        chain.addSegment(
            kdl.Segment(
                kdl.Joint(kdl.Joint.RotZ),
                kdl.Frame(kdl.Rotation.RotX(alpha), kdl.Vector(a, 0.0, d))
            )
        )

    # Fixed flange-to-TCP segment; a default kdl.Joint() adds no DOF.
    tool_frame = kdl.Frame(kdl.Rotation.RPY(*TOOL_OFFSET_RPY), kdl.Vector(*TOOL_OFFSET_XYZ))
    chain.addSegment(kdl.Segment(kdl.Joint(), tool_frame))

    return chain


# --------------------------------------------------------------------------
# Filtered derivative
# --------------------------------------------------------------------------

class FilteredDerivative:
    """
    First-order low-pass filtered derivative of a vector signal.

    Used for the PD controller's D term so that measurement noise is not
    amplified into the velocity command.
    """

    def __init__(self, tau, size):
        """Set the filter time constant [s] and the signal size."""
        self.tau = tau
        self.size = size
        self.prev_error = None
        self.filtered = np.zeros(size)

    def reset(self):
        """Clear the filter state."""
        self.prev_error = None
        self.filtered = np.zeros(self.size)

    def update(self, error, dt):
        """Add a sample and return the filtered derivative."""
        if self.prev_error is None or dt <= 0.0:
            self.prev_error = error.copy()
            return self.filtered.copy()

        raw = (error - self.prev_error) / dt
        alpha = dt / (self.tau + dt)  # IIR low-pass coefficient
        self.filtered = self.filtered + alpha * (raw - self.filtered)
        self.prev_error = error.copy()
        return self.filtered.copy()


# --------------------------------------------------------------------------
# Node class
# --------------------------------------------------------------------------

class arm_waypoints(Node):
    """
    Drive the UR7e through pick-and-place using joint velocity commands.

    A task state machine, fed by the ore TFs from the perception node, controls
    the magnet and the motion legs. Ore positions are stored before the arm
    moves; later rescans and belt sweeps pick up any ore left behind.

    Trajectory per ore:
        above ore -> descend -> magnet ON -> lift -> rise to transit height ->
        over placement waypoint -> descend -> magnet OFF -> rise to transit
        height -> back over waypoint 1.
    """

    def __init__(self):
        """Create the publishers, subscriptions, clients and state."""

        # Set use_sim_time here so the node always runs on the simulation clock.
        super().__init__(
            'arm_waypoints_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        # ---- Publishers ----

        # Tool twist in base_link
        self.twist_pub = self.create_publisher(TwistStamped, '/delta_twist_cmds', 10)
        # Joint velocities
        self.joint_pub = self.create_publisher(JointJog, '/delta_joint_cmds', 10)

        # ---- Subscriptions ----

        self.tcp_sub = self.create_subscription(PoseStamped, '/tcp_pose_raw', self.tcpposecb, 20)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.jointstatecb, 50)
        self.status_sub = self.create_subscription(Int32, '/arm_status', self.armstatuscb, 10)
        self.force_sub = self.create_subscription(Float32, FORCE_TOPIC, self.forcecb, 10)
        self.force_n = None
        self.force_t = None
        self._force_warned = False
        self.package_removed_pub = self.create_publisher(
            Bool, '/task3b/package_removed', 10)

        # ---- Variables and objects ----

        self.control_rate = 0.05  # Control period [s]
        self.switch_cli = self.create_client(  # Selects the live command topic
            SwitchController, f'{servo_ns}/switch_controller')
        # Runs the control loop
        self.timer = self.create_timer(self.control_rate, self.process_waypoints)

        self.tcp_pose = None  # Set by tcpposecb()
        self.joint_angles = None  # Set by jointstatecb()
        self.arm_status = None  # Set by armstatuscb()

        ############ ADD YOUR CODE HERE ############

        # KDL chain and solvers.
        self.chain = build_ur_chain()
        self.ikvel_solver = kdl.ChainIkSolverVel_pinv(self.chain)
        # For debugging
        self.fk_solver = kdl.ChainFkSolverPos_recursive(self.chain)
        # For DLS and sigma_min
        self.jac_solver = kdl.ChainJntToJacSolver(self.chain)

        # Via points of the current leg; the last one is the target.
        self.route = []
        self.route_idx = 0
        self.leg_min_sigma = float('inf')
        self._last_diag_t = 0.0

        # Protective-stop release.
        self.unlock_cli = self.create_client(Trigger, UNLOCK_SERVICE)
        self._unlock_future = None
        self._unlock_resume = None
        self._unlock_last_t = 0.0
        self._status_ack = None  # Status code cleared by an unlock

        self.pick_rotation = kdl.Rotation.Quaternion(*PICK_ORIENTATION_QUAT)
        # Tool z at pick
        self.pick_down_axis = quat_to_matrix(*PICK_ORIENTATION_QUAT)[:, 2]

        # ---- Motion-leg state ----
        self.state = 'IDLE'  # 'IDLE', 'MOVING' or 'HOLDING'
        self.hold_start_time = None
        self.target_xyz = None  # Current leg target
        self.leg_label = ''
        self.leg_hold_s = HOLD_TIME_S
        self.leg_tol = POS_TOLERANCE_M
        self.leg_blocked = False
        self._contact_win = None
        self.leg_t0 = None
        self.leg_active = False
        self.leg_done = False
        self.leg_failed = False

        # 3 linear + 3 angular errors
        self.deriv = FilteredDerivative(DERIV_FILTER_TAU, 6)

        self.active_interface = None
        self._status_fault_logged = False

        # TF listener for the ore frames.
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Magnet service clients.
        self.magnet_cli = self.create_client(SetBool, MAGNET_SERVICE)
        self.magnet_status_cli = self.create_client(Trigger, MAGNET_STATUS_SERVICE)
        self._txn = None  # Active magnet transaction
        self.magnet_may_be_on = False  # True until OFF is verified

        # ---- Task state machine and ore bookkeeping ----
        self.task_state = 'INIT_MAGNET_OFF'
        self._state_t0 = self._now_s()
        self._state_entered = False
        self.package_lifted = False
        self.transit_speed = V_TRANSIT_MPS
        self._stall_win = None
        self.detected_ores = []  # Work queue of detected ores
        self.stored_ores = []  # Snapshot of the start-up scan
        self.current_ore = None  # Entry being picked or placed
        self.placed_ores = set()  # Frames placed
        self.placed_positions = []  # Where they were (duplicate guard)
        self.failed_ores = set()  # Frames given up on
        self.failed_positions = []  # Where they were
        self._last_sweep_t = 0.0
        self._retry_sweeps = 0
        self._pkg_seen = None
        self._pkg_track = None  # Package position and still time
        self.ore_attempts = {}  # Failed attempts per frame
        self._recover_target = None  # Recovery lift target, if any
        self._leg_retry = 0
        self._fault_resume = 'GO_TO_WAYPOINT_1'
        self._fault_txn_active = False
        self.package_removed = False  # eBot has been released
        self.packages_finished = 0  # Packages delivered or given up

        # Called from __init__ because it spins the node, which would hang inside a
        # callback.
        self.switch_controller('joint_controller')

        ############################################


    def tcpposecb(self, data):
        """
        Store the latest tool pose.

        Args:
            data (PoseStamped): Tool pose in base_link.
        """

        ############ ADD YOUR CODE HERE ############

        self.tcp_pose = data.pose

        ############################################


    def jointstatecb(self, data):
        """
        Store the latest joint angles, ordered as in joint_names.

        Args:
            data (JointState): Joint feedback from the arm.
        """

        ############ ADD YOUR CODE HERE ############

        # Match by name; the message order is not guaranteed.
        try:
            self.joint_angles = [data.position[data.name.index(j)] for j in joint_names]
        except ValueError:
            # Incomplete message: keep the previous reading.
            pass

        ############################################


    @property
    def package_frame(self):
        '''TF frame of the package being waited for or carried.'''
        return PACKAGE_FRAMES[min(self.packages_finished, len(PACKAGE_FRAMES) - 1)]

    @property
    def package_done(self):
        '''True once there is no package left to handle.'''
        return self.packages_finished >= len(PACKAGE_FRAMES)

    def _next_package(self):
        '''Finished with this package: clear its state so the next one starts fresh.'''
        self.packages_finished += 1
        self.package_lifted = False
        self.package_removed = False
        self._pkg_seen = None
        self._pkg_track = None

    def forcecb(self, data):
        """Store the latest tool force reading."""
        self.force_n = float(data.data)
        self.force_t = self._now_s()

    def log_tool_force(self, what):
        """Log the tool force for analysis only."""
        if self.force_t is None or self._now_s() - self.force_t > FORCE_MAX_AGE_S:
            if not self._force_warned:
                self.get_logger().warn(f'No recent {FORCE_TOPIC} reading')
                self._force_warned = True
            return
        self.get_logger().info(f'Tool force ({what}): {self.force_n:.2f} N')

    def armstatuscb(self, data):
        """
        Store the arm status code and log changes.

        Args:
            data (Int32): Arm state code; 0 is healthy.
        """

        ############ ADD YOUR CODE HERE ############

        if data.data != self.arm_status:
            self._status_ack = None  # A new code is unacknowledged
            q = np.round(self.joint_angles, 3).tolist() if self.joint_angles else None
            message = f'/arm_status {self.arm_status} -> {data.data} (q={q})'
            if data.data == 0:
                self.get_logger().info(message)
            else:
                self.get_logger().warn(message)

        self.arm_status = data.data

        ############################################


    def switch_controller(self, controller):
        """
        Activate one of the arm's two command interfaces.

        Args:
            controller (str): 'twist_controller' or 'joint_controller'.

        Returns:
            bool: True if the controller was activated.
        """

        ############ ADD YOUR CODE HERE ############

        activate = joint_controller if controller == 'joint_controller' else twist_controller
        deactivate = twist_controller if controller == 'joint_controller' else joint_controller

        if not self.switch_cli.wait_for_service(timeout_sec=20.0):
            self.get_logger().error('switch_controller service not available')
            return False

        req = SwitchController.Request()
        req.activate_controllers = [activate]
        req.deactivate_controllers = [deactivate]
        req.strictness = SwitchController.Request.STRICT

        # The first attempt is expected to fail.
        for attempt in (1, 2):
            future = self.switch_cli.call_async(req)
            rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
            result = future.result()
            if result is not None and result.ok:
                self.active_interface = controller
                self.get_logger().info(f'Activated {activate} (attempt {attempt})')
                return True
            self.get_logger().warn(f'Attempt {attempt} to activate {activate} failed')

        self.get_logger().error(f'Could not activate {activate}')
        return False

        ############################################


    # ---------------- Control tick ----------------

    def process_waypoints(self):
        """
        Run one control cycle.

        Advances the task state machine, then drives the active leg or publishes
        zero velocity. A command is published on every tick.
        """

        ############ ADD YOUR CODE HERE ############

        # Wait until pose, joints and status have arrived.
        if self.tcp_pose is None or self.joint_angles is None or self.arm_status is None:
            return

        self.step_task()

        if self.leg_active and not self.leg_done and not self.leg_failed:
            self.drive_to_target()
        else:
            self.publish_joint_jog([0.0] * len(joint_names))

        ############################################


    def drive_to_target(self):
        """
        Run one PD and IK step towards the current leg target.

        Marks the leg as done or failed for the task state machine.
        """

        now = self.get_clock().now()

        # Time out a leg that never converges.
        if (now - self.leg_t0).nanoseconds * 1e-9 > LEG_TIMEOUT_S:
            self.leg_failed = True
            self.leg_active = False
            self.state = 'IDLE'
            self.get_logger().error(f'Leg "{self.leg_label}" timed out after {LEG_TIMEOUT_S:.0f} s')
            self.publish_joint_jog([0.0] * len(joint_names))
            return

        # Current and target poses as KDL frames.
        p = self.tcp_pose.position
        o = self.tcp_pose.orientation

        # Advance along the via points; only the last needs the tolerance and hold.
        cur = np.array([p.x, p.y, p.z])
        while (self.route_idx < len(self.route) - 1 and
               np.linalg.norm(np.array(self.route[self.route_idx]) - cur) < VIA_TOLERANCE_M):
            self.route_idx += 1
            self.deriv.reset()  # Avoid a derivative kick
        self.target_xyz = self.route[self.route_idx]
        final_target = self.route_idx == len(self.route) - 1
        current_frame = kdl.Frame(
            kdl.Rotation.Quaternion(o.x, o.y, o.z, o.w),
            kdl.Vector(p.x, p.y, p.z)
        )

        target_frame = kdl.Frame(self.pick_rotation, kdl.Vector(*self.target_xyz))

        # kdl.diff gives the twist from the current frame to the target frame.
        err_twist = kdl.diff(current_frame, target_frame)
        e_lin = np.array([err_twist.vel.x(), err_twist.vel.y(), err_twist.vel.z()])

        # Angular error in the tool frame. With FREE_TOOL_YAW only the tilt is
        # controlled, so wrist_3 does not wind up into its joint limit.
        R_cur = quat_to_matrix(o.x, o.y, o.z, o.w)
        if FREE_TOOL_YAW:
            e_ang_base = tilt_error(R_cur[:, 2], self.pick_down_axis, R_cur[:, 0])
            e_ang = R_cur.T @ e_ang_base
            e_ang[2] = 0.0
        else:
            e_ang = R_cur.T @ np.array([err_twist.rot.x(), err_twist.rot.y(), err_twist.rot.z()])
        error = np.concatenate([e_lin, e_ang])

        pos_err_norm = float(np.linalg.norm(e_lin))
        ang_err_norm = float(np.linalg.norm(e_ang))

        # PD control with a filtered derivative.
        d_filtered = self.deriv.update(error, self.control_rate)
        if not final_target:
            speed = self.transit_speed
            self._check_transit_stall(cur)
        elif pos_err_norm > self.leg_tol:
            floor = V_MIN_APPROACH if pos_err_norm > POS_TOLERANCE_M else V_MIN_CONTACT
            speed = min(V_CRUISE_MPS, math.sqrt(2.0 * A_BRAKE_MPS2 * pos_err_norm),
                        max(floor, KP_APPROACH * pos_err_norm))
        else:
            speed = KP_APPROACH * pos_err_norm
        v_lin = (speed / max(pos_err_norm, 1e-9)) * e_lin
        if final_target:
            v_lin = v_lin + KD_LIN * d_filtered[0:3]
        if self.leg_blocked:
            v_lin = np.zeros(3)  # Resting on the object: do not press
        v_ang = KP_ANG * e_ang + KD_ANG * d_filtered[3:6]

        # Cap the vector magnitude, preserving its direction.
        v_lin = self._scale_to_cap(v_lin, cap_linear_mps if final_target else self.transit_speed)
        v_ang = self._scale_to_cap(v_ang, cap_angular_rps)

        # Leg state: MOVING -> HOLDING -> done.
        if final_target:
            self._stall_win = None
        reached = final_target and (pos_err_norm < self.leg_tol or self._contact_blocked(cur, pos_err_norm)) and (ang_err_norm < ANG_TOLERANCE_RAD)

        if self.state == 'MOVING':
            if reached:
                self.state = 'HOLDING'
                self.hold_start_time = now
                self.get_logger().info(
                    f'Leg "{self.leg_label}" reached '
                    f'(pos_err={pos_err_norm:.4f} m, ang_err={ang_err_norm:.4f} rad), holding')
        elif self.state == 'HOLDING':
            if not reached:
                # Drifted out of tolerance: resume tracking.
                self.state = 'MOVING'
            elif (now - self.hold_start_time).nanoseconds * 1e-9 >= self.leg_hold_s:
                self.leg_done = True
                self.leg_active = False
                self.state = 'IDLE'
                self.get_logger().info(f'Leg "{self.leg_label}" complete (min sigma {self.leg_min_sigma:.3f})')
                self.publish_joint_jog([0.0] * len(joint_names))
                return

        # Convert the Cartesian twist to joint velocities.
        q_now = kdl.JntArray(len(joint_names))
        for i, ang in enumerate(self.joint_angles):
            q_now[i] = ang

        # A latched protective stop ignores all commands, so fail immediately.
        if self._arm_locked():
            self._fail_leg(f'arm locked (/arm_status={self.arm_status})')
            return

        # Damped least squares keeps joint rates bounded near singularities.
        # Task Jacobian: 3 linear rows plus the controlled angular rows.
        rows = 2 if FREE_TOOL_YAW else 3
        A, sigma = self._task_jacobian(q_now, R_cur, rows)
        s_min = float(sigma[-1])
        self.leg_min_sigma = min(self.leg_min_sigma, s_min)
        v = np.concatenate([v_lin, v_ang[:rows]])
        lam2 = (DLS_LAMBDA_MAX ** 2) * max(0.0, 1.0 - (s_min / SIGMA_DAMP_START) ** 2)
        qd = A.T @ np.linalg.solve(A @ A.T + lam2 * np.eye(A.shape[0]), v)

        # Apply the per-joint speed cap.
        qd = self._scale_to_joint_cap(qd)

        # Joint-limit guard: never push further into a limit band.
        q_list = list(self.joint_angles)
        for i, (qi, qdi) in enumerate(zip(q_list, qd)):
            if abs(qi) > JOINT_LIMIT_RAD[i] - JOINT_LIMIT_MARGIN_RAD and qi * qdi > 0.0:
                self._fail_leg(f'{joint_names[i]} at {qi:.3f} rad would move further toward '
                               f'its limit (+/-{JOINT_LIMIT_RAD[i]:.3f})')
                return

        # Singularity guard: refuse steps that move closer to a singularity beyond the
        # threshold. Moving away is still allowed so that recovery works.
        q_next = kdl.JntArray(len(joint_names))
        for i in range(len(joint_names)):
            q_next[i] = q_now[i] + qd[i] * self.control_rate
        s_next = float(self._task_jacobian(q_next, R_cur, rows)[1][-1])
        if s_next < SIGMA_ABORT and s_next <= s_min:
            self._fail_leg(f'approaching singularity (sigma_min {s_min:.4f} -> {s_next:.4f})')
            return

        t_now = self._now_s()
        if t_now - self._last_diag_t >= DIAG_LOG_PERIOD_S:
            self._last_diag_t = t_now
            self.get_logger().info(
                f'[{self.leg_label}] via {self.route_idx + 1}/{len(self.route)} '
                f'tcp=({p.x:.3f},{p.y:.3f},{p.z:.3f}) tgt=({self.target_xyz[0]:.3f},'
                f'{self.target_xyz[1]:.3f},{self.target_xyz[2]:.3f}) '
                f'pos_err={pos_err_norm:.3f} ang_err={ang_err_norm:.3f} '
                f'sigma_min={s_min:.3f} |qd|max={float(np.abs(qd).max()):.3f} '
                f'status={self.arm_status} q={np.round(self.joint_angles, 2).tolist()}')

        self.publish_joint_jog(qd.tolist())


    # ---------------- Task state machine ----------------

    def _now_s(self):
        """Return the current node time in seconds."""
        return self.get_clock().now().nanoseconds * 1e-9

    def _state_age(self):
        """Return the seconds spent in the current task state."""
        return self._now_s() - self._state_t0

    def set_task_state(self, new_state):
        """Switch to new_state and reset its entry flags."""
        self.get_logger().info(f'Task state: {self.task_state} -> {new_state}')
        self.task_state = new_state
        self._state_t0 = self._now_s()
        self._state_entered = False

    # ---------- Motion-leg helpers ----------

    def start_leg(self, label, xyz, hold_s, routed=False, tol=POS_TOLERANCE_M):
        """Start a leg towards xyz; routed=True swings around the base."""
        goal = tuple(float(v) for v in xyz)
        if routed:
            p = self.tcp_pose.position
            self.route = plan_transit_route((p.x, p.y, p.z), goal, self.joint_angles[0])
        else:
            self.route = [goal]
        self.route_idx = 0
        self.leg_min_sigma = float('inf')
        self.target_xyz = self.route[0]
        self.leg_label = label
        self.leg_hold_s = hold_s
        self.leg_tol = tol
        self.leg_blocked = False
        self._contact_win = None
        self.leg_t0 = self.get_clock().now()
        self.leg_done = False
        self.leg_failed = False
        self.leg_active = True
        self.state = 'MOVING'
        self.deriv.reset()  # Avoid a derivative kick
        self.get_logger().info(
            f'Leg "{label}" -> ({xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f})'
            + (f' via {len(self.route) - 1} arc point(s)' if len(self.route) > 1 else ''))

    def tick_leg(self, first, label, xyz, hold_s, routed=False, tol=POS_TOLERANCE_M):
        """
        Start or poll a motion leg.

        Returns:
            bool: True when finished, False when failed, None while running.
        """
        if first:
            if self._arm_locked():
                # Do not start a leg while a protective stop is latched.
                self.get_logger().error(
                    f'Leg "{label}" not started: /arm_status={self.arm_status}')
                self.leg_failed = True
                self.leg_active = False
                return None
            self.start_leg(label, xyz, hold_s, routed, tol)
            return None
        if self.leg_failed:
            return False
        if self.leg_done:
            return True
        return None

    def hover_xyz(self):
        """Return the hover point above the current ore."""
        x, y, z = self.current_ore['pos']
        return (x, y, z + MAGNET_CONTACT_OFFSET_Z + APPROACH_CLEARANCE_M)

    def contact_xyz(self):
        """Return the contact point on the current ore."""
        x, y, z = self.current_ore['pos']
        return (x, y, z + MAGNET_CONTACT_OFFSET_Z)

    def transit_over_ore_xyz(self):
        """Return the point above the ore at transit height, radius-limited."""
        x, y, _ = self.current_ore['pos']
        r = math.hypot(x, y)
        if r > TRANSIT_MAX_RADIUS_M:
            k = TRANSIT_MAX_RADIUS_M / r
            x, y = x * k, y * k
        return (x, y, get_transit_z())

    def package_hover_xyz(self):
        """Return the hover point above the package."""
        x, y, z = self.current_ore['pos']
        return (x, y, z + APPROACH_CLEARANCE_M)

    def package_contact_xyz(self):
        """Return the contact point on the package."""
        return tuple(self.current_ore['pos'])

    def publish_package_removed(self):
        """Tell the eBot that the package is off its deck."""
        message = Bool()
        message.data = True
        self.package_removed_pub.publish(message)
        self.package_removed = True

    def transit_over_placement_xyz(self):
        """Return the point above the placement waypoint at transit height."""
        x, y, _ = get_waypoint(self.current_ore['target_wp'])
        return (x, y, get_transit_z())

    def transit_over_pickup_xyz(self):
        """Return the point above waypoint 1 at transit height."""
        x, y, _ = get_waypoint(PICKUP_WAYPOINT)
        return (x, y, get_transit_z())

    # ---------- Ore helpers (perception TF) ----------

    @staticmethod
    def _valid_ore_position(pos, z_range=ORE_Z_RANGE):
        """Return True if pos is finite, reachable and in z_range."""
        x, y, z = pos
        if not all(math.isfinite(v) for v in pos):
            return False
        if math.hypot(x, y) > ORE_MAX_REACH_M:
            return False
        return z_range[0] <= z <= z_range[1]

    def lookup_ore_position(self, frame, z_range=ORE_Z_RANGE, max_age_s=None):
        """
        Look up an object position in base_link.

        Returns:
            tuple: (pos, reason); pos is None if unavailable, stale or invalid.
        """
        try:
            tf = self.tf_buffer.lookup_transform(base_frame, frame, Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            return None, 'unavailable'
        if max_age_s is not None:
            age = (self.get_clock().now() - Time.from_msg(tf.header.stamp)).nanoseconds * 1e-9
            if age > max_age_s:
                return None, 'stale'
        t = tf.transform.translation
        pos = (float(t.x), float(t.y), float(t.z))
        if not self._valid_ore_position(pos, z_range):
            return None, 'invalid'
        return pos, ''

    def _near_processed(self, pos):
        """Return True if pos matches an already placed ore."""
        for q in self.placed_positions:
            if math.dist(pos[:2], q[:2]) < DUPLICATE_RADIUS_M:
                return True
        return False

    @staticmethod
    def _near_any(pos, positions):
        """Return True if pos is close to any of the positions."""
        return any(math.dist(pos[:2], q[:2]) < REDETECT_RADIUS_M for q in positions)

    def _done_with(self, pos):
        """Return True if the ore at pos was placed or given up on."""
        return self._near_any(pos, self.placed_positions + self.failed_positions)

    def merge_new_ores(self, why):
        """
        Rescan and queue every ore not yet known.

        Perception reuses frame names, so ores are matched by position.

        Args:
            why (str): Reason for the rescan, for logging.

        Returns:
            list: Frame names that were added.
        """
        known = self.placed_positions + self.failed_positions + [o['pos'] for o in self.detected_ores]
        if self.current_ore is not None and 'pos' in self.current_ore:
            known.append(self.current_ore['pos'])
        added = []
        for o in self.scan_ores():
            if not self._near_any(o['pos'], known):
                self.detected_ores.append(o)
                known.append(o['pos'])
                added.append(o['frame'])
        if added:
            self.get_logger().info(f'Rescan ({why}) found new ore(s): {added}')
        return added

    def sweep_belt(self):
        """
        Queue any ore still visible on the belt.

        An ore visible where one was recorded as placed was never picked up.

        Returns:
            bool: True if anything was queued.
        """
        now = self._now_s()
        if self._state_age() < ORE_SETTLE_S or now - self._last_sweep_t < SWEEP_PERIOD_S:
            return False
        self._last_sweep_t = now

        retry = self._retry_sweeps < MAX_RETRY_SWEEPS
        queued, retried = [], False
        for o in self.scan_ores(include_done=True):
            pos = o['pos']
            if self._near_any(pos, [q['pos'] for q in self.detected_ores]):
                continue
            if self._done_with(pos):
                if not retry:
                    continue
                self.get_logger().warn(f'{o["frame"]} is still on the belt; trying it again')
                self.placed_positions = [q for q in self.placed_positions
                                         if not self._near_any(pos, [q])]
                self.failed_positions = [q for q in self.failed_positions
                                         if not self._near_any(pos, [q])]
                self.placed_ores.discard(o['frame'])
                self.failed_ores.discard(o['frame'])
                self.ore_attempts.pop(o['frame'], None)
                retried = True
            self.detected_ores.append(o)
            queued.append(o['frame'])
        if retried:
            self._retry_sweeps += 1
        if queued:
            self.get_logger().info(f'Belt sweep queued: {queued}')
        return bool(queued)

    def scan_ores(self, include_done=False):
        """
        Read the ore TFs and return the valid ores.

        Args:
            include_done (bool): Also return placed or given-up ores.

        Returns:
            list: Dicts with 'frame', 'type', 'target_wp' and 'pos', sorted
            nearest-first from waypoint 1.
        """
        wp1 = get_waypoint(PICKUP_WAYPOINT)
        found = []
        for frame in ORE_FRAME_NAMES:
            if not self.tf_buffer.can_transform(base_frame, frame, Time()):
                continue
            pos, why = self.lookup_ore_position(frame, max_age_s=ORE_TF_MAX_AGE_S)
            if pos is None:
                if why == 'invalid':
                    self.get_logger().warn(f'{frame}: transformed position invalid/unreachable; ignoring',
                                           throttle_duration_sec=5.0)
                continue
            if not include_done and self._done_with(pos):
                continue  # Already placed or given up
            name = normalise_ore_name(frame)
            wp = ORE_TO_WAYPOINT.get(name) if name else None
            if name is None or wp is None or wp in SKIPPED_WAYPOINTS or wp not in WAYPOINT_DICT:
                self.get_logger().error(f'{frame}: unknown ore type / invalid waypoint ({name}, {wp}); ignoring')
                self.note_ore_failure(frame, permanent=True)
                continue
            found.append({'frame': frame, 'type': name, 'target_wp': wp, 'pos': pos})

        found.sort(key=lambda o: math.hypot(o['pos'][0] - wp1[0], o['pos'][1] - wp1[1]))
        return found

    def note_ore_failure(self, frame, permanent=False):
        """Count a failed attempt and give up once the limit is reached."""
        n = self.ore_attempts.get(frame, 0) + 1
        self.ore_attempts[frame] = n
        if permanent or n >= MAX_ORE_ATTEMPTS:
            self.failed_ores.add(frame)
            self.get_logger().error(f'Giving up on {frame} (attempts={n})')

    def track_package(self):
        """Track where the package is and since when it has been still."""
        if not self.tf_buffer.can_transform(base_frame, self.package_frame, Time()):
            return
        pos, _ = self.lookup_ore_position(self.package_frame, PACKAGE_Z_RANGE, max_age_s=ORE_TF_MAX_AGE_S)
        if pos is None:
            return
        now = self._now_s()
        if self._pkg_track is None or math.dist(pos, self._pkg_track['pos']) > PACKAGE_STILL_M:
            self._pkg_track = {'pos': pos, 'still_since': now, 'last': now}
        else:
            self._pkg_track['last'] = now

    def package_ready(self):
        """Return True if an unhandled package is waiting on a stopped eBot."""

        if self.package_done or self.package_lifted or self.package_frame in self.failed_ores:
            return False
        tr = self._pkg_track
        if tr is None:
            return False
        now = self._now_s()
        return now - tr['last'] <= PACKAGE_FRESH_S and now - tr['still_since'] >= PACKAGE_STILL_S

    def requeue_if_retryable(self, ore):
        """
        Put a failed ore back at the end of the queue unless given up on.
        """
        if ore is None:
            return
        f = ore['frame']
        if f in PACKAGE_FRAMES:
            return  # Packages have their own retry
        if f in self.failed_ores and 'pos' in ore:
            self.failed_positions.append(ore['pos'])
        if f in self.placed_ores or f in self.failed_ores:
            return
        if all(o['frame'] != f for o in self.detected_ores):
            self.detected_ores.append(ore)
            self.get_logger().info(f'{f} put back in the array for another attempt')

    def skip_ore(self, reason, permanent=False):
        """Skip the current ore before the arm has moved towards it."""
        self.get_logger().error(f'Skipping ore: {reason}')
        if self.current_ore:
            self.note_ore_failure(self.current_ore['frame'], permanent)
            self.requeue_if_retryable(self.current_ore)
        self.current_ore = None
        self.set_task_state('NEXT_ORE')

    # ---------- Magnet control (non-blocking, verified) ----------

    def begin_magnet_txn(self, energise):
        """Start a transaction: command the magnet, then verify its status."""
        self._txn = {
            'energise': energise,
            'want': 'on' if energise else 'off',
            'phase': 'WAIT_SERVICES',
            't0': self._now_s(),
            'future': None,
            'cmd_attempts': 0,
            'verify_attempts': 0,
            'reason': '',
        }
        self.get_logger().info(f'Magnet: commanding {"ON" if energise else "OFF"}')

    def _txn_send_set(self):
        """Send the /magnet request."""
        t = self._txn
        req = SetBool.Request()
        req.data = t['energise']
        t['future'] = self.magnet_cli.call_async(req)
        t['phase'] = 'SET'
        t['t0'] = self._now_s()
        t['cmd_attempts'] += 1

    def _txn_send_status(self):
        """Send the /magnet_status query."""
        t = self._txn
        t['future'] = self.magnet_status_cli.call_async(Trigger.Request())
        t['phase'] = 'STATUS'
        t['t0'] = self._now_s()

    def _txn_fail(self, reason):
        """Mark the transaction as failed."""
        self._txn['reason'] = reason
        self._txn['phase'] = 'FAILED'
        self.get_logger().error(f'Magnet {self._txn["want"].upper()} failed: {reason}')
        return False

    def _txn_retry_set(self, reason):
        """Re-send the command, or fail once retries are exhausted."""
        t = self._txn
        t['reason'] = reason
        if t['cmd_attempts'] <= MAGNET_CMD_RETRIES:
            self.get_logger().warn(f'{reason}; re-sending /magnet')
            self._txn_send_set()
            return None
        return self._txn_fail(reason)

    def _txn_status_attempt_failed(self, reason):
        """Count a failed status check and schedule another."""
        t = self._txn
        t['verify_attempts'] += 1
        t['reason'] = reason
        if t['verify_attempts'] >= MAGNET_VERIFY_RETRIES:
            return self._txn_fail(reason)
        t['phase'] = 'SETTLE'
        t['t0'] = self._now_s()
        return None

    @staticmethod
    def _future_result(future):
        """Return the future result, or None if it raised."""
        try:
            return future.result()
        except Exception:
            return None

    def _cancel(self, client, future):
        """Drop a pending service request."""
        try:
            client.remove_pending_request(future)
        except Exception:
            pass

    def poll_magnet_txn(self):
        """
        Advance the magnet transaction.

        Returns:
            bool: True if verified, False if failed, None while in progress.
        """
        t = self._txn
        now = self._now_s()
        phase = t['phase']

        if phase == 'WAIT_SERVICES':
            if self.magnet_cli.service_is_ready() and self.magnet_status_cli.service_is_ready():
                self._txn_send_set()
            elif now - t['t0'] > SERVICE_WAIT_TIMEOUT_S:
                return self._txn_fail('magnet services unavailable')
            return None

        if phase == 'SET':
            f = t['future']
            if f.done():
                res = self._future_result(f)
                if res is None:
                    return self._txn_retry_set('/magnet call failed')
                if not res.success:
                    # The status check decides, not the success flag.
                    self.get_logger().warn(f'/magnet replied success=False ({res.message}); verifying via status')
                t['phase'] = 'SETTLE'
                t['t0'] = now
            elif now - t['t0'] > SERVICE_TIMEOUT_S:
                self._cancel(self.magnet_cli, f)
                return self._txn_retry_set('/magnet call timed out')
            return None

        if phase == 'SETTLE':
            if now - t['t0'] >= MAGNET_SETTLE_S:
                self._txn_send_status()
            return None

        if phase == 'STATUS':
            f = t['future']
            if f.done():
                res = self._future_result(f)
                # Judge by the message; success only means the query worked.
                if res is None or not res.success:
                    return self._txn_status_attempt_failed('/magnet_status query failed')
                msg = res.message.strip().lower()
                if msg == t['want']:
                    self.get_logger().info(f'Magnet status verified: "{msg}"')
                    t['phase'] = 'VERIFIED'
                    return True
                return self._txn_status_attempt_failed(
                    f'/magnet_status says "{msg}", expected "{t["want"]}"')
            elif now - t['t0'] > SERVICE_TIMEOUT_S:
                self._cancel(self.magnet_status_cli, f)
                return self._txn_status_attempt_failed('/magnet_status timed out')
            return None

        return None

    # ---------- Failure handling ----------

    def handle_failure(self, reason):
        """Recover from a failure after the arm started moving to an ore."""
        came_from = self.task_state
        self.get_logger().error(f'FAILURE in {came_from}: {reason}')
        self.leg_active = False
        self.state = 'IDLE'
        if self.current_ore and self.current_ore['frame'] not in self.placed_ores:
            self.note_ore_failure(self.current_ore['frame'])
            self.requeue_if_retryable(self.current_ore)
        # A package lost after lifting cannot be retaken.
        if (self.current_ore and self.current_ore['frame'] == self.package_frame
                and self.package_lifted):
            self.get_logger().error(f'{self.package_frame} lost after the lift; moving on')
            self._next_package()

        # Near the ore or placement point: lift straight up before moving sideways.
        self._recover_target = None
        if self.current_ore is not None:
            if came_from in ('DESCEND_TO_ORE', 'MAGNET_ON'):
                self._recover_target = self.hover_xyz()
            elif came_from == 'DESCEND_TO_PLACEMENT':
                self._recover_target = self.transit_over_placement_xyz()

        if self.magnet_may_be_on:
            # Never leave the magnet energised
            self.set_task_state('RECOVER_MAGNET_OFF')
        else:
            self._after_magnet_recovery()

    def _after_magnet_recovery(self):
        """Choose the next state once the magnet is off."""
        # Return via the transit height above waypoint 1.
        nxt = 'RECOVER_LIFT' if self._recover_target else 'RETURN_ABOVE_WP1'
        if self._arm_locked():
            self._unlock_resume = nxt
            self.set_task_state('UNLOCK_ARM')  # Release the latched stop first
        else:
            self.set_task_state(nxt)

    def enter_fault(self, reason, resume_state):
        """Stop moving and retry magnet-off before resuming."""
        self.get_logger().error(f'FAULT: {reason}. Holding still, will retry magnet-off and resume at {resume_state}')
        self.leg_active = False
        self.state = 'IDLE'
        self._fault_resume = resume_state
        self._fault_txn_active = False
        self.set_task_state('FAULT')

    def retry_or_fault(self, state):
        """Retry a failed leg, or enter FAULT after too many tries."""
        self._leg_retry += 1  # Unlock attempts also count
        if self._arm_locked() and self._leg_retry <= LEG_RETRIES:
            self._unlock_resume = state
            self.set_task_state('UNLOCK_ARM')
            return
        if self._leg_retry <= LEG_RETRIES:
            self.get_logger().warn(f'Retrying {state} ({self._leg_retry}/{LEG_RETRIES})')
            self.set_task_state(state)
        else:
            self._leg_retry = 0
            self.enter_fault(f'{state} leg failed repeatedly', state)

    # ---------- State machine ----------

    def step_task(self):
        """Run one step of the task state machine."""
        s = self.task_state
        first = not self._state_entered
        self._state_entered = True
        log = self.get_logger()
        if not self.package_lifted and not self.package_done:
            self.track_package()

        # Make sure the magnet is off before anything moves.
        if s == 'INIT_MAGNET_OFF':
            if first:
                self.begin_magnet_txn(False)
            r = self.poll_magnet_txn()
            if r is True:
                self.magnet_may_be_on = False
                self.set_task_state('SCAN_ORES')  # Scan before any motion
            elif r is False:
                self.enter_fault('could not verify magnet OFF at start-up', 'SCAN_ORES')

        elif s == 'SCAN_ORES':
            # One-time scan before any motion. Detections are accumulated across ticks and
            # matched by position, so a dropped frame loses no ore.
            if self.stored_ores:  # Never scan twice
                self.set_task_state('GO_TO_WAYPOINT_1')
                return
            if first:
                self._scan_found = []
            if self._state_age() < ORE_SETTLE_S:
                return
            for o in self.scan_ores():
                for i, known in enumerate(self._scan_found):
                    if self._near_any(o['pos'], [known['pos']]):
                        self._scan_found[i] = o  # Keep the latest reading
                        break
                else:
                    self._scan_found.append(o)

            count = len(self._scan_found)
            timed_out = self._state_age() > SCAN_TIMEOUT_S
            if count >= EXPECTED_ORE_COUNT or (count and timed_out):
                self.detected_ores = self._scan_found[:EXPECTED_ORE_COUNT]
                self.stored_ores = [dict(o) for o in self.detected_ores]
                if len(self.stored_ores) < EXPECTED_ORE_COUNT:
                    log.warn(f'Only {len(self.stored_ores)}/{EXPECTED_ORE_COUNT} ores seen after '
                             f'{SCAN_TIMEOUT_S:.0f} s; starting, will look for the rest')
                log.info(f'Stored {len(self.stored_ores)} ore position(s) BEFORE motion:')
                for i, o in enumerate(self.detected_ores):
                    log.info(f'  [{i}] {o["frame"]} ({o["type"]}) -> waypoint {o["target_wp"]}, '
                             f'pos=({o["pos"][0]:.4f}, {o["pos"][1]:.4f}, {o["pos"][2]:.4f})')
                self.set_task_state('GO_TO_WAYPOINT_1')
            else:
                log.info(f'Scanning ores: {count}/{EXPECTED_ORE_COUNT} found',
                         throttle_duration_sec=2.0)

        elif s == 'GO_TO_WAYPOINT_1':
            r = self.tick_leg(first, 'waypoint 1', get_waypoint(PICKUP_WAYPOINT), LEG_HOLD_TIME_S, routed=True, tol=PASS_TOLERANCE_M)
            if r is True:
                self._leg_retry = 0
                self.set_task_state('NEXT_ORE')  # Positions already stored
            elif r is False:
                self.retry_or_fault('GO_TO_WAYPOINT_1')

        elif s == 'NEXT_ORE':
            # Take the next ore from the queue.
            after_ores = 'PACKAGE_COMPLETE' if self.package_done else 'WAIT_FOR_PACKAGE'
            if len(self.placed_positions) >= EXPECTED_ORE_COUNT and not self.detected_ores:
                self.set_task_state(after_ores)
                return
            self.current_ore = None
            if self.package_ready():
                pos = self._pkg_track['pos']
                self.current_ore = {'frame': self.package_frame, 'pos': pos}
                log.info(f'{self.package_frame} ready on the eBot at ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}); '
                         f'taking it now ({len(self.placed_positions)} ore(s) placed so far)')
                self.set_task_state('MOVE_ABOVE_PACKAGE')
                return
            if not self.detected_ores:
                self.merge_new_ores('array empty')
            while self.detected_ores:
                cand = self.detected_ores.pop(0)
                if self._done_with(cand['pos']):
                    continue  # Already processed
                self.current_ore = cand
                break
            if self.current_ore is None:
                log.info(f'Ore array empty - {len(self.placed_positions)} ore(s) placed so far')
                self.set_task_state(after_ores)
            else:
                log.info(f'Next ore from array: {self.current_ore["frame"]} '
                         f'({len(self.detected_ores)} left in array)')
                self.set_task_state('SELECT_PLACEMENT_WAYPOINT')

        elif s == 'SELECT_PLACEMENT_WAYPOINT':
            # Validate the ore and its placement waypoint.
            name = normalise_ore_name(self.current_ore['frame'])
            wp = ORE_TO_WAYPOINT.get(name) if name else None
            if name is None:
                self.skip_ore('unknown ore type', permanent=True)
            elif wp is None or wp in SKIPPED_WAYPOINTS or wp not in WAYPOINT_DICT:
                self.skip_ore(f'invalid target waypoint {wp}', permanent=True)
            elif not self._valid_ore_position(self.current_ore['pos']):
                self.skip_ore('stored ore position is invalid/unreachable')
            else:
                self.current_ore['type'] = name
                self.current_ore['target_wp'] = wp
                log.info(f'{name} -> placement waypoint {wp}')
                self.set_task_state('MOVE_ABOVE_ORE')

        elif s == 'WAIT_FOR_PACKAGE':
            if self.package_done:
                self.set_task_state('PACKAGE_COMPLETE')
                return
            if self.package_frame in self.failed_ores:
                # Retrying a package that fell off would repeat the collision. It stays on the
                # deck, so no further package can arrive.
                log.error(f'{self.package_frame} given up on while still on the deck; eBot stays')
                self.packages_finished = len(PACKAGE_FRAMES)
                self.set_task_state('PACKAGE_COMPLETE')
                return
            if not self.package_ready() and self.sweep_belt():
                # Handle the leftover ore first
                self.set_task_state('NEXT_ORE')
                return
            if not self.tf_buffer.can_transform(base_frame, self.package_frame, Time()):
                return
            pos, why = self.lookup_ore_position(self.package_frame, PACKAGE_Z_RANGE,
                                                max_age_s=ORE_TF_MAX_AGE_S)
            if pos is None:
                self.get_logger().warn(
                    f'Package TF is not usable ({why}); waiting',
                    throttle_duration_sec=2.0)
                return
            # Wait until the eBot has stopped before taking the package.
            now = self._now_s()
            if first or self._pkg_seen is None or math.dist(pos, self._pkg_seen[0]) > PACKAGE_STILL_M:
                self._pkg_seen = (pos, now)
                return
            if now - self._pkg_seen[1] < PACKAGE_STILL_S:
                return
            self.current_ore = {'frame': self.package_frame, 'pos': pos}
            self.get_logger().info(
                f'{self.package_frame} detected at ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})')
            self.set_task_state('MOVE_ABOVE_PACKAGE')

        elif s == 'MOVE_ABOVE_PACKAGE':
            r = self.tick_leg(first, 'above package', self.package_hover_xyz(), LEG_HOLD_TIME_S, routed=True, tol=PASS_TOLERANCE_M)
            if r is True:
                self.set_task_state('DESCEND_TO_PACKAGE')
            elif r is False:
                self.handle_failure('motion failure above package')

        elif s == 'DESCEND_TO_PACKAGE':
            r = self.tick_leg(first, 'descend to package', self.package_contact_xyz(), HOLD_TIME_S,
                              tol=CONTACT_TOLERANCE_M)
            if r is True:
                self.set_task_state('PACKAGE_MAGNET_ON')
            elif r is False:
                self.handle_failure('motion failure descending to package')

        elif s == 'PACKAGE_MAGNET_ON':
            if first:
                self.magnet_may_be_on = True
                self.begin_magnet_txn(True)
            r = self.poll_magnet_txn()
            if r is True:
                self.set_task_state('LIFT_PACKAGE')
            elif r is False:
                self.handle_failure('package magnet failed to turn on')

        elif s == 'LIFT_PACKAGE':
            r = self.tick_leg(first, 'lift package', self.package_hover_xyz(), LEG_HOLD_TIME_S, tol=PASS_TOLERANCE_M)
            if r is True:
                self.log_tool_force('package after the lift')
                self.package_lifted = True
                # Release the eBot now so that its drive home overlaps the crusher trip.
                if not self.package_removed:
                    self.publish_package_removed()
                    log.info('Package is off the deck; eBot released')
                self.set_task_state('PACKAGE_RISE_TO_TRANSIT')
            elif r is False:
                self.handle_failure('motion failure lifting package')

        elif s == 'PACKAGE_RISE_TO_TRANSIT':
            # Rise vertically first; a routed leg would swing the package into the hopper.
            x, y, _ = self.current_ore['pos']
            r = self.tick_leg(first, 'package to transit Z', (x, y, get_transit_z()), LEG_HOLD_TIME_S, tol=PASS_TOLERANCE_M)
            if r is True:
                self.set_task_state('MOVE_TO_CRUSHER')
            elif r is False:
                self.handle_failure('motion failure raising package')

        elif s == 'MOVE_TO_CRUSHER':
            hx, hy, _ = CRUSHER_HOPPER_XYZ
            r = self.tick_leg(
                first, 'over crusher', (hx, hy, get_transit_z()), LEG_HOLD_TIME_S, routed=True, tol=PASS_TOLERANCE_M)
            if r is True:
                self.set_task_state('DESCEND_TO_CRUSHER')
            elif r is False:
                self.handle_failure('motion failure moving to crusher')

        elif s == 'DESCEND_TO_CRUSHER':
            r = self.tick_leg(first, 'descend to crusher', CRUSHER_HOPPER_XYZ, HOLD_TIME_S)
            if r is True:
                self.set_task_state('PACKAGE_MAGNET_OFF')
            elif r is False:
                self.handle_failure('motion failure descending to crusher')

        elif s == 'PACKAGE_MAGNET_OFF':
            if first:
                self.begin_magnet_txn(False)
            r = self.poll_magnet_txn()
            if r is True:
                self.magnet_may_be_on = False
                if not self.package_removed:
                    self.publish_package_removed()
                log.info(f'{self.package_frame} in the crusher')
                self._next_package()
                # Then NEXT_ORE: remaining ores, then the next package.
                self.set_task_state('RETURN_ABOVE_WP1')
            elif r is False:
                self.handle_failure('package magnet failed to turn off')

        elif s == 'PACKAGE_COMPLETE':
            self.publish_joint_jog([0.0] * len(joint_names))
            if self.sweep_belt():
                self.set_task_state('NEXT_ORE')

        elif s == 'MOVE_ABOVE_ORE':
            r = self.tick_leg(first, 'above ore', self.hover_xyz(), LEG_HOLD_TIME_S, tol=PASS_TOLERANCE_M)
            if r is True:
                self.set_task_state('DESCEND_TO_ORE')
            elif r is False:
                self.handle_failure('motion failure while moving above ore')

        elif s == 'DESCEND_TO_ORE':
            r = self.tick_leg(first, 'descend to ore', self.contact_xyz(), HOLD_TIME_S,
                              tol=CONTACT_TOLERANCE_M)
            if r is True:
                self.set_task_state('MAGNET_ON')
            elif r is False:
                self.handle_failure('motion failure while descending to ore')

        elif s == 'MAGNET_ON':
            # Energise and verify.
            if first:
                self.magnet_may_be_on = True  # Release is now mandatory
                self.begin_magnet_txn(True)
            r = self.poll_magnet_txn()
            if r is True:
                self.set_task_state('LIFT_ORE')
            elif r is False:
                self.handle_failure(f'magnet failed to turn ON ({self._txn["reason"]})')

        elif s == 'LIFT_ORE':
            r = self.tick_leg(first, 'lift ore', self.hover_xyz(), LEG_HOLD_TIME_S, tol=PASS_TOLERANCE_M)
            if r is True:
                self.log_tool_force(f'{self.current_ore["frame"]} after the lift')
                self.set_task_state('RISE_TO_TRANSIT')
            elif r is False:
                self.handle_failure('motion failure while lifting ore')

        # ---- Trip to placement at transit height ----
        elif s == 'RISE_TO_TRANSIT':
            # Far ores are pulled inward while rising.
            r = self.tick_leg(first, 'rise to transit Z (wp2)', self.transit_over_ore_xyz(), LEG_HOLD_TIME_S, tol=PASS_TOLERANCE_M)
            if r is True:
                self.set_task_state('MOVE_TO_PLACEMENT')
            elif r is False:
                self.handle_failure('motion failure while rising to transit height')

        elif s == 'MOVE_TO_PLACEMENT':
            # Move across at transit height to above the placement waypoint.
            wp = self.current_ore['target_wp']
            r = self.tick_leg(first, f'transit over waypoint {wp}', self.transit_over_placement_xyz(), LEG_HOLD_TIME_S,
                               routed=True, tol=PASS_TOLERANCE_M)
            if r is True:
                self.set_task_state('DESCEND_TO_PLACEMENT')
            elif r is False:
                self.handle_failure(f'motion failure while moving over waypoint {wp}')

        elif s == 'DESCEND_TO_PLACEMENT':
            wp = self.current_ore['target_wp']
            r = self.tick_leg(first, f'placement waypoint {wp}', get_waypoint(wp), HOLD_TIME_S)
            if r is True:
                self.set_task_state('MAGNET_OFF')
            elif r is False:
                self.handle_failure(f'motion failure while descending to waypoint {wp}')

        elif s == 'MAGNET_OFF':
            # Release and verify.
            if first:
                self.begin_magnet_txn(False)
            r = self.poll_magnet_txn()
            if r is True:
                self.magnet_may_be_on = False
                self.set_task_state('MARK_ORE_PLACED')
            elif r is False:
                # The magnet may still be energised: do not continue.
                self.enter_fault(f'magnet failed to turn OFF ({self._txn["reason"]})',
                                 'MARK_ORE_PLACED')

        elif s == 'MARK_ORE_PLACED':
            ore = self.current_ore
            self.placed_ores.add(ore['frame'])
            self.placed_positions.append(ore['pos'])
            log.info(f'{ore["frame"]} placed at waypoint {ore["target_wp"]} '
                     f'({len(self.placed_positions)}/{EXPECTED_ORE_COUNT})')
            # Belt is unoccluded here
            self.merge_new_ores('arm over the containers')
            self.set_task_state('ASCEND_FROM_PLACEMENT')

        elif s == 'ASCEND_FROM_PLACEMENT':
            # Rise vertically so the tool never drags across placed ores.
            r = self.tick_leg(first, 'ascend to transit Z (wp2)', self.transit_over_placement_xyz(), LEG_HOLD_TIME_S, tol=PASS_TOLERANCE_M)
            if r is True:
                self._leg_retry = 0
                self.set_task_state('RETURN_ABOVE_WP1')
            elif r is False:
                self.retry_or_fault('ASCEND_FROM_PLACEMENT')

        elif s == 'RETURN_ABOVE_WP1':
            # The next hover leg starts above waypoint 1; no descent is needed.
            r = self.tick_leg(first, 'transit over waypoint 1', self.transit_over_pickup_xyz(), LEG_HOLD_TIME_S,
                               routed=True, tol=PASS_TOLERANCE_M)
            if r is True:
                self._leg_retry = 0
                self.current_ore = None
                self.set_task_state('NEXT_ORE')  # Next ore from the queue
            elif r is False:
                self.retry_or_fault('RETURN_ABOVE_WP1')

        # ---- Recovery states ----
        elif s == 'RECOVER_MAGNET_OFF':
            if first:
                self.begin_magnet_txn(False)
            r = self.poll_magnet_txn()
            if r is True:
                self.magnet_may_be_on = False
                self._after_magnet_recovery()
            elif r is False:
                self.enter_fault('could not release magnet during recovery', 'RETURN_ABOVE_WP1')

        elif s == 'UNLOCK_ARM':
            # Release a latched protective stop, then resume.
            if first:
                self._unlock_future = None
                log.warn(f'/arm_status={self.arm_status}: calling {UNLOCK_SERVICE}')
            if not self._arm_locked():
                log.info(f'Arm unlocked (/arm_status={self.arm_status}) - '
                         f'resuming at {self._unlock_resume}')
                self.set_task_state(self._unlock_resume or 'RETURN_ABOVE_WP1')
            elif self._unlock_future is None:
                if self._now_s() - self._unlock_last_t < 1.0:
                    pass  # One attempt per second
                elif self.unlock_cli.service_is_ready():
                    self._unlock_last_t = self._now_s()
                    self._unlock_future = self.unlock_cli.call_async(Trigger.Request())
                elif self._state_age() > SERVICE_WAIT_TIMEOUT_S:
                    self.enter_fault(f'{UNLOCK_SERVICE} unavailable (check its type with '
                                     f'"ros2 service type")', self._unlock_resume or 'RETURN_ABOVE_WP1')
            elif self._unlock_future.done():
                res = self._future_result(self._unlock_future)
                msg = str(getattr(res, 'message', res))
                log.info(f'unlock reply: {msg}')
                self._unlock_future = None
                if 'unlocked' in msg.lower() or 'no protective stop' in msg.lower():
                    self._status_ack = self.arm_status
                    # Legs re-plan from the current pose; the joint-limit guard prevents pushing
                    # further into the fault.
                    log.info(f'Protective stop released - resuming at {self._unlock_resume}')
                    self.set_task_state(self._unlock_resume or 'RETURN_ABOVE_WP1')
                elif self._state_age() > 3 * SERVICE_WAIT_TIMEOUT_S:
                    self.enter_fault('arm stays locked after unlock attempts',
                                     self._unlock_resume or 'RETURN_ABOVE_WP1')

        elif s == 'RECOVER_LIFT':
            r = self.tick_leg(first, 'recovery lift', self._recover_target, LEG_HOLD_TIME_S)
            if r is not None:  # Continue whether or not it lifted
                self._recover_target = None
                self.set_task_state('RETURN_ABOVE_WP1')

        elif s == 'FAULT':
            # Hold still, verify the magnet is OFF, then resume.
            if not self._fault_txn_active:
                if self._state_age() < FAULT_RETRY_S:
                    return
                self.begin_magnet_txn(False)
                self._fault_txn_active = True
            r = self.poll_magnet_txn()
            if r is True:
                self._fault_txn_active = False
                self.magnet_may_be_on = False
                log.info(f'Fault cleared - resuming at {self._fault_resume}')
                self.set_task_state(self._fault_resume)
            elif r is False:
                self._fault_txn_active = False
                self.set_task_state('FAULT')  # Retry after FAULT_RETRY_S

        elif s == 'COMPLETE':
            if first:
                log.info(f'Pick-and-place finished. Placed: {sorted(self.placed_ores)}; '
                         f'given up on: {sorted(self.failed_ores)}')
            # Nothing to do; zero velocity is published every tick.

    def emergency_magnet_off(self):
        """Release the magnet on shutdown, on a best-effort basis."""
        try:
            if not self.magnet_cli.service_is_ready():
                return
            req = SetBool.Request()
            req.data = False
            future = self.magnet_cli.call_async(req)
            rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
        except Exception:
            pass


    def _scale_to_cap(self, vec, cap):
        """Scale vec so its magnitude does not exceed cap."""
        norm = np.linalg.norm(vec)
        if norm > cap and norm > 1e-9:
            return vec * (cap / norm)
        return vec


    def _task_jacobian(self, q, R_cur, ang_rows):
        """
        Compute the task Jacobian and its singular values.

        Args:
            q (PyKDL.JntArray): Joint angles.
            R_cur (numpy.ndarray): Current tool rotation matrix.
            ang_rows (int): Angular rows in the tool frame (2 = yaw free, 3 = full).

        Returns:
            tuple: (A, singular values in descending order).
        """
        jac = kdl.Jacobian(len(joint_names))
        self.jac_solver.JntToJac(q, jac)
        J = np.array([[jac[r, c] for c in range(jac.columns())] for r in range(6)])
        A = np.vstack([J[0:3], (R_cur.T @ J[3:6])[0:ang_rows]])
        return A, np.linalg.svd(A, compute_uv=False)

    def _arm_locked(self):
        """Return True if an unacknowledged protective stop is latched."""
        # The simulator may report the old code until the arm moves, so an
        # acknowledged code does not count as locked.
        return (self.arm_status is not None and self.arm_status >= LATCHING_STATUS_MIN
                and self.arm_status != self._status_ack)

    def _contact_blocked(self, cur, pos_err_norm):
        """Return True once the object stops the arm short on a contact leg."""
        if self.leg_tol >= POS_TOLERANCE_M or pos_err_norm >= POS_TOLERANCE_M:
            return self.leg_blocked
        if self.leg_blocked:
            return True
        now_s = self._now_s()
        if self._contact_win is None:
            self._contact_win = (now_s, cur.copy())
            return False
        if now_s - self._contact_win[0] < CONTACT_STALL_S:
            return False
        moved = float(np.linalg.norm(cur - self._contact_win[1]))
        self._contact_win = (now_s, cur.copy())
        if moved < CONTACT_STALL_MOVE_M:
            self.leg_blocked = True
            self.get_logger().warn(
                f'Leg "{self.leg_label}": stopped {pos_err_norm * 1000:.1f} mm short of the target '
                f'(blocked by the object); treating it as contact')
        return self.leg_blocked

    def _check_transit_stall(self, cur):
        """Fall back to V_FALLBACK_MPS if fast transit commands stall."""
        if self.transit_speed <= V_FALLBACK_MPS:
            return
        now_s = self._now_s()
        if self._stall_win is None:
            self._stall_win = (now_s, cur.copy())
            return
        if now_s - self._stall_win[0] < STALL_WINDOW_S:
            return
        moved = float(np.linalg.norm(cur - self._stall_win[1]))
        if moved < STALL_MIN_MOVE_M:
            self.get_logger().warn(
                f'Transit at {self.transit_speed:.2f} m/s moved only {moved:.3f} m in '
                f'{STALL_WINDOW_S:.1f} s; using {V_FALLBACK_MPS:.2f} m/s from now on')
            self.transit_speed = V_FALLBACK_MPS
        self._stall_win = (now_s, cur.copy())

    def _fail_leg(self, reason):
        """Abort the current leg and stop the arm."""
        p = self.tcp_pose.position
        self.get_logger().error(
            f'Leg "{self.leg_label}" aborted: {reason}; tcp=({p.x:.3f}, {p.y:.3f}, {p.z:.3f}) '
            f'q={np.round(self.joint_angles, 3).tolist()}')
        self.leg_failed = True
        self.leg_active = False
        self.state = 'IDLE'
        self.publish_joint_jog([0.0] * len(joint_names))

    def _scale_to_joint_cap(self, qd):
        """Scale all joint rates so no joint exceeds the cap."""
        cap = cap_joint_rps * JOINT_CAP_MARGIN
        peak = float(np.max(np.abs(qd)))
        if peak > cap:
            qd = qd * (cap / peak)
        return qd


    def publish_joint_jog(self, velocities):
        """Publish one JointJog message on /delta_joint_cmds."""
        msg = JointJog()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = joint_names
        msg.velocities = [float(v) for v in velocities]
        msg.duration = command_timeout_s
        self.joint_pub.publish(msg)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    """Create the arm_waypoints node and spin it."""

    rclpy.init(args=sys.argv)
    process = rclpy.create_node('arm_waypoints_process')
    process.get_logger().info('Node created: Arm waypoints process')
    node = None
    try:
        node = arm_waypoints()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl+C: exit cleanly
    finally:
        # Ignore a second SIGINT from ros2 launch so cleanup finishes.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if node is not None:
            try:
                node.emergency_magnet_off()
            except Exception:  # Context may already be shut down
                pass
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':

    main()