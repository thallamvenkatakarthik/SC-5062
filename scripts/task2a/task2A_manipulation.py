#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 1B of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          5062
# Author List:		Anudeep, Karthik, Kalesha, Naveen
# Filename:		    task2A_manipulation.py
# Functions:
#			        build_ur_chain, normalise_ore_name, get_waypoint, get_transit_z,
#                   get_intermediate_xyz,
#                   arm_waypoints.__init__, arm_waypoints.tcpposecb,
#                   arm_waypoints.jointstatecb, arm_waypoints.armstatuscb,
#                   arm_waypoints.switch_controller, arm_waypoints.process_waypoints,
#                   arm_waypoints.step_task, arm_waypoints.drive_to_target,
#                   arm_waypoints.scan_ores,
#                   arm_waypoints._scale_to_cap, arm_waypoints.publish_joint_jog, main
# Nodes:		    Publishing Topics  - [ /delta_twist_cmds, /delta_joint_cmds ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /arm_status, /tf ]
#                   Service Clients    - [ /magnet, /magnet_status, switch_controller ]


################### IMPORT MODULES #######################

import rclpy
import sys
import re                                                   # ore name normalisation
import math
import numpy as np
import PyKDL as kdl
import tf2_ros                                              # read ore TFs from perception
from rclpy.node import Node
from rclpy.time import Time
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32
from std_srvs.srv import SetBool, Trigger                   # magnet services

##################### TASK CONSTANTS #######################

# Tool positions in base_link, in metres, in the order they must be reached. The tool
# stops at each one and holds it for at least two seconds. Copy the signs as they are:
# base_link is the UR7e's own frame, not the Gazebo world's.
# All five waypoints stay defined. Waypoint 2's X/Y are never visited; only its Z
# (0.3967) is used, as the transit height between waypoint 1 and the placement waypoints.
waypoints = [
    (-0.4085, -0.5379, 0.1967),   # 1
    (-0.8000, -0.0005, 0.3967),   # 2   (only its Z is used - as the transit height)
    (-0.5730,  0.5380, 0.1967),   # 3
    (-0.4097,  0.5380, 0.1967),   # 4
    (-0.1163,  0.5380, 0.1967),   # 5
]

# The two command interfaces. Only ONE is active at a time; messages to the other are
# accepted and ignored.
servo_ns = '/ur_arm_controller'
twist_controller = 'delta_twist_controller'
joint_controller = 'delta_joint_controller'

# The only frame a twist may be stamped with; any other is refused, not converted. Note
# 'base' is base_link turned through 180 degrees, not another name for it.
base_frame = 'base_link'

# JointJog velocities are matched to these names, in this order.
joint_names = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]

# What the servo accepts. A command above one of these is dropped WHOLE, not clamped.
cap_linear_mps = 0.15     # magnitude of a twist's linear part
cap_angular_rps = 0.35    # magnitude of its angular part
cap_joint_rps = 0.35      # per joint

# Dead-man switch: the arm stops this long after the last message it received.
command_timeout_s = 0.15


##################### WAYPOINT SELECTION / ORE MAPPING #######################

# 1-based waypoint dictionary built FROM the existing list (list is untouched).
WAYPOINT_DICT = {i + 1: xyz for i, xyz in enumerate(waypoints)}

# Waypoint where ores are detected/picked.
PICKUP_WAYPOINT = 1

# Waypoint 2 is never a *destination*: get_waypoint() refuses it, so no leg can ever
# target its X/Y. Its Z is read through get_transit_z() instead.
SKIPPED_WAYPOINTS = frozenset({2})

# UPDATED: waypoint whose Z value is the transit height for every wp1 <-> placement trip.
TRANSIT_WAYPOINT = 2

# NEW: the intermediate (via) waypoint is built from waypoint 1 and waypoint 2:
#   x, y = midpoint of waypoint 1 and waypoint 2 (their X/Y averaged)
#   z    = waypoint 2's Z (the transit height)
# Every wp1 <-> placement trip is routed through it, so the straight line across the base
# (close to the shoulder singularity) is never flown.
INTERMEDIATE_FROM_WAYPOINTS = (1, 2)

# Ore-to-placement waypoint mapping
ORE_TO_WAYPOINT = {
    'vanadinite': 3,
    'malachite': 4,
    'azurite': 5,
}

# Colour names -> mineral (perception uses frames named after the mineral; red is
# Vanadinite there, orange in the task text, so both are accepted).
COLOUR_TO_ORE = {
    'orange': 'vanadinite',
    'red': 'vanadinite',
    'green': 'malachite',
    'blue': 'azurite',
}

# Ore TF frames broadcast by task1a.py: '<type>_ore_<id>', id 1 or 2.
ORE_FRAME_NAMES = [f'{t}_ore_{i}'
                   for t in ('azurite', 'malachite', 'vanadinite')
                   for i in (1, 2)]

# Stop after this many ores have been placed (task statement: 4 ores). The run also
# ends when no further ore is detected, so this is only an upper bound.
EXPECTED_ORE_COUNT = 4


##################### MAGNET CONFIG #######################

MAGNET_SERVICE = '/magnet'                  # std_srvs/SetBool   (data: true = energise)
MAGNET_STATUS_SERVICE = '/magnet_status'    # std_srvs/Trigger   (message: "on" / "off")

SERVICE_WAIT_TIMEOUT_S = 15.0    # how long to wait for the magnet services to appear
SERVICE_TIMEOUT_S = 3.0          # per-call response timeout
MAGNET_SETTLE_S = 0.3            # pause between a command and its status check
MAGNET_VERIFY_RETRIES = 5        # status checks before declaring a verify failure
MAGNET_CMD_RETRIES = 2           # re-sends of /magnet if a call fails or times out


##################### PICK-AND-PLACE TUNING #######################

APPROACH_CLEARANCE_M = 0.10      # TUNE: hover height of the TCP above the ore top face
MAGNET_CONTACT_OFFSET_Z = 0.0    # TUNE: TCP z minus ore-top z at contact (magnet face vs
                                 # the reported TCP; TOOL_OFFSET_XYZ below is zero)
LEG_HOLD_TIME_S = 0.5            # hold at approach/descend/lift/transit points (waypoints
                                 # still use the original HOLD_TIME_S)
LEG_TIMEOUT_S = 45.0             # a single motion leg that takes longer is a motion failure
LEG_RETRIES = 3                  # retries for plain legs before declaring a fault
ORE_SETTLE_S = 1.0               # let the camera/TF settle before the start-up ore scan
SCAN_STABLE_S = 1.0              # fallback only: if fewer than 4 ores ever show up, the visible set
                                 # must stay unchanged this long before it is stored
SCAN_TIMEOUT_S = 15.0            # fallback only: after this, store the (<4) stable ores that are visible
MAX_ORE_ATTEMPTS = 2             # attempts per ore before it is given up on
DUPLICATE_RADIUS_M = 0.03        # a "new" ore this close to a placed ore's old spot is a duplicate
ORE_MAX_REACH_M = 01.0           # sanity: ore farther than this from the base is unreachable
ORE_Z_RANGE = (-0.30, 0.50)      # TUNE: sanity range for ore z in base_link
FAULT_RETRY_S = 2.0              # wait between recovery attempts in FAULT


##################### KINEMATICS CONFIG #######################

# Official UR5e/UR7e Denavit-Hartenberg parameters (standard DH: a, alpha, d - the UR7e
# shares the UR5e arm). Source:
# universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics
# Each tuple is (a [m], alpha [rad], d [m]); theta is the joint variable itself.
DH_A_ALPHA_D = [
    (0.0,      math.pi / 2,  0.1625),   # shoulder_pan_joint
    (-0.425,   0.0,          0.0),      # shoulder_lift_joint
    (-0.3922,  0.0,          0.0),      # elbow_joint
    (0.0,      math.pi / 2,  0.1333),   # wrist_1_joint
    (0.0,     -math.pi / 2,  0.0997),   # wrist_2_joint
    (0.0,      0.0,          0.0996),   # wrist_3_joint
]

# Fixed offset from the DH chain's tip (the wrist_3/flange frame) to the point whose
# pose is actually reported on /tcp_pose_raw. Leave at zero if that topic already
# reports the bare flange. If your gripper/tool adds a real offset, set it here -
# don't try to compensate for it inside the controller.
TOOL_OFFSET_XYZ = (0.0, 0.0, 0.0)
TOOL_OFFSET_RPY = (0.0, 0.0, 0.0)

# Orientation held at every single waypoint ("pick" orientation): tool z-axis pointing
# straight down, anti-parallel to base_link's z. (x, y, z, w).
# CONFIRM THIS against your task document/URDF before trusting it: echo /tcp_pose_raw
# while the sim is at the taught pick pose and paste the real quaternion here if it
# differs - a wrong tool-frame convention here is the single likeliest source of a
# "reaches the right point, wrong orientation" bug.
PICK_ORIENTATION_QUAT = (1.0, 0.0, 0.0, 0.0)

# ---- Cartesian PD gains ----
KP_LIN = 2.5             # (1/s) on position error, metres
KD_LIN = 0.5             # (s)   on filtered d(position error)/dt
KP_ANG = 2.0              # (1/s) on orientation error, axis-angle radians
KD_ANG = 0.2             # (s)   on filtered d(orientation error)/dt
DERIV_FILTER_TAU = 0.08   # (s) low-pass time constant applied ONLY to the D term,
                           # so measurement/servo noise isn't differentiated straight
                           # into the joint velocity command.

# ---- Waypoint acceptance / hold ----
POS_TOLERANCE_M = 0.006
ANG_TOLERANCE_RAD = 0.035
HOLD_TIME_S = 2.0


##################### HELPER FUNCTIONS #######################

def normalise_ore_name(raw):
    '''
    Description:    Turn a perception name (TF frame like 'Azurite_ore_1', a mineral
                    name, or a colour) into a lower-case key of ORE_TO_WAYPOINT.

    Args:
        raw         (str):  frame name / mineral / colour, any capitalisation

    Returns:
        name        (str):  'vanadinite' | 'malachite' | 'azurite', or None if unknown
    '''
    if raw is None:
        return None
    name = str(raw).strip().lower()
    name = re.sub(r'_\d+$', '', name)        # strip the trailing ore id
    name = re.sub(r'_ore$', '', name)        # strip the '_ore' suffix
    name = COLOUR_TO_ORE.get(name, name)
    return name if name in ORE_TO_WAYPOINT else None


def get_waypoint(number):
    '''
    Description:    Return the position of a waypoint that the pick-and-place trajectory is
                    allowed to travel TO. Waypoint 2 (and any invalid number) is refused,
                    though it remains defined in `waypoints` (its Z is exposed separately
                    through get_transit_z()).

    Args:
        number      (int):  1-based waypoint number

    Returns:
        xyz         (tuple): waypoint position in base_link
    '''
    if number in SKIPPED_WAYPOINTS:
        raise ValueError(f'Waypoint {number} is skipped in the pick-and-place trajectory')
    if number not in WAYPOINT_DICT:
        raise ValueError(f'Invalid waypoint {number}')
    return WAYPOINT_DICT[number]


def get_transit_z():
    '''
    Description:    NEW: The Z value of Waypoint 2 (0.3967 m). Used as the transit height
                    for the trip from waypoint 1 to the placement waypoint (and back).
                    Only the Z is used - the arm never travels to waypoint 2's X/Y.

    Returns:
        z           (float): transit height in base_link
    '''
    return float(WAYPOINT_DICT[TRANSIT_WAYPOINT][2])


def get_intermediate_xyz():
    '''
    Description:    NEW: The intermediate (via) waypoint flown through on every
                    waypoint 1 <-> placement trip so the arm swings around the base
                    instead of crossing close to it (shoulder singularity).
                        x, y = midpoint of waypoint 1 and waypoint 2 (X/Y averaged)
                        z    = waypoint 2's Z (transit height)
                    Built directly from WAYPOINT_DICT (bypasses get_waypoint(), which
                    refuses waypoint 2 as a destination) - waypoint 2's own X/Y are
                    still never visited, only used to compute this midpoint.

    Returns:
        xyz         (tuple): intermediate position in base_link
    '''
    a, b = INTERMEDIATE_FROM_WAYPOINTS
    x = -0.4830
    y = -0.0005
    z = get_transit_z()
    return (float(x), float(y), float(z))


##################### HELPER: KDL CHAIN #######################

def build_ur_chain():
    '''
    Description:    Builds a KDL::Chain for the UR7e straight from the official DH
                    table above, plus a fixed tool-offset segment.

    Args:
    Returns:
        chain (PyKDL.Chain)
    '''

    chain = kdl.Chain()

    for a, alpha, d in DH_A_ALPHA_D:
        # Joint::RotZ supplies the theta(q) part of the DH transform; the Frame below
        # supplies the fixed a/alpha/d part that follows it - together they reproduce
        # Rot_z(theta) * Trans_z(d) * Trans_x(a) * Rot_x(alpha).
        chain.addSegment(
            kdl.Segment(
                kdl.Joint(kdl.Joint.RotZ),
                kdl.Frame(kdl.Rotation.RotX(alpha), kdl.Vector(a, 0.0, d))
            )
        )

    # Fixed flange -> TCP offset. kdl.Joint() with no arguments defaults to a rigid
    # (non-articulated) joint, so this segment adds no extra DOF to the chain.
    tool_frame = kdl.Frame(kdl.Rotation.RPY(*TOOL_OFFSET_RPY), kdl.Vector(*TOOL_OFFSET_XYZ))
    chain.addSegment(kdl.Segment(kdl.Joint(), tool_frame))

    return chain


##################### HELPER: FILTERED DERIVATIVE #######################

class FilteredDerivative:
    '''
    ___CLASS___

    Description:    First-order low-pass filtered numerical derivative of a vector
                    signal, used only for the PD controller's D term. Filtering it
                    (rather than differentiating the raw error) keeps sensor/servo
                    noise from being amplified straight into a velocity command.
    '''

    def __init__(self, tau, size):
        self.tau = tau
        self.size = size
        self.prev_error = None
        self.filtered = np.zeros(size)

    def reset(self):
        self.prev_error = None
        self.filtered = np.zeros(self.size)

    def update(self, error, dt):
        if self.prev_error is None or dt <= 0.0:
            self.prev_error = error.copy()
            return self.filtered.copy()

        raw = (error - self.prev_error) / dt
        alpha = dt / (self.tau + dt)                          # exponential (IIR) low-pass
        self.filtered = self.filtered + alpha * (raw - self.filtered)
        self.prev_error = error.copy()
        return self.filtered.copy()


##################### CLASS DEFINITION #######################

class arm_waypoints(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to drive the UR7e's tool through the
                    given waypoints using the arm's velocity command interfaces.
                    Waypoint traversal is driven by a magnet pick-and-place state machine
                    fed by the ore TFs published by the perception node.
                    UPDATED: the positions of the FIRST 4 detected ores are stored, once, in an
                    array BEFORE ANY ARM MOTION starts (SCAN_ORES, right after the magnet-off
                    check); the ores are then processed one by one from that stored array
                    using the latched positions - no rescan during the run.
                    Trajectory per ore:
                        wp1 -> above ore -> descend -> magnet ON -> lift -> rise to
                        waypoint-2 Z -> INTERMEDIATE waypoint (midpoint of wp1/wp2 X/Y at
                        waypoint-2 Z) -> across at that Z over the placement waypoint
                        -> descend -> magnet OFF -> rise to waypoint-2 Z -> INTERMEDIATE
                        waypoint -> back over wp1 at that Z -> descend to wp1.
                    The intermediate waypoint keeps the arm away from the singular
                    configuration it would hit on a straight line across the base.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class arm_waypoints
        '''

        # use_sim_time is set here, not on the command line, so this node runs on the
        # simulation clock however it is started.
        super().__init__(                                                               # registering node
            'arm_waypoints_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic PUBLISHERS ############

        self.twist_pub = self.create_publisher(TwistStamped, '/delta_twist_cmds', 10)    # end-effector velocity, in base_link
        self.joint_pub = self.create_publisher(JointJog, '/delta_joint_cmds', 10)        # per-joint velocity

        ############ Topic SUBSCRIPTIONS ############

        self.tcp_sub = self.create_subscription(PoseStamped, '/tcp_pose_raw', self.tcpposecb, 20)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.jointstatecb, 50)
        self.status_sub = self.create_subscription(Int32, '/arm_status', self.armstatuscb, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        self.control_rate = 0.05                                                        # rate of time to run one control cycle (seconds)
        self.switch_cli = self.create_client(                                           # client used to pick which command topic is live
            SwitchController, f'{servo_ns}/switch_controller')
        self.timer = self.create_timer(self.control_rate, self.process_waypoints)       # creating a timer based function which gets called on every 0.05 seconds (as defined by 'control_rate' variable)

        self.tcp_pose = None                                                            # tool pose variable (from tcpposecb())
        self.joint_angles = None                                                        # joint feedback variable (from jointstatecb())
        self.arm_status = None                                                          # arm state code variable (from armstatuscb())

        ############ ADD YOUR CODE HERE ############

        # KDL chain built from the official DH table + a KDL Cartesian-velocity IK
        # solver (Jacobian pseudo-inverse) used to turn a desired tool twist into
        # joint velocities each cycle.
        self.chain = build_ur_chain()
        self.ikvel_solver = kdl.ChainIkSolverVel_pinv(self.chain)
        self.fk_solver = kdl.ChainFkSolverPos_recursive(self.chain)   # handy for debug/sanity checks

        self.pick_rotation = kdl.Rotation.Quaternion(*PICK_ORIENTATION_QUAT)

        # ---- motion-leg state (the original MOVING/HOLDING logic, now per leg) ----
        self.state = 'IDLE'                # 'MOVING' -> 'HOLDING' -> leg done ('IDLE' between legs)
        self.hold_start_time = None
        self.target_xyz = None             # current leg target
        self.leg_label = ''
        self.leg_hold_s = HOLD_TIME_S
        self.leg_t0 = None
        self.leg_active = False
        self.leg_done = False
        self.leg_failed = False

        self.deriv = FilteredDerivative(DERIV_FILTER_TAU, 6)   # 3 linear + 3 angular error channels

        self.active_interface = None
        self._status_fault_logged = False

        # TF listener - reads the ore frames broadcast by the perception node
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Magnet control - service clients
        self.magnet_cli = self.create_client(SetBool, MAGNET_SERVICE)
        self.magnet_status_cli = self.create_client(Trigger, MAGNET_STATUS_SERVICE)
        self._txn = None                   # active magnet transaction (set + verify)
        self.magnet_may_be_on = False      # True from the moment we ask for ON until OFF is verified

        # Task-level state machine + ore bookkeeping
        self.task_state = 'INIT_MAGNET_OFF'
        self._state_t0 = self._now_s()
        self._state_entered = False
        self.detected_ores = []            # ARRAY of detected ores (work queue), filled ONCE by SCAN_ORES
                                           #      before any motion; each entry:
                                           #      {'frame', 'type', 'target_wp', 'pos'}
        self.stored_ores = []              # UPDATED: full snapshot of that array (positions latched at start-up)
        self._scan_first_seen = {}         # UPDATED: frame -> order in which it was first detected
        self._scan_sig = None              # frames seen in the previous scan tick (fallback stability)
        self._scan_sig_t0 = 0.0            # UPDATED: when that set last changed
        self.current_ore = None            # the entry currently being picked/placed
        self.placed_ores = set()           # frames successfully placed
        self.placed_positions = []         # their original positions (duplicate guard)
        self.failed_ores = set()           # frames given up on
        self.ore_attempts = {}             # frame -> failed attempts
        self._recover_target = None        # UPDATED: xyz of the recovery lift (None = no lift needed)
        self._leg_retry = 0
        self._fault_resume = 'GO_TO_WAYPOINT_1'
        self._fault_txn_active = False

        # Pick the joint-velocity interface once, from __init__ (safe here - would hang
        # if called later from a callback of an already-spinning node).
        self.switch_controller('joint_controller')

        ############################################


    def tcpposecb(self, data):
        '''
        Description:    Callback function for the tool pose topic.
                        Use this function to receive where the tool currently is.

        Args:
            data (PoseStamped):    Pose of the tool, reported in base_link

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        self.tcp_pose = data.pose

        ############################################


    def jointstatecb(self, data):
        '''
        Description:    Callback function for the joint states topic.
                        Use this function to receive the current angle of each joint.

        Args:
            data (JointState):    Joint feedback published by the arm

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # Matched BY NAME - the order /joint_states publishes in is not promised.
        try:
            self.joint_angles = [data.position[data.name.index(j)] for j in joint_names]
        except ValueError:
            # Not every expected joint has shown up in this message yet; keep the
            # previous reading (or None) rather than crash.
            pass

        ############################################


    def armstatuscb(self, data):
        '''
        Description:    Callback function for the arm status topic.
                        Use this function to receive the arm's current state code.

        Args:
            data (Int32):    One state code describing what the arm is doing

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # Zero is healthy; anything else is the arm telling you about the last command
        # or its own state. A protective stop LATCHES and cannot be cleared from here -
        # if you see one, the run is over and the node just needs to keep publishing
        # zero rather than hang or crash.
        if data.data != 0 and not self._status_fault_logged:
            self.get_logger().warn(f'/arm_status reports non-zero code: {data.data}')
            self._status_fault_logged = True
        elif data.data == 0:
            self._status_fault_logged = False

        self.arm_status = data.data

        ############################################


    def switch_controller(self, controller):
        '''
        Description:    Function to make one of the arm's two command interfaces the active
                        one, so that commands published to it are acted on.

        Args:
            controller  (str):      Name of the controller to activate, either
                                    'twist_controller' or 'joint_controller'

        Returns:
            success     (bool):     Whether the controller was activated
        '''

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

        # Expect the first attempt to fail.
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


    ######################################################################
    #  CONTROL TICK
    ######################################################################

    def process_waypoints(self):
        '''
        Description:    Timer function (every control cycle). First advances the
                        pick-and-place task state machine, then either drives the active
                        motion leg with the PD controller or publishes zero
                        velocity (published on EVERY tick, zero included).

        Args:
        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # Return early until pose, joints and status have all arrived.
        if self.tcp_pose is None or self.joint_angles is None or self.arm_status is None:
            return

        self.step_task()                                    # task state machine

        if self.leg_active and not self.leg_done and not self.leg_failed:
            self.drive_to_target()
        else:
            self.publish_joint_jog([0.0] * len(joint_names))

        ############################################


    def drive_to_target(self):
        '''
        Description:    The per-cycle PD + KDL IK waypoint logic, aimed at self.target_xyz
                        and reporting leg completion / failure to the task state machine.
        '''

        now = self.get_clock().now()

        # Motion failure - a leg that never converges
        if (now - self.leg_t0).nanoseconds * 1e-9 > LEG_TIMEOUT_S:
            self.leg_failed = True
            self.leg_active = False
            self.state = 'IDLE'
            self.get_logger().error(f'Leg "{self.leg_label}" timed out after {LEG_TIMEOUT_S:.0f} s')
            self.publish_joint_jog([0.0] * len(joint_names))
            return

        # ---- current & target pose as KDL frames ----
        p = self.tcp_pose.position
        o = self.tcp_pose.orientation
        current_frame = kdl.Frame(
            kdl.Rotation.Quaternion(o.x, o.y, o.z, o.w),
            kdl.Vector(p.x, p.y, p.z)
        )

        target_frame = kdl.Frame(self.pick_rotation, kdl.Vector(*self.target_xyz))

        # kdl.diff(F1, F2) gives the twist that moves F1 onto F2: its linear part is
        # the plain position error, its angular part is the axis*angle rotation
        # needed to align the orientations - exactly the 6-DOF error the PD loop needs.
        err_twist = kdl.diff(current_frame, target_frame)
        e_lin = np.array([err_twist.vel.x(), err_twist.vel.y(), err_twist.vel.z()])
        e_ang = np.array([err_twist.rot.x(), err_twist.rot.y(), err_twist.rot.z()])
        error = np.concatenate([e_lin, e_ang])

        pos_err_norm = float(np.linalg.norm(e_lin))
        ang_err_norm = float(np.linalg.norm(e_ang))

        # ---- PD with filtered derivative ----
        d_filtered = self.deriv.update(error, self.control_rate)
        v_lin = KP_LIN * e_lin + KD_LIN * d_filtered[0:3]
        v_ang = KP_ANG * e_ang + KD_ANG * d_filtered[3:6]

        # Cap the WHOLE vector (scale it down), never clamp axis-by-axis.
        v_lin = self._scale_to_cap(v_lin, cap_linear_mps)
        v_ang = self._scale_to_cap(v_ang, cap_angular_rps)

        # ---- leg state machine (MOVING -> HOLDING -> done) ----
        reached = (pos_err_norm < POS_TOLERANCE_M) and (ang_err_norm < ANG_TOLERANCE_RAD)

        if self.state == 'MOVING':
            if reached:
                self.state = 'HOLDING'
                self.hold_start_time = now
                self.get_logger().info(
                    f'Leg "{self.leg_label}" reached '
                    f'(pos_err={pos_err_norm:.4f} m, ang_err={ang_err_norm:.4f} rad), holding')
        elif self.state == 'HOLDING':
            if not reached:
                # Drifted back out of tolerance during the hold - resume tracking.
                self.state = 'MOVING'
            elif (now - self.hold_start_time).nanoseconds * 1e-9 >= self.leg_hold_s:
                self.leg_done = True
                self.leg_active = False
                self.state = 'IDLE'
                self.get_logger().info(f'Leg "{self.leg_label}" complete')
                self.publish_joint_jog([0.0] * len(joint_names))
                return

        # ---- Cartesian twist -> joint velocities, via the KDL IK velocity solver ----
        q_now = kdl.JntArray(len(joint_names))
        for i, ang in enumerate(self.joint_angles):
            q_now[i] = ang

        desired_twist = kdl.Twist(kdl.Vector(*v_lin), kdl.Vector(*v_ang))
        qdot = kdl.JntArray(len(joint_names))
        ret = self.ikvel_solver.CartToJnt(q_now, desired_twist, qdot)

        if ret < 0:
            self.get_logger().warn('KDL IK velocity solver failed this cycle; commanding zero')
            joint_vel = [0.0] * len(joint_names)
        else:
            joint_vel = np.array([qdot[i] for i in range(len(joint_names))])
            joint_vel = self._scale_to_cap(joint_vel, cap_joint_rps).tolist()

        self.publish_joint_jog(joint_vel)


    ######################################################################
    #  TASK STATE MACHINE
    ######################################################################

    def _now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _state_age(self):
        return self._now_s() - self._state_t0

    def set_task_state(self, new_state):
        self.get_logger().info(f'Task state: {self.task_state} -> {new_state}')
        self.task_state = new_state
        self._state_t0 = self._now_s()
        self._state_entered = False

    # ---------- motion-leg helpers ----------

    def start_leg(self, label, xyz, hold_s):
        '''Begin a motion leg toward xyz (base_link). Reuses the PD controller.'''
        self.target_xyz = tuple(float(v) for v in xyz)
        self.leg_label = label
        self.leg_hold_s = hold_s
        self.leg_t0 = self.get_clock().now()
        self.leg_done = False
        self.leg_failed = False
        self.leg_active = True
        self.state = 'MOVING'
        self.deriv.reset()                  # avoid a derivative kick on the new target
        self.get_logger().info(
            f'Leg "{label}" -> ({xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f})')

    def tick_leg(self, first, label, xyz, hold_s):
        '''Returns True when the leg finished, False when it failed, None while running.'''
        if first:
            self.start_leg(label, xyz, hold_s)
            return None
        if self.leg_failed:
            return False
        if self.leg_done:
            return True
        return None

    def hover_xyz(self):
        x, y, z = self.current_ore['pos']
        return (x, y, z + MAGNET_CONTACT_OFFSET_Z + APPROACH_CLEARANCE_M)

    def contact_xyz(self):
        x, y, z = self.current_ore['pos']
        return (x, y, z + MAGNET_CONTACT_OFFSET_Z)

    def transit_over_ore_xyz(self):
        '''UPDATED: straight above the ore, at waypoint 2's Z (transit height).'''
        x, y, _ = self.current_ore['pos']
        return (x, y, get_transit_z())

    def transit_intermediate_xyz(self):
        '''
        NEW: the intermediate waypoint - X/Y midpoint of waypoint 1 and waypoint 2,
        at waypoint 2's Z. Flown through on every wp1 <-> placement trip so the arm
        avoids the singular configuration on the direct path across the base.
        '''
        return get_intermediate_xyz()

    def transit_over_placement_xyz(self):
        '''UPDATED: straight above the ore's placement waypoint (3/4/5), at waypoint 2's Z.'''
        x, y, _ = get_waypoint(self.current_ore['target_wp'])
        return (x, y, get_transit_z())

    def transit_over_pickup_xyz(self):
        '''UPDATED: straight above waypoint 1, at waypoint 2's Z.'''
        x, y, _ = get_waypoint(PICKUP_WAYPOINT)
        return (x, y, get_transit_z())

    # ---------- ore helpers (read perception's TF output) ----------

    @staticmethod
    def _valid_ore_position(pos):
        x, y, z = pos
        if not all(math.isfinite(v) for v in pos):
            return False
        if math.hypot(x, y) > ORE_MAX_REACH_M:
            return False
        return ORE_Z_RANGE[0] <= z <= ORE_Z_RANGE[1]

    def lookup_ore_position(self, frame):
        '''
        Read the transformed ore position (already in base_link) published by the
        perception node. Returns (pos, reason): pos is None when unavailable/invalid.
        '''
        try:
            tf = self.tf_buffer.lookup_transform(base_frame, frame, Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            return None, 'unavailable'
        t = tf.transform.translation
        pos = (float(t.x), float(t.y), float(t.z))
        if not self._valid_ore_position(pos):
            return None, 'invalid'
        return pos, ''

    def _near_processed(self, pos):
        for q in self.placed_positions:
            if math.dist(pos[:2], q[:2]) < DUPLICATE_RADIUS_M:
                return True
        return False

    def scan_ores(self):
        '''
        Store the detected ores in an ARRAY.
        Reads every ore TF published by perception (already transformed to base_link),
        keeps the valid, unprocessed ones and returns them as a list of dicts
            {'frame', 'type', 'target_wp', 'pos'}
        sorted nearest-first from waypoint 1. UPDATED: called at start-up (SCAN_ORES),
        before the arm has moved; the positions are latched there.
        '''
        wp1 = get_waypoint(PICKUP_WAYPOINT)
        found = []
        for frame in ORE_FRAME_NAMES:
            if frame in self.placed_ores or frame in self.failed_ores:
                continue                                    # already processed
            if not self.tf_buffer.can_transform(base_frame, frame, Time()):
                continue
            pos, why = self.lookup_ore_position(frame)
            if pos is None:
                if why == 'invalid':
                    self.get_logger().warn(f'{frame}: transformed position invalid/unreachable; ignoring',
                                           throttle_duration_sec=5.0)
                continue
            if self._near_processed(pos):
                self.get_logger().warn(
                    f'{frame} sits where a placed ore was (stale/duplicate); ignoring',
                    throttle_duration_sec=5.0)
                continue
            name = normalise_ore_name(frame)                # Ore-to-placement waypoint mapping
            wp = ORE_TO_WAYPOINT.get(name) if name else None
            if name is None or wp is None or wp in SKIPPED_WAYPOINTS or wp not in WAYPOINT_DICT:
                self.get_logger().error(f'{frame}: unknown ore type / invalid waypoint ({name}, {wp}); ignoring')
                self.note_ore_failure(frame, permanent=True)
                continue
            found.append({'frame': frame, 'type': name, 'target_wp': wp, 'pos': pos})

        found.sort(key=lambda o: math.hypot(o['pos'][0] - wp1[0], o['pos'][1] - wp1[1]))
        return found

    def note_ore_failure(self, frame, permanent=False):
        n = self.ore_attempts.get(frame, 0) + 1
        self.ore_attempts[frame] = n
        if permanent or n >= MAX_ORE_ATTEMPTS:
            self.failed_ores.add(frame)
            self.get_logger().error(f'Giving up on {frame} (attempts={n})')

    def requeue_if_retryable(self, ore):
        '''
        UPDATED: with no rescan during the run, an ore whose attempt failed but that has
        not been given up on goes back to the END of the stored array (same latched
        position) for another try.
        '''
        if ore is None:
            return
        f = ore['frame']
        if f in self.placed_ores or f in self.failed_ores:
            return
        if all(o['frame'] != f for o in self.detected_ores):
            self.detected_ores.append(ore)
            self.get_logger().info(f'{f} put back in the array for another attempt')

    def skip_ore(self, reason, permanent=False):
        '''Failure before the arm moved toward the ore: just take the next ore in the array.'''
        self.get_logger().error(f'Skipping ore: {reason}')
        if self.current_ore:
            self.note_ore_failure(self.current_ore['frame'], permanent)
            self.requeue_if_retryable(self.current_ore)
        self.current_ore = None
        self.set_task_state('NEXT_ORE')

    # ---------- Magnet control (non-blocking set + status verification) ----------

    def begin_magnet_txn(self, energise):
        '''Start "command magnet, then verify via /magnet_status message".'''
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
        t = self._txn
        req = SetBool.Request()
        req.data = t['energise']
        t['future'] = self.magnet_cli.call_async(req)
        t['phase'] = 'SET'
        t['t0'] = self._now_s()
        t['cmd_attempts'] += 1

    def _txn_send_status(self):
        t = self._txn
        t['future'] = self.magnet_status_cli.call_async(Trigger.Request())
        t['phase'] = 'STATUS'
        t['t0'] = self._now_s()

    def _txn_fail(self, reason):
        self._txn['reason'] = reason
        self._txn['phase'] = 'FAILED'
        self.get_logger().error(f'Magnet {self._txn["want"].upper()} failed: {reason}')
        return False

    def _txn_retry_set(self, reason):
        t = self._txn
        t['reason'] = reason
        if t['cmd_attempts'] <= MAGNET_CMD_RETRIES:
            self.get_logger().warn(f'{reason}; re-sending /magnet')
            self._txn_send_set()
            return None
        return self._txn_fail(reason)

    def _txn_status_attempt_failed(self, reason):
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
        try:
            return future.result()
        except Exception:
            return None

    def _cancel(self, client, future):
        try:
            client.remove_pending_request(future)
        except Exception:
            pass

    def poll_magnet_txn(self):
        '''Returns True = verified, False = failed, None = still working.'''
        t = self._txn
        now = self._now_s()
        phase = t['phase']

        if phase == 'WAIT_SERVICES':
            if self.magnet_cli.service_is_ready() and self.magnet_status_cli.service_is_ready():
                self._txn_send_set()
            elif now - t['t0'] > SERVICE_WAIT_TIMEOUT_S:
                return self._txn_fail('magnet services unavailable')    # Magnet service unavailable
            return None

        if phase == 'SET':
            f = t['future']
            if f.done():
                res = self._future_result(f)
                if res is None:
                    return self._txn_retry_set('/magnet call failed')
                if not res.success:
                    # success is NOT trusted either way - the status message decides.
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
                # Magnet status verification - branch on MESSAGE, never on success.
                # success only says the status query itself worked.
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

    # ---------- failure handling ----------

    def handle_failure(self, reason):
        '''Recovery for a failure at/after the arm started moving toward an ore.'''
        came_from = self.task_state
        self.get_logger().error(f'FAILURE in {came_from}: {reason}')
        self.leg_active = False
        self.state = 'IDLE'
        if self.current_ore and self.current_ore['frame'] not in self.placed_ores:
            self.note_ore_failure(self.current_ore['frame'])
            self.requeue_if_retryable(self.current_ore)

        # UPDATED: tool is at/near the ore (or the placement waypoint) in these states ->
        # lift straight up before moving sideways.
        self._recover_target = None
        if self.current_ore is not None:
            if came_from in ('DESCEND_TO_ORE', 'MAGNET_ON'):
                self._recover_target = self.hover_xyz()
            elif came_from == 'DESCEND_TO_PLACEMENT':
                self._recover_target = self.transit_over_placement_xyz()

        if self.magnet_may_be_on:
            self.set_task_state('RECOVER_MAGNET_OFF')       # never leave the magnet energised
        else:
            self._after_magnet_recovery()

    def _after_magnet_recovery(self):
        # UPDATED: always come back to waypoint 1 via the intermediate waypoint (at transit
        # Z) and then over wp1 - never straight across the base.
        self.set_task_state('RECOVER_LIFT' if self._recover_target else 'RETURN_VIA_INTERMEDIATE')

    def enter_fault(self, reason, resume_state):
        self.get_logger().error(f'FAULT: {reason}. Holding still, will retry magnet-off and resume at {resume_state}')
        self.leg_active = False
        self.state = 'IDLE'
        self._fault_resume = resume_state
        self._fault_txn_active = False
        self.set_task_state('FAULT')

    def retry_or_fault(self, state):
        self._leg_retry += 1
        if self._leg_retry <= LEG_RETRIES:
            self.get_logger().warn(f'Retrying {state} ({self._leg_retry}/{LEG_RETRIES})')
            self.set_task_state(state)
        else:
            self._leg_retry = 0
            self.enter_fault(f'{state} leg failed repeatedly', state)

    # ---------- the state machine ----------

    def step_task(self):
        s = self.task_state
        first = not self._state_entered
        self._state_entered = True
        log = self.get_logger()

        # Safe magnet initialisation: make sure the magnet is OFF before anything moves.
        if s == 'INIT_MAGNET_OFF':
            if first:
                self.begin_magnet_txn(False)
            r = self.poll_magnet_txn()
            if r is True:
                self.magnet_may_be_on = False
                self.set_task_state('SCAN_ORES')            # UPDATED: scan BEFORE any motion
            elif r is False:
                self.enter_fault('could not verify magnet OFF at start-up', 'SCAN_ORES')

        elif s == 'SCAN_ORES':
            # UPDATED: ONE-TIME scan before any motion. Stores ONLY the FIRST
            # EXPECTED_ORE_COUNT (4) ores detected, in the order they were first seen
            # (ores seen in the same tick are ordered nearest-first from waypoint 1).
            # Any further ore (5th, 6th) is ignored for the whole run.
            if self.stored_ores:                            # already stored: never scan twice
                self.set_task_state('GO_TO_WAYPOINT_1')
                return
            now = self._now_s()
            if first:
                self._scan_first_seen = {}
                self._scan_sig = None
                self._scan_sig_t0 = now
            if self._state_age() < ORE_SETTLE_S:
                return
            ores = self.scan_ores()                         # currently valid ores, nearest-first
            for o in ores:
                if o['frame'] not in self._scan_first_seen:
                    self._scan_first_seen[o['frame']] = len(self._scan_first_seen)

            by_frame = {o['frame']: o for o in ores}
            ordered = [f for f in sorted(self._scan_first_seen, key=self._scan_first_seen.get)
                       if f in by_frame]                    # first-detected first

            sig = sorted(by_frame)
            if sig != self._scan_sig:
                self._scan_sig = sig
                self._scan_sig_t0 = now
            stable = (now - self._scan_sig_t0) >= SCAN_STABLE_S
            timed_out = self._state_age() > SCAN_TIMEOUT_S

            if len(ordered) >= EXPECTED_ORE_COUNT:
                chosen = ordered[:EXPECTED_ORE_COUNT]       # first 4 detected, store once
            elif ordered and timed_out and stable:
                chosen = ordered                            # fewer than 4 ever appeared
            else:
                chosen = None

            if chosen:
                self.detected_ores = [by_frame[f] for f in chosen]
                self.stored_ores = [dict(o) for o in self.detected_ores]
                ignored = [f for f in by_frame if f not in chosen]
                log.info(f'Stored the first {len(chosen)} detected ore(s) in array BEFORE motion '
                         f'(stored once; ignoring: {ignored if ignored else "none"}):')
                for i, o in enumerate(self.detected_ores):
                    log.info(f'  [{i}] {o["frame"]} ({o["type"]}) -> waypoint {o["target_wp"]}, '
                             f'pos=({o["pos"][0]:.4f}, {o["pos"][1]:.4f}, {o["pos"][2]:.4f})')
                self.set_task_state('GO_TO_WAYPOINT_1')
            elif timed_out and not ordered:
                log.warn('No ore detected yet; still waiting before moving',
                         throttle_duration_sec=5.0)         # keep waiting, don't crash

        elif s == 'GO_TO_WAYPOINT_1':
            r = self.tick_leg(first, 'waypoint 1', get_waypoint(PICKUP_WAYPOINT), HOLD_TIME_S)
            if r is True:
                self._leg_retry = 0
                self.set_task_state('NEXT_ORE')             # UPDATED: positions already stored
            elif r is False:
                self.retry_or_fault('GO_TO_WAYPOINT_1')

        elif s == 'NEXT_ORE':
            # Take the next ore from the stored array.
            if len(self.placed_ores) >= EXPECTED_ORE_COUNT:
                self.set_task_state('COMPLETE')
                return
            self.current_ore = None
            while self.detected_ores:
                cand = self.detected_ores.pop(0)
                if cand['frame'] in self.placed_ores or cand['frame'] in self.failed_ores:
                    continue                                # duplicate / already processed
                self.current_ore = cand
                break
            if self.current_ore is None:
                log.info('Ore array empty - all stored ores processed')
                self.set_task_state('COMPLETE')
            else:
                log.info(f'Next ore from array: {self.current_ore["frame"]} '
                         f'({len(self.detected_ores)} left in array)')
                self.set_task_state('SELECT_PLACEMENT_WAYPOINT')

        elif s == 'SELECT_PLACEMENT_WAYPOINT':
            # Ore-to-placement waypoint mapping (re-validated; also filled in by scan_ores)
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

        elif s == 'MOVE_ABOVE_ORE':
            r = self.tick_leg(first, 'above ore', self.hover_xyz(), LEG_HOLD_TIME_S)
            if r is True:
                self.set_task_state('DESCEND_TO_ORE')
            elif r is False:
                self.handle_failure('motion failure while moving above ore')

        elif s == 'DESCEND_TO_ORE':
            r = self.tick_leg(first, 'descend to ore', self.contact_xyz(), LEG_HOLD_TIME_S)
            if r is True:
                self.set_task_state('MAGNET_ON')
            elif r is False:
                self.handle_failure('motion failure while descending to ore')

        elif s == 'MAGNET_ON':
            # Magnet control + status verification
            if first:
                self.magnet_may_be_on = True                # from here on, always make sure we release
                self.begin_magnet_txn(True)
            r = self.poll_magnet_txn()
            if r is True:
                self.set_task_state('LIFT_ORE')
            elif r is False:
                self.handle_failure(f'magnet failed to turn ON ({self._txn["reason"]})')

        elif s == 'LIFT_ORE':
            r = self.tick_leg(first, 'lift ore', self.hover_xyz(), LEG_HOLD_TIME_S)
            if r is True:
                self.set_task_state('RISE_TO_TRANSIT')
            elif r is False:
                self.handle_failure('motion failure while lifting ore')

        # ---- UPDATED: wp1 -> placement trip flies at waypoint 2's Z, via the intermediate waypoint ----
        elif s == 'RISE_TO_TRANSIT':
            # Straight up (same X/Y as the ore) to waypoint 2's Z.
            r = self.tick_leg(first, 'rise to transit Z (wp2)', self.transit_over_ore_xyz(), LEG_HOLD_TIME_S)
            if r is True:
                self.set_task_state('MOVE_TO_INTERMEDIATE')
            elif r is False:
                self.handle_failure('motion failure while rising to transit height')

        elif s == 'MOVE_TO_INTERMEDIATE':
            # NEW: outbound via-point - midpoint of wp1/wp2 X/Y, at waypoint 2's Z. Keeps the
            # arm swinging around the base instead of crossing close to the singularity.
            r = self.tick_leg(first, 'intermediate waypoint (outbound)', self.transit_intermediate_xyz(), LEG_HOLD_TIME_S)
            if r is True:
                self.set_task_state('MOVE_TO_PLACEMENT')
            elif r is False:
                self.handle_failure('motion failure while moving to intermediate waypoint')

        elif s == 'MOVE_TO_PLACEMENT':
            # Fly from the intermediate waypoint at waypoint 2's Z to directly above
            # placement waypoint 3/4/5 (never to waypoint 2's X/Y).
            wp = self.current_ore['target_wp']
            r = self.tick_leg(first, f'transit over waypoint {wp}', self.transit_over_placement_xyz(), LEG_HOLD_TIME_S)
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
            # Magnet control + status verification
            if first:
                self.begin_magnet_txn(False)
            r = self.poll_magnet_txn()
            if r is True:
                self.magnet_may_be_on = False
                self.set_task_state('MARK_ORE_PLACED')
            elif r is False:
                # Magnet may still be energised: never carry on silently.
                self.enter_fault(f'magnet failed to turn OFF ({self._txn["reason"]})',
                                 'MARK_ORE_PLACED')

        elif s == 'MARK_ORE_PLACED':
            ore = self.current_ore
            self.placed_ores.add(ore['frame'])
            self.placed_positions.append(ore['pos'])
            log.info(f'{ore["frame"]} placed at waypoint {ore["target_wp"]} '
                     f'({len(self.placed_ores)}/{EXPECTED_ORE_COUNT})')
            self.set_task_state('ASCEND_FROM_PLACEMENT')

        elif s == 'ASCEND_FROM_PLACEMENT':
            # Straight back up to waypoint 2's Z so the tool never drags across placed ores.
            r = self.tick_leg(first, 'ascend to transit Z (wp2)', self.transit_over_placement_xyz(), LEG_HOLD_TIME_S)
            if r is True:
                self._leg_retry = 0
                self.set_task_state('RETURN_VIA_INTERMEDIATE')
            elif r is False:
                self.retry_or_fault('ASCEND_FROM_PLACEMENT')

        elif s == 'RETURN_VIA_INTERMEDIATE':
            # NEW: return via-point - same intermediate waypoint as the outbound trip, so the
            # arm swings back around the base rather than cutting across it.
            r = self.tick_leg(first, 'intermediate waypoint (return)', self.transit_intermediate_xyz(), LEG_HOLD_TIME_S)
            if r is True:
                self._leg_retry = 0
                self.set_task_state('RETURN_ABOVE_WP1')
            elif r is False:
                self.retry_or_fault('RETURN_VIA_INTERMEDIATE')

        elif s == 'RETURN_ABOVE_WP1':
            # Fly from the intermediate waypoint at waypoint 2's Z to directly above waypoint 1.
            r = self.tick_leg(first, 'transit over waypoint 1', self.transit_over_pickup_xyz(), LEG_HOLD_TIME_S)
            if r is True:
                self._leg_retry = 0
                self.set_task_state('RETURN_TO_WAYPOINT_1')
            elif r is False:
                self.retry_or_fault('RETURN_ABOVE_WP1')

        elif s == 'RETURN_TO_WAYPOINT_1':
            r = self.tick_leg(first, 'return to waypoint 1', get_waypoint(PICKUP_WAYPOINT), HOLD_TIME_S)
            if r is True:
                self._leg_retry = 0
                self.current_ore = None
                self.set_task_state('NEXT_ORE')             # next ore from the array
            elif r is False:
                self.retry_or_fault('RETURN_TO_WAYPOINT_1')

        # ---- recovery states ----
        elif s == 'RECOVER_MAGNET_OFF':
            if first:
                self.begin_magnet_txn(False)
            r = self.poll_magnet_txn()
            if r is True:
                self.magnet_may_be_on = False
                self._after_magnet_recovery()
            elif r is False:
                self.enter_fault('could not release magnet during recovery', 'RETURN_VIA_INTERMEDIATE')

        elif s == 'RECOVER_LIFT':
            r = self.tick_leg(first, 'recovery lift', self._recover_target, LEG_HOLD_TIME_S)
            if r is not None:                               # lifted or not, head back to waypoint 1
                self._recover_target = None
                self.set_task_state('RETURN_VIA_INTERMEDIATE')

        elif s == 'FAULT':
            # Hold still (zeros are published by process_waypoints), keep trying to get the
            # magnet verifiably OFF, then resume.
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
                self.set_task_state('FAULT')                # wait FAULT_RETRY_S, try again

        elif s == 'COMPLETE':
            if first:
                log.info(f'Pick-and-place finished. Placed: {sorted(self.placed_ores)}; '
                         f'given up on: {sorted(self.failed_ores)}')
            # nothing to do: zero velocity is published every tick

    def emergency_magnet_off(self):
        '''Best-effort magnet release on shutdown (never leave the magnet energised).'''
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
        '''Scale the WHOLE vector down to `cap` magnitude if it exceeds it; never clamp per-axis.'''
        norm = np.linalg.norm(vec)
        if norm > cap and norm > 1e-9:
            return vec * (cap / norm)
        return vec


    def publish_joint_jog(self, velocities):
        '''Build and publish one JointJog message on /delta_joint_cmds.'''
        msg = JointJog()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = joint_names
        msg.velocities = [float(v) for v in velocities]
        msg.duration = command_timeout_s
        self.joint_pub.publish(msg)


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    arm_waypoints class to perform its task
    '''

    rclpy.init(args=sys.argv)                                       # initialisation

    node = rclpy.create_node('arm_waypoints_process')               # creating ROS node

    node.get_logger().info('Node created: Arm waypoints process')   # logging information

    arm_waypoints_class = arm_waypoints()                           # creating a new object for class 'arm_waypoints'

    try:
        rclpy.spin(arm_waypoints_class)                             # spining on the object to make it alive in ROS 2 DDS
    except KeyboardInterrupt:
        pass
    finally:
        arm_waypoints_class.emergency_magnet_off()                  # never leave the magnet energised on exit
        arm_waypoints_class.destroy_node()                          # destroy node after spin ends
        if rclpy.ok():
            rclpy.shutdown()                                        # shutdown process


if __name__ == '__main__':

    main()