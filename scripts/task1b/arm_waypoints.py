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

# Team ID:          [ Team-ID ]
# Author List:		[ Names of team members worked on this file separated by Comma: Name1, Name2, ... ]
# Filename:		    task1b.py
# Functions:
#			        [ dh_transform, forward_kinematics_all, geometric_jacobian,
#                       manipulability_index, dls_joint_velocity ]
# Nodes:		    Add your publishing and subscribing node
#                   Example:
#			        Publishing Topics  - [ /delta_twist_cmds, /delta_joint_cmds ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /etc... ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import time
import numpy as np
from rclpy.node import Node
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32
from scipy.spatial.transform import Rotation as ScipyRotation


##################### TASK CONSTANTS #######################

# Tool positions in base_link, in metres, in the order they must be reached. The tool
# stops at each one and holds it for at least two seconds. Copy the signs as they are:
# base_link is the UR7e's own frame, not the Gazebo world's.
waypoints = [
    (-0.4085, -0.5379, 0.1967),   # 1
    (-0.8000, -0.0005, 0.3967),   # 2
    (-0.7430,  0.5280, 0.1967),   # 3
    (-0.4097,  0.5280, 0.1967),   # 4
    (-0.0763,  0.5280, 0.1967),   # 5
]

# The two command interfaces. Only ONE is active at a time; messages to the other are
# accepted and ignored. END-EFFECTOR SERVOING is the default at startup and the ONLY
# one this node uses — /delta_joint_cmds is never published to.
servo_ns = '/ur_arm_controller'
twist_controller = 'delta_twist_controller'
joint_controller = 'delta_joint_controller'

# The only frame a twist may be stamped with; any other is refused, not converted. Note
# 'base' is base_link turned through 180 degrees, not another name for it.
base_frame = 'base_link'

# JointJog velocities are matched to these names, in this order. (Declared to mirror the
# boilerplate; this node never publishes JointJog messages.)
joint_names = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]

# Keep a margin below the servo limits. Commands at the exact limit can be
# rejected after floating-point rounding inside the controller.
cap_linear_mps = 0.12     # magnitude of a twist's linear part (servo limit: 0.15)
cap_angular_rps = 0.20    # magnitude of its angular part
cap_joint_rps = 0.35      # per joint (unused — no JointJog is published)

# Dead-man switch: the arm stops this long after the last message it received.
command_timeout_s = 0.15

# ------------------------------------------------------------------------------------
# UR5e/UR7e standard Denavit-Hartenberg parameters, theta_i = raw joint angle q_i.
# Source: Universal Robots' official "DH Parameters for calculations of kinematics and
# dynamics" article (UR5e/UR7e row). Used to build the Jacobian for the manipulability
# index AND the damped least-squares projection below — our own differential
# kinematics, never a planning library.
# ------------------------------------------------------------------------------------
DH_A     = [0.0,   -0.425,  -0.3922, 0.0,     0.0,      0.0   ]
DH_D     = [0.1625, 0.0,     0.0,    0.1333,  0.0997,   0.0996]
DH_ALPHA = [math.pi / 2, 0.0, 0.0,   math.pi / 2, -math.pi / 2, 0.0]

# --- Cartesian P-control gains / tolerances ---
KP_LIN = 1.6          # proportional gain, linear (1/s)
KP_ANG = 1.6          # proportional gain, angular (1/s)
POS_TOL = 0.004        # metres — position considered "reached"
ANG_TOL = 0.02         # radians — orientation considered "reached"
HOLD_SECONDS = 2.0     # wall-clock hold time required at each waypoint

# --- Damped least-squares (adaptive damping, Nakamura-Hanafusa) ---
# lambda^2 = 0                                    when manip >= MANIP_EPS   (no damping)
# lambda^2 = LAMBDA_MAX^2 * (1 - (manip/EPS)^2)    when manip <  MANIP_EPS   (damped)
MANIP_EPS = 0.01
LAMBDA_MAX = 0.08
SINGULAR_SPEED_SCALE = 0.35
JOINT_SPEED_MARGIN = 0.80


##################### DH / JACOBIAN / DLS HELPERS #######################

def dh_transform(theta, d, a, alpha):
    '''Standard DH homogeneous transform for one joint.'''
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])


def forward_kinematics_all(q):
    '''Return base_T_i for i = 0..6 (i=0 is the base frame itself).'''
    T = np.eye(4)
    transforms = [T.copy()]
    for i in range(6):
        Ti = dh_transform(q[i], DH_D[i], DH_A[i], DH_ALPHA[i])
        T = T @ Ti
        transforms.append(T.copy())
    return transforms


def geometric_jacobian(q):
    '''6x6 geometric Jacobian (linear stacked over angular) at joint config q.'''
    transforms = forward_kinematics_all(q)
    p_e = transforms[-1][:3, 3]
    J = np.zeros((6, 6))
    for i in range(6):
        T_prev = transforms[i]
        z_prev = T_prev[:3, 2]
        p_prev = T_prev[:3, 3]
        J[:3, i] = np.cross(z_prev, p_e - p_prev)
        J[3:, i] = z_prev
    return J


def manipulability_index(J):
    '''sqrt(det(J Jt)) — 0 at a true singularity, larger away from one.'''
    val2 = np.linalg.det(J @ J.T)
    return math.sqrt(max(val2, 0.0))


def dls_joint_velocity(J, manip, v_desired):
    '''
    Damped least-squares resolved-rate inverse:
        qdot = Jt (J Jt + lambda^2 I)^-1 v_desired
    lambda^2 is adaptively raised as `manip` drops below MANIP_EPS, so the
    solution stays bounded through a singularity instead of blowing up the
    way a plain pseudo-inverse would.
    '''
    if manip >= MANIP_EPS:
        lambda2 = 0.0
    else:
        lambda2 = (LAMBDA_MAX ** 2) * (1.0 - (manip / MANIP_EPS) ** 2)

    JJt = J @ J.T + lambda2 * np.eye(6)
    qdot = J.T @ np.linalg.solve(JJt, v_desired)
    return qdot, lambda2


##################### CLASS DEFINITION #######################

class arm_waypoints(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to drive the UR7e's tool through the
                    given waypoints using the arm's velocity command interfaces.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class arm_waypoints
        '''

        super().__init__(
            'arm_waypoints_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic PUBLISHERS ############

        self.twist_pub = self.create_publisher(TwistStamped, '/delta_twist_cmds', 10)
        self.joint_pub = self.create_publisher(JointJog, '/delta_joint_cmds', 10)  # unused

        ############ Topic SUBSCRIPTIONS ############

        self.tcp_sub = self.create_subscription(PoseStamped, '/tcp_pose_raw', self.tcpposecb, 20)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.jointstatecb, 50)
        self.status_sub = self.create_subscription(Int32, '/arm_status', self.armstatuscb, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        control_rate = 0.05
        self.switch_cli = self.create_client(
            SwitchController, f'{servo_ns}/switch_controller')
        self.timer = self.create_timer(control_rate, self.process_waypoints)

        self.tcp_pose = None          # (pos: np.array(3,), quat: np.array(4,) xyzw)
        self.joint_angles = None      # np.array(6,), ordered as `joint_names`
        self.arm_status = None
        self._last_arm_status = None
        self._last_dls_log_time = 0.0

        ############ Task-specific state ############

        self.wp_index = 0             # which waypoint (0-4) we are driving to
        self.hold_start = None        # wall-clock time we first entered tolerance
        self.target_rotmat = None     # orientation to hold, captured on first pose
        self.task_finished = False

        # This node uses end-effector servoing ONLY — make sure it's the active
        # interface. It's the default at startup, so failure here is not fatal.
        self.switch_controller(twist_controller)

        self.get_logger().info('arm_waypoints node ready — driving 5 waypoints (twist + DLS).')

    # ══════════════════════════════════════════════════════════════════════
    # CALLBACKS
    # ══════════════════════════════════════════════════════════════════════

    def tcpposecb(self, data):
        '''
        Description:    Callback function for the tool pose topic.
        '''
        pos = np.array([
            data.pose.position.x,
            data.pose.position.y,
            data.pose.position.z,
        ])
        quat = np.array([
            data.pose.orientation.x,
            data.pose.orientation.y,
            data.pose.orientation.z,
            data.pose.orientation.w,
        ])
        self.tcp_pose = (pos, quat)

    def jointstatecb(self, data):
        '''
        Description:    Callback function for the joint states topic.
        '''
        try:
            angles = [data.position[data.name.index(j)] for j in joint_names]
        except (ValueError, IndexError):
            # A joint we need was not in this message — do not update with a
            # partial/garbage array, keep the last good reading instead.
            return
        self.joint_angles = np.array(angles)

    def armstatuscb(self, data):
        '''
        Description:    Callback function for the arm status topic.
        '''
        self.arm_status = data.data
        if self.arm_status != self._last_arm_status:
            if self.arm_status == 0:
                self.get_logger().info('[arm_status] 0 (healthy)')
            else:
                self.get_logger().warning(f'[arm_status] changed to {self.arm_status}')
            self._last_arm_status = self.arm_status

    # ══════════════════════════════════════════════════════════════════════
    # CONTROLLER SWITCH
    # ══════════════════════════════════════════════════════════════════════

    def switch_controller(self, controller):
        '''
        Description:    Function to make one of the arm's two command interfaces the
                        active one. This node only ever calls it with `twist_controller`.
        '''
        if controller == twist_controller:
            activate, deactivate = [twist_controller], [joint_controller]
        else:
            activate, deactivate = [joint_controller], [twist_controller]

        if not self.switch_cli.wait_for_service(timeout_sec=20.0):
            self.get_logger().warning(
                'switch_controller service not available — assuming the default '
                'end-effector servoing interface is already active.')
            return False

        req = SwitchController.Request()
        req.activate_controllers = activate
        req.deactivate_controllers = deactivate
        req.strictness = SwitchController.Request.STRICT

        future = self.switch_cli.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)

        if future.done() and future.result() is not None and future.result().ok:
            self.get_logger().info(f'Activated {controller}.')
            return True

        self.get_logger().warning(
            f'Could not confirm switch to {controller} (it may already be active).')
        return False

    # ══════════════════════════════════════════════════════════════════════
    # TWIST PUBLISH HELPER
    # ══════════════════════════════════════════════════════════════════════

    def _publish_twist(self, v_lin, v_ang):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z = v_lin.tolist()
        msg.twist.angular.x, msg.twist.angular.y, msg.twist.angular.z = v_ang.tolist()
        self.twist_pub.publish(msg)

    # ══════════════════════════════════════════════════════════════════════
    # MAIN CONTROL LOOP
    # ══════════════════════════════════════════════════════════════════════

    def process_waypoints(self):
        '''
        Description:    Timer function used to drive the tool through the waypoints.
        '''

        # Wait until pose, joints and status have all arrived at least once.
        if self.tcp_pose is None or self.joint_angles is None or self.arm_status is None:
            return

        # Never continue driving after the servo reports a non-healthy state.
        # Publishing zero lets the dead-man watchdog receive a deliberate stop.
        if self.arm_status != 0:
            self._publish_twist(np.zeros(3), np.zeros(3))
            self.hold_start = None
            return

        if self.task_finished:
            self._publish_twist(np.zeros(3), np.zeros(3))
            return

        # Capture the orientation the tool starts with and hold it for the whole run.
        if self.target_rotmat is None:
            _, quat0 = self.tcp_pose
            self.target_rotmat = ScipyRotation.from_quat(quat0).as_matrix()

        cur_pos, cur_quat = self.tcp_pose
        cur_rotmat = ScipyRotation.from_quat(cur_quat).as_matrix()

        target_pos = np.array(waypoints[self.wp_index])

        pos_err = target_pos - cur_pos
        pos_err_norm = float(np.linalg.norm(pos_err))
        z_first_active = abs(float(pos_err[2])) > POS_TOL

        # Rotation error as a single axis-angle vector (generalises the
        # cross/dot single-axis formula to the full orientation).
        rot_err_mat = self.target_rotmat @ cur_rotmat.T
        rotvec = ScipyRotation.from_matrix(rot_err_mat).as_rotvec()
        ang_err_norm = float(np.linalg.norm(rotvec))

        within_tol = (pos_err_norm < POS_TOL) and (ang_err_norm < ANG_TOL)
        now = time.time()

        if within_tol:
            if self.hold_start is None:
                self.hold_start = now
                self.get_logger().info(
                    f'Waypoint {self.wp_index + 1} reached '
                    f'(pos_err={pos_err_norm:.4f} m, ang_err={ang_err_norm:.4f} rad) — holding')

            held_for = now - self.hold_start
            self._publish_twist(np.zeros(3), np.zeros(3))   # publish every tick, zero included

            if held_for >= HOLD_SECONDS:
                self.get_logger().info(
                    f'Waypoint {self.wp_index + 1} held for {held_for:.2f} s — advancing')
                self.wp_index += 1
                self.hold_start = None

                if self.wp_index >= len(waypoints):
                    self.get_logger().info('All 5 waypoints reached and held. Task complete.')
                    self.task_finished = True
            return

        # Left tolerance (or never entered it this tick) — hold timer resets.
        self.hold_start = None

        # ---- Desired Cartesian velocity (P-control on pose error) ----
        # Approach every waypoint in two stages. While Z is still outside its
        # tolerance, suppress XY translation so the arm reaches the requested
        # height first. Once Z is aligned, resume the full Cartesian approach.
        position_control_error = pos_err.copy()
        if z_first_active:
            position_control_error[0] = 0.0
            position_control_error[1] = 0.0
        v_lin = KP_LIN * position_control_error
        v_ang = KP_ANG * rotvec
        v_desired = np.concatenate([v_lin, v_ang])

        # ---- Damped least-squares projection, purely as a singularity guard ----
        # We resolve v_desired to a joint velocity via the damped pseudo-inverse,
        # then map it FORWARD through the Jacobian again. Away from a singularity
        # this reproduces v_desired almost exactly; near one, the damping term
        # shrinks the unsafe component instead of letting it blow up — and the
        # result is still a plain Cartesian twist, published on the same
        # end-effector servoing interface the task specifies.
        J = geometric_jacobian(self.joint_angles)
        manip = manipulability_index(J)
        qdot_dls, lambda2 = dls_joint_velocity(J, manip, v_desired)

        if lambda2 > 0.0 and time.time() - self._last_dls_log_time >= 1.0:
            self.get_logger().warning(
                f'[DLS] manip={manip:.2e} < {MANIP_EPS:.2e} — damping lambda^2={lambda2:.2e}')
            self._last_dls_log_time = time.time()

        # Keep the requested Cartesian direction. The DLS result is used to
        # estimate how aggressively to move, not fed back through J: near a
        # singularity, J @ qdot_dls can erase a pure-Z command completely.
        v_lin_safe = v_desired[:3].copy()
        v_ang_safe = v_desired[3:].copy()

        # Slow down near a singularity and before the controller's joint-speed
        # limiter has to intervene. This preserves the commanded direction while
        # reducing the chance of status faults caused by large resolved rates.
        speed_scale = 1.0
        if manip < MANIP_EPS:
            speed_scale = max(SINGULAR_SPEED_SCALE, manip / MANIP_EPS)
        predicted_joint_speed = float(np.max(np.abs(qdot_dls)))
        if predicted_joint_speed > cap_joint_rps * JOINT_SPEED_MARGIN:
            speed_scale = min(
                speed_scale,
                (cap_joint_rps * JOINT_SPEED_MARGIN) / predicted_joint_speed)
        v_lin_safe *= speed_scale
        v_ang_safe *= speed_scale

        # ---- Cap magnitude, scaling the whole vector so direction is preserved ----
        lin_norm = float(np.linalg.norm(v_lin_safe))
        if lin_norm > cap_linear_mps:
            v_lin_safe = v_lin_safe * (cap_linear_mps / lin_norm)

        ang_norm = float(np.linalg.norm(v_ang_safe))
        if ang_norm > cap_angular_rps:
            v_ang_safe = v_ang_safe * (cap_angular_rps / ang_norm)

        self._publish_twist(v_lin_safe, v_ang_safe)
        self.get_logger().debug(
            f'wp{self.wp_index + 1} pos_err={pos_err_norm:.4f} ang_err={ang_err_norm:.4f} '
            f'manip={manip:.2e}')


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    arm_waypoints class to perform its task
    '''

    rclpy.init(args=sys.argv)

    node = rclpy.create_node('arm_waypoints_process')

    node.get_logger().info('Node created: Arm waypoints process')

    arm_waypoints_class = arm_waypoints()

    rclpy.spin(arm_waypoints_class)

    arm_waypoints_class.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':

    main()