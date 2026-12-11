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
# Author List:		Anudeep D, Karthik, Kalesha Shaik, Naveen Pagidela
# Filename:		    task3B_nodes.launch.py
# Functions:
#			        generate_launch_description
# Description:      Starts the four Task 3B nodes (not the world: launch that on its own
#                   with `ros2 launch eyantra_kepler_colony task3b.launch.py`).
#
#                       ros2 launch algorithms task3B_nodes.launch.py
#
#                   Ctrl+C here stops all four, which the evaluator waits for between runs.


################### IMPORT MODULES #######################

from launch import LaunchDescription
from launch.actions import TimerAction
from launch_ros.actions import Node


##################### TASK CONSTANTS #######################

# The arm's start-up ore scan reads perception's transforms, so it starts a little later.
ARM_START_DELAY_S = 3.0


##################### FUNCTION DEFINITION #######################

def generate_launch_description():
    '''
    Description:    Launches perception, planning and navigation at once and manipulation
                    ARM_START_DELAY_S later, all printing to this terminal.

    Returns:
        LaunchDescription:    the four nodes
    '''

    def node(executable):
        return Node(package='algorithms', executable=executable, output='screen')

    return LaunchDescription([
        node('task4A_perception.py'),
        node('task4B_planning.py'),
        node('task4B_navigation.py'),
        TimerAction(period=ARM_START_DELAY_S, actions=[node('task4B_manipulation.py')]),
    ])
