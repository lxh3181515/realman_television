import casadi                                                                       
import meshcat.geometry as mg
import numpy as np
import pinocchio as pin                             
import time
from pinocchio import casadi as cpin    
from pinocchio.visualize import MeshcatVisualizer   
import os
import sys
import logging_mp
logger_mp = logging_mp.get_logger(__name__)
parent2_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(parent2_dir)

from weighted_moving_filter import WeightedMovingFilter

class REALMAN_IK:
    def __init__(self, Unit_Test = False, Visualization = False):
        np.set_printoptions(precision=5, suppress=True, linewidth=200)

        self.Unit_Test = Unit_Test
        self.Visualization = Visualization

        base = './assets/realman'
        urdf_path = os.path.join(base, 'upper_robot_description_copy.urdf')
        mesh_paths = [base]
        self.robot = pin.RobotWrapper.BuildFromURDF(urdf_path, mesh_paths)
        # for i, name in enumerate(self.robot.model.names):
        #     print(f"joint id: {i}, name: {name}")

        # Lock every movable joint that is not part of the 6-DOF manipulators
        # defined in overseas_65_b_v_description.urdf (l_joint1-6, r_joint1-6).
        allowed_arm_joints = {
            f"l_joint{i}" for i in range(1, 7)
        } | {
            f"r_joint{i}" for i in range(1, 7)
        }
        allowed_arm_joints.update({"l_hand_joint", "r_hand_joint"})

        self.mixed_jointsToLockIDs = [
            joint_name
            for joint_name in self.robot.model.names
            if joint_name != "universe" and joint_name not in allowed_arm_joints
        ]

        self.reduced_robot = self.robot.buildReducedRobot(
            list_of_joints_to_lock=self.mixed_jointsToLockIDs,
            reference_configuration=np.array([0.0] * self.robot.model.nq),
        )

        self.camera_frame_id = None
        if self.reduced_robot.model.existFrame("camera_link"):
            self.camera_frame_id = self.reduced_robot.model.getFrameId("camera_link")
            neutral_q = pin.neutral(self.reduced_robot.model)
            pin.forwardKinematics(self.reduced_robot.model, self.reduced_robot.data, neutral_q)
            pin.updateFramePlacements(self.reduced_robot.model, self.reduced_robot.data)
            self.camera_pose_world = self.reduced_robot.data.oMf[self.camera_frame_id].copy()
        else:
            self.camera_pose_world = pin.SE3.Identity()

        # self.reduced_robot.model.addFrame(
        #     pin.Frame('L_ee',
        #               self.reduced_robot.model.getJointId('l_joint6'),
        #               pin.SE3.Identity(),
        #               pin.FrameType.OP_FRAME)
        # )

        # self.reduced_robot.model.addFrame(
        #     pin.Frame('R_ee',
        #               self.reduced_robot.model.getJointId('r_joint6'),
        #               pin.SE3.Identity(),
        #               pin.FrameType.OP_FRAME)
        # )

        # for i in range(self.reduced_robot.model.nframes):
        #     frame = self.reduced_robot.model.frames[i]
        #     frame_id = self.reduced_robot.model.getFrameId(frame.name)
        #     logger_mp.debug(f"Frame ID: {frame_id}, Name: {frame.name}")
        # for idx, name in enumerate(self.reduced_robot.model.names):
        #     logger_mp.debug(f"{idx}: {name}")

        # Creating Casadi models and data for symbolic computing
        self.cmodel = cpin.Model(self.reduced_robot.model)
        self.cdata = self.cmodel.createData()

        # Creating symbolic variables
        self.cq = casadi.SX.sym("q", self.reduced_robot.model.nq, 1) 
        self.cTf_l = casadi.SX.sym("tf_l", 4, 4)
        self.cTf_r = casadi.SX.sym("tf_r", 4, 4)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)

        # Get the hand joint ID and define the error function
        # self.L_hand_id = self.reduced_robot.model.getFrameId("L_ee")
        # self.R_hand_id = self.reduced_robot.model.getFrameId("R_ee")

        self.L_hand_id = self.reduced_robot.model.getFrameId("l_hand_base_link")
        self.R_hand_id = self.reduced_robot.model.getFrameId("r_hand_base_link")

        self.translational_error = casadi.Function(
            "translational_error",
            [self.cq, self.cTf_l, self.cTf_r],
            [
                casadi.vertcat(
                    self.cdata.oMf[self.L_hand_id].translation - self.cTf_l[:3,3],
                    self.cdata.oMf[self.R_hand_id].translation - self.cTf_r[:3,3]
                )
            ],
        )
        self.rotational_error = casadi.Function(
            "rotational_error",
            [self.cq, self.cTf_l, self.cTf_r],
            [
                casadi.vertcat(
                    cpin.log3(self.cdata.oMf[self.L_hand_id].rotation @ self.cTf_l[:3,:3].T),
                    cpin.log3(self.cdata.oMf[self.R_hand_id].rotation @ self.cTf_r[:3,:3].T)
                )
            ],
        )

        # Defining the optimization problem
        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(self.reduced_robot.model.nq)
        self.var_q_last = self.opti.parameter(self.reduced_robot.model.nq)   # for smooth
        self.param_tf_l = self.opti.parameter(4, 4)
        self.param_tf_r = self.opti.parameter(4, 4)
        self.translational_cost = casadi.sumsqr(self.translational_error(self.var_q, self.param_tf_l, self.param_tf_r))
        self.rotation_cost = casadi.sumsqr(self.rotational_error(self.var_q, self.param_tf_l, self.param_tf_r))
        self.regularization_cost = casadi.sumsqr(self.var_q)
        self.smooth_cost = casadi.sumsqr(self.var_q - self.var_q_last)

        self.elbow_cost = casadi.sumsqr(self.var_q[self.reduced_robot.model.getJointId("l_joint3")]) - casadi.sumsqr(self.var_q[self.reduced_robot.model.getJointId("r_joint3")])

        # Setting optimization constraints and goals
        self.opti.subject_to(self.opti.bounded(
            self.reduced_robot.model.lowerPositionLimit,
            self.var_q,
            self.reduced_robot.model.upperPositionLimit)
        )
        self.opti.minimize(50 * self.translational_cost + self.rotation_cost + 0.02 * self.regularization_cost + 0.1 * self.smooth_cost + 0.02 * self.elbow_cost)

        opts = {
            'ipopt':{
                'print_level':0,
                'max_iter':50,
                'tol':1e-6
            },
            'print_time':False,# print or not
            'calc_lam_p':False # https://github.com/casadi/casadi/wiki/FAQ:-Why-am-I-getting-%22NaN-detected%22in-my-optimization%3F
        }
        self.opti.solver("ipopt", opts)

        self.init_data = np.zeros(self.reduced_robot.model.nq)
        self.smooth_filter = WeightedMovingFilter(np.array([0.4, 0.3, 0.2, 0.1]), self.reduced_robot.model.nq)
        self.vis = None

        if self.Visualization:
            # Initialize the Meshcat visualizer for visualization
            self.vis = MeshcatVisualizer(self.reduced_robot.model, self.reduced_robot.collision_model, self.reduced_robot.visual_model)
            self.vis.initViewer(open=True) 
            self.vis.loadViewerModel("pinocchio") 
            frame_ids = [
                # self.reduced_robot.model.getFrameId('L_ee'),
                # self.reduced_robot.model.getFrameId('R_ee'),
                self.reduced_robot.model.getFrameId('l_hand_base_link'),
                self.reduced_robot.model.getFrameId('r_hand_base_link')
            ]
            self.vis.displayFrames(True, frame_ids=frame_ids, axis_length = 0.15, axis_width = 5)
            self.vis.display(pin.neutral(self.reduced_robot.model))

            # Enable the display of end effector target frames with short axis lengths and greater width.
            frame_viz_names = ['L_ee_target', 'R_ee_target']
            FRAME_AXIS_POSITIONS = (
                np.array([[0, 0, 0], [1, 0, 0],
                          [0, 0, 0], [0, 1, 0],
                          [0, 0, 0], [0, 0, 1]]).astype(np.float32).T
            )
            FRAME_AXIS_COLORS = (
                np.array([[1, 0, 0], [1, 0.6, 0],
                          [0, 1, 0], [0.6, 1, 0],
                          [0, 0, 1], [0, 0.6, 1]]).astype(np.float32).T
            )
            axis_length = 0.1
            axis_width = 20
            for frame_viz_name in frame_viz_names:
                self.vis.viewer[frame_viz_name].set_object(
                    mg.LineSegments(
                        mg.PointsGeometry(
                            position=axis_length * FRAME_AXIS_POSITIONS,
                            color=FRAME_AXIS_COLORS,
                        ),
                        mg.LineBasicMaterial(
                            linewidth=axis_width,
                            vertexColors=True,
                        ),
                    )
                )
    # If the robot arm is not the same size as your arm :)
    def scale_arms(self, human_left_pose, human_right_pose, human_arm_length=0.55, robot_arm_length=0.8):
        scale_factor = robot_arm_length / human_arm_length
        robot_left_pose = human_left_pose.copy()
        robot_right_pose = human_right_pose.copy()
        robot_left_pose[:3, 3] *= scale_factor
        robot_right_pose[:3, 3] *= scale_factor
        return robot_left_pose, robot_right_pose

    def solve_ik(self, left_wrist, right_wrist, current_lr_arm_motor_q = None, current_lr_arm_motor_dq = None):
        left_wrist = np.asarray(left_wrist, dtype=float)
        right_wrist = np.asarray(right_wrist, dtype=float)

        if left_wrist.shape != (4, 4) or right_wrist.shape != (4, 4):
            raise ValueError("left_wrist and right_wrist must be 4x4 homogeneous matrices expressed in camera_link frame")

        if self.camera_frame_id is not None:
            camera_to_left = pin.SE3(left_wrist)
            camera_to_right = pin.SE3(right_wrist)
            left_wrist_world = (self.camera_pose_world * camera_to_left).homogeneous
            right_wrist_world = (self.camera_pose_world * camera_to_right).homogeneous
        else:
            left_wrist_world = left_wrist
            right_wrist_world = right_wrist

        if current_lr_arm_motor_q is not None:
            self.init_data = current_lr_arm_motor_q
        self.opti.set_initial(self.var_q, self.init_data)

        left_wrist_world, right_wrist_world = self.scale_arms(left_wrist_world, right_wrist_world)
        if self.Visualization:
            self.vis.viewer['L_ee_target'].set_transform(left_wrist_world)   # for visualization
            self.vis.viewer['R_ee_target'].set_transform(right_wrist_world)  # for visualization

        self.opti.set_value(self.param_tf_l, left_wrist_world)
        self.opti.set_value(self.param_tf_r, right_wrist_world)
        self.opti.set_value(self.var_q_last, self.init_data) # for smooth

        try:
            sol = self.opti.solve()
            # sol = self.opti.solve_limited()

            sol_q = self.opti.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            if current_lr_arm_motor_dq is not None:
                v = current_lr_arm_motor_dq * 0.0
            else:
                v = (sol_q - self.init_data) * 0.0

            self.init_data = sol_q

            sol_tauff = pin.rnea(self.reduced_robot.model, self.reduced_robot.data, sol_q, v, np.zeros(self.reduced_robot.model.nv))

            if self.Visualization:
                self.vis.display(sol_q)  # for visualization

            return sol_q, sol_tauff
        
        except Exception as e:
            logger_mp.error(f"ERROR in convergence, plotting debug info.{e}")

            sol_q = self.opti.debug.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            if current_lr_arm_motor_dq is not None:
                v = current_lr_arm_motor_dq * 0.0
            else:
                v = (sol_q - self.init_data) * 0.0

            self.init_data = sol_q

            sol_tauff = pin.rnea(self.reduced_robot.model, self.reduced_robot.data, sol_q, v, np.zeros(self.reduced_robot.model.nv))

            logger_mp.error(f"sol_q:{sol_q} \nmotorstate: \n{current_lr_arm_motor_q} \nleft_pose: \n{left_wrist} \nright_pose: \n{right_wrist}")
            if self.Visualization:
                self.vis.display(sol_q)  # for visualization

            # return sol_q, sol_tauff
            return current_lr_arm_motor_q, np.zeros(self.reduced_robot.model.nv)
