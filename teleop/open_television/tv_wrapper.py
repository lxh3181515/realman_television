import numpy as np
from teleop.open_television.television import TeleVision
from teleop.open_television.constants import *
from teleop.utils.mat_tool import mat_update, fast_mat_inv

"""
(basis) OpenXR  Convention : y up, z back, x right. 
(basis) Robot   Convention : z up, y left, x front.  
(basis) Realman Convention : z up, y back, x left.  
p.s. Vuer's all raw data follows OpenXR Convention, WORLD coordinate.

under (basis) Robot Convention, wrist's initial pose convention:

    # # (Left Wrist) XR/AppleVisionPro Convention:
    #     - the x-axis pointing from wrist toward middle.
    #     - the y-axis pointing from index toward pinky.
    #     - the z-axis pointing from palm toward back of the hand.

    # # (Right Wrist) XR/AppleVisionPro Convention:
    #     - the x-axis pointing from wrist toward middle.
    #     - the y-axis pointing from pinky toward index.
    #     - the z-axis pointing from palm toward back of the hand.

    # (Left Wrist) XR/AppleVisionPro Convention:
        - the x-axis pointing from pinky toward index.
        - the y-axis pointing from palm toward back of the hand.
        - the z-axis pointing from middle toward wrist.

    # (Right Wrist) XR/AppleVisionPro Convention:
        - the x-axis pointing from index toward pinky.
        - the y-axis pointing from palm toward back of the hand.
        - the z-axis pointing from middle toward wrist.
  
    # (Left Wrist URDF) Unitree Convention:
        - the x-axis pointing from wrist toward middle.
        - the y-axis pointing from palm toward back of the hand.
        - the z-axis pointing from pinky toward index.

    # (Right Wrist URDF) Unitree Convention:
        - the x-axis pointing from wrist toward middle.
        - the y-axis pointing from back of the hand toward palm. 
        - the z-axis pointing from pinky toward index.

    # (Left Wrist URDF) Realman Convention:
        - the x-axis pointing from pinky toward index.
        - the y-axis pointing from back of the hand toward palm.
        - the z-axis pointing from wrist toward middle.

    # (Right Wrist URDF) Realman Convention:
        - the x-axis pointing from index toward pinky.
        - the y-axis pointing from back of the hand toward palm. 
        - the z-axis pointing from wrist toward middle.

under (basis) Robot Convention, hand's initial pose convention:

    # (Left Hand) XR/AppleVisionPro Convention:
        - the x-axis pointing from wrist toward middle.
        - the y-axis pointing from index toward pinky.
        - the z-axis pointing from palm toward back of the hand.

    # (Right Hand) XR/AppleVisionPro Convention:
        - the x-axis pointing from wrist toward middle.
        - the y-axis pointing from pinky toward index.
        - the z-axis pointing from palm toward back of the hand.

    # (Left Hand URDF) Unitree Convention:   
        - The x-axis pointing from palm toward back of the hand. 
        - The y-axis pointing from middle toward wrist.
        - The z-axis pointing from pinky toward index.

    # (Right Hand URDF) Unitree Convention: 
        - The x-axis pointing from palm toward back of the hand. 
        - The y-axis pointing from middle toward wrist.
        - The z-axis pointing from index toward pinky. 

    p.s. From website: https://registry.khronos.org/OpenXR/specs/1.1/man/html/openxr.html.
         You can find **(Left/Right Wrist) XR/AppleVisionPro Convention** related information like this below:
           "The wrist joint is located at the pivot point of the wrist, which is location invariant when twisting the hand without moving the forearm. 
            The backward (+Z) direction is parallel to the line from wrist joint to middle finger metacarpal joint, and points away from the finger tips. 
            The up (+Y) direction points out towards back of the hand and perpendicular to the skin at wrist. 
            The X direction is perpendicular to the Y and Z directions and follows the right hand rule."
         Note: The above context is of course under **(basis) OpenXR Convention**.

    p.s. **(Wrist/Hand URDF) Unitree Convention** information come from URDF files.
"""

class TeleVisionWrapper:
    def __init__(self, binocular, img_shape, img_shm_name):
        self.tv = TeleVision(binocular, img_shape, img_shm_name)

    def get_data(self):

        # --------------------------------wrist-------------------------------------

        # TeleVision obtains a basis coordinate that is OpenXR Convention
        head_vuer_mat, head_flag = mat_update(const_head_vuer_mat, self.tv.head_matrix.copy())
        left_wrist_vuer_mat, left_wrist_flag  = mat_update(const_left_wrist_vuer_mat, self.tv.left_hand.copy())
        right_wrist_vuer_mat, right_wrist_flag = mat_update(const_right_wrist_vuer_mat, self.tv.right_hand.copy())
        
        # print(f"self.tv.head_matrix: {self.tv.head_matrix}")
        # print(f"self.tv.left_hand: {self.tv.left_hand}")
        # print(f"self.tv.right_hand: {self.tv.right_hand}")

        # print(f"head_flag: {head_flag}, left_wrist_flag: {left_wrist_flag}, right_wrist_flag: {right_wrist_flag}")

        # Change basis convention: VuerMat ((basis) OpenXR Convention) to WristMat ((basis) Robot Convention)
        # p.s. WristMat = T_{robot}_{openxr} * VuerMat * T_{robot}_{openxr}^T
        # Reason for right multiply fast_mat_inv(T_robot_openxr):
        #   This is similarity transformation: B = PAP^{-1}, that is B ~ A
        #   For example:
        #   - For a pose data T_r under the Robot Convention, left-multiplying WristMat means:
        #   - WristMat * T_r  ==>  T_{robot}_{openxr} * VuerMat * T_{openxr}_{robot} * T_r
        #   - First, transform to the OpenXR Convention (The function of T_{openxr}_{robot})
        #   - then, apply the rotation VuerMat in the OpenXR Convention (The function of VuerMat)
        #   - finally, transform back to the Robot Convention (The function of T_{robot}_{openxr})
        #   This results in the same rotation effect under the Robot Convention as in the OpenXR Convention.
        # head_mat = T_robot_openxr @ head_vuer_mat @ fast_mat_inv(T_robot_openxr)
        left_wrist_mat  = T_robot_openxr @ left_wrist_vuer_mat @ fast_mat_inv(T_robot_openxr)
        right_wrist_mat = T_robot_openxr @ right_wrist_vuer_mat @ fast_mat_inv(T_robot_openxr)

        realman_head_mat = T_realman_openxr @ head_vuer_mat
        realman_left_wrist_mat  = T_realman_openxr @ left_wrist_vuer_mat
        realman_right_wrist_mat = T_realman_openxr @ right_wrist_vuer_mat

        # print(f"left_wrist_mat: {realman_left_wrist_mat}")
        # print(f"right_wrist_mat: {realman_right_wrist_mat}")

        # Change wrist convention: WristMat ((Left Wrist) XR/AppleVisionPro Convention) to UnitreeWristMat((Left Wrist URDF) Unitree Convention)
        # Reason for right multiply (T_to_unitree_left_wrist) : Rotate 90 degrees counterclockwise about its own x-axis.
        # Reason for right multiply (T_to_unitree_right_wrist): Rotate 90 degrees clockwise about its own x-axis.
        # unitree_left_wrist = left_wrist_mat @ (T_to_unitree_left_wrist if left_wrist_flag else np.eye(4)) @ T2_to_unitree_left_wrist
        # unitree_right_wrist = right_wrist_mat @ (T_to_unitree_right_wrist if right_wrist_flag else np.eye(4)) @ T2_to_unitree_right_wrist
        realman_left_wrist = realman_left_wrist_mat @ fast_mat_inv(T_to_realman_left_wrist)
        realman_right_wrist = realman_right_wrist_mat @ fast_mat_inv(T_to_realman_right_wrist)
        # now rotate y 90 counter for left wrist, rotate y 90 clockwise for right wrist
        # unitree_left_wrist = left_wrist_mat @ (T_to_unitree_left_wrist if left_wrist_flag else np.eye(4))


        # Transfer from WORLD to HEAD coordinate (translation only).
        realman_left_wrist[0:3, 3]  = realman_left_wrist[0:3, 3] - realman_head_mat[0:3, 3]
        realman_right_wrist[0:3, 3] = realman_right_wrist[0:3, 3] - realman_head_mat[0:3, 3]

        # --------------------------------hand-------------------------------------

        # left_hand_mat = self.tv.left_landmarks.copy().T
        # right_hand_mat = self.tv.right_landmarks.copy().T

        # Homogeneous, [xyz] to [xyz1]
        # p.s. np.concatenate([25,3]^T,(1,25)) ==> hand_vuer_mat.shape is (4,25)
        # Now under (basis) OpenXR Convention, mat shape like this:
        #    x0 x1 x2 ··· x23 x24
        #    y0 y1 y1 ··· y23 y24
        #    z0 z1 z2 ··· z23 z24
        #     1  1  1 ···   1   1
        left_hand_vuer_mat  = np.concatenate([self.tv.left_landmarks.copy().T, np.ones((1, self.tv.left_landmarks.shape[0]))])
        right_hand_vuer_mat = np.concatenate([self.tv.right_landmarks.copy().T, np.ones((1, self.tv.right_landmarks.shape[0]))])

        # print(f"left_hand_vuer_mat: {left_hand_vuer_mat}")
        # print(f"right_hand_vuer_mat: {right_hand_vuer_mat}")

        # Change basis convention: from (basis) OpenXR Convention to (basis) Robot Convention
        # Just a change of basis for 3D points. No rotation, only translation. No need to right-multiply fast_mat_inv(T_robot_openxr).
        left_hand_mat  = T_robot_openxr @ left_hand_vuer_mat
        right_hand_mat = T_robot_openxr @ right_hand_vuer_mat

        # Transfer from WORLD to WRIST coordinate. (this process under (basis) Robot Convention)
        # p.s.  HandMat_WristBased = WristMat_{wrold}_{wrist}^T * HandMat_{wrold}
        #       HandMat_WristBased = WristMat_{wrist}_{wrold}   * HandMat_{wrold}, that is HandMat_{wrist}
        left_hand_mat_wb  = fast_mat_inv(left_wrist_mat) @ left_hand_mat
        right_hand_mat_wb = fast_mat_inv(right_wrist_mat) @ right_hand_mat
        # Change hand convention: HandMat ((Left Hand) XR/AppleVisionPro Convention) to UnitreeHandMat((Left Hand URDF) Unitree Convention)
        # Reason for left multiply : T_to_unitree_hand @ left_hand_mat_wb ==> (4,4) @ (4,25) ==> (4,25), (4,25)[0:3, :] ==> (3,25), (3,25).T ==> (25,3)           
        # Now under (Left Hand URDF) Unitree Convention, mat shape like this:
        #    [x0, y0, z0]
        #    [x1, y1, z1]
        #    ···
        #    [x23,y23,z23] 
        #    [x24,y24,z24]               
        unitree_left_hand  = (T_to_unitree_hand @ left_hand_mat_wb)[0:3, :].T
        unitree_right_hand = (T_to_unitree_hand @ right_hand_mat_wb)[0:3, :].T
        # --------------------------------offset-------------------------------------

        realman_head_rmat = realman_head_mat[:3, :3]
        # The origin of the coordinate for IK Solve is the WAIST joint motor. You can use teleop/robot_control/robot_arm_ik.py Unit_Test to check it.
        # The origin of the coordinate of unitree_left_wrist is HEAD. So it is necessary to translate the origin of unitree_left_wrist from HEAD to WAIST.
        # unitree_left_wrist[0, 3] +=0.15
        # unitree_right_wrist[0,3] +=0.15
        # unitree_left_wrist[2, 3] +=0.45
        # unitree_right_wrist[2,3] +=0.45

        # Reason for right multiply T_to_realman_left_wrist and T_to_realman_right_wrist:
        #   Rotate 90 degrees clockwise about its own z-axis.
        # realman_left_wrist = T_to_realman_left_wrist @ unitree_left_wrist 
        #   Rotate 90 degrees counterclockwise about its own z-axis.
        # realman_right_wrist = T_to_realman_right_wrist @ unitree_right_wrist


        if left_wrist_flag or right_wrist_flag:
            # offset
            realman_left_wrist[1, 3] -= 0.15
            realman_right_wrist[1, 3] -= 0.15

            # realman_left_wrist[2, 3] -= 0.25    
            # realman_right_wrist[2, 3] -= 0.25

            # collision avoidance
            realman_left_wrist[0, 3] += 0.05
            realman_right_wrist[0, 3] -= 0.05

        # 遮挡
        # realman_left_wrist[0, 3] += 0.05
        # realman_right_wrist[0, 3] -= 0.05

        return realman_head_rmat, realman_left_wrist, realman_right_wrist, unitree_left_hand, unitree_right_hand
    

if __name__ == '__main__':
    import os 
    import sys
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    sys.path.append(parent_dir)
    
    # example1
    # img_shape = (480, 1280, 3)
    # img_shm = shared_memory.SharedMemory(create=True, size=np.prod(img_shape) * np.uint8().itemsize)
    # img_array = np.ndarray(img_shape, dtype=np.uint8, buffer=img_shm.buf)
    # tv_wrapper = TeleVisionWrapper(binocular=True, img_shape=img_shape, img_shm_name=img_shm.name)

    # example2
    tv_wrapper = TeleVisionWrapper(binocular=False, img_shape=(480, 640, 3), img_shm_name=None)

    print("TeleVisionWrapper unit test program running...")