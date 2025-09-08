# Copyright (c) 2020-2024, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#
import os
import json
import argparse
import sys
import re
from isaacsim import SimulationApp

# This sample loads a usd stage and starts simulation
CONFIG = {"width": 1280, "height": 720, "sync_loads": True, "headless": False, "renderer": "RaytracedLighting"}


# Set up command line arguments
parser = argparse.ArgumentParser("Usd Load sample")
parser.add_argument("--headless", default=False, action="store_true", help="Run stage headless")
parser.add_argument("--test", default=False, action="store_true", help="Run in test mode")
parser.add_argument("--data_path", default="./InteriorAgent", help="Data path")
parser.add_argument("--scene_num", default="0026", help="Scene number") # 026, 033, 036
parser.add_argument("--robot", default="g1_29dof_with_hand.usdc", help="Robot model")

args, unknown = parser.parse_known_args()
# Start the omniverse application
CONFIG["headless"] = args.headless
kit = SimulationApp(launch_config=CONFIG)

import carb
import omni
import omni.usd
from pxr import Usd, UsdGeom, Sdf, Gf
from dynamic_environment import DynamicEnvironment


# USD stage 가져오기
stage = omni.usd.get_context().get_stage()

data_path = os.path.abspath(args.data_path)
scene_num = args.scene_num
robot = args.robot

stage_prim_path = f"/World/kujiale_{scene_num}"
robot_prim_path = f"/World/G1_Robot"
stage_usd_path = os.path.join(data_path, f"kujiale_{scene_num}", f"kujiale_{scene_num}.usda")
robot_usd_path = os.path.join("robot_model", f"{robot}")


dome_light_path = "/World/DomeLight"
dome_light_texture_path = os.path.join(data_path, f"kujiale_{scene_num}", "buikslotermeerplein_4k.hdr")

from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import XFormPrim 
import omni.replicator.core as rep
from pxr import UsdLux
import numpy as np
import glob

# USD 좌표계 설정 - Z축이 위쪽으로 오도록
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

# 경로 확인 및 출력
print(f"Data path: {data_path}")
print(f"Stage USD path: {stage_usd_path}")
print(f"Stage USD path exists: {os.path.exists(stage_usd_path)}")

if not stage.GetPrimAtPath(dome_light_path).IsValid():
    dome_light = UsdLux.DomeLight.Define(stage, dome_light_path)
    dome_light.CreateIntensityAttr(5000.0)
    dome_light.CreateTextureFileAttr(dome_light_texture_path)
else:
    dome_light = UsdLux.DomeLight(stage.GetPrimAtPath(dome_light_path))
    dome_light.CreateTextureFileAttr(dome_light_texture_path)

world = World(stage_units_in_meters=1.0)

if os.path.exists(stage_usd_path):
    add_reference_to_stage(usd_path=stage_usd_path, prim_path=stage_prim_path)
    
    if os.path.exists(robot_usd_path):
        from omni.isaac.core.prims import XFormPrim
        add_reference_to_stage(usd_path=robot_usd_path, prim_path=robot_prim_path)

        robot = XFormPrim(prim_path=robot_prim_path)
        robot.set_world_pose(
            position=(1.65105, 0.0, 0.88771),
            orientation=None,
        )
    print(f"Main stage loaded: {stage_usd_path}")
else:
    print(f"Warning: Main stage file not found: {stage_usd_path}")


dynamic_env = DynamicEnvironment(stage, scene_num, data_path)

left_cam_path = "/World/G1_Robot/torso_link/d435_link/left_cam"
right_cam_path = "/World/G1_Robot/torso_link/d435_link/right_cam"
height, width = 1080, 720


# def get_image(cam_prim_path, render_product):
#     """기존 함수 호환성 유지"""
#     from omni.isaac.sensor import Camera
    
#     camera = Camera(cam_prim_path, resolution=(height, width), frequency=30)
#     camera.initialize()
    
#     # 렌더링 업데이트 (여러 번 실행하여 안정화)
#     kit.update()
    
#     rgb_image = camera.get_rgb()
#     return rgb_image


# 시뮬레이션 시작
omni.timeline.get_timeline_interface().play()


while kit.is_running():
    kit.update()
    
    if sample_requested:
        print("\n=== Sampling new scene arrangement ===")
        dynamic_env.sample_new_scene_arrangement()
        sample_requested = False
        print("=== Sampling completed ===\n")
    
    # 자동 샘플링 (옵션) - 5초마다
    # if frame_count % sample_interval == 0:
    #     print("\n=== Auto-sampling new arrangement ===")
    #     dynamic_env.sample_new_scene_arrangement()
    #     print("=== Auto-sampling completed ===\n")
    
    # left_img = get_image(left_cam_path, left_render_product)
    

omni.timeline.get_timeline_interface().stop()
kit.close()
