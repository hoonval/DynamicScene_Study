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
# isaacsim 라이브러리는 NVIDIA의 Omniverse Isaac Sim 시뮬레이션 환경을 초기화하고 실행하는 데 사용되는 핵심 라이브러리입니다.
# 이 라이브러리의 SimulationApp 클래스는 시뮬레이션 환경의 설정, 렌더링, 물리 엔진 구동 등 전체적인 시뮬레이션 앱의 생명주기를 관리합니다.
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

# HSSD-HAB 데이터셋 경로 설정
data_path = os.path.abspath(args.data_path)  # 절대 경로로 변환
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
# world.scene.add_default_ground_plane()

# 메인 스테이지 USD 파일을 스테이지에 참조로 추가
if os.path.exists(stage_usd_path):
    add_reference_to_stage(usd_path=stage_usd_path, prim_path=stage_prim_path)
    if os.path.exists(robot_usd_path):
        from omni.isaac.core.prims import XFormPrim
        add_reference_to_stage(usd_path=robot_usd_path, prim_path=robot_prim_path)
        robot = XFormPrim(prim_path=robot_prim_path)
        robot.set_world_pose(
            position=(1.65105, 0.0, 0.88771),
            orientation=None,  # 쿼터니언이면 (w, x, y, z)
        )
    print(f"Main stage loaded: {stage_usd_path}")
else:
    print(f"Warning: Main stage file not found: {stage_usd_path}")


# 동적 환경 시스템 초기화 (시맨틱 배치 기능 포함)
# dynamic_env = DynamicEnvironment(stage, scene_num, data_path)


left_cam_path = "/World/G1_Robot/torso_link/d435_link/left_cam"
right_cam_path = "/World/G1_Robot/torso_link/d435_link/right_cam"
height, width = 1920, 1080

# Replicator 카메라 및 annotation 설정
def setup_replicator_annotations(cam_path):
    """Replicator annotation 설정"""
    # 기존 카메라를 render product로 변환
    # left_cam_prim = stage.GetPrimAtPath('left_cam')
    # right_cam_prim = stage.GetPrimAtPath(right_cam_path)
    
    # Render product 생성
    render_product = rep.create.render_product(cam_path, (height, width))
    
    # 다양한 annotator 설정
    annotators = {
        'rgb': rep.AnnotatorRegistry.get_annotator("rgb"),
        'semantic_segmentation': rep.AnnotatorRegistry.get_annotator("semantic_segmentation"),
        'instance_segmentation': rep.AnnotatorRegistry.get_annotator("instance_segmentation"),
        'bbox_2d_tight': rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight"),
        'bbox_3d': rep.AnnotatorRegistry.get_annotator("bounding_box_3d"),
        'depth': rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"),
    }
    
    # 왼쪽 카메라에 annotator 연결
    for name, annotator in annotators.items():
        annotator.attach([render_product])
    
    return render_product, annotators

# Annotation 설정
left_render_product, annotators = setup_replicator_annotations(left_cam_path)
# right_render_product, annotators = setup_replicator_annotations(right_cam_path)

def get_image_with_annotations(cam_prim_path, render_product):
    """이미지와 annotation 데이터 획득"""
    from omni.isaac.sensor import Camera
    
    camera = Camera(cam_prim_path, resolution=(height, width), frequency=30)
    camera.initialize()
    
    # 렌더링 업데이트 (여러 번 실행하여 안정화)
    for _ in range(3):
        kit.update()
    
    rgb_image = camera.get_rgb()
    annotation_data = {}
    if render_product and annotators:
        for name, annotator in annotators.items():
            if name == 'rgb':
                continue  # RGB는 위에서 이미 획득
            
            data = annotator.get_data()
            if data is not None:
                # 데이터 유효성 검사
                if hasattr(data, 'ndim') and data.ndim == 0:
                    continue
                if hasattr(data, '__len__') and len(data) == 0:
                    continue
                    
                annotation_data[name] = data
    
    return rgb_image, annotation_data

def get_image(cam_prim_path, render_product):
    """기존 함수 호환성 유지"""
    rgb_image, _ = get_image_with_annotations(cam_prim_path, render_product)
    return rgb_image


# 시뮬레이션 시작
omni.timeline.get_timeline_interface().play()
import cv2
import torch
import numpy as np
import time

# SAM2 import 설정
import sys
import os
sys.path.append('/home/user/isaacsim/sam2')

# 작업 디렉토리를 sam2로 변경 (`Hydra` config 경로 문제 해결)
original_cwd = os.getcwd()
os.chdir('/home/user/isaacsim/sam2')

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# SAM2 모델 설정
checkpoint = "checkpoints/sam2.1_hiera_large.pt"  # 상대 경로
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"  # Hydra config name (확장자 없음)

predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint))
print("✅ SAM2 모델 로드 완료")

def save_annotation_data(annotation_data, timestamp):
    """Annotation 데이터를 파일로 저장"""
    import json
    
    for name, data in annotation_data.items():
        if name == 'semantic_segmentation':
            # Semantic segmentation을 컬러맵으로 저장
            if hasattr(data, 'shape') and len(data.shape) >= 2:
                # 세그멘테이션 맵을 컬러로 변환
                colored_seg = np.zeros((*data.shape[:2], 3), dtype=np.uint8)
                unique_ids = np.unique(data)
                colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), 
                            (255, 0, 255), (0, 255, 255), (128, 128, 128), (255, 128, 0)]
                
                for i, uid in enumerate(unique_ids):
                    if uid > 0:  # 배경 제외
                        color = colors[i % len(colors)]
                        colored_seg[data == uid] = color
                
                seg_filename = f"../images/semantic_seg_{timestamp}.png"
                cv2.imwrite(seg_filename, colored_seg)
                
        elif name == 'instance_segmentation':
            # Instance segmentation을 컬러맵으로 저장
            if hasattr(data, 'shape') and len(data.shape) >= 2:
                colored_inst = np.zeros((*data.shape[:2], 3), dtype=np.uint8)
                unique_ids = np.unique(data)
                
                # 각 인스턴스에 다른 색상 할당
                for i, uid in enumerate(unique_ids):
                    if uid > 0:
                        # HSV 색상 공간에서 균등하게 분포된 색상 생성
                        hue = (i * 137) % 180  # 황금각을 사용한 균등 분포
                        hsv_color = np.array([[[hue, 255, 255]]], dtype=np.uint8)
                        bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0, 0]
                        colored_inst[data == uid] = bgr_color
                
                inst_filename = f"images/instance_seg_{timestamp}.png"
                cv2.imwrite(inst_filename, colored_inst)
                
        elif name == 'depth':
            # Depth map을 저장
            if hasattr(data, 'shape') and len(data.shape) >= 2:
                # Depth를 0-255 범위로 정규화
                depth_normalized = ((data - data.min()) / (data.max() - data.min()) * 255).astype(np.uint8)
                depth_filename = f"../images/depth/depth_{timestamp}.png"
                cv2.imwrite(depth_filename, depth_normalized)
                
        elif name in ['bbox_2d_tight', 'bbox_3d']:
            # Bounding box 데이터를 JSON으로 저장
            bbox_filename = f"images/{name}_{timestamp}.json"
            bbox_data = str(data)
                
            with open(bbox_filename, 'w') as f:
                json.dump(bbox_data, f, indent=2)

def extract_bbox_coordinates(bbox_data):
    """바운딩 박스 데이터에서 좌표 추출"""
    coords = []
    
    # 바운딩 박스 데이터가 딕셔너리 형태인지 확인
    if hasattr(bbox_data, 'get') and 'data' in bbox_data:
        data_array = bbox_data['data']
        
        if hasattr(data_array, 'dtype') and hasattr(data_array, '__len__'):
            # structured array인지 확인
            if hasattr(data_array.dtype, 'names') and data_array.dtype.names:
                # structured array에서 좌표 추출
                for item in data_array:
                    x_min = item['x_min']
                    y_min = item['y_min'] 
                    x_max = item['x_max']
                    y_max = item['y_max']
                    coords.append([int(x_min), int(y_min), int(x_max), int(y_max)])
            else:
                # 일반 배열에서 좌표 추출
                for item in data_array:
                    if hasattr(item, '__len__') and len(item) >= 5:
                        semantic_id, x_min, y_min, x_max, y_max = item[:5]
                        coords.append([int(x_min), int(y_min), int(x_max), int(y_max)])
                        
    return coords
                

def visualize_bounding_boxes(image, bbox_data, save_path=None):
    """2D Bounding box를 이미지에 그리기"""
    result_image = image.copy()
    
    # 바운딩 박스 좌표 추출
    coords = extract_bbox_coordinates(bbox_data)
    
    if coords:
        # 클래스별 색상 정의
        class_colors = {
            0: (255, 0, 0),    # cabinet - 빨강
            1: (0, 255, 0),    # shelf - 초록
            2: (0, 0, 255),    # bathroom_product - 파랑
            3: (255, 255, 0),  # daily_equipment - 노랑
            4: (255, 0, 255),  # wall - 자홍
            5: (0, 255, 255),  # door - 청록
            6: (128, 128, 128) # floor - 회색
        }
        
        for i, bbox in enumerate(coords):
            if len(bbox) >= 4:
                x_min, y_min, x_max, y_max = bbox[:4]
                
                # 이미지 경계 내에 있는지 확인
                h, w = image.shape[:2]
                x_min = max(0, min(x_min, w-1))
                y_min = max(0, min(y_min, h-1))
                x_max = max(0, min(x_max, w-1))
                y_max = max(0, min(y_max, h-1))
                
                # 유효한 바운딩 박스인지 확인
                if x_max > x_min and y_max > y_min:
                    # 색상 선택
                    color = class_colors.get(i % len(class_colors), (0, 255, 0))
                    
                    # 바운딩 박스 그리기
                    cv2.rectangle(result_image, (x_min, y_min), (x_max, y_max), color, 2)
                    
                    # 라벨 텍스트
                    label = f"Obj_{i}"
                    cv2.putText(result_image, label, (x_min, max(y_min-5, 15)), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    if save_path:
        cv2.imwrite(save_path, result_image)
    
    return result_image


frame_count = 0
max_frames = 100

while kit.is_running() and frame_count < max_frames:
    kit.update()
    
    # 이미지와 annotation 데이터 획득
    left_img, annotation_data = get_image_with_annotations(left_cam_path, left_render_product)
    
    os.makedirs("../images/rgb", exist_ok=True)
    os.makedirs("../images/depth", exist_ok=True)
    os.makedirs("../images/bbox_2d_tight", exist_ok=True)
    os.makedirs("../images/segmentation", exist_ok=True)
    timestamp = int(time.time() * 1000)

    if left_img is None or left_img.shape == (0,):
        continue

    if annotation_data:
        save_annotation_data(annotation_data, timestamp)
        
        # 바운딩 박스 시각화
        if 'bbox_2d_tight' in annotation_data:
            bbox_vis_filename = f"../images/bbox_2d_tight/bbox_2d_tight_{timestamp}.png"
            visualize_bounding_boxes(cv2.cvtColor(left_img, cv2.COLOR_RGB2BGR), 
                                   annotation_data['bbox_2d_tight'], bbox_vis_filename)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        rgb_img = left_img
        if rgb_img.dtype != np.uint8:
            rgb_img = (rgb_img * 255).astype(np.uint8)
        
        predictor.set_image(rgb_img)
        
        # 모든 바운딩 박스에 대해 SAM2 세그멘테이션 수행
        all_masks = []
        all_scores = []
        
        if 'bbox_2d_tight' in annotation_data:
            coords = extract_bbox_coordinates(annotation_data['bbox_2d_tight'])
            if coords:
                for bbox_coord in coords:
                    # 각 바운딩 박스에 대해 SAM2 예측 수행
                    bbox_array = np.array(bbox_coord)  # [x_min, y_min, x_max, y_max]
                    
                    masks, scores, logits = predictor.predict(
                        point_coords=None,
                        point_labels=None,
                        box=bbox_array,
                        multimask_output=False,
                    )
                    
                    if len(masks) > 0:
                        all_masks.extend(masks)
                        all_scores.extend(scores)
        
        # 결과를 기존 변수명으로 할당
        masks = all_masks
        scores = all_scores
        
        # 원본 이미지 저장
        original_filename = f"../images/rgb/rgb_{timestamp}.png"
        cv2.imwrite(original_filename, cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR))
        print(f"💾 원본 이미지 저장: {original_filename}")
        
        # 마스크 시각화 및 저장
        if len(masks) > 0:
            # 1. 원본 이미지에 오버레이 스타일 (만화/일러스트 스타일)
            overlay_filename = f"../images/segmentation/segmentation_{timestamp}.png"
            # 원본 이미지에 마스크를 오버레이하여 시각화
            overlay_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR).copy()
            
            # 각 마스크에 대해 반투명 색상으로 오버레이
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
            for i, mask in enumerate(masks):
                color = colors[i % len(colors)]
                # 마스크를 boolean 타입으로 변환하여 인덱싱 문제 해결
                if mask.dtype != bool:
                    mask_bool = mask.astype(bool)
                else:
                    mask_bool = mask
                
                if mask_bool.ndim == 2:
                    if mask_bool.shape != overlay_img.shape[:2]:
                        continue
                    
                    # 마스크가 적용된 영역에 색상 적용 (안전한 방식)
                    mask_indices = np.where(mask_bool)
                    for y, x in zip(mask_indices[0], mask_indices[1]):
                        overlay_img[y, x] = [int(c * 0.3 + overlay_img[y, x][i] * 0.7) 
                                        for i, c in enumerate(color)]
                else:
                    continue
                    
            cv2.imwrite(overlay_filename, overlay_img)
            print(f"🎨 오버레이 세그멘테이션 저장: {overlay_filename}")
            
            # 2. 완전히 만화 스타일 세그멘테이션 (이미지처럼)
            # cartoon_filename = f"images/sam2_cartoon_{timestamp}.png"
            # create_cartoon_style_segmentation(cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR), masks, cartoon_filename)
            
        #     # 3. 각 마스크별로 개별 저장 (기존)
        #     for i, (mask, score) in enumerate(zip(masks, scores)):
        #         mask_individual = f"images/sam2_mask_{i}_score_{score:.3f}_{timestamp}.png"
        #         cv2.imwrite(mask_individual, (mask * 255).astype(np.uint8))
        #         print(f"   💾 개별 마스크 {i} 저장: {mask_individual}")
                
        #     print(f"🎨 총 {len(masks)}개 객체의 만화 스타일 세그멘테이션 완료!")
        # else:
        #     print("⚠️ 마스크가 감지되지 않았습니다.")
    
    frame_count += 1
    time.sleep(2)

# 작업 디렉토리 복원
os.chdir(original_cwd)

omni.timeline.get_timeline_interface().stop()
kit.close()
