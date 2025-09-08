import omni.usd
import omni.isaac.core.utils.prims as prim_utils
from pxr import Usd, UsdGeom, Gf, Vt
import os
from SemanticPlacementEngine import SemanticPlacementEngine
from SurfaceDetector import SurfaceDetector
from PlacementConstraints import PlacementConstraints, ConstraintType
from RoomAnalyzer import RoomAnalyzer
from room_segmentation import RoomSegmentation


# 동적 환경을 위한 객체 분류 및 추적 시스템 (시맨틱 배치 기능 포함)
class DynamicEnvironment:
    def __init__(self, stage, scene_num, data_path="./InteriorAgent"):
        self.stage = stage
        self.scene_graph = {}

        # self.rooms = Room_Segmentation(stage)
        self.furniture_objects = {}
        self.portable_objects = {}
        
        # self.static_keywords = [
        #     'gas_stove', 'unknown','range_hood', 'ornament', 'storage', 'shelf',             
        #     'bathroom_product', 'electric_appliance','shelf', 'overhead_cabinet',          # kitchen
        #     'shield_tv', 'shelf', 'vase', 'flower', 'tablecloth', 'table_lamp',
        #     'throw_pillow', 'chandelier', 'television', 'picture_frame', 
        #     'curtain', 'spot_light', 'table_0001', 'table_0002', 'sofa',                   # livingroom
        #     'dartboard', 'unknown','ornament', 'storage', 'painting', 'clock', 'cabinet',
        #     'chandelier', 'pillow', 'picture_frame', 'office_supply', 'curtain', 'chair',          # studyroom
        #     'chair', 'vase', 'flower', 'painting','ceiling_light','doorsill',              # diningroom
        #     'shelf', 'bathroom_product', 'closestool', 'cabinet', 'daily_equipment',
        #     'ceiling_light', 'water_tap',
        #     'clock', 'cabinet', 'chandelier', 'pillow', 'television', 'curtain',
        #     'wall', 'table_lamp', 'door', 'window', 'ceiling', 'floor'
        # ]

        self.furniture_keywords = [
            'sink', 'sink_cabinet', # kitchen
            'table', 'cabinet_0003', 'cabinet_0005', 'table_0000' # livingroom
            'whittershins', 'desk', # diningroom
            'dining_table',   #diningroom
            'basin', 'bedding_0000'
        ]

        self.portable_keywords = [
            'ladle','spatula','knife',  # kitchen
            'camera', 'shield_controller', 'remote_control', 
            'book', 'cup', 'spoon', # livingroom
            'dart_zebra', 'dart_greenstripe', 'chessset_fullset', 'laptop'
            'wine_set','plate', 'tablecloth', 'chopstick', # diningroom
            'clock'
        ]


    def classify_objects(self):
        # World 하위의 모든 prim 탐색
        world_prim = self.stage.GetPrimAtPath("/World")
        if world_prim.IsValid():
            self._traverse_prims(world_prim, "/World")

        if self.portable_objects:
            for path, info in self.portable_objects.items():
                print(f"  - {path}: {info['name']}")

        if self.furniture_objects:
            for path, info in self.furniture_objects.items():
                print(f"  - {path}: {info['name']}")

        if self.static_objects:
            for path, info in self.static_objects.items():
                print(f"  - {path}: {info['name']}")
        
        # Furniture 표면 정보 계산
        self._calculate_furniture_surfaces()
    
    def _traverse_prims(self, prim, prim_path):
        """재귀적으로 prim들을 탐색하여 분류"""
        for child in prim.GetChildren():
            child_path = f"{prim_path}/{child.GetName()}"
            child_name = child.GetName().lower()
            
            # USD 파일을 참조하는 객체인지 확인
            if child.GetReferences():
                print()
                object_info = {
                    'name': child.GetName(),
                    'path': child_path,
                    'prim': child,
                    'type': self._classify_object(child_name)
                }
                # Material이나 Looks 관련 객체는 제외
                if 'material' in child_name or 'looks' in child_name or 'sm' in child_name:
                    continue
                
                if object_info['type'] == 'portable':
                    self.portable_objects[child_path] = object_info
                elif object_info['type'] == 'furniture':
                    self.furniture_objects[child_path] = object_info
                else:
                    self.static_objects[child_path] = object_info
            # 하위 prim들도 탐색
            self._traverse_prims(child, child_path)
    
    def _classify_object(self, name):
        """객체 이름을 기반으로 portable, furniture, static 분류"""
        name_lower = name.lower()
        
        # Furniture 키워드 확인 (우선 순위 높음)
        for keyword in self.furniture_keywords:
            if keyword in name_lower:
                return 'furniture'
        
        # Portable 키워드 확인
        for keyword in self.portable_keywords:
            if keyword in name_lower:
                return 'portable'
        
        # Static 키워드 확인
        for keyword in self.static_keywords:
            if keyword in name_lower:
                return 'static'

        # 기본값은 static (불확실한 경우)
        return 'static'
    
    def get_portable_positions(self):
        """모든 portable 객체들의 현재 위치 반환"""
        positions = {}
        for path, info in self.portable_objects.items():
            prim = info['prim']
            if prim.IsValid():
                xform = UsdGeom.Xform(prim)
                transform = xform.ComputeLocalToWorldTransform(0)
                position = transform.ExtractTranslation()
                positions[path] = {
                    'name': info['name'],
                    'position': [position[0], position[1], position[2]]
                }
        return positions
    
    def move_portable_object(self, prim_path, new_position):
        """Portable 객체를 새로운 위치로 이동"""
        if prim_path not in self.portable_objects:
            print(f"Object {prim_path} is not a portable object")
            return False
            
        try:
            info = self.portable_objects[prim_path]
            prim = info['prim']
            
            if not prim.IsValid():
                print(f"Prim {prim_path} is not valid")
                return False
                
            xform = UsdGeom.Xform(prim)
            if not xform:
                print(f"Could not create Xform for {prim_path}")
                return False
            
            # 기존 translate operation이 있는지 확인
            existing_translate = None
            xform_ops = xform.GetOrderedXformOps()
            # print(f"Found {len(xform_ops)} xform operations for {info['name']}")
            
            for op in xform_ops:
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    existing_translate = op
                    # print(f"Found existing translate operation for {info['name']}")
                    break
            xform_ops = []
            
            if existing_translate:
                # 기존 translate operation 사용
                existing_translate.Set(Gf.Vec3d(new_position[0], new_position[1], new_position[2]))
                # print(f"Updated existing translate for {info['name']} to {new_position}")

            else:
                # 새로운 translate operation 생성
                translate_op = xform.AddTranslateOp()
                translate_op.Set(Gf.Vec3d(new_position[0], new_position[1], new_position[2]))
                # print(f"Created new translate operation for {info['name']} to {new_position}")
            return True
            
        except Exception as e:
            print(f"Error moving {prim_path}: {e}")
            return False
    
    def randomize_portable_positions(self):
        """Portable 객체들의 위치를 시맨틱 규칙에 따라 변경"""
        if not self.semantic_placement_enabled:
            self._fallback_random_placement()
            return
            
        print("Placing objects using semantic rules...")
        
        for path, info in self.portable_objects.items():
            object_name = info['name']
            
            try:
                # 시맨틱 배치 엔진을 사용하여 적절한 위치 생성
                new_position = self.semantic_engine.generate_semantic_position(object_name)
                
                # 제약 조건 검증
                room_type = self._get_room_type_for_position(new_position)
                surface_type = self._infer_surface_type_for_position(new_position)
                
                constraint_results = self.constraints_validator.validate_all_constraints(
                    object_name, new_position, room_type, surface_type
                )
                
                # 제약 조건을 만족하면 이동, 아니면 안전한 대체 위치 찾기
                if self.constraints_validator.is_placement_valid(constraint_results):
                    self.move_portable_object(path, list(new_position))
                    placement_score = self.constraints_validator.get_placement_score(constraint_results)
                    print(f"Placed {object_name} with score: {placement_score:.2f}")
                else:
                    # 대체 위치 시도
                    fallback_position = self._find_fallback_position(object_name, new_position)
                    self.move_portable_object(path, list(fallback_position))
                    print(f"Used fallback position for {object_name}")
                    
            except Exception as e:
                print(f"Error placing {object_name}: {e}")
                # 기본 위치로 fallback
                self.move_portable_object(path, [0, 0, 0.8])
    
    def place_object_with_context(self, object_name: str, context: str):
        """컨텍스트 기반 객체 배치 (예: "John이 접시를 거실 테이블에 올려놓았다")"""
        if not self.semantic_placement_enabled:
            print("Semantic placement not available")
            return
            
        # 해당 객체 찾기
        target_object = None
        for path, info in self.portable_objects.items():
            if object_name.lower() in info['name'].lower():
                target_object = (path, info)
                break
        
        if not target_object:
            print(f"Object '{object_name}' not found")
            return
            
        path, info = target_object
        
        try:
            # 컨텍스트 기반 위치 생성
            new_position = self.semantic_engine.place_object_with_context(object_name, context)
            
            # 제약 조건 검증
            room_type = self._get_room_type_for_position(new_position)
            surface_type = self._infer_surface_type_for_position(new_position)
            
            constraint_results = self.constraints_validator.validate_all_constraints(
                object_name, new_position, room_type, surface_type
            )
            
            if self.constraints_validator.is_placement_valid(constraint_results):
                self.move_portable_object(path, list(new_position))
                print(f"Successfully placed {object_name} according to context: '{context}'")
            else:
                print(f"Context placement failed constraints for {object_name}")
                # 실패 사유 출력
                for constraint_type, result in constraint_results.items():
                    if not result.is_valid:
                        print(f"  {constraint_type.value}: {result.reason}")
                        
        except Exception as e:
            print(f"Error with context placement: {e}")
    
    def get_room_object_distribution(self) -> dict:
        """방별 객체 분포 현황 반환"""
        if not self.semantic_placement_enabled:
            return {}
            
        distribution = {}
        
        for path, info in self.portable_objects.items():
            # 현재 위치에서 방 정보 얻기
            current_pos = self.get_object_position(path)
            if current_pos:
                room_name = self.room_analyzer.get_room_at_position(current_pos[0], current_pos[1])
                if room_name:
                    if room_name not in distribution:
                        distribution[room_name] = []
                    distribution[room_name].append(info['name'])
        
        return distribution
    
    def get_object_position(self, prim_path: str) -> list:
        """객체의 현재 위치 반환"""
        if prim_path not in self.portable_objects:
            return None
            
        try:
            prim = self.portable_objects[prim_path]['prim']
            if prim.IsValid():
                xform = UsdGeom.Xform(prim)
                transform = xform.ComputeLocalToWorldTransform(0)
                position = transform.ExtractTranslation()
                return [position[0], position[1], position[2]]
        except Exception as e:
            print(f"Error getting position for {prim_path}: {e}")
            
        return None
    
    def _fallback_random_placement(self):
        """시맨틱 시스템이 사용 불가능할 때 기존 랜덤 배치 사용"""
        import random
        
        print("Using fallback random placement...")
        for path, info in self.portable_objects.items():
            x = random.uniform(-2, 2)
            y = random.uniform(-2, 2)
            z = random.uniform(0.5, 1.5)
            self.move_portable_object(path, [x, y, z])
    
    def _get_room_type_for_position(self, position: tuple) -> str:
        """위치에 해당하는 방의 타입 반환"""
        if not self.semantic_placement_enabled:
            return "unknown"
            
        try:
            room_name = self.room_analyzer.get_room_at_position(position[0], position[1])
            if room_name and room_name in self.room_analyzer.room_polygons:
                return self.room_analyzer.room_polygons[room_name]['type']
        except Exception:
            pass
            
        return "unknown"
    
    def _infer_surface_type_for_position(self, position: tuple) -> str:
        """위치에 해당하는 표면 타입 추정"""
        height = position[2]
        
        # 높이를 기반으로 표면 타입 추정
        if height < 0.2:
            return "floor"
        elif 0.3 <= height <= 0.5:
            return "coffee_table"
        elif 0.7 <= height <= 0.8:
            return "dining_table"
        elif height > 0.9:
            return "counter"
        else:
            return "table"
    
    def _find_fallback_position(self, object_name: str, failed_position: tuple) -> tuple:
        """제약 조건을 만족하지 않는 위치에 대한 대체 위치 찾기"""
        try:
            # 안전한 기본 위치들 시도
            fallback_positions = [
                (0.5, 0.5, 0.8),   # 중앙 테이블
                (-0.5, 0.5, 0.8),  # 좌측 테이블
                (0.5, -0.5, 0.8),  # 우측 테이블
                (0, 0, 1.0)        # 중앙 높은 위치
            ]
            
            for pos in fallback_positions:
                room_type = self._get_room_type_for_position(pos)
                surface_type = self._infer_surface_type_for_position(pos)
                
                constraint_results = self.constraints_validator.validate_all_constraints(
                    object_name, pos, room_type, surface_type
                )
                
                if self.constraints_validator.is_placement_valid(constraint_results):
                    return pos
            
            # 모든 대체 위치가 실패하면 기본 위치
            return (0, 0, 0.8)
            
        except Exception:
            return (0, 0, 0.8)
    
    def _calculate_furniture_surfaces(self):
        """Furniture 객체들의 표면 정보를 계산"""
        print("Calculating furniture surface information...")
        
        for path, info in self.furniture_objects.items():
            prim = info['prim']
            if prim.IsValid():
                try:
                    # Furniture의 위치와 크기 정보 계산
                    bbox = UsdGeom.Imageable(prim).ComputeWorldBound(0.0, "default")
                    if bbox:
                        bbox_range = bbox.GetRange()
                        min_point = bbox_range.GetMin()
                        max_point = bbox_range.GetMax()
                        
                        # 표면 정보 저장 (상단 표면)
                        surface_info = {
                            'center': [(min_point[0] + max_point[0]) / 2, 
                                     (min_point[1] + max_point[1]) / 2],
                            'height': max_point[2],  # 상단 표면 높이
                            'width': max_point[0] - min_point[0],
                            'depth': max_point[1] - min_point[1],
                            'placement_area': {
                                'x_min': min_point[0] + 0.05,  # 가장자리에서 약간 안쪽
                                'x_max': max_point[0] - 0.05,
                                'y_min': min_point[1] + 0.05,
                                'y_max': max_point[1] - 0.05,
                            }
                        }
                        info['surface'] = surface_info
                        print(f"  {info['name']}: surface at height {surface_info['height']:.2f}")
                        
                except Exception as e:
                    print(f"Error calculating surface for {info['name']}: {e}")
    
    def get_available_furniture_surfaces(self):
        """배치 가능한 furniture 표면들의 목록 반환"""
        available_surfaces = []
        for path, info in self.furniture_objects.items():
            if 'surface' in info:
                available_surfaces.append({
                    'path': path,
                    'name': info['name'],
                    'surface': info['surface']
                })
        return available_surfaces
    
    def place_portable_on_furniture(self, portable_path, furniture_path):
        """특정 portable object를 특정 furniture 위에 배치"""
        if portable_path not in self.portable_objects:
            print(f"Portable object not found: {portable_path}")
            return False
            
        if furniture_path not in self.furniture_objects:
            print(f"Furniture not found: {furniture_path}")
            return False
        
        furniture_info = self.furniture_objects[furniture_path]
        if 'surface' not in furniture_info:
            print(f"Surface information not available for {furniture_info['name']}")
            return False
        
        surface = furniture_info['surface']
        
        # 가구 표면 위의 랜덤한 위치 선택
        import random
        x = random.uniform(surface['placement_area']['x_min'], 
                          surface['placement_area']['x_max'])
        y = random.uniform(surface['placement_area']['y_min'], 
                          surface['placement_area']['y_max'])
        z = surface['height'] + 0.05  # 표면 위 약간 위
        
        new_position = [x, y, z]
        success = self.move_portable_object(portable_path, new_position)
        
        if success:
            portable_name = self.portable_objects[portable_path]['name']
            furniture_name = furniture_info['name']
            print(f"Placed {portable_name} on {furniture_name} at {new_position}")
            
        return success
    
    def randomize_portable_on_furniture(self):
        """모든 portable object들을 furniture 표면에 랜덤하게 재배치"""
        print("Redistributing portable objects on furniture surfaces...")
        
        available_furniture = self.get_available_furniture_surfaces()
        if not available_furniture:
            print("No furniture surfaces available, using fallback placement")
            self._fallback_random_placement()
            return
        import random
        
        for portable_path, portable_info in self.portable_objects.items():
            # 랜덤하게 furniture 선택
            selected_furniture = random.choice(available_furniture)
            
            success = self.place_portable_on_furniture(portable_path, selected_furniture['path'])
            if not success:
                print(f"Failed to place {portable_info['name']}, trying fallback position")
                # 실패 시 안전한 위치에 배치
                self.move_portable_object(portable_path, [0, 0, 0.8])
    
    def sample_new_scene_arrangement(self):
        """새로운 scene arrangement를 샘플링 - portable object들을 다른 furniture로 이동"""
        print("Sampling new scene arrangement...")
        self.randomize_portable_on_furniture()
    
    def get_portable_objects_list(self):
        """이동 가능한 객체들의 목록을 반환 (사용자 선택용)"""
        objects_list = []
        for i, (path, info) in enumerate(self.portable_objects.items()):
            objects_list.append({
                'index': i,
                'name': info['name'],
                'path': path
            })
        return objects_list
    
    def move_selected_objects(self, selected_indices):
        """선택된 인덱스의 객체들만 이동"""
        if not selected_indices:
            print("No objects selected for movement.")
            return
        
        available_furniture = self.get_available_furniture_surfaces()
        if not available_furniture:
            print("No furniture surfaces available")
            return
        
        import random
        objects_list = list(self.portable_objects.items())
        moved_count = 0
        
        for index in selected_indices:
            if 0 <= index < len(objects_list):
                portable_path, portable_info = objects_list[index]
                
                # 랜덤하게 furniture 선택
                selected_furniture = random.choice(available_furniture)
                
                success = self.place_portable_on_furniture(portable_path, selected_furniture['path'])
                if success:
                    moved_count += 1
                else:
                    print(f"Failed to move {portable_info['name']}")
        
        print(f"Successfully moved {moved_count} objects")
    
    def move_specific_object_by_name(self, object_name, target_furniture_name=None):
        """이름으로 특정 객체를 이동 (옵션으로 목표 furniture 지정 가능)"""
        # 객체 찾기
        target_object = None
        for path, info in self.portable_objects.items():
            if object_name.lower() in info['name'].lower():
                target_object = (path, info)
                break
        
        if not target_object:
            print(f"Object '{object_name}' not found in portable objects")
            return False
        
        portable_path, portable_info = target_object
        
        # 목표 furniture 찾기
        if target_furniture_name:
            target_furniture = None
            for path, info in self.furniture_objects.items():
                if target_furniture_name.lower() in info['name'].lower():
                    target_furniture = (path, info)
                    break
            
            if target_furniture:
                furniture_path, furniture_info = target_furniture
                success = self.place_portable_on_furniture(portable_path, furniture_path)
                if success:
                    print(f"Moved {portable_info['name']} to {furniture_info['name']}")
                return success
            else:
                print(f"Furniture '{target_furniture_name}' not found")
        
        # 목표 furniture가 지정되지 않았거나 찾을 수 없는 경우 랜덤 선택
        available_furniture = self.get_available_furniture_surfaces()
        if available_furniture:
            import random
            selected_furniture = random.choice(available_furniture)
            success = self.place_portable_on_furniture(portable_path, selected_furniture['path'])
            if success:
                print(f"Moved {portable_info['name']} to {selected_furniture['name']}")
            return success
        else:
            print("No furniture surfaces available")
            return False
