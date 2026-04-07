#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import torch
import os
import random
import json
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON

class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=False, ply_path=None, resolution_scales=[1.0]):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        source_path = args.source_path

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}
        
        self.train_idu_cameras = {}  # NOTE: for iterative datasets update
        self.train_road_local_cameras = {}

        if not os.path.isdir(source_path):
            raise FileNotFoundError(
                f"Dataset source path does not exist or is not a directory: {source_path}"
            )

        
        if os.path.exists(os.path.join(source_path, "transforms_train.json")):
            if os.path.exists(os.path.join(source_path, "points3D.txt")) or os.path.exists(os.path.join(source_path, "depths_moge")):
                print("Found transforms_train.json and points3D.txt files, assuming multi-scale Satellite data set!")
                scene_info = sceneLoadTypeCallbacks["Satellite"](source_path, args.white_background, args.eval)
            else:
                print("Found transforms_train.json file, assuming Blender data set!")
                scene_info = sceneLoadTypeCallbacks["Blender"](source_path, args.white_background, args.eval)
        elif os.path.exists(os.path.join(source_path, "sparse")):
            scene_info = sceneLoadTypeCallbacks["Colmap"](source_path, args.images, args.eval)
        elif os.path.exists(os.path.join(source_path, "metadata.json")):
            print("Found metadata.json file, assuming multi scale Blender data set!")
            scene_info = sceneLoadTypeCallbacks["Multi-scale"](source_path, args.white_background, args.eval, args.load_allres)
        else:
            raise AssertionError(
                "Could not recognize scene type for source path "
                f"'{source_path}'. Expected one of: "
                "`transforms_train.json` (Blender/Satellite), `sparse/` (COLMAP), "
                "or `metadata.json` (multi-scale Blender)."
            )

        if not self.loaded_iter:
            with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            assert False, "Shuffling is not supported anymore!"
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            # random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        self.cameras_extent = scene_info.nerf_normalization["radius"]
        print(f"[DEBUG] nerf_normalization = {scene_info.nerf_normalization}")
        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args)
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)

        if self.loaded_iter:
            print("Loading point cloud from iteration {}".format(self.loaded_iter))
            if ply_path:
                self.gaussians.load_ply(os.path.join(ply_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"))
            else:
                self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"))
        else:
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)
                    # 👇 请把下面这段直接粘贴进你的代码里 👇
        print("\n" + "="*50)
        print("[DEBUG] 场景加载完成，关键参数检查！")
        print(f"  -> 当前使用的 cameras_extent (核心空间范围): {self.cameras_extent}")
        print(f"  -> 初始化高斯点数量: {self.gaussians.get_xyz.shape[0]}")
        
        # 打印当前所有训练相机的中心位置范围，看看场景到底有多大
        cam_centers = torch.stack([cam.camera_center for cam in self.getTrainCameras()])
        print(f"  -> 相机分布范围:")
        print(f"       X: [{cam_centers[:,0].min().item():.2f}, {cam_centers[:,0].max().item():.2f}]")
        print(f"       Y: [{cam_centers[:,1].min().item():.2f}, {cam_centers[:,1].max().item():.2f}]")
        print(f"       Z: [{cam_centers[:,2].min().item():.2f}, {cam_centers[:,2].max().item():.2f}]")

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]

    def getTrainIDUCameras(self, scale=1.0):
        return self.train_idu_cameras.get(scale, [])

    def getTrainRoadLocalCameras(self, scale=1.0):
        return self.train_road_local_cameras.get(scale, [])
