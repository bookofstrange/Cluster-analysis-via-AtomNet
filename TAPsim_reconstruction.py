# -*- coding: utf-8 -*-
"""
Created on Wed Apr 23 08:45:57 2025

@author: JiWei Yu
"""
import numpy as np
import open3d as o3d


# %% read and save
data = np.array([0 ,0, 0, 0, 0, 0, 0, 0])
for i in ['00000001', '00010000', '00020000', '00030000', '00040000',
          '00050000', '00060000', '00070000', '00080000', '00090000',
          '00100000', '00110000', '00120000',
          '00130000', '00140000', '00150000', '00160000', '00170000',
          '00180000', '00190000', '00200000', '00210000', '00220000',
          '00230000', '00240000', '00250000', '00260000', '00270000',
          '00280000', 
          '00290000',
          ]:
# for i in ['00260000']:   
    file_path = f'C:/Users/ASUS/Desktop/results_data/test2/results_data.{i}'

    matrix = matrix = np.loadtxt(file_path)
    selected_columns = matrix[:, [1, *range(3, 10)]]

    # 获取矩阵的列索引
    cols = np.arange(selected_columns.shape[1])

    # 重新排列列索引，将第一列索引放到最后
    new_cols = np.roll(cols, -1)
    new_cols = np.roll(new_cols, -1)

    # 根据新的列索引重新排列矩阵的列
    selected_columns = selected_columns[:, new_cols]
    
    data = np.vstack((data, selected_columns))

data = data[1:]
mask = data[:, 3]**2 + data[:, 4]**2 <= 0.4 ** 2 # rd = 0.4
data = data[mask]
# %% show FIM-ish

data_new = data[:, [*range(0, 3), 6]]


def show_range(data_new=data_new):
    col_max = np.amax(data_new, axis=0)
    col_min = np.amin(data_new, axis=0)
    print(f"每列的最大值: {col_max}")
    print(f"每列的最小值: {col_min}")


show_range()

atom_Al, atom_Cu = data_new[data_new[:, 3] == 10], data_new[data_new[:, 3] == 11]
atom_vaccum = data_new[data_new[:, 3] == 0]
atom_bottom = data_new[data_new[:, 3] == 2]

points1=atom_Al[:,0:3]
point_cloud1 = o3d.geometry.PointCloud()
point_cloud1.points =o3d.utility.Vector3dVector(points1)    
point_cloud1.paint_uniform_color([0.8,1,1])
# point_cloud1.paint_uniform_color([0.8,0.8,1])

points2=atom_Cu[:,0:3]
point_cloud2 = o3d.geometry.PointCloud()
point_cloud2.points =o3d.utility.Vector3dVector(points2)    
point_cloud2.paint_uniform_color([0.8,0.4,0])


# points3=atom_vaccum[:,0:3]
# point_cloud3 = o3d.geometry.PointCloud()
# point_cloud3.points =o3d.utility.Vector3dVector(points3)    
# point_cloud3.paint_uniform_color([0, 1, 0])

points4=data_new[:,0:3]
point_cloud4 = o3d.geometry.PointCloud()
point_cloud4.points =o3d.utility.Vector3dVector(points4)    
point_cloud4.paint_uniform_color([0, 0, 0])


img=o3d.pybind.visualization.draw_geometries(
    [point_cloud1, point_cloud2])

# img=o3d.pybind.visualization.draw_geometries(
#     [point_cloud2])

# import matplotlib.pyplot as plt
# plt.figure(figsize=(5, 5))
# plt.scatter(points4[:, 0], points4[:, 1])
# %% reconstruct
Xd, Yd = data[:, 3].reshape(len(data), 1), data[:, 4].reshape(len(data), 1)

ra = 9.898e-9
Ω = 0.016e-27
V = -data[:, 7] + 1e3
L = 1e-1 - 2.2018e-8
kf = 3
Fa = np.ones((len(V), 1)) * 18e9 # Al
Fa[data[:, 6] == 11] = 30e9
ζ = 1
Ad = np.pi * 0.4**2
# ξ = 0.2
# M = L/(ra*ξ)
M = 0.4/ra
ξ = L/(ra*M)

# ra = 7.474e-9
# Ω = 0.016e-27
# V = -data[:, 7] + 1e3
# L = 1e-1 - 1.919e-8
# kf = 6.5
# Fa = np.ones((len(V), 1)) * 18e9 # Al
# Fa[data[:, 6] == 11] = 30e9
# ζ = 1
# Ad = np.pi * 0.43**2
# M = 0.43/ra
# ξ = L/(ra*M)
# ξ = 2
# M = L/(ra*ξ)


# Ω = 0.016e-27
# V = (-data[:, 7] + 1e3).reshape(len(data), 1)
# L = 1e-1 - 1.919e-8
# kf = 5
# Fa = np.ones((len(V), 1)) * 18e9 # Al
# Fa[data[:, 6] == 11] = 30e9
# ζ = 1
# Ad = np.pi * 0.43**2
# # M = 0.43/ra
# # ξ = L/(ra*M)
# ξ = 0.2
# ra = V/(kf*Fa)
# M = L/(ra*ξ)

x, y = (Xd/M).reshape(len(V), 1), (Yd/M).reshape(len(V), 1)

p1 = (Ω/V**2).reshape(len(V), 1)
p2 = (L*kf*Fa)**2
p3 = ζ*(ξ**2)*Ad
p4 = p1*p2
dz = p4/p3

dz_cum = np.cumsum(dz).reshape(len(V), 1)

# dz = (Ω/V**2) * (((L*kf*Fa)**2) / (ζ*(ξ**2)*Ad))
p5 = (x**2 + y**2)
p6 = ra**2 - p5
p7 = np.sqrt(np.abs(p6))
dz_correction = (ra - p7)

z = dz_cum + dz_correction
# z = dz_cum

# %% reshow
points5=np.hstack([x, y, z])
show_range(points5)
point_cloud5 = o3d.geometry.PointCloud()
point_cloud5.points =o3d.utility.Vector3dVector(points5)    
point_cloud5.paint_uniform_color([0.8, 1, 1])

img=o3d.pybind.visualization.draw_geometries(
    [point_cloud5])

# import matplotlib.pyplot as plt
# plt.figure(figsize=(5, 5))
# plt.scatter(points5[:, 0], points5[:, 1])
# %%
atom_Al, atom_Cu = points5[data_new[:, 3] == 10], points5[data_new[:, 3] == 11]
# atom_vaccum = data_new[data_new[:, 3] == 0]
# atom_bottom = data_new[data_new[:, 3] == 2]

points1=atom_Al[:,0:3]
point_cloud1 = o3d.geometry.PointCloud()
point_cloud1.points =o3d.utility.Vector3dVector(points1)    
point_cloud1.paint_uniform_color([0.8,1,1])

points2=atom_Cu[:,0:3]
point_cloud2 = o3d.geometry.PointCloud()
point_cloud2.points =o3d.utility.Vector3dVector(points2)    
point_cloud2.paint_uniform_color([0.8,0.4,0])

# points3=atom_vaccum[:,0:3]
# point_cloud3 = o3d.geometry.PointCloud()
# point_cloud3.points =o3d.utility.Vector3dVector(points3)    
# point_cloud3.paint_uniform_color([0, 1, 0])



img=o3d.pybind.visualization.draw_geometries(
    [point_cloud2, point_cloud2])

import sys
sys.exit()

# data_Al = np.hstack((points1, np.ones( (len(points1), 1) ) ))
# data_Cu = np.hstack((points2, np.ones( (len(points2), 1) )*2) )
# data_out = np.vstack((data_Al, data_Cu))
# data_out[:, 0:3] *= 1e9/0.405
# data_out = np.hstack((data_out, np.zeros((len(data_out), 1))))
# for i in range(0, 18):
#     mask_z=((i*2.5)<=data_out[:,2])&(data_out[:,2]<((i+1)*2.5))
#     data_local = data_out[mask_z]
#     np.save(f'noise/tap_{i}',data_local)
# %% DBSCAN
import open3d as o3d
# import numpy as np
import matplotlib.pyplot as plt

print("->正在加载点云... ")
pcd = point_cloud2    # Cu reconstruction

print("->正在DBSCAN聚类...")
eps = 0.28e-9       # 同一聚类中最大点间距
# eps = 0.7e-9
min_points = 10   # 有效聚类的最小点数
with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Debug) as cm:
    labels = np.array(pcd.cluster_dbscan(eps, min_points, print_progress=True))
max_label = labels.max()    # 获取聚类标签的最大值 [-1,0,1,2,...,max_label]，label = -1 为噪声，因此总聚类个数为 max_label + 1
print(f"point cloud has {max_label + 1} clusters")
colors = plt.get_cmap("tab20")(labels / (max_label if max_label > 0 else 1))
colors[labels < 0] = 1  # labels = -1 的簇为噪声，以黑色显示
pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])
vis = o3d.visualization.Visualizer()
vis.create_window()	#创建窗口
render_option: o3d.visualization.RenderOption = vis.get_render_option()	#设置点云渲染参数
render_option.background_color = np.array([1, 1, 1])	#设置背景色（这里为黑色）
render_option.point_size = 5.0	#设置渲染点的大小
vis.add_geometry(pcd)	#添加点云
vis.run()
vis.destroy_window()


# %% DBSCAN without noise

points = points2[labels != -1]
# points = points[:,0:3]
clear_points = points
point_cloud = o3d.geometry.PointCloud()
point_cloud.points =o3d.utility.Vector3dVector(points)    
pcd = point_cloud
print("->正在DBSCAN聚类...")
# eps = 1.8         # 同一聚类中最大点间距
# eps = 2.5
# min_points = 10    # 有效聚类的最小点数
with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Debug) as cm:
    labels = np.array(pcd.cluster_dbscan(eps, min_points, print_progress=True))
max_label = labels.max()    # 获取聚类标签的最大值 [-1,0,1,2,...,max_label]，label = -1 为噪声，因此总聚类个数为 max_label + 1
print(f"point cloud has {max_label + 1} clusters")
colors = plt.get_cmap("tab20")(labels / (max_label if max_label > 0 else 1))
colors[labels < 0] = 1  # labels = -1 的簇为噪声，以黑色显示
pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])
vis = o3d.visualization.Visualizer()
vis.create_window()	#创建窗口
render_option: o3d.visualization.RenderOption = vis.get_render_option()	#设置点云渲染参数
render_option.background_color = np.array([1, 1, 1])	#设置背景色（这里为黑色）
render_option.point_size = 5.0	#设置渲染点的大小
vis.add_geometry(pcd)	#添加点云
vis.run()
vis.destroy_window()
