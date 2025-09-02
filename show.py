# -*- coding: utf-8 -*-
"""
Created on Sat Feb 25 14:28:06 2023

@author: JiWei Yu
"""

import numpy as np
import open3d as o3d
#%% pd read
# import pandas as pd
# df=pd.read_csv('pred_extract_0_190nm_above_62_win_4_stride_1_cross_validation.csv')
# # df=pd.read_csv('R18_15386-v24-clip_non_pole.csv')
# data=np.array(df)
#%%
# classes = 2
# k='ex(2h)'
k = '1'
# k = 'sim_20'
# data=np.load(f'perfect/{k}.npy')
# data=np.load(f'rotate/{k}.npy')
data=np.load(f'noise/{k}.npy')

p_label=np.load(f'prediction/{k}.npy')>0.5
# %% pole
# sample = 'ex(60min)_'
# sample = 'tap_'
# data=np.load(f'noise/{sample}0.npy')
# # p_label=np.load(f'prediction2/{sample}0.npy')[:,classes]>0.34
# p_label=np.load(f'prediction/{sample}0.npy')>0.5
# # for i in range(1,50):
# for i in range(1,12):
#     # i = str(i) +'_r2(30-170)'
#     data_per=np.load(f'noise/{sample}{i}.npy')
#     label_per=np.load(f'prediction/{sample}{i}.npy')>0.5
#     # label_per=np.load(f'prediction2/{sample}{i}.npy')[:,classes]>0.34
#     data=np.concatenate((data,data_per),axis=0)
#     p_label=np.concatenate((p_label,label_per),axis=0)

# Dsiplay
# display_ratio = 0.3
# np.random.shuffle(data)
# data = data[:int(len(data)*display_ratio)]
#%%

r_min=np.min(data,axis=0)
r_max=np.max(data,axis=0)
atom_Al,atom_Cu=data[(data[:,3]==1)],data[(data[:,3]==2)] 
r1=len(atom_Al)/len(data)
r2=len(atom_Cu)/len(data)
r3=1-r1-r2
# Cu_t=atom_Cu[atom_Cu[:,-1]==classes]
# Al_t=atom_Al[atom_Al[:,-1]==classes]
Cu_t=atom_Cu[atom_Cu[:,-1]==1]
Al_t=atom_Al[atom_Al[:,-1]==1]
points6=atom_Cu[:,0:3]
point_cloud6 = o3d.geometry.PointCloud()
point_cloud6.points =o3d.utility.Vector3dVector(points6)    
point_cloud6.paint_uniform_color([0,1,0])
points4=atom_Al[:,0:3]
point_cloud4 = o3d.geometry.PointCloud()
point_cloud4.points =o3d.utility.Vector3dVector(points4)    
point_cloud4.paint_uniform_color([0,191/255,1])
#%% show crystal structure with o3d

points1=Al_t[:,0:3]
point_cloud1 = o3d.geometry.PointCloud()
point_cloud1.points =o3d.utility.Vector3dVector(points1)    
point_cloud1.paint_uniform_color([1,0.8314,0])
points2=Cu_t[:,0:3]
point_cloud2 = o3d.geometry.PointCloud()
point_cloud2.points =o3d.utility.Vector3dVector(points2)    
point_cloud2.paint_uniform_color([1,0/255,0/255])
# points3=atom_Mg[:,0:3]
# point_cloud3 = o3d.geometry.PointCloud()
# point_cloud3.points =o3d.utility.Vector3dVector(points3)    
# point_cloud3.paint_uniform_color([1,0,0])


img=o3d.pybind.visualization.draw_geometries([point_cloud2,point_cloud6])
# img=o3d.pybind.visualization.draw_geometries([point_cloud1,point_cloud2])
img=o3d.pybind.visualization.draw_geometries([point_cloud6,point_cloud4,point_cloud2])

#%%
import sys
sys.exit()
# %% show by plt
import matplotlib.pyplot as plt
plt.hist(data[:,3],bins=5)
plt.hist(data[:,4],bins=2)
# %% visualization for prediction
# k='ex4'
# p_label=p_label[mark_z&mark_x&mark_y]
# p_label=p_label[mark_z]
# p_label=np.load(f'prediction_2/np0_0.npy')
data=np.hstack((data[:,:-1],p_label.reshape(len(p_label),1)))
atom_Al,atom_Cu=data[(data[:,3]==1)],data[(data[:,3]==2)]
# Cu_p=atom_Cu[atom_Cu[:,-1]==classes]
# Al_p=atom_Al[atom_Al[:,-1]==classes]
Cu_p=atom_Cu[atom_Cu[:,-1]==1]
Al_p=atom_Al[atom_Al[:,-1]==1]
# Mg_p=atom_Mg[atom_Mg[:,-1]==1]
points5=Cu_p[:,0:3]
point_cloud5 = o3d.geometry.PointCloud()
point_cloud5.points =o3d.utility.Vector3dVector(points5)    
point_cloud5.paint_uniform_color([255/255,165/255,0/255])
# img=o3d.pybind.visualization.draw_geometries([point_cloud5,point_cloud2])
points7=Al_p[:,0:3]
point_cloud7 = o3d.geometry.PointCloud()
point_cloud7.points =o3d.utility.Vector3dVector(points7)    
point_cloud7.paint_uniform_color([160/255,32/255,240/255])
# points8=Mg_p[:,0:3]
# point_cloud8 = o3d.geometry.PointCloud()
# point_cloud8.points =o3d.utility.Vector3dVector(points8)    
# point_cloud8.paint_uniform_color([0,0.39,0])
img=o3d.pybind.visualization.draw_geometries([point_cloud7,point_cloud5,point_cloud4])
img=o3d.pybind.visualization.draw_geometries([point_cloud2,point_cloud1])
img=o3d.pybind.visualization.draw_geometries([point_cloud5,point_cloud7])
# r_o=(len(Al_p)+len(Li_p))/(len(atom_Al)+len(atom_Li))
# print(r_o)
#%%
import sys
sys.exit()
#%% save data to csv for AP
data_all = data[:,:-1]
data_order = data_all[data[:,-1]==1]
data_all[:,:-1]*=0.405
data_order[:,:-1]*=0.405
import pandas as pd
df_all = pd.DataFrame(data_all)
df_all.to_csv('data/all_1.csv',index=False,header=False)
df_order = pd.DataFrame(data_order)
df_order.to_csv('data/orderd_1.csv',index=False,header=False)
#%%
# dt1=data[:,:-1]
# mark=dt1[:,3]==0
# dt1[:,3][mark]=27
# dt1[:,3][dt1[:,3]==1]=7
# dt1[:,3][dt1[:,3]==2]=12
# dt=np.concatenate((atom_Al,atom_Cu),axis=0)
dt = data[data[:,-1]==0]
dt = Cu_p
dt=dt[:,:-1]
dt[:,3][dt[:,3]==1]=27
dt[:,3][dt[:,3]==2]=64
dt[:,0]*=0.405
dt[:,1]*=0.405
dt[:,2]*=0.405
import pandas as pd
df=pd.DataFrame(dt)
df.to_csv('r2-cv.csv',index=False,header=False)

# %% DBSCAN
# import open3d as o3d
# import numpy as np
import matplotlib.pyplot as plt

print("->正在加载点云... ")
pcd = point_cloud5    # Cu predicted
# pcd = point_cloud6    # Cu all


print("->正在DBSCAN聚类...")
# eps = 2.5         # 同一聚类中最大点间距
eps = 0.29/0.405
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
# o3d.visualization.draw_geometries([pcd])
# pred = colors[labels >= 0]
# pcd = pred
# pcd.colors = o3d.utility.Vector3dVector(pred[:, :3])
# o3d.visualization.draw_geometries([pcd])

# Label extraction for Cu map
# label_extraction = (labels != -1)
# np.save(f'prediction(Cu map)/{k}_small.npy', label_extraction)
# %% Shape analysis by PCA
# Also Counts distribution
from sklearn.decomposition import PCA
import math
import pandas as pd
from collections import Counter

# name = 'r1(45min) + AtomNet'
name = 'ex(2h) + AtomNet'
Cu_p = Cu_p
# Cu_p = atom_Cu
# Cu_p = pd.read_csv('Cu_ordered.csv')
shape_stat = []
for i in range(0, max_label+1):
    data = Cu_p[labels == i]
    data = data[:, :3]

    pca = PCA()
    pca.fit(data)
    eigenvalues = pca.explained_variance_
    try:
        ld1, ld2, ld3 = eigenvalues[0], eigenvalues[1], eigenvalues[2]
    except:
        continue
    # s1 = math.sqrt(5/2 * abs(ld2 + ld3 - ld1))
    # s2 = math.sqrt(5/2 * abs(ld1 + ld3 - ld2))
    # s3 = math.sqrt(5/2 * abs(ld2 + ld1 - ld3))
    # s = [s1, s2, s3]
    s = [ld1, ld2, ld3]
    s.sort()
    flatness = s[0] / s[1]
    wid_len_ratio = s[1] / s[2]
    num = len(data)
    shape_stat.append([flatness, wid_len_ratio, num])

shape_stat = np.array(shape_stat)
plt.figure(dpi=300, figsize=(5, 5))
plt.scatter(shape_stat[:, 0], shape_stat[:, 1], 
            marker='.', 
            s=5 * shape_stat[:, 2],
            # c=plt.get_cmap('tab20b')(range(len(shape_stat)))
            # c=np.random.rand(len(shape_stat),3)
            c='skyblue'
            )
plt.plot((0.5, 0.5), (0, 1), linestyle='--', alpha=0.1, color='blue')
plt.plot((0, 1), (0.5, 0.5), linestyle='--', alpha=0.1, color='blue')
plt.text(0.2, 0.8, 'Plate', fontsize=12, color='blue', alpha=0.2)
plt.text(0.2, 0.2, 'Lath', fontsize=12, color='blue', alpha=0.2)
plt.text(0.7, 0.8, 'Sphere', fontsize=12, color='blue', alpha=0.2)
plt.text(0.7, 0.2, 'Rod', fontsize=12, color='blue', alpha=0.2)
# plt.colorbar()
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel('Oblateness', fontsize=12)
plt.ylabel('Aspect ratio', fontsize=12)
plt.title(f'Shape distribution of {name}')
plt.savefig(f'img/Shape distribution of {name}')

# plt.clf()
plt.figure(dpi=300, figsize=(7, 5))
counts = list(shape_stat[:, 2])
counts.sort()
stat = Counter(counts)
stat_key, stat_value = list(stat.keys()), list(stat.values())
plt.bar(stat_key, stat_value, color='orange', alpha=0.8)
stat = np.array((stat_key, stat_value)).T

np.save(f'img/Stat of {name}.npy', stat)

plt.xlabel('Number of atoms', fontsize=12)
plt.ylabel('Counts', fontsize=12)
# plt.xlim(2, 30)
# plt.ylim(0, 100)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
# plt.yscale('log')
# plt.xscale('log')
plt.title(f'Counts distribution of {name}')
plt.savefig(f'img/Counts distribution of {name}')
# %% Draw box
xyz = np.asarray(pcd.points)

vis = o3d.visualization.Visualizer()
vis.create_window()

for i,label in enumerate(np.unique(labels)):
    if label==-1:
        continue
    else:
        idx=np.where(labels==label,True,False)

        xyz_building = o3d.geometry.PointCloud()
        xyz_building.points=o3d.utility.Vector3dVector(xyz[idx])

        vis.add_geometry(xyz_building)

        bbox = xyz_building.get_axis_aligned_bounding_box()
        # bbox = xyz_building.get_oriented_bounding_box()
        bbox.color=(0,0,0)
        vis.add_geometry(bbox)

        vis.poll_events()
        vis.update_renderer()
# o3d.visualization.draw_geometries([pcd])
vis.run()
vis.destroy_window()
# %% Draw counts
plt.figure(dpi=300, figsize=(7, 5))
stat1 = np.load('img/Stat of ex(30min) + AtomNet.npy')
stat2 = np.load('img/Stat of ex(45min) + AtomNet.npy')
stat3 = np.load('img/Stat of ex(60min) + AtomNet.npy')
stat4 = np.load('img/Stat of ex(2h) + AtomNet.npy')



def stat_round(stat, end=200):
    new_stat = np.zeros((int(end/10), 1))
    for i in range(0, int(end/10)-1):
        mask1 = stat[:, 0] <= (i*10 + 15)
        mask2 = stat[:, 0] > (i*10 + 5)
        new_stat[i] = sum(stat[:, 1][mask1 & mask2])
    i = int(end/10)-1
    mask2 = stat[:, 0] > (i*10 + 5)
    new_stat[i] = sum(stat[:, 1][mask2])
    return new_stat


stat1 = stat_round(stat1, 200)
x = np.array(range(10, 210, 10)) - 3
y = stat1.reshape(len(stat1, ))
plt.bar(x, y, width=2,
        color='red', alpha=0.5, label='30min')
stat2 = stat_round(stat2, 200)
x = np.array(range(10, 210, 10)) - 1
y = stat2.reshape(len(stat2, ))
plt.bar(x, y, width=2,
        color='orange', alpha=0.5, label='45min')
stat3 = stat_round(stat3, 200)
x = np.array(range(10, 210, 10)) + 1
y = stat3.reshape(len(stat3, ))
plt.bar(x, y, width=2,
        color='green', alpha=0.5, label='60min')
stat4 = stat_round(stat4, 200)
x = np.array(range(10, 210, 10)) + 3
y = stat4.reshape(len(stat4, ))
plt.bar(x, y, width=2,
        color='blue', alpha=0.5, label='120min')
print(sum(stat1), sum(stat2), sum(stat3), sum(stat4))
# stat1 = stat_round(stat1, 200)
# x = np.array(range(10, 210, 10)) - 2
# y = stat1.reshape(len(stat1, ))
# plt.bar(x, y, width=4,
#         # color='gold', alpha=0.7,
#         # color='green', alpha=1,
#         # edgecolor='#228B22',
#         color='#A2FE49', alpha=1,
#         label='Original')
# stat2 = stat_round(stat2, 200)
# x = np.array(range(10, 210, 10)) + 2
# y = stat2.reshape(len(stat2, ))
# plt.bar(x, y, width=4,
#         color='grey', alpha=0.5, label='Random')


# plt.bar(stat1[:, 0]-0.2, stat1[:, 1], width=0.4,
#         # color='gold', alpha=0.7,
#         # color='green', alpha=1,
#         # edgecolor='#228B22',
#         color='#A2FE49', alpha=1,
#         label='Original')

# plt.bar(stat2[:, 0]+0.2, stat2[:, 1], width=0.4,
#         color='grey', alpha=0.5, label='Random')

plt.xlabel('Number of atoms', fontsize=16)
plt.ylabel('Counts', fontsize=16)
# plt.xlim(0, 10)
# plt.ylim(0, 100)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.yscale('log')
# plt.xscale('log')
plt.legend(fontsize=16)
# plt.title('Count distribution: 30min + Cu map', fontsize=16)
# plt.savefig('img/Counts distribution of 30min + Cu map')
plt.title('Count distribution of all', fontsize=16)
plt.savefig('img/Counts distribution of all')

# %% DBSCAN without noise
data=np.hstack((data[:,:-1],p_label.reshape(len(p_label),1)))
atom_Al,atom_Cu=data[(data[:,3]==1)],data[(data[:,3]==2)]

Cu_p=atom_Cu[atom_Cu[:,-1]==1] # Cu_p
# Cu_p = atom_Cu # Cu all

points = Cu_p[labels != -1]
points = points[:,0:3]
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
# %% PLT
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def display_plt(title=None, rotation=None):

    fig, ax = plt.subplots(subplot_kw={"projection": "3d"}, figsize=(16, 16))
    # plt.axis('off')

    # s=5
    s=80

    # plt.gca().set_box_aspect((48.278, 49.137, 300.890)) # 60min
    # plt.gca().set_box_aspect((49.378, 49.381, 308.626)) # 45min
    plt.gca().set_box_aspect((1, 1, 1)) # easy simulation

    points = clear_points
    
    xs, ys, zs = points[:,0], points[:,1], points[:,2]
    
    # xs, ys, zs = xs, -zs, ys
    # plt.gca().set_box_aspect((48.278, 300.890, 49.137)) # 60min after rotate
    
    # mask = (zs>-340)&(zs<=-290)
    # plt.gca().set_box_aspect((48.278, 49.137, 40))
    # plt.gca().set_box_aspect((49.378, 49.381, 50)) # 45min
    # xs, ys, zs = xs[mask], ys[mask], zs[mask]
    # label = labels[mask]
    
    label = labels
    
    ax.scatter(xs, ys, zs,
                # color='blue',
                s=s,
                alpha=0.5,
                cmap='prism',
                c=label,
                )
    
    points = atom_Cu
    xs ,ys ,zs = points[:,0], points[:,1], points[:,2]
    ax.scatter(xs, ys, zs,
                # color='blue',
                s=s,
                alpha=0.1,
                # cmap='prism',
                c='gold',
                )


    # span_x = xs.max()-xs.min()
    # span_y = ys.max()-ys.min()
    # span_z = zs.max()-zs.min()
    # plt.gca().set_box_aspect((span_x, span_y, span_z))

    # plt.show()
    # plt.title(f'{title}')
    ax.view_init(elev=0, azim=0)

    def rotate(angle):
        ax.view_init(elev=0, azim=angle)

    if rotation is not None:
        # anim = animation.FuncAnimation(fig, rotate, frames=range(0, 360, 10))
        # anim = animation.FuncAnimation(fig, rotate, frames=range(0, 360, 5))
        anim = animation.FuncAnimation(fig, rotate, frames=range(0, 1, 1))
        anim.save(f'{title}.gif', writer='imagemagick', fps=300)

display_plt('sim_05', None)

# %% mayavi
# from mayavi import mlab

# x, y, z, value = np.random.random((4, 40))	# 随机生成x,y,z坐标，以及小球的值
# # x, y, z = points[:, 0], points[:, 1], points[:, 2]
# # value = colors[:, 3]
# mlab.figure(bgcolor=(1, 1, 1))
# mlab.points3d(x, y, z, value)		# mode默认是小球体
# mlab.show()

# %% Projection
import matplotlib.pyplot as plt
# data = atom_Al
plt.scatter(data[:, 0], data[:, 2])
# data_norm = data[:, :3]
# mean = np.mean(data_norm, axis=0)
# data_norm = data_norm - np.tile(mean, len(data)).reshape((len(data), 3))
# plt.scatter(data_norm[:, 0], data_norm[:, 2])

# %% Plot NN
import matplotlib.pyplot as plt
import numpy as np


infor_64 = np.load('information/val_AUCfeature64.npy')
infor_32 = np.load('information/val_AUCfeature32.npy')
infor_128 = np.load('information/val_AUCfeature128.npy')
infor_16 = np.load('information/val_AUCfeature16.npy')
# infor_8 = np.load('information/val_AUCfeature8.npy')
# infor_256 = np.load('information/val_AUCfeature256.npy')
# infor_128 = np.load('information/val_AUCfeature128.npy')
# infor_16 = np.load('information/val_AUCfeature16.npy')
# infor_16 = np.load('information/accfeature16.npy')
plt.figure(dpi=300)
# plt.plot(range(len(infor_8)), infor_8, color='grey', label='8')
plt.plot(range(len(infor_16)), infor_16, color=	'orange', label='16')
plt.plot(range(len(infor_32)), infor_32, color='blue', label='32')
plt.plot(range(len(infor_64)), infor_64, color='red', label='64')
plt.plot(range(len(infor_128)), infor_128, color='purple', label='128')
# plt.plot(range(len(infor_256)), infor_256, color='green', label='256')

# plt.plot(range(len(infor_32_2)), infor_32_2, color='blue', label='32')
# plt.plot(range(len(infor_64_2)), infor_64_2, color='red', label='64')
plt.title('Performances on different number of neighbors')
plt.xlabel('Epochs')
plt.ylabel('Validation AUC')
plt.xlim(-1, 8)
plt.legend()
plt.show()

# %% Plot distribution
import matplotlib.pyplot as plt

data_z = data[:, 2]
data_z -= min(data_z)
data_z = data_z[(data_z < 2.6) & (data_z > 0)]
# data_z = new_z
i = 0
y = sum(abs(np.sin((data_z-0.005*i)*2*np.pi)))
print(y)
plt.figure(dpi=300, figsize=(8, 3))
plt.hist(x=data_z, bins=150)
# plt.title('Original Z distribution')
# plt.show()

# plt.figure(dpi=300, figsize=(8, 3))
x = np.linspace(0, 2.5, 500)
plt.plot(x, 20*abs(np.sin((x-0.005*i)*2*np.pi)), color='tomato')
# plt.title('abs(sin(2πx))')
plt.show()

# %% Z normalization using sin(x)
# length = 1
# separation = length / 0.01
# y = abs(sin((x-0.01*i)*pi)))
data_z = data[:, 2]
data_z -= min(data_z)
value = []
for i in range(100):
    y = sum(abs(np.sin((data_z-0.005*i)*2*np.pi)))
    value.append(y)
num_max = np.argmax(value)
# print(num_max)
# print(value[num_max])

data_z -= 0.005*num_max
new_z = np.floor(data_z*2)/2 + 0.25
data[:, 2] = new_z

# data_z = new_z
# data_z = data_z[(data_z < 2.6) & (data_z > 0)]
# i = 0
# y = sum(abs(np.sin((data_z-0.005*i)*2*np.pi)))
# print(y)
# plt.figure(dpi=300, figsize=(8, 3))
# plt.hist(x=data_z, bins=150)
# plt.title('Corrected Z distribution')
# plt.xlim(-0.1, 2.6)
# plt.show()
# %% Demonstrate it!
atom_Al,atom_Cu=data[(data[:,3]==1)],data[(data[:,3]==2)] 
Cu_t=atom_Cu[atom_Cu[:,-1]==1]
Al_t=atom_Al[atom_Al[:,-1]==1]
points6=atom_Cu[:,0:3]
point_cloud6 = o3d.geometry.PointCloud()
point_cloud6.points =o3d.utility.Vector3dVector(points6)    
point_cloud6.paint_uniform_color([0,1,0])
points4=atom_Al[:,0:3]
point_cloud4 = o3d.geometry.PointCloud()
point_cloud4.points =o3d.utility.Vector3dVector(points4)    
point_cloud4.paint_uniform_color([0,191/255,1])

data=np.hstack((data[:,:-1],p_label.reshape(len(p_label),1)))
atom_Al,atom_Cu=data[(data[:,3]==1)],data[(data[:,3]==2)]
Cu_p=atom_Cu[atom_Cu[:,-1]==1]
Al_p=atom_Al[atom_Al[:,-1]==1]
# Mg_p=atom_Mg[atom_Mg[:,-1]==1]
points5=Cu_p[:,0:3]
point_cloud5 = o3d.geometry.PointCloud()
point_cloud5.points =o3d.utility.Vector3dVector(points5)    
point_cloud5.paint_uniform_color([255/255,165/255,0/255])

img=o3d.pybind.visualization.draw_geometries([point_cloud5,point_cloud4])
img=o3d.pybind.visualization.draw_geometries([point_cloud5])
# %% Display by plt
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

data=np.concatenate((data,p_label),axis=1)
atom_Al,atom_Cu=data[(data[:,3]==1)],data[(data[:,3]==2)]

# Mg_p=atom_Mg[atom_Mg[:,-1]==1]

Cu_tr=atom_Cu[atom_Cu[:,-2]==0]
Al_tr=atom_Al[atom_Al[:,-2]==0]
# Mg_tr=atom_Mg[atom_Mg[:,-2]==0]

Cu_pr=atom_Cu[atom_Cu[:,-1]==0]
Al_pr=atom_Al[atom_Al[:,-1]==0]
Cu_p=atom_Cu[atom_Cu[:,-1]==1]

points = Cu_p[labels != -1]
# points = atom_Cu[labels != -1]
points = points[:,0:3]
Cu_p = points

fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
s=22
# s=10

# xs ,ys ,zs = Cu_pr[:,0] ,Cu_pr[:,1] ,Cu_pr[:,2]
# # ax.scatter(xs, ys, zs,color='lime',s=s, label='Li random')

# cmap = plt.get_cmap('viridis')
# norm = mcolors.Normalize(vmin=0, vmax=12)
# colors = [cmap(norm(i)) for i in zs]
# ax.scatter(xs, ys, zs,color='purple',s=s, label='Li random', alpha=0.5)

xs ,ys ,zs = Cu_p[:,0], Cu_p[:,1], Cu_p[:,2]
ax.scatter(xs, ys, zs,color='tomato',s=2*s)
# plt.gca().set_box_aspect((1, 1, 10))
# plt.xlim(-20, 20)
# plt.ylim(-20, 20)
# plt.zlim(-10, 30)
plt.axis('off')

np.random.shuffle(Al_pr)
Al_pr = Al_pr[:int(0.15*len(Al_pr))]
xs ,ys ,zs = Al_pr[:,0] ,Al_pr[:,1] ,Al_pr[:,2]
ax.scatter(xs, ys, zs,color='skyblue',s=s, alpha=0.1)
# xs ,ys ,zs = Cu_pr[:,0] ,Cu_pr[:,1] ,Cu_pr[:,2]
# ax.scatter(xs, ys, zs,color='skyblue',s=s, alpha=0.1)
# plt.axis('off')