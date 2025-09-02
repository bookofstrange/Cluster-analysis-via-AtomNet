# -*- coding: utf-8 -*-
"""
Created on Tue Mar 25 14:19:31 2025

@author: JiWei Yu
"""

import numpy as np
import random
import open3d as o3d

# %% Genenrate a perfect fcc matrix and set some parameters


# Lattice parameter is 1 by default
# k0 = 24  # r=7.5
k0 = 30
data0 = [[i, j, k] for i in range(-k0, k0+1)
         for j in range(-k0, k0+1) for k in range(-k0, k0+1)]
data1 = [[i+0.5, j+0.5, k] for i in range(-k0, k0)
         for j in range(-k0, k0) for k in range(-k0, k0+1)]
data2 = [[i+0.5, j, k+0.5] for i in range(-k0, k0)
         for j in range(-k0, k0+1) for k in range(-k0, k0)]
data3 = [[i, j+0.5, k+0.5] for i in range(-k0, k0+1)
         for j in range(-k0, k0) for k in range(-k0, k0)]
data_base = np.concatenate((data0, data1, data2, data3))
total_num = len(data_base)

# set atom ratio in matrix
r_Cu = 0.0173 # SSS
# r_Cu = 0.0 # better view
r_Al = 1 - r_Cu
num_Cu = int(total_num*r_Cu)
num_Al = total_num - num_Cu


# Add element type into perfect FCC
def fcc(data=data_base):
    # Assign ratio
    np.random.shuffle(data)
    atom_Al = data[0:num_Al]
    atom_Cu = data[num_Al:]

    # Add atom type
    data_Al = np.concatenate((atom_Al, np.ones((num_Al, 1))*10), axis=-1)
    data_Cu = np.concatenate((atom_Cu, np.ones((num_Cu, 1))*11), axis=-1)
    data = np.concatenate((data_Al, data_Cu), axis=0)

    # Add matrix label (matrix: 0)
    # data = np.concatenate((data, np.zeros((len(data), 1))), axis=1)
    
    return data


data = fcc()
data[:, 0:3] *= 0.404


def APT_shape(data=data, radius=2.5, ball=2.5):
    data_raw = data
    mask = (data_raw[:, 0]**2 + data_raw[:, 1]**2) <=radius**2
    data_raw = data_raw[mask]

    mask_2 = (data_raw[:, 2]<ball) | ((
        data_raw[:, 0]**2 + data_raw[:, 1]**2 + (data_raw[:, 2]-ball)**2)<=radius**2)

    data_new = data_raw[mask_2]
    print('Z span: from', min(data_new[:, 2]),'to', max(data_new[:, 2]))
    print('diameter:', radius*2)

    return data_new


def add_GP1(data, s=(0, 0, 1), q=(0, 0, 0), h=3, r=3,
               ratio=1):
    data_new = data
    x,y,z = data_new[:,0],data_new[:,1],data_new[:,2]
    l,m,n = s[0],s[1],s[2]
    x0,y0,z0 = q[0],q[1],q[2]

    data_1 = data_new[((x-x0)**2+(y-y0)**2+(z-z0)**2-r**2<(l*(x-x0)+m*(y-y0)+n*(z-z0))/(l**2+m**2+n**2))&
                  ((-h/2<l*(x-x0)+m*(y-y0)+n*(z-z0))&(l*(x-x0)+m*(y-y0)+n*(z-z0)<h/2))]
    data_2 = data_new[((x-x0)**2+(y-y0)**2+(z-z0)**2-r**2>=(l*(x-x0)+m*(y-y0)+n*(z-z0))/(l**2+m**2+n**2))|
                  ((-h/2>=l*(x-x0)+m*(y-y0)+n*(z-z0))|(l*(x-x0)+m*(y-y0)+n*(z-z0)>=h/2))]
    num_Cu = int(len(data_1)*ratio)
    np.random.shuffle(data_1)
    data_1[:num_Cu,-1] = 11
    # !!!!! Key parameter !!!!!!

    # if abs(s[2]) == 1:
    #     data_1[:, -1] = 1
    # else:
    #     data_1[:, -1] = 0

    data_new = np.concatenate((data_1,data_2))
    np.random.shuffle(data_new)
    return data_new


def vaccum_layer(data_raw=data, r1=2.5, r2=2.5, ball=2.5):
    mask_1 = (data_raw[:, 2] <= ball) & ((data_raw[:, 0]**2 + data_raw[:, 1]**2) > r1**2)
    mask_2 = (data_raw[:, 2] <= ball) & ((data_raw[:, 0]**2 + data_raw[:, 1]**2) <= r2**2)
    data_p1 = data_raw[mask_1 & mask_2]

    mask_3 = (data_raw[:, 2] > ball) & ((
        data_raw[:, 0]**2 + data_raw[:, 1]**2 + (data_raw[:, 2]-ball)**2)<= r2 **2) & ((
            data_raw[:, 0]**2 + data_raw[:, 1]**2 + (data_raw[:, 2]-ball)**2) > r1 **2)

    data_p2 = data_raw[mask_3]
    data_new = np.concatenate((data_p1, data_p2), axis=0)
    data_new[:, 3] = 0
    
    mask_4 = data_new[:, 2] < min(data_new[:, 2]) + 0.01
    data_new[:, 3][mask_4] = 2
    return data_new

# data_new = APT_shape(data, 0.404, 2.5, 2.5) # k=12
# data_new = APT_shape(data, 7.5, 2) # k=37
# data_0 = vaccum_layer(data, 7.5, 8.5, 2)
# data_new = add_GP1(data_new, (0, 0, 1), (0, 0, 5), 0.2, 2.5, 1)
# data_new = add_GP1(data_new, (1, 0, 0), (0, 0, -3.5), 0.2, 2.5, 1)
# data_new = add_GP1(data_new, (0, 0, 1), (3.5, 3.5, -2), 0.2, 2.5, 1)
# data_new = add_GP1(data_new, (1, 0, 0), (-3, -3, 2), 0.2, 2.5, 1)

data_new = APT_shape(data, 10, 0)
data_0 = vaccum_layer(data, 10, 10.5, 0)


# for aggregate-growth

# 0 0 7 / 1
r0 = 2
data_new = add_GP1(data_new, (0, 0, 1),
                    (np.sin(np.pi*2/3)*r0, np.cos(np.pi*2/3)*r0, 7), 0.2, 1, 1)
data_new = add_GP1(data_new, (0, 0, 1),
                    (np.sin(np.pi*4/3)*r0, np.cos(np.pi*4/3)*r0, 7), 0.2, 1, 1)
data_new = add_GP1(data_new, (0, 0, 1),
                    (np.sin(np.pi*6/3)*r0, np.cos(np.pi*6/3)*r0, 7), 0.2, 1, 1)

# 0 0 -1 / 2
r0 = 2.5
data_new = add_GP1(data_new, (0, 0, 1),
                    (0, 0, -1), 0.2, 2.5, 1)

# 6 0 3 / 1
data_new = add_GP1(data_new, (1, 0, 0),
                    (6, np.cos(np.pi*2/4)*r0, np.sin(np.pi*2/4)*r0 + 3), 0.2, 1, 1)
data_new = add_GP1(data_new, (1, 0, 0),
                    (6, np.cos(np.pi*4/4)*r0, np.sin(np.pi*4/4)*r0 + 3), 0.2, 1, 1)
data_new = add_GP1(data_new, (1, 0, 0),
                    (6, np.cos(np.pi*6/4)*r0, np.sin(np.pi*6/4)*r0 + 3), 0.2, 1, 1)
data_new = add_GP1(data_new, (1, 0, 0),
                    (6, np.cos(np.pi*8/4)*r0, np.sin(np.pi*8/4)*r0 + 3), 0.2, 1, 1)

# 6 0 -5 / 2
data_new = add_GP1(data_new, (1, 0, 0),
                    (6, 0, -5), 0.2, 2.5, 1)

# 0 5 3 / 1
r0 = 2.8
data_new = add_GP1(data_new, (0, 1, 0),
                    (np.cos(np.pi*2/5)*r0, 5, np.sin(np.pi*2/5)*r0 + 3), 0.2, 1, 1)
data_new = add_GP1(data_new, (0, 1, 0),
                    (np.cos(np.pi*4/5)*r0, 5, np.sin(np.pi*4/5)*r0 + 3), 0.2, 1, 1)
data_new = add_GP1(data_new, (0, 1, 0),
                    (np.cos(np.pi*6/5)*r0, 5, np.sin(np.pi*6/5)*r0 + 3), 0.2, 1, 1)
data_new = add_GP1(data_new, (0, 1, 0),
                    (np.cos(np.pi*8/5)*r0, 5, np.sin(np.pi*8/5)*r0 + 3), 0.2, 1, 1)
data_new = add_GP1(data_new, (0, 1, 0),
                    (np.cos(np.pi*10/5)*r0, 5, np.sin(np.pi*10/5)*r0 + 3), 0.2, 1, 1)

# 0 5 -5 / 2
data_new = add_GP1(data_new, (0, 1, 0),
                    (0, 5, -5), 0.2, 2.5, 1)

data_new = np.concatenate((data_new, data_0), axis=0)

data_new[:, 2] -= min(data_new[:, 2])

data_new[:, 0:3] *= 1e-9
#%%

atom_Al, atom_Cu = data_new[data_new[:, 3] == 10], data_new[data_new[:, 3] == 11]
atom_vaccum = data_new[data_new[:, 3] == 0]
atom_bottom = data_new[data_new[:, 3] == 2]

points1=atom_Al[:,0:3]
point_cloud1 = o3d.geometry.PointCloud()
point_cloud1.points =o3d.utility.Vector3dVector(points1)    
point_cloud1.paint_uniform_color([0.85,1,1])

points2=atom_Cu[:,0:3]
point_cloud2 = o3d.geometry.PointCloud()
point_cloud2.points =o3d.utility.Vector3dVector(points2)    
point_cloud2.paint_uniform_color([0.8,0.4,0])

points3=atom_vaccum[:,0:3]
point_cloud3 = o3d.geometry.PointCloud()
point_cloud3.points =o3d.utility.Vector3dVector(points3)    
point_cloud3.paint_uniform_color([0, 1, 0])

points4=atom_bottom[:,0:3]
point_cloud4 = o3d.geometry.PointCloud()
point_cloud4.points =o3d.utility.Vector3dVector(points4)    
point_cloud4.paint_uniform_color([1, 0, 0])


# img=o3d.pybind.visualization.draw_geometries(
#     [point_cloud1, point_cloud2, point_cloud3, point_cloud4])

img=o3d.pybind.visualization.draw_geometries(
    [point_cloud2, point_cloud2])

import sys
sys.exit()
# %%
matrix = data_new


# 打开文件以写入数据
with open('C:/Users/ASUS/Desktop/sample/test2.txt', 'w') as file:
    for row in matrix:
        # 格式化每行数据
        # row[3] = int(row[3])
        formatted_row = "{:.5e}\t{:.5e}\t{:.5e}\t{:d}".format(row[0], row[1], row[2], int(row[3]))
        # 写入格式化后的行并添加换行符
        file.write(formatted_row + '\n')
    

# np.savetxt('C:/Users/ASUS/Desktop/test.txt', matrix, delimiter='\t')


# %% read data
data_new = np.loadtxt('C:/Users/ASUS/Desktop/example.txt')

col_max = np.amax(data_new, axis=0)
col_min = np.amin(data_new, axis=0)

print(f"每列的最大值: {col_max}")
print(f"每列的最小值: {col_min}")

atom_0, atom_1 = data_new[data_new[:, 3] == 0], data_new[data_new[:, 3] == 1]
atom_2, atom_3 = data_new[data_new[:, 3] == 2], data_new[data_new[:, 3] == 3]
atom_10= data_new[data_new[:, 3] == 10]

points1=atom_0[:,0:3]
point_cloud1 = o3d.geometry.PointCloud()
point_cloud1.points =o3d.utility.Vector3dVector(points1)    
point_cloud1.paint_uniform_color([0.8,1,1])

points2=atom_10[:,0:3]
point_cloud2 = o3d.geometry.PointCloud()
point_cloud2.points =o3d.utility.Vector3dVector(points2)    
point_cloud2.paint_uniform_color([0.8,0.4,0])

points3=atom_2[:,0:3]
point_cloud3 = o3d.geometry.PointCloud()
point_cloud3.points =o3d.utility.Vector3dVector(points3)    
point_cloud3.paint_uniform_color([0, 1, 0])


img=o3d.pybind.visualization.draw_geometries([point_cloud1, point_cloud2, point_cloud3])



