# -*- coding: utf-8 -*-
"""
Created on Wed Apr  9 08:47:13 2025

@author: JiWei Yu
"""

import numpy as np
import random
import open3d as o3d
import matplotlib.pyplot as plt

# %% Genenrate a perfect fcc matrix and set some parameters


# Add element type into perfect FCC
def fcc(k0=10):
    # Lattice parameter is 1 by default
    k0 = k0
    data0 = [[i, j, k] for i in range(-k0, k0+1)
             for j in range(-k0, k0+1) for k in range(-k0, k0+1)]
    data1 = [[i+0.5, j+0.5, k] for i in range(-k0, k0)
             for j in range(-k0, k0) for k in range(-k0, k0+1)]
    data2 = [[i+0.5, j, k+0.5] for i in range(-k0, k0)
             for j in range(-k0, k0+1) for k in range(-k0, k0)]
    data3 = [[i, j+0.5, k+0.5] for i in range(-k0, k0+1)
             for j in range(-k0, k0) for k in range(-k0, k0)]
    data = np.concatenate((data0, data1, data2, data3))
    total_num = len(data)

    # set atom ratio in matrix
    r_Cu = 0.0173 # SSS
    # r_Cu = 0.0 # better view
    r_Al = 1 - r_Cu
    num_Cu = int(total_num*r_Cu)
    num_Al = total_num - num_Cu
    
    # Assign ratio
    np.random.shuffle(data)
    atom_Al = data[0:num_Al]
    atom_Cu = data[num_Al:]

    # Add atom type
    data_Al = np.concatenate((atom_Al, np.ones((num_Al, 1))*1), axis=-1)
    data_Cu = np.concatenate((atom_Cu, np.ones((num_Cu, 1))*2), axis=-1)
    data = np.concatenate((data_Al, data_Cu), axis=0)

    # Add matrix label (matrix: 0)
    data = np.concatenate((data, np.zeros((len(data), 1))), axis=1)
    
    return data


data = fcc(8)


def separate(data=data):
    mask = ((data[:, 0]**2 + data[:, 1]**2) <= 6**2) & (data[:, 2]==0)
    matrix = data[~mask]
    cluster = data[mask]
    cluster[:, 3] = 2
    cluster[:, 4] = 1
    return matrix, cluster


# matrix, cluster = separate(data)
# np.save('easy simulation/matrix.npy', matrix)
# np.save('easy simulation/cluster.npy', cluster)


def separate_v2(data=data, points=(0, 0, 0), r=2):
    x, y, z = points[0], points[1], points[2]
    mask = (((data[:, 0]-x)**2 + (data[:, 1]-y)**2) <= r**2) & (data[:, 2]==z)
    matrix = data[~mask]
    cluster = data[mask]
    cluster[:, 3] = 2
    cluster[:, 4] = 1
    return matrix, cluster


# r0 = 5.2 # G.P.1
r0 = 5.8 # G.P.2
r1 = 2.1
# matrix, cluster_1 = separate_v2(data, (np.sin(0)*r0, np.cos(0)*r0, 0), r1)
# matrix, cluster_2 = separate_v2(matrix, (np.sin(np.pi*1/3)*r0, np.cos(np.pi*1/3)*r0, 0), r1)
# matrix, cluster_3 = separate_v2(matrix, (np.sin(np.pi*2/3)*r0, np.cos(np.pi*2/3)*r0, 0), r1)
# matrix, cluster_4 = separate_v2(matrix, (np.sin(np.pi*3/3)*r0, np.cos(np.pi*3/3)*r0, 0), r1)
# matrix, cluster_5 = separate_v2(matrix, (np.sin(np.pi*4/3)*r0, np.cos(np.pi*4/3)*r0, 0), r1)
# matrix, cluster_6 = separate_v2(matrix, (np.sin(np.pi*5/3)*r0, np.cos(np.pi*5/3)*r0, 0), r1)

# cluster = np.vstack((cluster_1, cluster_2, cluster_3,
#                      cluster_4, cluster_5, cluster_6))

# G.P.2
matrix, cluster_1 = separate_v2(data, (np.sin(0)*r0, np.cos(0)*r0, 0), r1)
matrix, cluster_2 = separate_v2(matrix, (np.sin(np.pi*2/5)*r0, np.cos(np.pi*2/5)*r0, 0), r1)
matrix, cluster_3 = separate_v2(matrix, (np.sin(np.pi*4/5)*r0, np.cos(np.pi*4/5)*r0, 0), r1)
matrix, cluster_4 = separate_v2(matrix, (np.sin(np.pi*6/5)*r0, np.cos(np.pi*6/5)*r0, 0), r1)
matrix, cluster_5 = separate_v2(matrix, (np.sin(np.pi*8/5)*r0, np.cos(np.pi*8/5)*r0, 0), r1)
matrix, cluster_6 = separate_v2(matrix, (np.sin(np.pi*0)*r0, np.cos(np.pi*0)*r0, 2), r1)
matrix, cluster_7 = separate_v2(matrix, (np.sin(np.pi*2/5)*r0, np.cos(np.pi*2/5)*r0, 2), r1)
matrix, cluster_8 = separate_v2(matrix, (np.sin(np.pi*4/5)*r0, np.cos(np.pi*4/5)*r0, 2), r1)
matrix, cluster_9 = separate_v2(matrix, (np.sin(np.pi*6/5)*r0, np.cos(np.pi*6/5)*r0, 2), r1)
matrix, cluster_10 = separate_v2(matrix, (np.sin(np.pi*8/5)*r0, np.cos(np.pi*8/5)*r0, 2), r1)

cluster = np.vstack((cluster_1, cluster_2, cluster_3,cluster_4,
                     cluster_5, cluster_6, cluster_7, cluster_8,
                     cluster_9, cluster_10))

np.save('easy simulation/matrix3.npy', matrix)
np.save('easy simulation/cluster3.npy', cluster)
# %%
import random

# add detection efficiency and trajectory aberration
def noise(atom,noise=0,noise_z=0,missing=0,t=1):
    '''
    trajectory aberration:
        noise = noise_xy, bigger than noise z
        value of noise = std of normal distribution
    detection efficiency:
        missing is an uniform distribution to drop atoms
        t is the limit of n-std
    '''
    flux=np.random.normal(0,noise,((atom.shape[0],3)))
    flux_z=np.random.normal(0,noise_z,((atom.shape[0],3)))

    mark4=(flux[:,0]>t*noise)|(flux[:,0]<-t*noise)
    mark5=(flux[:,1]>t*noise)|(flux[:,1]<-t*noise)
    mark6=(flux[:,2]>t*noise_z)|(flux[:,2]<-t*noise_z)
    flux[mark4,0]=np.random.uniform(-t*noise,t*noise)
    flux[mark5,1]=np.random.uniform(-t*noise,t*noise)
    flux_z[mark6,2]=np.random.uniform(-t*noise_z,t*noise_z)
    atom[:,0]+=flux[:,0]
    atom[:,1]+=flux[:,1]
    atom[:,2]+=flux_z[:,2]
    k5=int(missing*len(atom))
    np.random.shuffle(atom)
    atom=atom[k5:]
    return atom


matrix = np.load('easy simulation/matrix3.npy')
cluster = np.load('easy simulation/cluster3.npy')

# cluster_15=noise(cluster,1.5,1.5,0.5,3)
# np.save('easy simulation/cluster3_15',cluster_15)

# matrix_05=noise(matrix, 0.5, 0.5, 0.5, 3)
# np.save('easy simulation/matrix3_05',matrix_05)

# cluster_05=noise(cluster, 0.5, 0.5, 0.5, 3)
# np.save('easy simulation/cluster3_05',cluster_05)

# cluster_20=noise(cluster,2,2,0.5,3)
# np.save('easy simulation/cluster3_20',cluster_20)

# cluster_10=noise(cluster,1,1,0.5,3)
# np.save('easy simulation/cluster3_10',cluster_10)

# cluster_08=noise(cluster,0.8,0.8,0.5,3)
# np.save('easy simulation/cluster3_08',cluster_08)

# cluster_02=noise(cluster,0.2,0.2,0.5,3)
# np.save('easy simulation/cluster3_02',cluster_02)
# %% show
fig, ax = plt.subplots(subplot_kw={"projection": "3d"}, figsize=(16,16))
# s=22
s=80

title = 'o_sim_05'
matrix = np.load('easy simulation/matrix_05.npy')
cluster = np.load('easy simulation/cluster_05.npy')

# Al
# atom_Al = matrix[matrix[:, 3]==1]
# ax.scatter(atom_Al[:, 0], atom_Al[:, 1], atom_Al[:, 2],
#             color='skyblue',s=0.2*s, label='Al', alpha=0.1)

# Cu in the matrix
# atom_Cu = matrix[matrix[:, 3]==2]
# ax.scatter(atom_Cu[:, 0], atom_Cu[:, 1], atom_Cu[:, 2],
#             color='gold',s=s, label='non-cluster Cu', alpha=0.2)

# Cu in the cluster
atom_Cu = cluster[cluster[:, 3]==2]
ax.scatter(atom_Cu[:, 0], atom_Cu[:, 1], atom_Cu[:, 2],
            color='tomato',s=1*s, label='cluster Cu',
           # c='prism',s=1*s, label='cluster Cu'
           )

plt.gca().set_box_aspect((1, 1, 1))

# 设置 X、Y、Z 轴的刻度位置
a = np.array([-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10])
ax.set_xticks(a)
ax.set_yticks(a)
ax.set_zticks(a)

# 设置 X、Y、Z 轴的刻度标签
b = a*0.4
b = np.round(b, 1)
ax.set_xticklabels(b, fontsize=24)
ax.set_yticklabels(b, fontsize=24)
ax.set_zticklabels(b, fontsize=24)
# plt.axis('off')


ax.view_init(elev=0, azim=0)
plt.savefig(f'easy simulation/{title}_xy.png')

ax.view_init(elev=90, azim=0)
plt.savefig(f'easy simulation/{title}_z.png')

col_max = np.amax(atom_Cu, axis=0)*0.404
col_min = np.amin(atom_Cu, axis=0)*0.404

print(f"每列的最大值: {col_max}")
print(f"每列的最小值: {col_min}")
import sys
sys.exit()
# %% Prepare final data
file = 3

matrix = np.load(f'easy simulation/matrix{file}_05.npy')

cluster = np.load(f'easy simulation/cluster{file}_02.npy')
data = np.concatenate((matrix, cluster), axis=0)
np.save(f'noise/sim{file}_02.npy', data)

cluster = np.load(f'easy simulation/cluster{file}_05.npy')
data = np.concatenate((matrix, cluster), axis=0)
np.save(f'noise/sim{file}_05.npy', data)

cluster = np.load(f'easy simulation/cluster{file}_08.npy')
data = np.concatenate((matrix, cluster), axis=0)
np.save(f'noise/sim{file}_08.npy', data)

cluster = np.load(f'easy simulation/cluster{file}_10.npy')
data = np.concatenate((matrix, cluster), axis=0)
np.save(f'noise/sim{file}_10.npy', data)

cluster = np.load(f'easy simulation/cluster{file}_15.npy')
data = np.concatenate((matrix, cluster), axis=0)
np.save(f'noise/sim{file}_15.npy', data)

cluster = np.load(f'easy simulation/cluster{file}_20.npy')
data = np.concatenate((matrix, cluster), axis=0)
np.save(f'noise/sim{file}_20.npy', data)
