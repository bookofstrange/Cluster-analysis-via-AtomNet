# -*- coding: utf-8 -*-
"""
Created on Tue Feb 21 09:12:12 2023

@author: JiWei Yu
"""

import pandas as pd
import numpy as np

#%% 
# df=pd.read_csv('91646_110.csv')
# data=np.array(df)
df=pd.read_csv('91242_100_AlCu_60mins.csv')
data=np.array(df)
# data = np.concatenate((data1, data2), axis=0)

x=range(0,len(data))
r_max=data.max(axis=0)
r_min=data.min(axis=0)
# import matplotlib.pyplot as plt
# y=data[:,-1]
# y=np.sort(y)
# plt.scatter(x,y)
# plt.show()

# add some constrains
# mark_z=(-80<data[:,2])&(data[:,2]<-60)
# mark_x=(-0<data[:,0])&(data[:,0]<20)
# mark_y=(-5<data[:,1])&(data[:,1]<5)

# mark_z=(-60<data[:,2])&(data[:,2]<-40)
# mark_x=(-5<data[:,0])&(data[:,0]<5)
# mark_y=(-5<data[:,1])&(data[:,1]<5)

mark_z=(-30<data[:,2])&(data[:,2]<-10)
# mark_x=(-8<data[:,0])&(data[:,0]<8)
# mark_y=(-8<data[:,1])&(data[:,1]<8)
# data=data[mark_z & mark_x & mark_y]
# data=data[mark_z]
#%% read rrng
pcd=data[:,0:3]
mask_Al = ((13.377<data[:,-1])&(data[:,-1]<14.767))|((26.650<data[:,-1])&(data[:,-1]<29.613))|(
(8.830<data[:,-1])&(data[:,-1]<9.344))
mask_Cu = ((62.639<data[:,-1])&(data[:,-1]<65.988))|((31.189<data[:,-1])&(data[:,-1]<33.052))


pcd_Al=pcd[mask_Al]
pcd_Cu=pcd[mask_Cu]
atom_num = len(pcd_Cu)  + len(pcd_Al) 
remian = atom_num / len(pcd)

r_Al=len(pcd_Al)/atom_num
r_Cu=len(pcd_Cu)/atom_num

# r_Al=1-r_Li-r_Mg
#%%
import open3d as o3d
points1=pcd_Al
point_cloud1 = o3d.geometry.PointCloud()
point_cloud1.points =o3d.utility.Vector3dVector(points1)    
point_cloud1.paint_uniform_color([0,0,1])
# point_cloud1.paint_uniform_color([1,0.8314,0])
points2=pcd_Cu
point_cloud2 = o3d.geometry.PointCloud()
point_cloud2.points =o3d.utility.Vector3dVector(points2)    
point_cloud2.paint_uniform_color([1,0.5,0])
# point_cloud2.paint_uniform_color([1,0,1])   
img=o3d.pybind.visualization.draw_geometries([point_cloud2])
img=o3d.pybind.visualization.draw_geometries([point_cloud2, point_cloud1])
#%%
# import matplotlib.pyplot as plt
# plt.scatter(pcd_Al[:,0],pcd_Al[:,1])
#%%
import sys
sys.exit()
# %% slice data into pieces for acceleration

df=pd.read_csv('91242_100_AlCu_60mins.csv')
for i in range(0, 50):
    data=np.array(df)
    mark_z=((-220+i*2.5)<=data[:,2])&(data[:,2]<(-217.5+i*2.5))
    # mark_r=((data[:,0]**2+data[:,1]**2) < 7**2)
    data=data[mark_z]
    pcd=data[:,0:3]
    mask_Al = ((13.377<data[:,-1])&(data[:,-1]<14.767))|((26.650<data[:,-1])&(data[:,-1]<29.613))|(
    (8.830<data[:,-1])&(data[:,-1]<9.344))
    mask_Cu = ((62.639<data[:,-1])&(data[:,-1]<65.988))|((31.189<data[:,-1])&(data[:,-1]<33.052))
    pcd_Al=pcd[mask_Al]
    pcd_Cu=pcd[mask_Cu]
    pcd_Al/=0.405
    pcd_Cu/=0.405
    # pcd_Ag/=0.39
    data_Al=np.concatenate((pcd_Al,np.ones((len(pcd_Al),1))),axis=-1)
    data_Cu=np.concatenate((pcd_Cu,np.ones((len(pcd_Cu),1))*2),axis=-1)
    data=np.concatenate((data_Al,data_Cu),axis=0)
    data=np.concatenate((data,np.zeros((len(data),1))),axis=1)
    np.save(f'noise/ex(45min)_{i}',data)
    dt1, dt2, dt3 = data.copy(), data.copy(), data.copy()
    dt4, dt5, dt6 = data.copy(), data.copy(), data.copy()
    np.random.shuffle(dt1[:,3])
    np.save(f'noise/r1(45min)_{i}',dt1)
    np.random.shuffle(dt2[:,3])
    np.save(f'noise/r2(45min)_{i}',dt2)
    np.random.shuffle(dt3[:,3])
    np.save(f'noise/r3(45min)_{i}',dt3)
    np.random.shuffle(dt4[:,3])
    np.save(f'noise/r4(45min)_{i}',dt2)
    np.random.shuffle(dt5[:,3])
    np.save(f'noise/r5(45min)_{i}',dt3)
