# -*- coding: utf-8 -*-
"""
Created on Sat Feb 25 14:02:02 2023

@author: JiWei Yu
"""

import numpy as np
import random

# %% Genenrate a perfect fcc matrix and set some parameters


# Lattice parameter is 1 by default
k0 = 5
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
r_Cu = 0.0173
r_Al = 1 - r_Cu
num_Cu = int(total_num*r_Cu)
num_Al = total_num - num_Cu
# %% Some functions


# Add element type into perfect FCC
def fcc(data=data_base):
    # Assign ratio
    np.random.shuffle(data)
    atom_Al = data[0:num_Al]
    atom_Cu = data[num_Al:]

    # Add atom type
    data_Al = np.concatenate((atom_Al, np.ones((num_Al, 1))), axis=-1)
    data_Cu = np.concatenate((atom_Cu, np.ones((num_Cu, 1))*2), axis=-1)
    data = np.concatenate((data_Al, data_Cu), axis=0)

    # Add matrix label (matrix: 0)
    data = np.concatenate((data, np.zeros((len(data), 1))), axis=1)
    return data


def theta1(k0=5, ro=(0, 0, 1)):
    # Some rotation functions borrowed from Internet
    def CW_rotate_X(angle, x, y, z):
        '''
        绕X轴正向旋转坐标计算
        INPUT --> 旋转角度, 原坐标
        '''
        angle = np.radians(angle) # 以弧度作为参数
        x = np.array(x)
        y = np.array(y)
        z = np.array(z)
        new_x = x
        new_y = y*np.cos(angle) + z*np.sin(angle)
        new_z = -(y*np.sin(angle)) + z*np.cos(angle)
        return new_x, new_y, new_z

    def CW_rotate_Y(angle, x, y, z):
        '''
        绕Y轴正向旋转坐标计算
        INPUT --> 旋转角度, 原坐标
        '''
        angle = np.radians(angle) # 以弧度作为参数
        x = np.array(x)
        y = np.array(y)
        z = np.array(z)
        new_x = x*np.cos(angle) - z*np.sin(angle)
        new_y = y
        new_z = x*np.sin(angle) + z*np.cos(angle)
        return new_x, new_y, new_z

    def CW_rotate_Z(angle, x, y, z):
        '''
        绕Z轴正向旋转坐标计算
        INPUT --> 旋转角度, 原坐标
        '''
        angle = np.radians(angle) # 以弧度作为参数
        x = np.array(x)
        y = np.array(y)
        z = np.array(z)
        new_x = x*np.cos(angle) + y*np.sin(angle)
        new_y = -(x*np.sin(angle)) + y*np.cos(angle)
        new_z = z
        return new_x, new_y, new_z

    def Crystal_rotation(data, angel_x, angel_y, angel_z):
        x, y, z = data[:, 0], data[:, 1], data[:, 2]
        x, y, z = CW_rotate_X(angel_x, x, y, z)
        x, y, z = CW_rotate_Y(angel_y, x, y, z)
        x, y, z = CW_rotate_Z(angel_z, x, y, z)
        data_rotate = np.vstack((x, y, z)).T
        return np.concatenate((data_rotate, data[:, 3:]), axis=-1)
    k0 = 5
    # Assign Al atoms
    data0 = [[i, j, k, 1] for i in range(-k0, k0+1)
             for j in range(-k0, k0+1) for k in range(-k0, k0+1)]
    data1 = [[i+0.5, j+0.5, k, 1] for i in range(-k0, k0)
             for j in range(-k0, k0) for k in range(-k0, k0+1)]
    # Assign Cu atoms
    # Notice that theta1 (Al2Cu) is asymmetrical, 6 variantions
    if random.choice((0, 1)) == 1:
        data2 = [[i+0.5, j, k+1.5, 2] for i in range(-k0, k0)
                 for j in range(-k0, k0+1) for k in range(-k0, k0, 2)]
        data3 = [[i, j+0.5, k+0.5, 2] for i in range(-k0, k0+1)
                 for j in range(-k0, k0) for k in range(-k0, k0, 2)]
    else:
        data2 = [[i+0.5, j, k+0.5, 2] for i in range(-k0, k0)
                 for j in range(-k0, k0+1) for k in range(-k0, k0, 2)]
        data3 = [[i, j+0.5, k+1.5, 2] for i in range(-k0, k0+1)
                 for j in range(-k0, k0) for k in range(-k0, k0, 2)]
    data_base = np.concatenate((data0, data1, data2, data3))
    data = np.concatenate((data_base, np.ones((len(data_base), 1))), axis=-1)

    # Rotate it to simulate x, y, z direction
    if abs(ro[0]) == 1:
        data = Crystal_rotation(data, angel_x=0,
                                angel_y=random.choice((-90, 90)), angel_z=0)
    elif abs(ro[1]) == 1:
        data = Crystal_rotation(data,
                                angel_x=random.choice((-90, 90)),
                                angel_y=0, angel_z=0)
    else:
        data = data
    return data

# %% Create domains


def add_theta2(data, s=(0, 0, 1), q=(0, 0, 0), h=3, r=3,
               ratio=random.uniform(0.8, 1), label=2):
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
    data_1[:num_Cu,-2] = 2
    # !!!!! Key parameter !!!!!!
    # data_1[:,-1] = label
    # if abs(s[2]) == 1:
    #     data_1[:, -1] = 1
    # else:
    #     data_1[:, -1] = 0
    
    data_1[:num_Cu,-1] = label
    data_new = np.concatenate((data_1,data_2))
    np.random.shuffle(data_new)
    return data_new


def add_theta1(matrix, precipitate,s=(0,0,1),q=(0,0,0),
                    h=3,r=3,label=1):
    l,m,n = s[0],s[1],s[2]
    x0,y0,z0 = q[0],q[1],q[2]
    
    data_new = precipitate
    x,y,z = data_new[:,0],data_new[:,1],data_new[:,2]
    data_1 = data_new[((x-x0)**2+(y-y0)**2+(z-z0)**2-r**2<(l*(x-x0)+m*(y-y0)+n*(z-z0))/(l**2+m**2+n**2))&
                  ((-h/2<l*(x-x0)+m*(y-y0)+n*(z-z0))&(l*(x-x0)+m*(y-y0)+n*(z-z0)<h/2))]
    
    data_new = matrix
    x,y,z = data_new[:,0],data_new[:,1],data_new[:,2]
    data_2 = data_new[((x-x0)**2+(y-y0)**2+(z-z0)**2-r**2>=(l*(x-x0)+m*(y-y0)+n*(z-z0))/(l**2+m**2+n**2))|
                  ((-h/2>=l*(x-x0)+m*(y-y0)+n*(z-z0))|(l*(x-x0)+m*(y-y0)+n*(z-z0)>=h/2))]

    data_3 = data_1[data_1[:,-2] == 2]
    data_4 = data_1[data_1[:,-2] != 2]
    data_4[:,-1] = 0
    data_new = np.concatenate((data_3,data_2,data_4))
    # data_1[:,-1] = label
    # data_new = np.concatenate((data_1,data_2))
    np.random.shuffle(data_new)
    return data_new

def random_orientation(ro='001'):
    # ro = random.choice(('001', '111'))
    if ro == '001':
        backup = np.array([[0,0,1],[0,1,0],[1,0,0]])
        symbol = random.choice((1,-1))
        return random.choice(backup)*symbol
    elif ro == '111':
        backup = np.array([[1,1,1],[1,1,-1],[1,-1,1],[-1,1,1]])
        symbol = random.choice((1,-1))
        return random.choice(backup)*symbol
    

# add detection efficiency and trajectory aberration
def noise(atom,noise=0,noise_z=0,missing=0,t=1):
    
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
#%% generate batched data
for i in range(0, 10):
    # Create fcc matrix randomly (step 1)
    data = fcc()

    # theta2
    # Number of single Cu layers
    num = random.randint(1, 3)
    # num = random.randint(3, 5)
    for k in range(num):
        s = random_orientation(ro='001')
        q = (random.uniform(-3, 3), random.uniform(-3, 3), random.uniform(-3, 3))
        # q = (random.uniform(-7, 7), random.uniform(-7, 7), random.uniform(-7, 7))
        data = add_theta2(data,
                          s=s,
                          q=q,
                          h=0.5,
                          r=2,
                          ratio=random.uniform(0.8, 1),
                          # ratio=random.uniform(0.5, 0.8),
                          label=1)
    # theta1
    # num = 0
    # for k in range(num):
    #     # s=random_orientation(ro=random.choice(('001', '111')))
    #     s = random_orientation(ro='001')
    #     precipitate = theta1(k0=k0,ro=s)
    #     q = (random.uniform(-3,3),random.uniform(-3,3),random.uniform(-3,3))
    #     # theta 1
    #     data = add_theta1(matrix=data,precipitate=precipitate,
    #                 s=s,
    #                 q=q,
    #                 # q=(random.uniform(-5,5),random.uniform(-5,5),random.uniform(-5,5)),
    #                 # h=random.uniform(1.5,2.5),
    #                 # h=2,
    #                 h=random.choice((1.5,2.5)),
    #                 # r=3,
    #                 r=random.uniform(3.5,4),
    #                 label=1
    #                 )

    # save perfect data
    np.save(f'perfect/{i}', data)
