# -*- coding: utf-8 -*-
"""
Created on Tue Mar 12 09:39:10 2024

@author: JiWei Yu
"""

import numpy as np

for i in range(0, 1):
    # name1 = 'ex' + str(i)
    name1 = '501'
    data = np.load(f'noise/{name1}.npy')
    np.random.shuffle(data[:, -2])
    # name2 = 'r1_' + str(i)
    name2 = '501r'
    np.save(f'noise/{name2}.npy', data)
