# -*- coding: utf-8 -*-
"""
Created on Mon Feb 27 13:34:46 2023

@author: JiWei Yu
"""

# %% Import
import os
from keras import layers
# from sklearn.utils import class_weight
import numpy as np
import random
from tensorflow import keras
from keras.utils import to_categorical
import tensorflow as tf
from keras.layers import Activation,Dense,Conv1D,MaxPool1D,BatchNormalization,AveragePooling1D
#%% prepare data

num_f = 64
def data_batch(start,end,random_sample=False,num=5):
    if random_sample==False:
        data_train,label_train=np.load(f'feature/{start}.npy'),np.load(f'label/{start}.npy')
        for i in range(start+1,end):
            # k=ramdom.randint(0,400)
            feature,label=np.load(f'feature/{i}.npy'),np.load(f'label/{i}.npy')
            data_train=np.concatenate((data_train,feature))
            label_train=np.concatenate((label_train,label))
    else:
        k=random.randint(start,end-1)
        data_train,label_train=np.load(f'feature/{k}.npy'),np.load(f'label/{k}.npy')
        for i in range(num-1):
            k=random.randint(start,end-1)
            feature,label=np.load(f'feature/{k}.npy'),np.load(f'label/{k}.npy')
            data_train=np.concatenate((data_train,feature))
            label_train=np.concatenate((label_train,label))
    # label_train = to_categorical(label_train, num_classes=3)
    return data_train[:,:num_f,:],label_train
data_train,label_train=data_batch(0, 8)
data_val,label_val=data_batch(8,9)

# y = np.argmax(label_train,axis=1)
# class_weights = class_weight.compute_class_weight(class_weight="balanced",
#                                                   classes=np.unique(y),
#                                                   y=y)
# class_weights = dict(enumerate(class_weights))
# %%
inputs = keras.Input(shape=(num_f, 5))

x1 = layers.Conv1D(32, kernel_size=5, strides=2, padding='same', activation='relu')(inputs)
x1 = layers.Conv1D(64, 5, 2, 'same', activation='relu')(x1)
x1 = layers.Conv1D(128, 5, 2, 'same', activation='relu')(x1)


x1 = layers.Flatten()(x1)
# x1 = layers.Dropout(0.2)(x1)
x1 = Dense(128, 'relu')(x1)
x1 = layers.Dropout(0.2)(x1)
y = Dense(1, 'sigmoid')(x1)
# %% 

model=keras.Model(inputs=inputs,outputs=y)
model.summary()
# keras.utils.plot_model(
#     model,
#     to_file="AtomNet_1.png",
#     show_shapes=True,
#     show_dtype=False,
#     show_layer_names=False,
#     rankdir="LR",
#     expand_nested=False,
#     dpi=500,
#     show_layer_activations=True,
#     show_trainable=False,
# )
# %%
# change model here
model_name = 'AtomNet_test'
# model_name = f'feature{num_f}'
metrics = ['AUC']
checkpoint_save_path=f'./checkpoint/{model_name}.weights.h5'

if os.path.exists(checkpoint_save_path):
    print('-------load the model-------')
    model.load_weights(checkpoint_save_path)

# set callbacks
callback=keras.callbacks.ModelCheckpoint(filepath=checkpoint_save_path,
                                                save_weights_only=True,
                                                save_best_only=True,
                                              )
model.compile(
    # optimizer='adam',
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    # loss='categorical_crossentropy',
    metrics=metrics,
    # metrics=[keras.metrics.F1Score()],
)

ep = 5

history=model.fit(data_train,label_train,epochs=ep,batch_size=256
            ,validation_data=(data_val,label_val),
            callbacks=callback,
            # class_weight=class_weights
            )

# %% use test datasets

model.load_weights(checkpoint_save_path)
for i in range(9, 10):
# for i in ['sim3_02', 'sim3_05', 'sim3_08', 'sim3_10', 'sim3_15', 'sim3_20']:
    # i = 'tap_' + str(i)
    # i = '501r'
    data_test=np.load(f'feature/{i}.npy')
    p=model.predict((data_test),batch_size=256)
    # model.evaluate()
    np.save(f'prediction/{i}.npy',p)
#%% plot training procedure
name=model_name
import matplotlib.pyplot as plt
h_dict=history.history
loss=h_dict['loss']
np.save(f'information/loss{name}.npy',loss)
ep=[i for i in range(ep)]
val_loss=h_dict['val_loss']
np.save(f'information/val_loss{name}.npy',val_loss)
plt.figure(dpi=200)
plt.plot(ep,loss,'go',label='Training loss')
plt.plot(ep,val_loss,'g--',label='Validation_loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.savefig(f'information/loss{name}.png')
plt.figure(dpi=200)
acc = h_dict["AUC"]
np.save(f'information/AUC{name}.npy',acc)
val_acc = h_dict["val_AUC"]
np.save(f'information/val_AUC{name}.npy',val_acc)
plt.plot(ep, acc, "bo", label="Training AUC")
plt.plot(ep, val_acc, "b--", label="Validation AUC")
plt.title("Training and validation accuracy")
plt.xlabel("Epochs")
plt.ylabel("AUC")
# plt.title(f'average_test_acc:{average_test_acc}')
plt.legend()
plt.savefig(f'information/acc{name}.png')
# %% F1
# plt.figure(dpi=200)
# acc = h_dict["f1_score"]
# # np.save(f'information/AUC{name}.npy',acc)
# val_acc = h_dict["val_f1_score"]
# # val_acc = h_dict["val_f1_score"]
# plt.plot(ep, acc, "bo", label="Training F1")
# plt.plot(ep, val_acc, "b--", label="Validation F1")
# plt.title("Training and validation F1")
# plt.xlabel("Epochs")
# plt.ylabel("F1")
# # plt.title(f'average_test_acc:{average_test_acc}')
# plt.legend()
# plt.savefig(f'information/metrics{name}.png')

