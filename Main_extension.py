from  tkinter import *
from ttkbootstrap.constants import *
import ttkbootstrap as tb
from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
import matplotlib.pyplot as plt
from PIL import Image, ImageTk
import numpy as np
from tkinter import ttk
from tkinter import filedialog
from tkinter.filedialog import askopenfilename
import pandas as pd
from keras.utils.np_utils import to_categorical
import pickle
import os
from keras.models import Sequential
from keras.layers import Conv2D, MaxPool2D, Flatten, Dense, InputLayer, BatchNormalization, Dropout
from keras.models import model_from_json
import cv2

root = tb.Window(themename= "darkly")

screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()
screen_resolution = str(screen_width)+ 'x' + str(screen_height)

root.title("Blood Cell Types Classification Using CNN")

root.geometry(screen_resolution)





global filename, label, my_label,file_entry,left_frame,right_frame
global accuracy_data
global classifier

labels = ['basophil','eosinophil','erythrocytes','ig','lymphocyte','monocyte','neutrophil','not a cell','thrombocytes']
global X_train
global Y_train
my_label = None


# Create the frames
left_frame = tb.Frame(root)
left_frame.grid(row=0, column=0, padx=10, pady=10)

# Create the right frame
right_frame = tb.Frame(root)
right_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)


def browse_file():
    global filename
    global tk_image
    filename = askopenfilename(initialdir="./testImages_updated")
    file_path.set(filename)
    # Open image using PIL
    image = Image.open(filename)

     # Clear the label before updating with a new value
    if my_label:
        my_label.config(text='')
        
    # Convert the PIL image to a Tkinter compatible image
    tk_image = ImageTk.PhotoImage(image)
    return tk_image

def submit():
    global label,my_label
    global tk_image
        
    # Create a label with the image
    label = tb.Label(right_frame,image=tk_image,bootstyle='success')
    label.grid(row=3, column=0, padx=5, pady=25)
   
    my_label = tb.Label(right_frame,text='', font=('Helvetica',12), bootstyle="light")
    my_label.grid(row=4, column=0, padx=5, pady=15)
      
    predict=classifyWBC()
     #project result label
    my_label.config(text='Blood Cell  Classified as : '+labels[predict].upper())




def preprocessDataset():
    global X_train
    global Y_train
    global filename
    '''
    for root, dirs, directory in os.walk(filename):
        for j in range(len(directory)):
            name = os.path.basename(root)
            print(name+" "+root+"/"+directory[j])
            if 'Thumbs.db' not in directory[j]:
                img = cv2.imread(root+"/"+directory[j])
                img = cv2.resize(img, (64,64))
                im2arr = np.array(img)
                im2arr = im2arr.reshape(64,64,3)
                X_train.append(im2arr)
                Y_train.append(getID(name))
    X_train = np.asarray(X_train)
    Y_train = np.asarray(Y_train)
    print(Y_train)
    X_train = X_train.astype('float32')
    X_train = X_train/255
    test = X_train[3]
    cv2.imshow("aa",test)
    cv2.waitKey(0)
    indices = np.arange(X_train.shape[0])
    np.random.shuffle(indices)
    X_train = X_train[indices]
    Y_train = Y_train[indices]
    Y_train = to_categorical(Y_train)
    np.save('model/X.txt',X_train)
    np.save('model/Y.txt',Y_train)
    '''
    X_train = np.load('model1/X.txt.npy')
    Y_train = np.load('model1/Y.txt.npy')
    temp = Y_train.argmax(axis=1)
    frequency = [2497,2483,2478,2499]
    
def executeCNN():
    global classifier
    global X_train
    global Y_train
    global accuracy_data
    if os.path.exists('model1/model.json'):
        with open('model1/model.json', "r") as json_file:
            loaded_model_json = json_file.read()
            classifier = model_from_json(loaded_model_json)
        classifier.load_weights("model1/model_weights.h5")
        classifier._make_predict_function()   
        #print(classifier.summary())
        f = open('model1/history.pckl', 'rb')
        data = pickle.load(f)
        f.close()
        acc = data['accuracy']
        accuracy_data = data
        accuracy = acc[11] * 100
    else:
        classifier = Sequential()
        classifier.add(InputLayer(input_shape=(64, 64, 3)))
        classifier.add(Conv2D(25, (5, 5), activation='relu', strides=(1, 1), padding='same'))
        classifier.add(MaxPool2D(pool_size=(2, 2), padding='same'))
        classifier.add(Conv2D(50, (5, 5), activation='relu', strides=(2, 2), padding='same'))
        classifier.add(MaxPool2D(pool_size=(2, 2), padding='same'))
        classifier.add(BatchNormalization())
        classifier.add(Conv2D(70, (3, 3), activation='relu', strides=(2, 2), padding='same'))
        classifier.add(MaxPool2D(pool_size=(2, 2), padding='valid'))
        classifier.add(BatchNormalization())
        classifier.add(Flatten())
        classifier.add(Dense(units=100, activation='relu'))
        classifier.add(Dense(units=100, activation='relu'))
        classifier.add(Dropout(0.25))
        classifier.add(Dense(units=4, activation='softmax'))
        classifier.compile(loss='categorical_crossentropy', optimizer="adam", metrics=['accuracy'])
        hist = classifier.fit(X_train, Y_train, batch_size=16, epochs=10, shuffle=True, verbose=2)
        classifier.save_weights('model1/model_weights.h5')            
        model_json = classifier.to_json()
        with open("model1/model.json", "w") as json_file:
            json_file.write(model_json)
        f = open('model1/history.pckl', 'wb')
        pickle.dump(hist.history, f)
        f.close()
        f = open('model1/history.pckl', 'rb')
        data = pickle.load(f)
        f.close()
        accuracy_data = data
        acc = data['accuracy']
        accuracy = acc[11] * 100
    

    
def classifyWBC():
    
    preprocessDataset()
    executeCNN()
    
    global classifier,filename
    image = cv2.imread(filename)
    img = cv2.resize(image, (64,64))
    im2arr = np.array(img)
    im2arr = im2arr.reshape(1,64,64,3)
    img = np.asarray(im2arr)
    img = img.astype('float32')
    img = img/255
    preds = classifier.predict(img)
    predict = np.argmax(preds)
    print(predict)
    
    return predict
    
   
           
#background image 
image =Image.open('wbc.png')
resized_image = image.resize((screen_width//2,screen_height))
bg = ImageTk.PhotoImage(resized_image)

# Add image
label1 = Label(left_frame, image=bg)
label1.grid(row=0, column=0, rowspan=2, padx=0, pady=0)


# Create a frame with padding and border

#project title label
title = tb.Label(right_frame,text="Blood Cell Types Classification Using CNN",font=('Helvetica',20),
                    bootstyle="default")
title.grid(row=0, column=0, padx=(5,5), pady=100)


# Create a label and file entry field in the frame
file_path = StringVar()
file_label = tb.Label(right_frame,text="Select a file:", font=('Helvetica',12))
file_label.configure(style='Secondary.TLabel')
file_label.grid(row=1, column=0, padx=5, pady=5, sticky="w")


file_entry = tb.Entry(right_frame,textvariable=file_path, state='readonly',width=20)
file_entry.grid(row=1, column=0, padx=150, pady=0,sticky='w')


# Create a Browse button
browse_button = tb.Button(right_frame,text="Browse", style='Button.info', command=browse_file)
browse_button.grid(row=1, column=0, padx=300, pady=0,sticky='e')

# Create a Submit button
submit_button = tb.Button(right_frame,text="SUBMIT", style='Button.success', command=submit)
submit_button.grid(row=2, column=0, padx=205, pady=15, sticky='w')



root.mainloop()