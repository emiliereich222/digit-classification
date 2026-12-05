import numpy as np 
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


#loading a preprocesing data 
mnist = fetch_openml('mnist_784', version=1)
X = mnist.data.to_numpy() #converts data into NumPy array
y = mnist.target.astype(int).to_numpy() #converts the labels to ints - default strings

#80% of data is used for training, 20% for testing
#random_state=42, ensures the split is even each time the code is run
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#normalize the pixel values 
X_train = X_train / 255.0
X_test = X_test / 255.0 

#one-hot encoding labels - Ex: 4 -> [0,0,0,0,1,0,0,0,0,0]
def one_hot(y, num_classes = 10):
    return np.eye(num_classes)[y]

y_train_onehot = one_hot(y_train)
y_test_onehot = one_hot(y_test)

