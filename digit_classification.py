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

#Defining nueral network architecture 
#initialize parameters
def initialize_parameters():
    np.random.seed(42)
    W1 = np.random.randn(128, 784) * 0.1 #Connects the input layer to the hidden layer
    b1 = np.zeros((128, 1)) #hidden layer's bias
    W2 = np.random.randn(10, 128) * 0.1 #Connects the hidden layer to the output later
    b2 = np.zeros((10, 1)) #output layer's bias
    return W1, b1, W2, b2

#activation functions - 
# ReLU for the hidden layer
def relu(Z): 
    return np.maximum(0, Z)
#Softmax for the output layer
def softmax(Z):
    Z_exp = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return Z_exp / np.sum(Z_exp, axis=0, keepdims=True)


#forward propagation
def forward_pass(X, weight1, bias1, weight2, bias2):
    #Hidden layer 
    #linear transformation
    Z1 = np.dot(weight1, X.T) + bias1 # z = W1X1 + X2X2 + ... + WnXn + bias
    #activation - introduces non linearity
    A1 = relu(Z1)

    #output layer computation
    Z2 = np.dot(weight2, A1) + bias2
    A2 = softmax(Z2)

    return Z1, A1, Z2, A2

#loss computation
#calculates the different between the actual values 
# and the expected probability distribution
def compute_loss(A2, Y):
    m = Y.shape[0]
    return -np.sum(Y * np.log(A2.T + 1e-8)) / m

#back propagation
def back_propagation(X, Y, Z1, A1, A2, W2):
    m = X.shape[0]

    #gradient at the output layer 
    #difference between the predicition and the true labels
    dZ2 = A2 - Y.T #calculates the error
    dWeight2 = np.dot(dZ2, A1.T) / m
    dBias2 = np.sum(dZ2, axis=1, keepdims=True) / m

    #gradient at the hidden layer 
    #backpropagate error, multipled by the derivative of the ReLU
    dZ1 = np.dot(W2.T, dZ2) * (Z1 > 0) 
    dWeight1 = np.dot(dZ1, X) / m
    dBias1 = np.sum(dZ1, axis=1, keepdims=True) / m

    return dWeight1, dBias1, dWeight2, dBias2

#update the parameters 
#alpha = learning rate (how big of step)
def update_parameters(weight1, bias1, weight2, bias2, dWeight1, dBias1, dWeight2, dBias2, alpha):
    weight1 -= alpha * dWeight1
    bias1 -= alpha * dBias1
    weight2 -= alpha * dWeight2
    bias2 -= alpha * dBias2

