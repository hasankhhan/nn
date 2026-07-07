import numpy as np

class Layers:
    def __init__(self, inputs, neurons, activation):
        self.weights = np.random.rand(inputs, neurons) * 0.1
        self.biases = np.random.rand(1, neurons) * 0.1
        self.activation = activation

    def forward(self, x):
        self.inputs = x
        self.weighted_sum = x @ self.weights + self.biases
        self.output = self.activation.forward(self.weighted_sum)
        return self.output
    
    def backward(self, gradient, learning_rate):
        gradient = self.activation.backwards(gradient)
        d_weights = self.inputs.T @ gradient
        d_biases = np.sum(gradient, axis=0, keepdims=True)
        gradient_input = gradient @ self.weights.T
        self.weights -= learning_rate * d_weights
        self.biases -= learning_rate * d_biases
        return gradient_input