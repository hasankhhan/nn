import numpy as np

class ReLU:
    def forward(self, x):
        self.input = x
        return np.maximum(0, x)
    def backwards  (self, gradients):
        return gradients * (self.input > 0)


Relu = ReLU
    

class Sigmoid:
    def forward(self, x):
        self.output = 1 / (1 + np.exp(-x))
        return self.output
    def backwards(self, gradients):
        return gradients * (self.output * (1 - self.output))
