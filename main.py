from network import Network
from activation_function import Sigmoid, ReLU
import network
from network_layer import Layers
import numpy as np

def main():
    np.random.seed(42)  # For reproducibility
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])  #

    network = Network()
    network.add(Layers(2, 8, activation=ReLU()))
    network.add(Layers(8, 1, activation=Sigmoid()))

    network.train(x, y, epochs=1000, learning_rate=0.1)
    output = network.forward(x)     
    print("Final output after training:", output)
    

if __name__ == "__main__":
    main()