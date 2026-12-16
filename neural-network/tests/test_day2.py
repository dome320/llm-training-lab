import numpy as np
from network import NeuralNetwork
from optimizers import SGD
from layers import DenseLayer
from activations import ReLU, sigmoid
from losses import MSEloss
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

iris = load_iris()

x = iris.data
labels = iris.target

expected = np.eye(3)[labels]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    expected,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

network = NeuralNetwork()

network.add_layer(DenseLayer(4, 8))
network.add_layer(ReLU())
network.add_layer(DenseLayer(8, 3))
network.add_layer(sigmoid())

loss_fn = MSEloss()

epochs = 5000
learning_rate = 0.05

sgd = SGD(learning_rate)

for i in range(epochs):

    prediction = network.forward(x_train)

    loss = loss_fn.forward(prediction, y_train)

    dloss = loss_fn.backward()

    network.backward(dloss)

    sgd.step(network.layers)

    if i % 500 == 0:
        print(f"Epoch {i}: Loss = {loss:.6f}")


train_predictions = network.forward(x_train)
train_classes = np.argmax(train_predictions, axis=1)
train_actual = np.argmax(y_train, axis=1)
train_accuracy = np.mean(train_classes == train_actual)

test_predictions = network.forward(x_test)

test_classes = np.argmax(test_predictions, axis=1)
test_actual = np.argmax(y_test, axis=1)

test_accuracy = np.mean(test_classes == test_actual)
test_loss = loss_fn.forward(test_predictions, y_test)

print("\n--- Training Complete ---")

print(f"Training Accuracy: {train_accuracy * 100:.2f}%")
print(f"Testing Accuracy:  {test_accuracy * 100:.2f}%")
print(f"Testing Loss:      {test_loss:.6f}")

print("\n--- Test Predictions ---")

for predicted, actual in zip(test_classes, test_actual):
    print(
        f"Predicted: {iris.target_names[predicted]:12} "
        f"Actual: {iris.target_names[actual]}"
    )