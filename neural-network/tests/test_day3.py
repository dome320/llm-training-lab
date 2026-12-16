from pathlib import Path
import sys
import numpy as np

# Allow imports from the project root and src directory
ROOT = Path(__file__).resolve().parent.parent

for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from activations import ReLU, Softmax
from layers import DenseLayer
from losses import CrossEntropyLoss
from network import NeuralNetwork
from optimizers import SGD, Adam


def test_softmax():

    logits = np.array([
        [1., 2., 3.],
        [1001., 1002., 1003.]
    ])

    original = logits.copy()
    probs = Softmax().forward(logits)

    expected = np.exp(np.array([-2., -1., 0.]))
    expected /= expected.sum()

    assert probs.shape == logits.shape
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0) & (probs <= 1))

    np.testing.assert_allclose(
        probs.sum(axis=1), [1., 1.]
    )

    np.testing.assert_allclose(
        probs, np.tile(expected, (2, 1))
    )

    np.testing.assert_array_equal(logits, original)

    print("PASS: Softmax shape, normalization, stability")


def test_cross_entropy():

    logits = np.array([
        [2., 1., 0.],
        [0., 1., 2.]
    ])

    targets = np.array([
        [1., 0., 0.],
        [0., 1., 0.]
    ])

    criterion = CrossEntropyLoss()

    loss = criterion.forward(logits, targets)
    gradient = criterion.backward().copy()

    expected_loss = np.log(
        np.exp(2.) + np.exp(1.) + 1.
    ) - 1.5

    np.testing.assert_allclose(
        loss, expected_loss, rtol=1e-8
    )

    assert gradient.shape == logits.shape

    np.testing.assert_allclose(
        gradient.sum(axis=1), 0., atol=1e-10
    )

    # Numerical gradient checking
    h = 1e-5
    numeric = np.zeros_like(logits)

    for index in np.ndindex(logits.shape):

        plus = logits.copy()
        minus = logits.copy()

        plus[index] += h
        minus[index] -= h

        numeric[index] = (
            criterion.forward(plus, targets)
            - criterion.forward(minus, targets)
        ) / (2 * h)

    np.testing.assert_allclose(
        gradient, numeric, rtol=1e-5, atol=1e-7
    )

    extreme = criterion.forward(
        np.array([[1000., -1000., 0.]]),
        np.array([[0., 1., 0.]])
    )

    assert np.isfinite(extreme) and extreme > 0

    print("PASS: Cross-entropy forward and backward")


def test_initialization():

    np.random.seed(42)

    n_in = 128
    n_out = 256

    expected_variances = {
        "normal": 0.1 ** 2,
        "xavier": 2 / (n_in + n_out),
        "he": 2 / n_in
    }

    for method, expected in expected_variances.items():

        layer = DenseLayer(
            n_in,
            n_out,
            initialization=method
        )

        assert layer.weights.shape == (n_in, n_out)

        np.testing.assert_array_equal(
            layer.bias, np.zeros(n_out)
        )

        observed = np.var(layer.weights)

        np.testing.assert_allclose(
            observed, expected, rtol=0.10
        )

        assert abs(np.mean(layer.weights)) < 0.1 * np.sqrt(expected)

        print(
            f"PASS: {method} initialization "
            f"variance = {observed:.6f} "
            f"(expected {expected:.6f})"
        )

    try:
        DenseLayer(2, 2, initialization="invalid")

    except ValueError:
        print("PASS: Invalid initialization raises ValueError")

    else:
        raise AssertionError(
            "Invalid initialization should raise ValueError"
        )


def test_sgd():

    layer = DenseLayer(2, 3)

    layer.weights[:] = 0.5
    layer.bias[:] = 0.1

    layer.Gw = np.full((2, 3), 2.)
    layer.Gb = np.full(3, -1.)

    optimizer = SGD(learning_rate=0.05)

    optimizer.step([layer, ReLU()])

    np.testing.assert_allclose(layer.weights, 0.4)
    np.testing.assert_allclose(layer.bias, 0.15)

    print("PASS: SGD parameter updates")


def test_adam():

    layers = [
        DenseLayer(2, 3),
        ReLU(),
        DenseLayer(3, 2)
    ]

    dense = [layers[0], layers[2]]

    lr = 0.001
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    optimizer = Adam(
        learning_rate=lr,
        beta1=beta1,
        beta2=beta2,
        epsilon=eps
    )

    expected_weights = [
        layer.weights.copy() for layer in dense
    ]

    expected_biases = [
        layer.bias.copy() for layer in dense
    ]

    weight_history = [[], []]
    bias_history = [[], []]

    # Test three consecutive optimization steps
    for t in range(1, 4):

        for i, layer in enumerate(dense):

            indices = np.arange(
                layer.weights.size
            ).reshape(layer.weights.shape)

            layer.Gw = (
                (-1.) ** (indices + t + i)
                * (indices + t) / 10
            )

            layer.Gb = np.linspace(
                -0.4, 0.5, layer.bias.size
            ) * ((-1) ** t)

            weight_history[i].append(layer.Gw.copy())
            bias_history[i].append(layer.Gb.copy())

        optimizer.step(layers)

        for i, layer in enumerate(dense):

            for history, expected, actual in (
                (
                    weight_history[i],
                    expected_weights[i],
                    layer.weights
                ),
                (
                    bias_history[i],
                    expected_biases[i],
                    layer.bias
                )
            ):

                # Independently verify Adam using weighted sums

                m_hat = sum(
                    (1 - beta1) * beta1 ** (t - k) * g
                    for k, g in enumerate(history, start=1)
                ) / (1 - beta1 ** t)

                v_hat = sum(
                    (1 - beta2) * beta2 ** (t - k) * g ** 2
                    for k, g in enumerate(history, start=1)
                ) / (1 - beta2 ** t)

                expected -= lr * m_hat / (
                    np.sqrt(v_hat) + eps
                )

                np.testing.assert_allclose(
                    actual,
                    expected,
                    rtol=1e-8,
                    atol=1e-10
                )

        assert optimizer.t == t, (
            "Increment timestep once per step, not per layer"
        )

    print("PASS: Adam updates, persistent state and timestep")


def test_dense_gradient():

    np.random.seed(42)

    layer = DenseLayer(2, 3)

    x = np.array([
        [0.2, -0.8],
        [1., 0.5],
        [-0.3, 0.7]
    ])

    targets = np.eye(3)
    criterion = CrossEntropyLoss()

    criterion.forward(layer.forward(x), targets)
    layer.backward(criterion.backward())

    analytic_w = layer.Gw.copy()
    analytic_b = layer.Gb.copy()

    h = 1e-5

    for parameter, analytic in (
        (layer.weights, analytic_w),
        (layer.bias, analytic_b)
    ):

        numeric = np.zeros_like(parameter)

        for index in np.ndindex(parameter.shape):

            old = parameter[index]

            parameter[index] = old + h
            plus = criterion.forward(
                layer.forward(x), targets
            )

            parameter[index] = old - h
            minus = criterion.forward(
                layer.forward(x), targets
            )

            parameter[index] = old

            numeric[index] = (plus - minus) / (2 * h)

        np.testing.assert_allclose(
            analytic,
            numeric,
            rtol=1e-5,
            atol=1e-7,
            err_msg=(
                "Dense gradient mismatch: "
                "check for an extra batch-size division."
            )
        )

    print("PASS: Dense layer backpropagation")


def run_iris_comparison(epochs=1000):

    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    iris = load_iris()

    x = iris.data
    targets = np.eye(3)[iris.target]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        targets,
        test_size=0.2,
        random_state=42,
        stratify=iris.target
    )

    scaler = StandardScaler()

    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    results = []

    for initialization in ("xavier", "he"):

        for name, factory in (
            ("SGD", lambda: SGD(learning_rate=0.05)),
            ("Adam", lambda: Adam(learning_rate=0.01))
        ):

            np.random.seed(42)

            network = NeuralNetwork()

            network.add_layer(
                DenseLayer(4, 8, initialization=initialization)
            )

            network.add_layer(ReLU())

            network.add_layer(
                DenseLayer(8, 3, initialization="xavier")
            )

            # No output activation.
            # CrossEntropyLoss handles softmax internally.

            criterion = CrossEntropyLoss()
            optimizer = factory()

            start_loss = float(
                criterion.forward(
                    network.forward(x_train), y_train
                )
            )

            print(f"\n--- {name} | {initialization} ---")

            for epoch in range(epochs):

                logits = network.forward(x_train)

                loss = float(
                    criterion.forward(logits, y_train)
                )

                assert np.isfinite(loss), (
                    f"Non-finite loss at epoch {epoch}"
                )

                gradient = criterion.backward()

                network.backward(gradient)

                optimizer.step(network.layers)

                if epoch % 200 == 0:
                    print(f"Epoch {epoch}: Loss = {loss:.6f}")

            train_logits = network.forward(x_train)

            end_loss = float(
                criterion.forward(train_logits, y_train)
            )

            train_accuracy = np.mean(
                np.argmax(train_logits, axis=1)
                == np.argmax(y_train, axis=1)
            )

            test_logits = network.forward(x_test)

            test_loss = float(
                criterion.forward(test_logits, y_test)
            )

            test_accuracy = np.mean(
                np.argmax(test_logits, axis=1)
                == np.argmax(y_test, axis=1)
            )

            assert np.isfinite(test_loss)

            assert end_loss < start_loss, (
                f"{name}/{initialization}: "
                "Training loss did not decrease"
            )

            results.append((
                name,
                initialization,
                start_loss,
                end_loss,
                test_loss,
                train_accuracy,
                test_accuracy
            ))

            print(f"Final Loss: {end_loss:.6f}")
            print(f"Training Accuracy: {train_accuracy:.2%}")
            print(f"Testing Accuracy: {test_accuracy:.2%}")

    print("\n--- Iris Experiment Summary ---")

    print(
        f"{'Optimizer':<10}"
        f"{'Init':<10}"
        f"{'Start Loss':>12}"
        f"{'End Loss':>12}"
        f"{'Test Loss':>12}"
        f"{'Train Acc':>12}"
        f"{'Test Acc':>12}"
    )

    for name, init, start, end, test_loss, train_acc, test_acc in results:

        print(
            f"{name:<10}"
            f"{init:<10}"
            f"{start:>12.4f}"
            f"{end:>12.4f}"
            f"{test_loss:>12.4f}"
            f"{train_acc:>12.2%}"
            f"{test_acc:>12.2%}"
        )

    print("\nPASS: All four models reduced training loss.")
    print(
        "SGD and Adam use different learning rates; "
        "this is a functional test, not a tuned benchmark."
    )


if __name__ == "__main__":

    print("\n--- Day 3 Component Tests ---\n")

    test_softmax()
    test_cross_entropy()
    test_initialization()
    test_sgd()
    test_adam()
    test_dense_gradient()

    print("\n--- All Component Tests Passed ---")

    run_iris_comparison()

    print("\n--- Day 3 Testing Complete ---")