from typing import Tuple, List, TypedDict, Literal
import math
import numpy as np


ActivationName = Literal["linear", "relu", "leaky_relu", "sigmoid", "softmax"]
LossName = Literal["mse", "binary_cross_entropy", "categorical_cross_entropy"]


class FromNode(TypedDict):
    index: int
    ratio: float
    grad: float


class Node(TypedDict):
    from_node: List[FromNode]
    bias: float


class Layer(TypedDict):
    layers: List["Node"]
    act: ActivationName


class Activation:
    @staticmethod
    def linear(x: float) -> float:
        return x

    @staticmethod
    def reLU(x: float) -> float:
        return max(0, x)

    @staticmethod
    def leakyReLU(x: float) -> float:
        return max(0.01 * x, x)

    @staticmethod
    def sigmoid(x: float) -> float:
        return 1 / (1 + math.exp(-x))

    @staticmethod
    def softmax(x_list: List[float]) -> List[float]:
        max_x = max(x_list)  # 減去最大值，避免 overflow
        exp_vals = [math.exp(x - max_x) for x in x_list]
        total = sum(exp_vals)
        return [v / total for v in exp_vals]


def layer_init(nodes: int, inputs: int):
    weights = np.random.uniform(-0.1, 0.1, size=(nodes, inputs))
    biases = np.random.uniform(-0.1, 0.1, size=(nodes,))
    return weights, biases


class Loss:
    @staticmethod
    def mse(*, expects: Tuple[float, ...], outputs: List[float]) -> float:
        if len(expects) != len(outputs):
            raise ValueError("expects and outputs must have the same length")

        loss = sum((e - o) ** 2 for e, o in zip(expects, outputs)) / len(expects)
        return loss

    @staticmethod
    def binary_cross_entropy(
        *, expects: Tuple[float, ...], outputs: List[float]
    ) -> float:
        if len(expects) != len(outputs):
            raise ValueError("expects and outputs must have the same length")

        length = 1 if len(expects) > 1 else len(expects)

        loss = (
            -sum(
                e * math.log(o) + (1 - e) * math.log(1 - o)
                for e, o in zip(expects, outputs)
            )
            / length
        )
        return loss

    @staticmethod
    def categorical_cross_entropy(
        *, expects: Tuple[float, ...], outputs: List[float]
    ) -> float:
        if len(expects) != len(outputs):
            raise ValueError("expects and outputs must have the same length")

        loss = -sum(e * math.log(o) for e, o in zip(expects, outputs))
        return loss


class Network:
    def __init__(
        self,
        *,
        # layers: List[Layer],
        loss: LossName,
    ):
        self.inputs: Tuple[float, ...] = tuple()
        self.outputs: List[float] = []
        self.expects: Tuple[float, ...] = tuple()
        self.results_list: List[List[float]] = []
        self.loss = loss
        # self.layers = layers
        self.layers: List[Layer] = []
        self.total_loss: float = 0

        self.learning_rate: float = 0

    def set_inputs(self, inputs: Tuple[float, float]) -> None:
        self.inputs = inputs

    def forward(
        self,
    ) -> None:
        results = list(self.inputs)

        for layer in self.layers:
            # 計算每個 node
            z_values: List[float] = [
                sum(
                    results[from_node["index"]] * from_node["ratio"]
                    for from_node in node["from_node"]
                )
                + node["bias"]
                for node in layer["layers"]
            ]

            if layer["act"] != "softmax":
                if layer["act"] == "linear":
                    activation_fn = Activation.linear
                elif layer["act"] == "relu":
                    activation_fn = Activation.reLU
                elif layer["act"] == "leaky_relu":
                    activation_fn = Activation.leakyReLU
                elif layer["act"] == "sigmoid":
                    activation_fn = Activation.sigmoid
                else:
                    raise ValueError(f"Unsupported activation function: {layer['act']}")

                tmpResult = [activation_fn(z) for z in z_values]

            elif layer["act"] == "softmax":
                tmpResult = Activation.softmax(z_values)

            else:
                tmpResult = z_values

            results = tmpResult
            self.results_list.append(results)

        self.outputs = self.results_list[-1]

        if self.loss == "mse":
            self.total_loss = Loss.mse(expects=self.expects, outputs=self.outputs)
        elif self.loss == "binary_cross_entropy":
            self.total_loss = Loss.binary_cross_entropy(
                expects=self.expects, outputs=self.outputs
            )
        elif self.loss == "categorical_cross_entropy":
            self.total_loss = Loss.categorical_cross_entropy(
                expects=self.expects, outputs=self.outputs
            )
        else:
            raise ValueError(f"Unsupported loss function: {self.loss}")

    def set_loss(self, loss: float) -> None:
        self.total_loss = loss

    def set_expects(self, expects: Tuple[float, ...]) -> None:
        self.expects = expects

    def reset(self) -> None:
        self.inputs = tuple()
        self.outputs = []
        self.expects = tuple()
        self.results_list = []
        self.layers = []

    def add_layer(
        self,
        *,
        activation: ActivationName,
        nodes_num: int,
        inputs_num: int,
        weights_hidden: np.ndarray,  # type: ignore
        biases_hidden: np.ndarray,  # type: ignore
    ) -> None:
        layer_nodes: List[Node] = []

        for i in range(nodes_num):
            node: Node = {
                "from_node": [
                    {"index": j, "ratio": weights_hidden[i, j], "grad": 0}
                    for j in range(inputs_num)
                ],
                "bias": biases_hidden[i],
            }
            layer_nodes.append(node)

        self.layers.append({"act": activation, "layers": layer_nodes})

    def backward(self):
        # ====== 1. Output layer ======
        last = len(self.layers) - 1
        for j, node in enumerate(self.layers[last]["layers"]):
            y = self.expects[j]
            o = self.outputs[j]

            # compute delta for output
            if self.loss == "binary_cross_entropy":
                delta = o - y
            elif self.loss == "mse":
                if self.layers[last]["act"] == "sigmoid":
                    delta = (o - y) * o * (1 - o)
                else:
                    delta = o - y

            # store delta for next layer usage
            node["delta"] = delta

            # update gradients
            prev = self.results_list[last - 1]
            for k, w_conn in enumerate(node["from_node"]):
                grad = delta * prev[k]
                w_conn["grad"] = grad

            # update bias
            node["bias"] -= self.learning_rate * delta

        # ====== 2. Hidden layers (from last-1 to 0) ======
        for layer_index in range(last - 1, -1, -1):

            act = self.layers[layer_index]["act"]

            for j, node in enumerate(self.layers[layer_index]["layers"]):

                # sum of (w * delta_k) from next layer
                e_total = 0
                for next_node in self.layers[layer_index + 1]["layers"]:
                    w = next_node["from_node"][j]["ratio"]
                    delta_k = next_node["delta"]
                    e_total += w * delta_k

                # derivative of activation
                out_h = self.results_list[layer_index][j]

                if act == "relu":
                    delta_h = e_total * (1.0 if out_h > 0 else 0.0)
                elif act == "leaky_relu":
                    delta_h = e_total * (1.0 if out_h > 0 else 0.01)
                elif act == "linear":
                    delta_h = e_total
                elif act == "sigmoid":
                    delta_h = e_total * out_h * (1 - out_h)

                node["delta"] = delta_h

                # update weight grads
                if layer_index == 0:
                    prev = self.inputs
                else:
                    prev = self.results_list[layer_index - 1]

                for k, x_in in enumerate(prev):
                    node["from_node"][k]["grad"] = delta_h * x_in

                # update bias
                node["bias"] -= self.learning_rate * delta_h

    def zero_grad(self):
        for i in range(len(self.layers)):
            for j in range(len(self.layers[i]["layers"])):
                for k in range(len(self.layers[i]["layers"][j]["from_node"])):
                    g = self.layers[i]["layers"][j]["from_node"][k]["grad"]
                    if g != 0:
                        new_w = (
                            self.layers[i]["layers"][j]["from_node"][k]["ratio"]
                            - self.learning_rate * g
                        )
                        self.layers[i]["layers"][j]["from_node"][k]["ratio"] = new_w
                        self.layers[i]["layers"][j]["from_node"][k]["grad"] = 0
