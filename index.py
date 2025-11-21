import pandas as pd
from sklearn.preprocessing import StandardScaler
from network import Network, layer_init
import numpy as np
from typing import List
from task2 import task2


def task1():
    df = pd.read_csv("gender-height-weight.csv")  # type: ignore

    # 打亂資料
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # type: ignore

    # 轉換性別為 0/1
    df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})

    # 先存原始 Weight
    y_original = df["Weight"].to_numpy().copy()

    # 標準化 Height 和 Weight
    scaler = StandardScaler()
    df[["Height", "Weight"]] = scaler.fit_transform(df[["Height", "Weight"]])  # type: ignore

    # 訓練用 X, y
    X = df[["Height", "Gender"]].to_numpy()
    y = df["Weight"].to_numpy()

    np.random.seed(42)  # 固定隨機數

    nn1 = Network(
        loss="mse",
    )

    # 隱藏層 1
    nodes_num_hidden1 = 16
    inputs_num_hidden1 = 2
    weights_hidden1, biases_hidden1 = layer_init(nodes_num_hidden1, inputs_num_hidden1)

    # 輸出層
    nodes_num_output = 1
    weights_output, biases_output = layer_init(nodes_num_output, nodes_num_hidden1)

    nn1.add_layer(  # type: ignore
        activation="relu",
        nodes_num=nodes_num_hidden1,
        inputs_num=inputs_num_hidden1,
        weights_hidden=weights_hidden1,
        biases_hidden=biases_hidden1,
    )

    nn1.add_layer(  # type: ignore
        activation="linear",
        nodes_num=nodes_num_output,
        inputs_num=nodes_num_hidden1,
        weights_hidden=weights_output,
        biases_hidden=biases_output,
    )

    initial_lr = 0.01
    decay = 0.95

    # train
    for epoch in range(15):
        nn1.learning_rate = initial_lr * (decay**epoch)
        errors: List[float] = []

        for i in range(len(X)):
            nn1.set_inputs(tuple(X[i]))
            nn1.set_expects((y[i],))
            nn1.forward()

            pred_std = nn1.outputs[0]
            pred = pred_std * scaler.scale_[1] + scaler.mean_[1]  # type: ignore
            errors.append(abs(pred - y_original[i]))  # type: ignore

            nn1.backward()
            nn1.zero_grad()

        avg_error = sum(errors) / len(errors)

        if epoch == 14:
            print("Average error (lbs):", avg_error)


def main() -> None:
    # print("------ Task 1 ------")
    # print("training...")
    # task1()
    # print()

    print("------ Task 2 ------")
    print("training...")
    task2()


if __name__ == "__main__":
    main()
