import pandas as pd
from sklearn.preprocessing import StandardScaler
from py.network import Network, layer_init
import numpy as np
from typing import List
import os

np.random.seed(42)  # 固定隨機數


def data_preprocess(df):

    # 打亂資料
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # 轉換性別為 0/1
    df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})

    # 先存原始 Weight
    y_original = df["Weight"].to_numpy().copy()

    # 標準化 Height 和 Weight
    scaler = StandardScaler()
    df[["Height", "Weight"]] = scaler.fit_transform(df[["Height", "Weight"]])

    # 訓練用 X, y
    X = df[["Height", "Gender"]].to_numpy()
    y = df["Weight"].to_numpy()

    return df, X, y, scaler, y_original


def task1():
    base_dir = os.path.dirname(os.path.abspath(__file__))  # 取得 task1.py 所在資料夾
    csv_path = os.path.join(base_dir, "..", "source", "gender-height-weight.csv")

    df = pd.read_csv(csv_path)

    df, X, y, scaler, y_original = data_preprocess(df)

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

    nn1.add_layer(
        activation="relu",
        nodes_num=nodes_num_hidden1,
        inputs_num=inputs_num_hidden1,
        weights_hidden=weights_hidden1,
        biases_hidden=biases_hidden1,
    )

    nn1.add_layer(
        activation="linear",
        nodes_num=nodes_num_output,
        inputs_num=nodes_num_hidden1,
        weights_hidden=weights_output,
        biases_hidden=biases_output,
    )

    initial_lr = 0.01
    decay = 0.95

    rounds = 15

    # train
    for epoch in range(rounds):
        nn1.learning_rate = initial_lr * (decay**epoch)
        errors: List[float] = []

        for i in range(len(X)):
            nn1.set_inputs(tuple(X[i]))
            nn1.set_expects((y[i],))
            nn1.forward()

            pred_std = nn1.outputs[0]
            pred = pred_std * scaler.scale_[1] + scaler.mean_[1]
            errors.append(abs(pred - y_original[i]))

            nn1.backward()
            nn1.zero_grad()

        avg_error = sum(errors) / len(errors)

        if epoch == rounds - 1:
            print(f"Average error: {avg_error:.2f} pounds")
