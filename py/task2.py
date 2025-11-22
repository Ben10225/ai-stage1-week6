import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from py.network import Network, layer_init
import os

np.random.seed(42)


def data_preprocess(df):

    # 處理缺失值
    df["Age"] = df.groupby(["Pclass", "Sex"])["Age"].transform(
        lambda x: x.fillna(x.median())
    )

    # 編碼類別欄位
    # Sex: male=0, female=1
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

    # Embarked: 用 one-hot encoding
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

    # 準備 X 和 y
    X = df[
        ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked_Q", "Embarked_S"]
    ].values
    y = df["Survived"].values  # 0 或 1

    # 標準化數值欄位 (Age, SibSp, Parch, Fare)
    scaler = StandardScaler()
    X[:, 2:6] = scaler.fit_transform(X[:, 2:6])

    return df, X, y


def task2():
    base_dir = os.path.dirname(os.path.abspath(__file__))  # 取得 task1.py 所在資料夾
    csv_path = os.path.join(base_dir, "..", "source", "titanic.csv")

    df = pd.read_csv(csv_path)

    df, X, y = data_preprocess(df)

    nn = Network(
        loss="binary_cross_entropy",
    )

    # 隱藏層 1
    nodes_num_hidden1 = 20
    inputs_num_hidden1 = 8
    weights_hidden1, biases_hidden1 = layer_init(nodes_num_hidden1, inputs_num_hidden1)

    # # 隱藏層 1
    # nodes_num_hidden2 = 10
    # weights_hidden2, biases_hidden2 = layer_init(nodes_num_hidden2, nodes_num_hidden1)

    # 輸出層
    nodes_num_output = 1
    weights_output, biases_output = layer_init(nodes_num_output, nodes_num_hidden1)

    nn.add_layer(
        activation="relu",
        nodes_num=nodes_num_hidden1,
        inputs_num=inputs_num_hidden1,
        weights_hidden=weights_hidden1,
        biases_hidden=biases_hidden1,
    )

    nn.add_layer(
        activation="sigmoid",
        nodes_num=nodes_num_output,
        inputs_num=nodes_num_hidden1,
        weights_hidden=weights_output,
        biases_hidden=biases_output,
    )

    initial_lr = 0.1
    decay = 0.95

    rounds = 80

    # train
    for epoch in range(rounds):
        nn.learning_rate = initial_lr * (decay**epoch)
        correct = 0

        for i in range(len(X)):
            nn.set_inputs(tuple(X[i]))
            nn.set_expects((y[i],))
            nn.forward()

            pred_class = 1 if nn.outputs[0] >= 0.5 else 0
            correct += pred_class == y[i]

            nn.backward()
            nn.zero_grad()

        if epoch == rounds - 1:
            accuracy = correct / len(X)
            print(f"Correct rate: {accuracy*100:.2f} %")
