import torch


def task3():
    # 1
    arr1 = [[2, 3, 1], [5, -2, 1]]
    t1 = torch.tensor(arr1)
    print("task3-1:")
    print("dtype:", t1.dtype, "shape:", t1.shape)
    print()

    # 2
    t2 = torch.rand(3, 4, 2)
    print("task3-2:")
    print("shape:", t2.shape)
    print(t2)
    print()

    # 3
    t3 = torch.full((2, 1, 5), 1)
    print("task3-3:")
    print("shape:", t3.shape)
    print(t3)
    print()

    # 4
    t4_1 = torch.tensor([[1, 2, 4], [2, 1, 3]])
    t4_2 = torch.tensor([[5], [2], [1]])
    t4 = torch.matmul(t4_1, t4_2)
    print("task3-4:")
    print(t4)
    print()

    # 5
    t5_1 = torch.tensor([[1, 2], [2, 3], [-1, 3]])
    t5_2 = torch.tensor([[5, 4], [2, 1], [1, -5]])
    t5 = torch.mul(t5_1, t5_2)
    print("task3-5:")
    print(t5)
