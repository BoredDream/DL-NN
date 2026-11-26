import os
import numpy as np
from tensorflow.keras import datasets



def load_mnist_data() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """
    加载并预处理 MNIST 数据集。
    返回: (训练集x, 训练集y), (测试集x, 测试集y)
    """
    (x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()
    # 将 0~255 的像素值归一化到 0~1 之间，有助于梯度下降的收敛
    x_train = x_train / 255.0
    x_test = x_test / 255.0
    return (x_train, y_train), (x_test, y_test)


class Matmul:
    """全连接层（矩阵乘法）的前向与反向传播"""
    def __init__(self):
        self.mem: dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray, W: np.ndarray) -> np.ndarray:
        """前向传播: h = x @ W"""
        h = np.matmul(x, W)
        self.mem = {"x": x, "W": W}
        return h

    def backward(self, grad_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        反向传播，计算梯度。
        grad_y: 上游传回来的梯度，shape (N, d')
        返回: 对 x 的梯度, 对 W 的梯度
        """
        x = self.mem["x"]
        W = self.mem["W"]
        # 对应 PDF 式(11): dL/dx = dL/dy * W^T
        grad_x = np.matmul(grad_y, W.T)
        # 对应 PDF 式(12): dL/dW = x^T * dL/dy
        grad_W = np.matmul(x.T, grad_y)
        return grad_x, grad_W


class Relu:
    """ReLU 激活函数的前向与反向传播"""
    def __init__(self):
        self.mem: dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播: max(0, x)"""
        self.mem["x"] = x
        return np.where(x > 0, x, 0.0)

    def backward(self, grad_y: np.ndarray) -> np.ndarray:
        """反向传播: 若 x>0 则梯度原样传递，否则为 0"""
        x = self.mem["x"]
        return (x > 0).astype(np.float32) * grad_y


class Softmax:
    """Softmax 函数的前向与反向传播"""
    def __init__(self):
        self.mem: dict[str, np.ndarray] = {}
        self.epsilon = 1e-12  # 防止分母为 0 的微小常数

    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播，对应 PDF 式(4)"""
        # 减去最大值防止 exp 计算时数值溢出 (现代实现的标准操作，原代码未做)
        x_max = np.max(x, axis=1, keepdims=True)
        x_exp = np.exp(x - x_max)
        denominator = np.sum(x_exp, axis=1, keepdims=True)
        out = x_exp / (denominator + self.epsilon)
        self.mem["out"] = out
        return out

    def backward(self, grad_y: np.ndarray) -> np.ndarray:
        """反向传播，对应 PDF 式(9)"""
        s = self.mem["out"]  # shape: (N, c)
        # 构造 sisj 矩阵，对应式(8)，shape: (N, c, c)
        sisj = np.matmul(np.expand_dims(s, axis=2), np.expand_dims(s, axis=1))
        g_y_exp = np.expand_dims(grad_y, axis=1)  # shape: (N, 1, c)
        tmp = np.matmul(g_y_exp, sisj)            # shape: (N, 1, c)
        tmp = np.squeeze(tmp, axis=1)             # shape: (N, c)

        # 对应式(9): dL/dx = dL/ds * (-s*s^T + s)
        softmax_grad = -tmp + grad_y * s
        return softmax_grad


class CrossEntropy:
    """交叉熵损失函数的前向与反向传播"""
    def __init__(self):
        self.epsilon = 1e-12
        self.mem: dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray, labels: np.ndarray) -> float:
        """前向传播，对应 PDF 式(1)"""
        log_prob = np.log(x + self.epsilon)
        out = np.mean(np.sum(-log_prob * labels, axis=1))
        self.mem["x"] = x
        return out

    def backward(self, labels: np.ndarray) -> np.ndarray:
        """反向传播，对应 PDF 式(3)"""
        x = self.mem["x"]
        return -1 / (x + self.epsilon) * labels


class MyModel:
    """全连接神经网络模型"""
    def __init__(self):
        # 输入特征数 28*28+1 (包含 bias)，隐藏层 100 个节点
        self.W1 = np.random.normal(size=[28 * 28 + 1, 100])
        # 隐藏层 100 个节点，输出层 10 个分类
        self.W2 = np.random.normal(size=[100, 10])

        self.mul_h1 = Matmul()
        self.relu = Relu()
        self.mul_h2 = Matmul()
        self.softmax = Softmax()
        self.cross_en = CrossEntropy()

    def forward(self, x: np.ndarray, labels: np.ndarray) -> None:
        """前向传播计算 Loss"""
        # 1. 将 (N, 28, 28) 铺平成 (N, 784)
        x = x.reshape(-1, 28 * 28)
        # 2. 拼接偏置项 (Bias)，变成 (N, 785)
        bias = np.ones(shape=[x.shape[0], 1])
        x = np.concatenate([x, bias], axis=1)

        # 3. 逐层计算
        self.h1 = self.mul_h1.forward(x, self.W1)
        self.h1_relu = self.relu.forward(self.h1)
        self.h2 = self.mul_h2.forward(self.h1_relu, self.W2)
        self.h2_soft = self.softmax.forward(self.h2)
        self.loss = self.cross_en.forward(self.h2_soft, labels)

    def backward(self, labels: np.ndarray) -> None:
        """反向传播，计算 W1 和 W2 的梯度"""
        loss_grad = self.cross_en.backward(labels)
        h2_soft_grad = self.softmax.backward(loss_grad)
        h2_grad, self.W2_grad = self.mul_h2.backward(h2_soft_grad)
        h1_relu_grad = self.relu.backward(h2_grad)
        _, self.W1_grad = self.mul_h1.backward(h1_relu_grad)


def compute_accuracy(prob: np.ndarray, labels: np.ndarray) -> float:
    """计算准确率"""
    predictions = np.argmax(prob, axis=1)  # 概率最大值的索引
    truth = np.argmax(labels, axis=1)      # 标签为 1 的索引
    return float(np.mean(predictions == truth))


def train_one_step(model: MyModel, x: np.ndarray, y: np.ndarray, lr: float = 1e-5) -> tuple[float, float]:
    """执行一步前向和反向传播，并更新参数"""
    model.forward(x, y)
    model.backward(y)

    # 梯度下降更新参数
    model.W1 -= lr * model.W1_grad
    model.W2 -= lr * model.W2_grad

    loss = model.loss
    accuracy = compute_accuracy(model.h2_soft, y)
    return loss, accuracy


def test(model: MyModel, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """在测试集上评估模型"""
    model.forward(x, y)
    loss = model.loss
    accuracy = compute_accuracy(model.h2_soft, y)
    return loss, accuracy


def one_hot_encode(labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """现代 Numpy 风格的 One-hot 编码"""
    return np.eye(num_classes)[labels]


if __name__ == '__main__':
    # 1. 准备数据
    train_data, test_data = load_mnist_data()

    # 现代风格：直接调用封装的 one_hot 函数，替代原来繁琐的 np.zeros + np.arange 填充法
    x_train, y_train_raw = train_data
    x_test, y_test_raw = test_data

    y_train = one_hot_encode(y_train_raw)
    y_test = one_hot_encode(y_test_raw)

    # 2. 实例化模型
    model = MyModel()

    # 3. 实际训练 (50 个 Epoch)
    print("开始训练...")
    for epoch in range(200):
        loss, accuracy = train_one_step(model, x_train, y_train)
        # 现代格式化输出：对齐、限制小数位数
        print(f"Epoch {epoch + 1:02d}/200 | Loss: {loss:.4f} | Accuracy: {accuracy * 100:.2f}%")

    # 4. 测试集评估
    print("-" * 40)
    test_loss, test_accuracy = test(model, x_test, y_test)
    print(f"测试集结果 | Loss: {test_loss:.4f} | Accuracy: {test_accuracy * 100:.2f}%")
