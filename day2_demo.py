import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import numpy as np
from sentence_transformers import SentenceTransformer

texts = [
    "梯度下降是一种优化算法，它沿着损失函数下降最快的方向不断更新参数。",
    "过拟合是指模型在训练集上表现很好，但在测试集上表现很差。",
    "卷积神经网络常用于图像识别，它通过卷积核提取局部特征。",
    "Transformer 是一种基于注意力机制的神经网络结构。",
    "学习率太大会导致训练不稳定，损失可能变成 NaN。",
    "今天中午吃了红烧肉。"
]

query = "卷积神经网络是啥"

model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

text_vecs = model.encode(texts)
query_vec = model.encode(query)

print("文字矩阵形状：", text_vecs.shape)
print("问题向量形状：", query_vec.shape)

def cosine(a, b):
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    return dot / (norm_a * norm_b)

scores = []
for i, text in enumerate(texts):
    score = cosine(query_vec, text_vecs[i])
    scores.append((score, text))

scores.sort(key=lambda x: x[0], reverse=True)

for score, text in scores:
    print(f"{score:.4f}  {text}")