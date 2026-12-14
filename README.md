# NLP 学习笔记与实验

基于 [Stanford CS224N: Natural Language Processing with Deep Learning](https://web.stanford.edu/class/cs224n/) 的 NLP 学习仓库，涵盖从词向量、依存句法分析到神经机器翻译、Transformer/GPT 和多任务 BERT 的经典与现代方法。

课程网站：<https://web.stanford.edu/class/cs224n/>

## 目录

| 目录 | 内容 |
| --- | --- |
| [`lab/lab1`](lab/lab1) | 词向量（共现矩阵、SVD、word2vec/GloVe） |
| [`lab/lab2`](lab/lab2) | 基于转移的依存句法分析 |
| [`lab/lab3`](lab/lab3) | 神经机器翻译与 beam search |
| [`lab/lab4`](lab/lab4) | Transformer / GPT：预训练、微调、RoPE |
| [`lab/final_lab`](lab/final_lab) | 多任务 BERT：情感分类、复述识别、语义相似度 |
| [`lab/huggingface_tutorial`](lab/huggingface_tutorial) | Hugging Face Transformers 教程 |
| [`notes`](notes) | NLP 学习笔记（含配图） |

## 环境配置

需要 Python 3.13+ 和 [uv](https://docs.astral.sh/uv/)：

```bash
uv sync
```

部分 lab 还提供了独立的环境文件（`env.yml`、`env-cpu.yml`、`requirements.txt`），详见各 lab 的 README。

## 数据与训练产物

较大的数据集、模型权重和训练输出**不会提交到仓库**（见 [`.gitignore`](.gitignore)），请参考各 lab 的安装脚本和讲义在本地准备。
