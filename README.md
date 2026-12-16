# Diffusion-and-FlowMatching
深度学习作业Track A

## 实验代码与复现

本项目比较 DDIM 与 Flow Matching 的少步采样质量和实际耗时。包含两个二维数据集、三个种子、18 个训练模型的实验流程、210 条采样记录及 54 组马尔可夫响应诊断。

- [复现说明](REPRODUCE.md)
- [实验协议](PROTOCOL.md)
- [训练与采样代码](src/experiment.py)
- [马尔可夫响应诊断](src/markov_diagnostic.py)
- [实验结果](results/summary.csv)

## AI 使用说明

本项目使用 OpenAI ChatGPT 辅助实验代码编写、调试、数据整理、图表生成和报告撰写。实验数据来自实际运行记录，研究结论仍需作者独立核验。
