# 大模型的统计实验室（book-llm）

本书基于开源实验项目 [`stat-llm-lab`](https://github.com/sunbjt/stat-llm-lab)，使用 R 语言的 `torch` 与 `luz` 深度学习框架，系统讲解如何从零构建、诊断、评测并部署现代大语言模型，并从统计学视角深入剖析各类前沿架构的得失。

## 目录结构

```text
book-llm/
├── _quarto.yml          # Quarto Book 核心配置（HTML + Typst 双输出）
├── index.qmd            # 前言与全书导读
├── OUTLINE.md           # 逐章详细大纲与原仓库脚本映射表
├── WRITING_GUIDE.md     # 全书写作规范、四段式体例与代码/图表标准
├── chapters/            # 各章正文（01~17 章 + 附录 A/B）
├── R/                   # 提炼后的教学版核心模块（与正文严格同步）
├── scripts/             # 分钟级 CPU Toy 示例与全量 GPU 训练入口
├── data-sample/         # 轻量级示例语料、Checkpoint CSV 日志与评测子集
└── assets/              # 静态 UI 截图与导出图片
```

## 本地预览与构建

需要安装 [Quarto](https://quarto.org/)（`>= 1.4`）与 R（`>= 4.5`）：

```bash
# 预览 HTML 电子书
quarto preview

# 构建 HTML 与 Typst PDF
quarto render --to html
quarto render --to typst
```

## 与 `stat-llm-lab` 的关系

- `stat-llm-lab` 保留完整实验历史、全量训练脚本与原始调研记录；
- `book-llm` 在此基础上提炼出**教学主干代码**（`R/` + `scripts/`）与可执行的**微缩 CPU 示例**，全量语料与预训练权重可通过[魔搭社区（ModelScope）](https://modelscope.cn/datasets/sunbjt/data-stat-llm-lab)或 [HuggingFace](https://huggingface.co/datasets/sunbjt/Rtomic) 获取。
