# 年报 AI 实质性识别演示

## 离线复核已发布的错例

在仓库根目录运行 `python demo/explore.py`，再双击生成的 `errors.html`。不需要安装模型、Gradio 或训练依赖。运行时会读取六份 errors JSONL，按样本编号检查原文及标签的一致性，拒绝同配置重复编号。可通过 `--out 文件名.html` 指定输出位置。

页面包含所有入选的测试集原文片段，支持按训练配置、误报、漏报、三组共同错例及关键词筛选。这里只能比较已记录的错例，无法重建完整预测分布或评估新文本。

## 查看新文本的关键词

从仓库根目录运行以下命令，使用 Python 3.10 或更高版本。

```bash
python -m venv demo/venv
. demo/venv/bin/activate
python -m pip install 'gradio>=5.49,<6' 'huggingface-hub<1'
python demo/app.py
```

打开 <http://127.0.0.1:7860/>。可粘贴公开年报或选择示例。「提取关键句」在本地按关键词数量排序，不给出分类。两种模式都使用前 3000 字，至少需要 20 字。高亮仅帮助定位用词，不能解释模型决策。

## 可选的教师模型评分

仓库未附带 Jev 脚本或 QLoRA 权重。没有脚本时评分按钮禁用，仍可提取关键句。已有兼容 Jev 环境时设置 `JEV_SCORE_SCRIPT` 指向受信任的本地 Python 脚本后再启动。默认检查 `~/workspace/skills/openrouter/bin/jev_score.py`。脚本需接受 `--state` 和 `--questions @文件`，并在标准输出返回含 `substance.score`（0–4）及 `substance.probabilities` 的 JSON。

点击「教师模型打分」可能消耗 OpenRouter 额度，文本会交给外部脚本处理。只使用公开数据。结果来自教师模型，不是微调模型预测。

| 分数 | 口径 |
|---|---|
| 1 | 套话或蹭热点 |
| 2 | 提到 AI，无具体行动 |
| 3 | 一般性布局或规划 |
| 4 | 具体项目、产品或研发 |
| 5 | 有金额、人员、专利或落地等具体投入 |

分数 ≤1.5 记为非实质，≥2.5 记为实质，中间带存疑。运行 `python demo/test_demo.py` 可离线检查数据和界面输出逻辑。
