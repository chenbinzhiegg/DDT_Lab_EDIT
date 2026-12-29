# DDT_Lab_EDIT · D1H 策略权重编辑

[阶段总结与后续研究](docs/stage-01.md) · [实验任务索引](experiments/README.md)

研究问题：给定冻结策略和闭环轨迹，LLM 能否在有限仿真预算内直接修改网络权重，恢复传感器故障下的控制，并保留正常表现？

## 从这里开始

在本仓库根目录使用装有 PyTorch 的 Python。以下命令只执行离线检查。

```bash
python lab.py check
python lab.py plan
python -m unittest discover -s tests -v
python scripts/np3o/check_edit.py
```

| 实验线 | 数据与接口 | 入口 |
|---|---|---|
| D1H 平地行走 | Template 159bf91，10×33，10 ms，需单独训练基线 | [模板操作](TEMPLATE.md) · [配置](experiment.json) |
| D1H 90° 跳转 | EGG 0ae910a 的 B3，10×36，20 ms | [实验索引](experiments/README.md) · [进度](STATUS.md) |

默认研究线是跳转。lab.py plan 只描述备用行走训练。不要混用两套资产、任务注册或 checkpoint。B3 检查默认只读同级 DDT_Lab_EGG，可用 --library 指定含 logs 的根目录。仓库保存[协议](docs/spin90/benchmark/protocol.json)、评分和历史成绩快照。仿真需另用 EGG 协议指定的 3acf68c 环境与加载器，在隔离副本接入实验，不修改原仓库。全部新输出写入本仓库 runs/ 下的唯一目录。

方法依据：Cho 等，Large Language Models Can Edit Robot Policies in Weight Space，用户提供的 EDIT.pdf，§3 和附录。这里研究回合间离线编辑，在线连续部署和真机不在范围内。
