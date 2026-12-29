# EDIT 当前进度

基于 Template 159bf91 创建，初始提交 e6165e6。实验设计与 E01-A 已完成。未启动训练、Isaac Lab 仿真或真机。

- env_isaaclab 下 python lab.py check 通过 4 个入口与 13 个资产；python lab.py plan 为备用行走线 ec8aa5dc41d41233b310562e201bb0707c91045ccc96440ff293dd37a587e003；python -m unittest discover -s tests -v 共 16 项通过。
- python scripts/np3o/check_edit.py 核对同级 EGG B3 SHA-256 通过。真实权重、合成输入，历史编码层最大误差 0.30975 → 1.43e-6，当前分支 0.13710 → 7.15e-7。未写权重。无闭环表现结论。
- 下一步按 [E01-B](experiments/E01.md) 实现隔离回放与故障注入，核对原始观测旁路。E02、E03 仅完成设计。更换机器须提供协议指定的 EGG 代码、资产与 B3。
