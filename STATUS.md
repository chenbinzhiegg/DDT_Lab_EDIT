# EDIT 当前进度

基于 Template 159bf91 创建，初始提交 e6165e6。E01-A、B 已完成。Isaac Lab 仿真已退出，未训练或连接真机。

- env_isaaclab 下 python lab.py check 通过 4 个入口与 13 个资产；python lab.py plan 为备用行走线 ec8aa5dc41d41233b310562e201bb0707c91045ccc96440ff293dd37a587e003；python -m unittest discover -s tests -v 共 16 项通过。
- python scripts/np3o/check_edit.py 核对同级 EGG B3 SHA-256 通过。真实权重、合成输入，历史编码层最大误差 0.30975 → 1.43e-6，当前分支 0.13710 → 7.15e-7。未写权重。无闭环表现结论。
- [E01-B](experiments/E01.md) 在 runs/e01b01 完成 480 回合。基线和理想补偿 clean 16/16、noise 61/64；故障及三种编辑均 0/16、0/64。网络入口回放补偿有效，完整策略有旁路残差。16 项原测试复跑通过。
- 建议下一步分离 Observer、TrackingPolicy 和 Landing 的影响，保留本轮失败对照。E02、E03 尚未执行。
- [E01-C](experiments/E01-C.md) 完成，runs/e01c01/OTL.pt 已冻结。带噪独立组 119/128，基线 122/128，故障 0/128，联合无安全违规。误跑和中断见实验卡，仿真已结束。19 项测试通过。下一步可做 E02 盲测，需单独隔离故障信息。本轮没有训练或真机操作。
- [E02](experiments/E02.md) 已完成，Isaac Lab 已退出。runs/e02a 下保留全部私有评测数据与 models 导出件。8 轮盲测诊断 6/6，联合标准 0/6，未晋级。19 项原测试通过，独立复核每组 NPZ 计数和模型偏置范数。未训练或部署。下一步建议单独验证多模块编辑和故障撤销策略。
- [E02-B](experiments/E02-B.md) 完成。runs/e02b01/models 仅作研究。六例持续故障 2837/3072，零违规；撤销后 493/3072、720 回合违规。严格 0/6。CPU 导出回放最大差 6.08e-6，单测 21 项通过。仿真已退出，未训练或部署。建议下一步在仿真中独立评估故障解除检测与回退。
- [E02-C](experiments/E02-C.md) 初版与单次校准完成，runs/e02c01、runs/e02c02。在线 275/384，违规 2，健康误启 1。未晋级。21 个已有测试通过。仿真已结束；下一步重点降低检出延迟与漏检。

- [E04](experiments/E04.md) 无训练反向跳转已验证，runs/e04d/trimmed.pt 无噪声 63/64、带噪 55/128，完整批次有越界，不部署。23 项测试通过，仿真已退出。下一步若继续先分析落地制动。
