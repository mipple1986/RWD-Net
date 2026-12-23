# 专精学生的损失配置（用于文档）
# 实际配置在 losses/specialized_loss.py 的 SPECIALIZED_CONFIGS

specialized_students:
  baseline:
    losses: ["bce", "dice"]
    target_weights: [1.0, 0.5]

  cbdice:
    losses: ["bce", "dice", "cbDice"]
    target_weights: [0.5, 0.3, 1.0]

  vtdl:
    losses: ["bce", "dice", "vtdl"]
    target_weights: [0.5, 0.3, 1.0]

  clce:
    losses: ["bce", "dice", "clce"]
    target_weights: [0.5, 0.3, 1.0]

  bdu:
    losses: ["bce", "dice", "bdu"]
    target_weights: [0.5, 0.3, 1.0]

  focal_tversky:
    losses: ["bce", "dice", "ft"]
    target_weights: [0.5, 0.3, 1.0]

  sac:
    losses: ["bce", "dice", "sac"]
    target_weights: [0.5, 0.3, 1.0]

  multiscale:
    losses: ["bce", "dice", "ms"]
    target_weights: [0.5, 0.3, 1.0]

# 自动加权参数
auto_weight:
  warmup_epochs: 5       # 前 5 epoch 用固定权重
  reg_weight: 0.01       # 软约束强度
  weight_min: 0.05       # 权重下界
  weight_max: 10.0       # 权重上界