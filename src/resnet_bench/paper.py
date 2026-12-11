"""Reference numbers from He, Zhang, Ren, Sun - "Deep Residual Learning for Image Recognition", CVPR 2016.
Owner: Faizan Bukhari."""

PAPER = "He et al., Deep Residual Learning for Image Recognition, CVPR 2016 (arXiv:1512.03385)"

# Table 6: CIFAR-10 test error (%) - best of 5 runs except where noted
CIFAR10_TEST_ERR = {20: 8.75, 32: 7.51, 44: 7.17, 56: 6.97, 110: 6.43}
CIFAR10_110_MEAN_STD = (6.61, 0.16)  # ResNet-110 mean +- std over 5 runs
PARAMS_M = {20: 0.27, 32: 0.46, 44: 0.66, 56: 0.85, 110: 1.7}

# Training recipe (Sec. 4.2)
RECIPE = dict(optimizer="SGD", momentum=0.9, weight_decay=1e-4, batch_size=128, lr=0.1,
              lr_drops="/10 at 32k and 48k iterations", total_iters=64000, split="45k/5k train/val",
              augmentation="4-px zero pad, random 32x32 crop, horizontal flip", shortcut="option A (zero-pad)",
              init="He (Kaiming) normal", resnet110_warmup="lr 0.01 until train error < 80% (~400 iters)")

# Fig. 6 (qualitative): plain nets get WORSE with depth (plain-56 > plain-20 training and test error),
# while ResNets get BETTER with depth. The paper gives no table for the plain CIFAR nets, so we only
# compare the trend, not exact numbers.
PLAIN_TREND = "plain-56 has higher train AND test error than plain-20 (degradation)"
