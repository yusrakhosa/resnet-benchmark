# Viva preparation — likely questions with short answers

## Everyone
* **What is degradation?** Deeper plain nets reach *higher training error* than shallower ones. It is an optimisation difficulty, not overfitting, because overfitting would show low training error.
* **Why do shortcuts help?** A block outputs F(x) + x. If the identity is near-optimal, the solver only pushes F → 0, which is easier than fitting an identity with stacked non-linear layers. Gradients also flow directly through the identity path.
* **Why are plain-56 and ResNet-56 a fair comparison?** Option-A shortcuts add zero parameters, so both have exactly 853,018 parameters (CIFAR-10).
* **Why is your error higher than the paper's?** Shorter schedule (50 vs ~182 epochs), 45k vs 50k training images, one seed vs best-of-5, mixed precision on one GPU.
* **What would you do with more compute?** Run the full 182 epochs, use 5 seeds, train ResNet-110 with warm-up, and train on the full 50k images for the final numbers.

## Yusra (models, CIFAR-10, integration)
* **Walk through the ResNet-20 parameter count.**
  * conv1: 3·3·3·16 = 432, plus BN 32.
  * Stage 1: 3 blocks × (2·2,304 + 64) = 14,016.
  * Stage 2: 13,952 + 2·18,560 = 51,072.
  * Stage 3: 55,552 + 2·73,984 = 203,520.
  * FC: 650.
  * Total: 269,722.
* **Option A vs option B?** Option A subsamples by 2 and zero-pads the new channels (no parameters). Option B uses a 1×1 stride-2 convolution plus BN on shape changes only.
* **Learning-rate schedule?** Starts at 0.1 and is divided by 10 at 50 % and 75 % of training, which matches the paper's 32k/48k of 64k iterations.
* **Why He initialisation?** It keeps activation variance stable through ReLU layers: std = √(2 / fan).

## Zafeer (data, CIFAR-100, ablations)
* **Why a 45k/5k split?** The paper uses it, and it gives a validation set for decisions so the test set is touched only for reporting. It uses a fixed seed, so all members share the same split.
* **What does the overfit-one-batch test prove?** That model, loss, backward pass and optimiser are wired correctly: a correct pipeline can memorise 128 images to 100 %.
* **Why compute normalisation statistics on the training split only?** To avoid leaking test-set information.
* **How to read the no-augmentation ablation?** Training error is lower but test error is higher, a larger generalisation gap. Augmentation acts as a regulariser.
* **Why change one factor at a time?** So any difference can be attributed to that factor alone.

## Faizan (evaluation, error analysis, demo)
* **Why macro-F1?** It weights every class equally. On balanced CIFAR it agrees with accuracy, but it reveals classes that are systematically weak.
* **Why report top-5 on CIFAR-100?** With 100 fine classes, many near-misses are semantically close (e.g. maple vs oak). Top-5 and the superclass analysis capture that.
* **How did you verify the reproduction?** By re-loading every checkpoint and re-evaluating it on the 10k test set: the numbers matched the logged ones.
* **How does the demo pre-process an uploaded photo?** It converts to RGB, resizes to 32×32 with bicubic interpolation, and normalises with the CIFAR mean and std, matching training exactly.
