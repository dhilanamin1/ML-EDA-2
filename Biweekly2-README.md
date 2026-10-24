# Biweekly Report

# Dhilan Amin

## LearningRate_BatchSize_SGDR_CIFAR10.ipynb

In this file I test two papers from the lectures on training neural networks, "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour" (Goyal et al., Session 5) and "SGDR: Stochastic Gradient Descent with Warm Restarts" (Loshchilov and Hutter, Session 6), on CIFAR-10 with a small convolutional network in Keras, using 40 trained networks with key settings repeated over three seeds.

**Batch size.** At a fixed learning rate, a 16× larger batch made 16× fewer updates and lost 6.5 points of validation accuracy (0.618 to 0.553). The linear scaling rule reproduced the paper's matching training curves at ×4. At ×16 the scaled rate never learned without warmup (0.099, random guessing), and with warmup it was still the wrong rate. A learning-rate sweep showed that the best rate grew about 4× (0.01 to 0.04) rather than the predicted 16×, and at that rate batch 1024 matched batch 64 (0.611 against 0.615) while overfitting far less. Measuring the gradient directly showed its noise falling like 1/n (0.274, 0.063 and 0.015 against 0.25, 0.0625 and 0.0156), which is the reasoning behind the rule.

**Learning-rate schedules.** Holding everything else fixed, every schedule that lowers the rate beat a constant rate by 2.4 to 3.9 points. The best three (SGDR with T0=10 and Tmult=1 at 0.632, step decay at 0.631, SGDR with T0=10 and Tmult=2 at 0.629) were tied within one standard deviation. Restarts gave strong models at the end of each cycle, and snapshot ensembles added about 1 point for free, while averaging three independently trained networks added 3 to 5 points.

**Test set.** The chosen single schedule scores 62.9% (validation 63.2%), and the chosen ensemble 67.3%. The most common mistakes are cat and dog confused with each other, and automobile and truck.

## Running it

1. Download the CIFAR-10 image folders from https://github.com/YoongiKim/CIFAR-10-images (Code → Download ZIP) and put the `train` and `test` folders in a folder named `Data` next to the notebook.
2. Install the requirements: `pip install tensorflow pandas matplotlib jupyter`.
3. Run the notebook top to bottom. Training all 40 networks took about 3.5 hours on a 2-core CPU. Each run is saved to `results/`, and finished runs are loaded instead of retrained, so later re-runs take minutes.

`Data/` and the saved weight files are left out of this repository because of their size.
