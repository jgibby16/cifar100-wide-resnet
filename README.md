# cifar100-wide-resnet

A pre-activation Wide Residual Network for CIFAR-100, implemented in PyTorch, with the hyperparameter experiments used to choose the final configuration.

CIFAR-100 has 60,000 32x32 colour images in 100 classes. The official 50,000-image training set is split 80/20 into training and validation sets, stratified by class, and the official 10,000-image test set is used once at the end.

## Model

Blocks use the pre-activation ordering (batch norm, ReLU, convolution) and the network is widened by a multiplier `k` instead of being made deeper. Depth is `6N + 4`, so `N=2, k=8` gives WRN-16-8 with 11.0 million parameters.

## Results

All numbers below come from short runs: 10 or 15 epochs, a constant learning rate, no weight decay and no data augmentation.

**Final model.** WRN-16-8 trained for 15 epochs with SGD (learning rate 0.1, momentum 0.9, batch size 64) reached **56.0% test accuracy**.

**Grid search** (WRN-16-4, Adam), sorted by validation accuracy:

| Batch size | Epochs | Learning rate | Train accuracy | Validation accuracy |
|---|---|---|---|---|
| 64 | 15 | 0.0005 | 90.3% | 54.8% |
| 64 | 15 | 0.001 | 91.5% | 54.0% |
| 128 | 15 | 0.001 | 93.0% | 53.5% |
| 128 | 10 | 0.001 | 67.7% | 53.2% |
| 64 | 10 | 0.001 | 69.8% | 52.6% |
| 64 | 10 | 0.0005 | 71.6% | 51.9% |
| 128 | 15 | 0.0005 | 91.1% | 51.2% |
| 128 | 10 | 0.0005 | 71.4% | 50.1% |

**One-at-a-time comparisons** (10 epochs each): width multiplier 8 beat 2 and 4, and SGD with momentum beat Adam.

### What the numbers say

The 15-epoch runs reach about 90% training accuracy and 54% validation accuracy. The model memorizes the training set long before it generalizes, which is what you expect without augmentation or weight decay. Published Wide ResNet results on CIFAR-100 are far higher and use both, along with a learning-rate schedule and many more epochs. `train.py` has flags for all three:

```bash
python train.py --augment --cosine --weight-decay 5e-4 --epochs 100
```

That configuration has not been run yet, so no number is reported for it here.

### A correction

In the original experiments the blocks created a dropout layer but never applied it, so the "dropout 0.0 versus 0.25" comparison trained the same network twice and the 56.0% model had no dropout. The block in `model.py` now applies dropout between its two convolutions. The results above predate that fix, and the dropout comparison should be rerun.

## Run it

```bash
pip install -r requirements.txt
python train.py            # downloads CIFAR-100 on first run; trains WRN-16-8 and prints test accuracy
python experiments.py      # grid search and one-at-a-time comparisons on the validation split
```

A GPU is strongly recommended.

## Files

| File | Purpose |
|---|---|
| `model.py` | Pre-activation block and Wide ResNet |
| `data.py` | CIFAR-100 download, stratified split and loaders |
| `train.py` | Training loop, evaluation and command-line options |
| `experiments.py` | Grid search and width, dropout and optimizer comparisons |

## References

- Zagoruyko and Komodakis, "Wide Residual Networks," BMVC 2016.
- He et al., "Identity Mappings in Deep Residual Networks," ECCV 2016.

## License

MIT. See [LICENSE](LICENSE).
