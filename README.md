# cifar100-wide-resnet

A pre-activation Wide Residual Network for CIFAR-100, implemented in PyTorch, with the hyperparameter experiments used to choose the final configuration.

CIFAR-100 has 60,000 32x32 colour images in 100 classes. The official 50,000-image training set is split 80/20 into training and validation sets, stratified by class, and the official 10,000-image test set is used once at the end.

## Model

Blocks use the pre-activation ordering (batch norm, ReLU, convolution) and the network is widened by a multiplier `k` instead of being made deeper. Depth is `6N + 4`, so `N=2, k=8` gives WRN-16-8 with 11.0 million parameters.

## Results

| Run | Epochs | Augmentation, weight decay, cosine schedule | Validation accuracy | Test accuracy |
|---|---|---|---|---|
| WRN-16-8, SGD | 100 | Yes | 77.09% | **77.35%** |
| WRN-16-8, SGD | 15 | No | 57.90% | 58.10% |

Both runs use SGD with momentum 0.9, learning rate 0.1 and dropout 0.25. The 100-epoch run uses batch size 128, random crops and horizontal flips, weight decay 5e-4 and a cosine learning-rate schedule:

```bash
python train.py --augment --cosine --weight-decay 5e-4 --epochs 100 --batch-size 128
```

The 15-epoch run reaches 88% training accuracy against 58% validation accuracy: without augmentation the network memorizes the training set long before it generalizes. With augmentation, training and validation accuracy stay close for the first half of training (83% and 66% at epoch 50), and most of the final gain arrives as the cosine schedule lowers the learning rate (75% validation at epoch 75, 77% at epoch 100).

### Hyperparameter experiments

These are short runs on the validation split (WRN-16-4 unless noted, no augmentation, one run per setting). The test set is not used.

**Grid search** (Adam), sorted by validation accuracy:

| Batch size | Epochs | Learning rate | Train accuracy | Validation accuracy |
|---|---|---|---|---|
| 64 | 15 | 0.001 | 89.8% | 54.6% |
| 64 | 10 | 0.0005 | 72.7% | 54.3% |
| 128 | 15 | 0.001 | 91.1% | 54.2% |
| 64 | 15 | 0.0005 | 92.0% | 53.2% |
| 64 | 10 | 0.001 | 69.7% | 52.3% |
| 128 | 10 | 0.001 | 69.8% | 51.0% |
| 128 | 10 | 0.0005 | 70.8% | 50.0% |
| 128 | 15 | 0.0005 | 93.0% | 49.2% |

**One-at-a-time comparisons** (10 epochs, batch size 128):

| Setting | Validation accuracy |
|---|---|
| Width multiplier 2 / 4 / 8 | 47.2% / 49.5% / 51.5% |
| Dropout 0.0 / 0.25 | 52.8% / 52.5% |
| Adam (lr 0.001) / SGD with momentum (lr 0.1) | 50.2% / 51.1% |

### How much to read into these

Four of the runs above are the same configuration (WRN-16-4, Adam, learning rate 0.001, batch size 128, 10 epochs): one in the grid search, the width-4 run, the dropout-0.0 run and the Adam run. They scored 51.0%, 49.5%, 52.8% and 50.2%, a spread of about 3 points from random initialization and data order alone.

So the dropout and optimizer differences, and most of the differences inside the grid search, are within noise. The width trend (wider is better) is consistent in direction but would need repeated runs to confirm. The clear effect in this project is the training recipe: augmentation, weight decay, a schedule and more epochs moved test accuracy from 58% to 77%.

### History

An earlier version of the block created a dropout layer without applying it. That version scored 56.0% test accuracy in the 15-epoch setting. The code and every number above use the corrected block.

## Run it

```bash
pip install -r requirements.txt
python train.py            # downloads CIFAR-100 on first run; 15-epoch WRN-16-8 baseline
python experiments.py      # grid search and one-at-a-time comparisons on the validation split
```

A GPU is strongly recommended. On an RTX 4090 the 100-epoch run takes about 75 minutes.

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
