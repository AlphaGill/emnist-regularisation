# Regularisation on EMNIST Balanced

How much regularisation helps a small character classifier? A three-layer PyTorch MLP reached **86.2% validation accuracy and 85.0% test accuracy** with light dropout and L2 regularisation across 47 character classes.

## Inspect the recorded runs

```sh
python analyse.py
```

The [learning curves](runs.csv) contain epoch 0 through 100 for 15 original model-selection runs and one later augmentation experiment. The analysis ranks models by final validation accuracy, breaking ties with lower validation cross-entropy. It excludes the follow-up experiment from selection. The full study also compared ten supplied reference configurations, which are excluded from this repository.

| Configuration | Validation accuracy | Validation cross-entropy |
| --- | ---: | ---: |
| Dropout, 70% retention | 83.56% | 0.487 |
| Dropout, 97% retention + L2 (0.0005) | 86.19% | 0.410 |
| Random affine augmentation, separate follow-up | 86.30% | 0.398 |

The selected model was evaluated once on the test set. Augmentation reduced the gap between training and validation loss, but its validation advantage amounted to just 17 images out of 15,800. All experiments used one seed, so that small difference is inconclusive.

## Run the model

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python train.py
python train.py --augment
```

Without data, both training commands run a one-epoch smoke test on synthetic inputs. To train on [EMNIST Balanced](https://www.nist.gov/itl/products-and-services/emnist-dataset), supply `emnist-train.npz` and `emnist-valid.npz` in a data directory. Each file needs an `inputs` array of 28×28 images with pixel values from 0 to 255 and a `targets` array of labels from 0 to 46.

```sh
python train.py --data data --epochs 100
python train.py --data data --epochs 100 --augment
```

The standalone training script uses three 128-unit ReLU layers, Xavier initialisation, Adam at 0.0001 and batches of 100. [Regularisation helpers](regularisation.py) implement L1, L2, elastic net and per-image affine transforms. The recorded runs used a fixed split of 100,000 training and 15,800 validation examples. A different split can change the results.

Individual project by Aryandeep Singh Gill at the University of Edinburgh. This edition contains the original regularisation functions, aggregate learning curves and a standalone training script. It excludes the course branch, teaching notebook, datasets and model checkpoints.
