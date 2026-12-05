# COMP2000 Assessment 1: Neural Networks on CIFAR-10

PyTorch experiments comparing an MLP and CNNs on CIFAR-10, with regularisation and width/depth studies.

## Contents
| File | Description |
|---|---|
| `Exercise_1_MLP.ipynb` | Three-layer MLP (3072-512-256-10) |
| `Exercise_2_CNN.ipynb` | CNN with three trainable layers and MLP vs CNN comparison |
| `Exercise_3_Regularisation.ipynb` | Baseline CNN vs dropout vs data augmentation |
| `Exercise_4_Width_Depth.ipynb` | 3 widths x 3 depths grid (3 seeds each) |
| `requirements.txt` | Python dependencies |

## Dataset
CIFAR-10 (50,000 training / 10,000 test images) is downloaded automatically by `torchvision.datasets.CIFAR10` into `./data` and is not included in this repository. The training set is split once into 45,000 training and 5,000 validation images (`torch.Generator().manual_seed(42)`). The test set is never used for training, tuning or model selection and is evaluated once per final model in Exercises 1 to 3. Exercise 4 uses validation data only.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```
Tested with Python 3.10+ and PyTorch 2.15 (CUDA). Any recent PyTorch 2.x should work. A CUDA GPU is used automatically if available; CPU also works but is slower.

## How to reproduce the results
Open each notebook and choose **Kernel > Restart & Run All**. The notebooks are independent, but Exercise 2 contains the MLP results from Exercise 1 as constants for the comparison, so run Exercise 1 first if you want to check them. Figures and CSV files are written to `./outputs` (created automatically).

Approximate runtime on a CUDA GPU: Exercises 1 to 3 take a few minutes each; Exercise 4 takes about 53 minutes (9 models x 3 seeds x 10 epochs). For a quick test set `SEEDS = [42]` in Exercise 4.

## Reproducibility notes
- Exercise 3 sets a global seed (42). Exercise 4 seeds every run (42, 43, 44).
- Exercises 1 and 2 seed only the train/validation split, so model initialisation and batch order differ between runs. Reruns can differ from the report by about 1 percentage point, which is the same order as the run-to-run variation seen between the Exercise 2 and Exercise 3 baselines.
- Training accuracy in Exercises 1, 2 and 4 is the running average over the final epoch (training mode). In Exercise 3 it is measured in evaluation mode on clean training images after training, so that train-test gaps are comparable.

## Reported results
| Experiment | Train acc. | Val. acc. | Test acc. | Parameters |
|---|---|---|---|---|
| MLP | 67.80% | 52.20% | 51.87% | 1,707,274 |
| CNN | 84.15% | 70.12% | 70.41% | 60,362 |
| CNN, Exercise 3 baseline | 87.52% | 69.80% | 69.90% | 60,362 |
| CNN + dropout (p = 0.3) | 82.43% | 72.94% | 72.16% | 60,362 |
| CNN + augmentation | 75.67% | 73.96% | 73.23% | 60,362 |

Exercise 4 (validation accuracy, mean of three seeds): best W64-D4 77.49% (1,556,106 parameters); W32-D4 77.26% (390,986 parameters).

## Authors
Ramanayake Mihisara, Adasooriya Adasooriya, Rammandalage Rammandala, Ekanayake Ekanayake
