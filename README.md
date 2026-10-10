# IndustrialVision: Steel Surface Defect Classification

IndustrialVision is a computer vision project for classifying steel surface defects using transfer learning with a pretrained ResNet-18 model and PyTorch.

The project includes data preparation, duplicate-aware dataset splitting, model fine-tuning, evaluation, and single-image inference.

## Problem

Surface defects can affect steel quality and manufacturing reliability. This project explores how deep learning can classify six types of defects from images.

## Defect classes

- Crazing
- Inclusion
- Patches
- Pitted surface
- Rolled-in scale
- Scratches

## Dataset

The project uses the NEU-DET steel surface defect image dataset, organized into six class folders.

Expected local structure:

    data/
      organized/
        crazing/
        inclusion/
        patches/
        pitted_surface/
        rolled-in_scale/
        scratches/

Obtain the dataset from its original or authorized distribution source and follow the applicable dataset terms. The dataset itself is not included in this repository.

## Methodology

- Model: ResNet-18 with pretrained ImageNet weights
- Framework: PyTorch and Torchvision
- Input resolution: 224 × 224
- Training: fine-tune the final residual block (`layer4`) and classification head
- Optimization: AdamW with separate learning rates for `layer4` and `fc`
- Data augmentation: horizontal and vertical flips, and random rotation during training
- Evaluation: accuracy, macro-F1, per-class precision/recall/F1, and confusion matrix
- Reproducibility: fixed random seed and a saved dataset split

Exact byte-identical images are grouped so that they cannot cross the train, validation, and test partitions.

## Held-out test results

Results from the duplicate-aware fine-tuning experiment:

| Metric | Result |
|---|---:|
| Test accuracy | 99.07% |
| Test macro-F1 | 99.07% |
| Best validation macro-F1 | 97.68% |
| Test images | 216 |
| Correct test predictions | 214 / 216 |

Test accuracy and macro-F1 are calculated on the held-out NEU-DET test partition. These results do not establish equivalent performance on new factories, cameras, materials, or real production lines. The dataset is relatively small, and additional external validation is needed.

## Project structure

    industrialvision/
      data/                     # Local dataset; not committed
      outputs/
        finetune/
          best_resnet18.pth     # Trained checkpoint
          metrics.json
          classification_report.json
          confusion_matrix.png
          training_curves.png
          training_history.csv
          data_split.csv
      src/
        prepare_data.py
        train.py
        finetune.py
        predict.py
      requirements.txt
      README.md
      .gitignore

## Setup

Python 3.13 was used for development. Create and activate a virtual environment:

    python -m venv .venv

Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements.txt

Place the dataset in `data/organized/` using the six class folders shown above.

## Train and evaluate

Run the fine-tuning experiment:

    python .\src\finetune.py

The script saves the model checkpoint, metrics, split manifest, classification report, confusion matrix, and training curves under `outputs/finetune/`.

The training script uses pretrained ResNet-18 weights; an internet connection may be needed on the first run if those weights are not cached.

## Run inference

After training has generated `outputs/finetune/best_resnet18.pth`, predict a defect class for an image:

    python .\src\predict.py "data\organized\crazing\crazing_110.jpg"

The script prints the predicted class, its model confidence, and the probability assigned to each class.

Confidence is a model output, not a guarantee that a prediction is correct.

## Limitations and future work

- Validate on an independent dataset and, ideally, real production-line images.
- Investigate near-duplicate images and possible dataset-specific biases.
- Compare against additional architectures and training strategies.
- Assess calibration, robustness to lighting and blur, and per-class error patterns.
- Explore deployment constraints such as inference latency and model size.

## Reproducibility

The fine-tuning experiment uses random seed 42 and saves the image-level partition manifest. Results can vary with software versions, pretrained weights, hardware, and other environmental differences.

## Acknowledgements

Dataset: NEU-DET steel surface defect dataset. Please cite the original dataset publication and follow its distribution terms when using or redistributing the data.

Model implementation: PyTorch and Torchvision.
