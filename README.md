# DAP-Food: Zero-Shot Food Recognition System

A PyTorch-based implementation of the Direct Attribute Prediction (DAP) model for zero-shot food recognition, designed for low-power, high-accuracy classification of processed food ingredients.

## Overview

This project applies zero-shot object recognition algorithms to food ingredient classification, enabling efficient and accurate identification of processed food items. The system is particularly suitable for applications in the catering industry and various household appliances.

## Key Features

- **Zero-Shot Learning**: Recognizes unseen food classes without requiring training data for each specific class
- **Low Power Consumption**: Optimized for efficient inference on resource-constrained devices
- **High Accuracy**: Achieves reliable classification performance through attribute-based learning
- **DAP Model Implementation**: Based on the Direct Attribute Prediction approach

## Methodology

This implementation is based on the research paper:
> "Learning To Detect Unseen Object Classes by Between-Class Attribute Transfer"

The DAP (Direct Attribute Prediction) model learns to predict semantic attributes from visual features, enabling classification of novel classes through attribute transfer.

## Dataset

The system is trained on a dataset containing 5 food categories:
- Cucumber (黄瓜)
- Potato (土豆) 
- Tomato (西红柿)
- Eggplant (茄子)
- Bamboo shoots (竹笋)

Each category contains 100 images, with 70 images used for training and 30 for testing.

## Project Structure

```
DAP-Food/
├── codes/                          # Main source code
│   ├── getFeature.py              # Feature extraction using GoogleNet
│   ├── attributesToClasses.py     # Attribute-to-class mapping
│   ├── featureToAttributes.py     # Feature-to-attribute prediction
│   ├── modelTest.py               # Model testing and evaluation
│   ├── model_*.pth                # Trained model weights
│   └── test_codes/                # Additional test scripts
├── pictures_new/                   # Original image dataset
├── pictures_tensor/                # Preprocessed tensor data
├── tensorboard/                    # Training logs
├── attributes.txt                  # Attribute definitions
└── class.txt                       # Class labels
```

## Installation

### Prerequisites

- Python 3.7+
- PyTorch 1.8+
- torchvision
- numpy
- pandas
- PIL (Pillow)
- imageio

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd DAP-Food
```

2. Install required packages:
```bash
pip install torch torchvision numpy pandas pillow imageio
```

3. Set up the environment:
```bash
# Create virtual environment (optional)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

## Usage

### Feature Extraction

Extract features from food images using GoogleNet:

```bash
python codes/getFeature.py
```

### Training

Train the attribute prediction models:

```bash
python codes/featureToAttributes.py
```

Train the classification model:

```bash
python codes/attributesToClasses.py
```

### Testing

Evaluate the trained model:

```bash
python codes/modelTest.py
```

## Model Architecture

The system consists of three main components:

1. **Feature Extractor**: GoogleNet backbone for visual feature extraction
2. **Attribute Predictor**: Multiple binary classifiers for attribute prediction
3. **Class Classifier**: Final classification layer mapping attributes to classes

## Performance

The model achieves competitive accuracy on the food recognition task while maintaining low computational requirements suitable for edge deployment.

## Applications

- **Restaurant Industry**: Automated food recognition for inventory management
- **Smart Kitchen Appliances**: Intelligent food identification systems
- **Nutritional Analysis**: Automated food logging and analysis
- **Food Safety**: Quality control and contamination detection

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this code in your research, please cite the original paper:

```bibtex
@article{lampert2009learning,
  title={Learning to detect unseen object classes by between-class attribute transfer},
  author={Lampert, Christoph H and Nickisch, Hannes and Harmeling, Stefan},
  journal={2009 IEEE conference on computer vision and pattern recognition},
  pages={951--958},
  year={2009},
  organization={IEEE}
}
```

## Contact

For questions and support, please open an issue in the repository.

---

**Note**: This implementation is for research and educational purposes. For commercial applications, please ensure compliance with relevant regulations and obtain necessary permissions.
