# ML Pipeline Boilerplate

A production-ready ML pipeline with preprocessing, multiple model backends, evaluation metrics, cross-validation, and serialization.

## Features

- **Modular pipeline**: DataPreprocessor → Model → Evaluation
- **Multiple models**: Random Forest, Logistic Regression, Gradient Boosting, SVM
- **Plugin architecture**: Register new models via `@ModelFactory.register`
- **Automatic scaling**: StandardScaler integration
- **Full metrics**: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
- **Feature importance**: Extracted automatically when available
- **Cross-validation**: Built-in k-fold CV
- **Serialization**: Save/load trained pipelines

## Usage

```python
from pipeline import MLPipeline, MLConfig
import pandas as pd

df = pd.read_csv("data.csv")
config = MLConfig(target_col="target", model_type="random_forest")
pipeline = MLPipeline(config).train(df)

print(pipeline.report())
print(pipeline.cross_validate(df))
pipeline.save_model("model.pkl")
```

## Quick Demo

```bash
pip install -r requirements.txt
python pipeline.py
```
