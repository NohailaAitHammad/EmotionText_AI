import matplotlib.pyplot as plt

import pandas as pd
from sklearn.metrics import (
      accuracy_score,
      precision_score,
      recall_score,
      f1_score
)
import re
from tensorflow.keras.utils import to_categorical

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import tensorflow as tf
import json
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization
import joblib

def plot_training_history(history, model_name):

      fig, axes = plt.subplots(1, 2, figsize=(14, 5))

      # Accuracy
      axes[0].plot(history.history["accuracy"], label="Train Accuracy")
      axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy")
      axes[0].set_title(f"{model_name} - Accuracy")
      axes[0].set_xlabel("Epochs")
      axes[0].set_ylabel("Accuracy")
      axes[0].legend()

      # Loss
      axes[1].plot(history.history["loss"], label="Train Loss")
      axes[1].plot(history.history["val_loss"], label="Validation Loss")
      axes[1].set_title(f"{model_name} - Loss")
      axes[1].set_xlabel("Epochs")
      axes[1].set_ylabel("Loss")
      axes[1].legend()

      plt.tight_layout()
      plt.show()


def evaluate_validation(y_true, y_pred, model_name):
      return {
            "Model": model_name,
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision Macro": precision_score(
                  y_true, y_pred, average="macro", zero_division=0
            ),
            "Recall Macro": recall_score(
                  y_true, y_pred, average="macro", zero_division=0
            ),
            "F1 Macro": f1_score(
                  y_true, y_pred, average="macro", zero_division=0
            )
      }
