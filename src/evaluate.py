import matplotlib.pyplot as plt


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
