import pandas as pd
from tensorflow.keras.utils import to_categorical 
from tensorflow.keras.layers import TextVectorization


def create_vectorizer(max_tokens=10000, max_len=60):
      #Crée une couche TextVectorization.

      return TextVectorization(
            max_tokens=max_tokens,
            output_mode='int',
            output_sequence_length=max_len
      )

def adapt_vectorizer(vectorizer, X_train):
      #Construit le vocabulaire uniquement avec les textes d'entraînement.

      vectorizer.adapt(X_train)
      return vectorizer


def transform_texts(vectorizer, texts):
      #Transforme les textes en séquences d'indices avec padding.

      return vectorizer(texts)

def get_vocabulary(vectorizer):
      #Retourne le vocabulaire construit par TextVectorization.

      return vectorizer.get_vocabulary()

def encode_labels(labels, num_classes=6):
      #Transform labels into One-Hot Encoded vectors.

      return to_categorical(labels, num_classes=num_classes)
