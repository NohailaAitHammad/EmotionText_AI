from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
      Input,
      Embedding,
      SimpleRNN,
      LSTM,
      Dense,
      Dropout
)
import tensorflow as tf
import os
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import time


def build_recurrent_model(vocab_size, recurent_type="SimpleRNN",embedding_dim=64,units=64,max_len=60, learning_rate=0.001 ):
      # Build a recurrent neural network for emotion classification.

      if recurent_type == "SimpleRNN":
            recurent_layer= SimpleRNN(units)
      elif recurent_type == "LSTM":
            recurent_layer= LSTM(units)
      else:
            raise ValueError("Unsupported reccurent type")
      
      model= Sequential([
                  Input(shape=(max_len,), dtype='int64'),
                  Embedding(input_dim=vocab_size,output_dim=embedding_dim, mask_zero=True),
                  Dropout(0.2),
                  recurent_layer,
                  Dropout(0.3),
                  Dense(units=6, activation="softmax")
            ])

      optimizer = tf.keras.optimizers.Adam(
            learning_rate=learning_rate
      )

      model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=['accuracy'])

      return model

def create_callbacks(model_name):

      checkpoint = ModelCheckpoint(
            filepath=f"models/best_{model_name}.keras",
            monitor='val_loss',
            mode='min',
            save_best_only=True,
            verbose=1
      )

      early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=3,
            mode='min',
            restore_best_weights=True,
            verbose=1
      )

      return [checkpoint, early_stopping]

def train_model(model, model_name, X_train, y_train, X_val, y_val, class_weights, epochs=20, batch_size=32):

      callbacks = create_callbacks(model_name)

      start_time= time.perf_counter()

      history= model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size, class_weight=class_weights, callbacks=callbacks,
            verbose=1,
            validation_data=(X_val, y_val))

      end_time = time.perf_counter()

      training_time= end_time - start_time

      print(f"Training time ({model_name}) : { training_time :.2f} seconds")

      return history, training_time
