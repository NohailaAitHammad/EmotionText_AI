import pandas as pd
from tensorflow.keras.utils import to_categorical 
import nltk
from nltk.tokenize import word_tokenize
from tensorflow.keras.preprocessing.sequence import pad_sequences

def tokenizer(text):

      if not isinstance(text, str):
            return []

      return word_tokenize(text.lower())

from collections import Counter

def build_vocabulary(tokenized_texts, max_vocab_size=10000):

      word_counts = Counter()

      for tokens in tokenized_texts:
            word_counts.update(tokens)

      vocab = {
            "<PAD>":0,
            "<OOV>":1
      }

      most_common_words = word_counts.most_common(max_vocab_size -2)

      for word, count in most_common_words:
            vocab[word] = len(vocab)

      return vocab

def sequences_index(tokens, vocab):
      if not isinstance(tokens, list):
            return []
      
      sequences = [
            vocab.get(word, vocab['<OOV>'])
            for word in tokens
      ]
      return sequences

def preprocessing_data(df, train=True):

      # Tokenization
      df['tokens'] = df['clean_text'].apply(tokenizer)

      #Vocabulaires
      if train:
            vocab = build_vocabulary(df['tokens'])
      
      # Conversation aux indices
      df['sequence'] = df['tokens'].apply(sequences_index, args=(vocab,))

      #Padding
      X = pad_sequences(
      df['sequence'],
      maxlen=60,
      padding='post',
      truncating='post',
      value=0
      )

      #OneHotEnoder
      y = to_categorical(df['label'], num_classes=6)

      return (X, y)
