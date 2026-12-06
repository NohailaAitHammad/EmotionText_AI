import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

def clean_text(text):

      text = text.lower()

      text  = re.sub(r'(http?://\S+@\w+)', '', text)

      text = re.sub(r'[^A-Za-z\s]', '', text)

      # stop_words = set(stopwords.words('english'))

      # text = " ".join(word for word in text.split() if word not in stop_words)
      
      text = " ".join(word for word in text.split() if word)

      text = ' '.join(text.split())

      return text


def cleaning_data(df):
      # nettoyage des données

      df_clean = df.copy()

      df_clean = df_clean.drop_duplicates()
      df_clean = df_clean.reset_index(drop=True)

      conflics = df_clean.groupby('text')['label'].nunique().reset_index(name='number_of_labels')

      conflics = conflics[conflics['number_of_labels'] > 1]

      df_clean = df_clean[~df_clean['text'].isin(conflics['text'])].copy()

      df_clean['clean_text'] = df['text'].apply(clean_text)

      emotion_mapping = {
            0: "sadness",
            1: "joy",
            2: "love",
            3: "anger",
            4: "fear",
            5: "surprise"
            }
      
      df_clean['emotion'] = df_clean['label'].map(emotion_mapping)

      return df_clean
