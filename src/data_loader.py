import pandas as pd
def load_data():

      splits = {'train': 'split/train-00000-of-00001.parquet', 'validation': 'split/validation-00000-of-00001.parquet', 'test': 'split/test-00000-of-00001.parquet'}

      # Train dataset
      train_df  = pd.read_parquet("hf://datasets/dair-ai/emotion/" + splits["train"])

      # Validation dataset
      val_df = pd.read_parquet("hf://datasets/dair-ai/emotion/" + splits["validation"])

      # Test dataset
      test_df = pd.read_parquet("hf://datasets/dair-ai/emotion/" + splits["test"])

      return train_df, val_df, test_df


# train_df, val_df, test_df = load_data()
# train_df.shape,val_df.shape,test_df.shape,