import pandas as pd

def load_data(train_path="data/train.csv", test_path="data/test.csv"):
    """Load Titanic train and test dataset"""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df
