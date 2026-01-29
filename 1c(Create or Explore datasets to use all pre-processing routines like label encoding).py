import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, Binarizer

# Display all columns in pandas output
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

def load_dataset(url):
    """Loads a CSV dataset from the given URL."""
    try:
        data = pd.read_csv(url)
        print("Dataset loaded successfully!")
        return data
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

def preprocess_data(data):
    """Handles missing values, encodes categorical data, scales, and binarizes numeric features."""

    # Handle missing numeric values by replacing them with mean
    numeric_cols = data.select_dtypes(include=['number']).columns
    data[numeric_cols] = data[numeric_cols].fillna(data[numeric_cols].mean())

    # Encode categorical columns using LabelEncoder
    for col in data.select_dtypes(include='object').columns:
        data[col] = LabelEncoder().fit_transform(data[col].astype(str))

    # Scale numeric columns between 0 and 1
    scaler = MinMaxScaler()
    data[numeric_cols] = scaler.fit_transform(data[numeric_cols])

    # Binarize numeric columns (values > 0.5 → 1, else 0)
    binarizer = Binarizer(threshold=0.5)
    data[numeric_cols] = binarizer.fit_transform(data[numeric_cols])

    return data

def main():
    url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
    data = load_dataset(url)

    if data is not None:
        print("\n Original Data:")
        print(data.head())

        data = preprocess_data(data)

        print("\n Preprocessed Data:")
        print(data.head())

if __name__ == "__main__":
    main()
