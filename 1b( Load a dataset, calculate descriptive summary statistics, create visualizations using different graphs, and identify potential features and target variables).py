import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_dataset(file_url):
    try:
        data = pd.read_csv(file_url)
        print("Dataset loaded successfully!")
        return data
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

def descriptive_statistics(data):
    print("\nDescriptive Statistics:")
    print(data.describe(include='all'))
    print("\nMissing Values in Each Column:")
    print(data.isnull().sum())

def create_visualizations(data):
    sns.set(style="whitegrid")

    # Use only numeric columns for plots
    numeric_data = data.select_dtypes(include=['int64', 'float64'])

    # Histogram (no plt.figure() here because hist creates its own figure)
    numeric_data.hist(bins=30, edgecolor='black', figsize=(12, 10))
    plt.suptitle('Histogram of Numeric Features')
    plt.show()

    # Box Plot
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=numeric_data)
    plt.title('Box Plot of Numeric Features')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # Correlation Heatmap
    plt.figure(figsize=(10, 6))
    sns.heatmap(numeric_data.corr(), annot=True, linewidths=0.5)
    plt.title('Correlation Heatmap of Numeric Features')
    plt.show()

    # Pairplot (only numeric to avoid errors and slowness)
    sns.pairplot(numeric_data)
    plt.show()

def main():
    file_url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
    data = load_dataset(file_url)

    if data is not None:
        descriptive_statistics(data)
        create_visualizations(data)

if __name__ == "__main__":
    main()
