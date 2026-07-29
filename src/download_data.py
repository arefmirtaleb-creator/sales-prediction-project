import os
import pandas as pd

def download_advertising_data():
    """
    Downloads the Advertising dataset from a public GitHub raw CSV URL
    and saves it locally inside the data folder.
    """
    url = "https://raw.githubusercontent.com/selva86/datasets/master/Advertising.csv"

    # Read the CSV directly from the URL
    df = pd.read_csv(url)

    # Make sure the data folder exists
    os.makedirs("data", exist_ok=True)

    # Save locally
    output_path = "data/advertising.csv"
    df.to_csv(output_path, index=False)

    print(f"Dataset saved to: {output_path}")
    print(df.head())

if __name__ == "__main__":
    download_advertising_data()
