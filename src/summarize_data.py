
import pandas as pd
import os

RAW_DIR = "/Users/zmair/Library/Mobile Documents/iCloud~md~obsidian/Documents/obsidian CK/论文/面向“碳中和”的电动汽车充电站选址-定容优化模型研究/论文草稿/model/data/raw"

def summarize_file(filename):
    path = os.path.join(RAW_DIR, filename)
    df = pd.read_csv(path)
    print(f"--- Summary for {filename} ---")
    print(f"Total Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    
    # Analyze 'type' column - split by semi-colon and take the 2nd level (e.g., 停车场) or just raw
    # Let's show raw top 5 types
    print("\nTop 5 Types:")
    print(df['type'].value_counts().head(5))

    # Split types for better aggregated view (e.g. catch all '停车场')
    # Usually format is Class1;Class2;Class3
    if 'type' in df.columns:
        df['main_type'] = df['type'].apply(lambda x: x.split(';')[1] if isinstance(x, str) and ';' in x else x)
        print("\nAggregated Main Types:")
        print(df['main_type'].value_counts().head(5))

    # Stats on Location
    print("\nLocation Bounds:")
    print(f"Lon: {df['lon'].min():.6f} - {df['lon'].max():.6f}")
    print(f"Lat: {df['lat'].min():.6f} - {df['lat'].max():.6f}")
    print("\n")

if __name__ == "__main__":
    summarize_file("candidate_pois.csv")
    summarize_file("demand_pois.csv")
