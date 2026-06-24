import pandas as pd
import numpy as np
import os

def generate_realestate_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ames_path = os.path.join(script_dir, 'ames_housing.csv')
    
    if not os.path.exists(ames_path):
        print("ames_housing.csv not found. Please download from Kaggle.")
        return None
    
    df = pd.read_csv(ames_path)
    
    df['City'] = 'Ames'
    df['Country'] = 'USA'
    df['Currency'] = 'USD'
    df['Property_Type'] = df['Bldg Type'].map({
        '1Fam': 'Single Family',
        '2fmCon': 'Duplex',
        'Duplex': 'Duplex',
        'Twnhs': 'Townhouse',
        'TwnhsE': 'Townhouse'
    }).fillna('Other')
    
    df['Bedrooms'] = df['Bedroom AbvGr']
    df['Area_SqFt'] = df['Gr Liv Area']
    df['Price'] = df['SalePrice']
    
    df['Annual_Rent'] = df['Price'] * np.random.uniform(0.05, 0.08, len(df))
    df['ROI_Percent'] = (df['Annual_Rent'] / df['Price']) * 100
    
    output_df = df[['City', 'Country', 'Currency', 'Property_Type', 'Bedrooms', 'Area_SqFt', 'Price', 'Annual_Rent', 'ROI_Percent']].copy()
    output_df = output_df.dropna()
    output_df['Bedrooms'] = output_df['Bedrooms'].astype(int)
    output_df['Area_SqFt'] = output_df['Area_SqFt'].astype(int)
    output_df['Price'] = output_df['Price'].astype(int)
    output_df['Annual_Rent'] = output_df['Annual_Rent'].astype(int)
    output_df['ROI_Percent'] = output_df['ROI_Percent'].round(2)
    
    output_path = os.path.join(script_dir, 'global_properties.csv')
    output_df.to_csv(output_path, index=False)
    print(f"Real estate data generated: {len(output_df)} samples")
    print(f"Saved to {output_path}")
    return output_df

if __name__ == "__main__":
    np.random.seed(42)
    generate_realestate_data()