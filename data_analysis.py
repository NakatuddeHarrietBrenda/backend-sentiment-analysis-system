# Data Preprocessing and Analysis Script

import pandas as pd
import numpy as np
from sklearn.utils import shuffle

def load_and_analyze_dataset(file_path):
    """Load and analyze dataset"""
    df = pd.read_csv(file_path)
    
    print(f"Dataset loaded: {len(df)} records")
    print(f"\nColumn names: {df.columns.tolist()}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nLabel distribution:\n{df['label'].value_counts()}")
    print(f"\nPercentage distribution:")
    print(df['label'].value_counts(normalize=True) * 100)
    
    return df

def add_more_samples(file_path):
    """Add more training samples to increase dataset"""
    additional_data = {
        'text': [
            'Exceptional course content and delivery',
            'Lecturer engagement was poor',
            'Facilities are satisfactory',
            'I gained valuable practical skills',
            'The assessments were unclear',
            'Supportive learning environment',
            'Outdated curriculum',
            'Great instructor-student interaction',
            'Poor material organization',
            'Well-structured modules',
            'Needs better time management',
            'Outstanding course overall',
            'Communication could improve',
            'Very informative and engaging',
            'Inadequate support services',
            'Excellent use of technology',
            'Confusing course requirements',
            'Supportive and approachable instructors',
            'Limited resources and materials',
            'Well-prepared lectures',
        ],
        'label': [2, 0, 1, 2, 0, 2, 0, 2, 0, 2, 0, 2, 1, 2, 0, 2, 0, 2, 0, 2]
    }
    
    new_df = pd.read_csv(file_path)
    additional_df = pd.DataFrame(additional_data)
    
    combined_df = pd.concat([new_df, additional_df], ignore_index=True)
    combined_df = combined_df.drop_duplicates()
    combined_df = shuffle(combined_df, random_state=42)
    
    combined_df.to_csv(file_path, index=False)
    print(f"Dataset updated: {len(combined_df)} total records")
    return combined_df

if __name__ == '__main__':
    dataset_path = '../Dataset/feedback.csv'
    
    print("=== Analyzing Dataset ===")
    df = load_and_analyze_dataset(dataset_path)
    
    print("\n\n=== Adding More Samples ===")
    add_more_samples(dataset_path)
