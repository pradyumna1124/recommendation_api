"""
Generate sample data for testing the recommendation API
"""

import pandas as pd
import numpy as np
import os


def generate_sample_data(n_users=100, n_items=50, n_interactions=1000, 
                        n_features=5, output_dir='sample_data'):
    """
    Generate sample interaction and metadata data
    
    Args:
        n_users: Number of users
        n_items: Number of items
        n_interactions: Number of user-item interactions
        n_features: Number of item features
        output_dir: Directory to save the data
    """
    np.random.seed(42)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate user-item interactions
    print(f"Generating {n_interactions} interactions...")
    user_ids = [f'user_{i}' for i in range(n_users)]
    item_ids = [f'item_{i}' for i in range(n_items)]
    
    # Create interactions with some users preferring certain items
    interactions = []
    for _ in range(n_interactions):
        user_id = np.random.choice(user_ids)
        item_id = np.random.choice(item_ids)
        # Rating between 1 and 5, with some bias towards higher ratings
        rating = np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.1, 0.15, 0.3, 0.4])
        interactions.append({
            'user_id': user_id,
            'item_id': item_id,
            'rating': float(rating)
        })
    
    interactions_df = pd.DataFrame(interactions)
    interactions_df = interactions_df.drop_duplicates(subset=['user_id', 'item_id'])
    
    # Split into train and test
    train_size = int(0.8 * len(interactions_df))
    train_df = interactions_df.iloc[:train_size]
    test_df = interactions_df.iloc[train_size:]
    
    # Save interactions
    train_path = os.path.join(output_dir, 'train_interactions.csv')
    test_path = os.path.join(output_dir, 'test_interactions.csv')
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Saved {len(train_df)} training interactions to {train_path}")
    print(f"Saved {len(test_df)} test interactions to {test_path}")
    
    # Generate item metadata
    print(f"Generating metadata for {n_items} items...")
    metadata = []
    for item_id in item_ids:
        features = {
            'item_id': item_id,
            **{f'feature_{i}': np.random.uniform(0, 1) for i in range(n_features)}
        }
        metadata.append(features)
    
    metadata_df = pd.DataFrame(metadata)
    metadata_path = os.path.join(output_dir, 'item_metadata.csv')
    metadata_df.to_csv(metadata_path, index=False)
    
    print(f"Saved item metadata to {metadata_path}")
    
    # Generate statistics
    print("\n=== Data Statistics ===")
    print(f"Total users: {len(user_ids)}")
    print(f"Total items: {len(item_ids)}")
    print(f"Total interactions: {len(interactions_df)}")
    print(f"Training interactions: {len(train_df)}")
    print(f"Test interactions: {len(test_df)}")
    print(f"Average rating: {interactions_df['rating'].mean():.2f}")
    print(f"Sparsity: {100 * len(interactions_df) / (n_users * n_items):.2f}%")
    
    return train_df, test_df, metadata_df


if __name__ == '__main__':
    generate_sample_data(
        n_users=100,
        n_items=50,
        n_interactions=1000,
        n_features=5,
        output_dir='sample_data'
    )