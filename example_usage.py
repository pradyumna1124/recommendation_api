"""
Example usage of the Recommendation API
Demonstrates training and getting recommendations
"""

import requests
import json


# API base URL
BASE_URL = "http://localhost:8000"


def train_model():
    """Train the recommendation model"""
    print("=== Training Model ===")
    
    # Prepare files
    files = {
        'interactions_file': open('sample_data/train_interactions.csv', 'rb'),
        'metadata_file': open('sample_data/item_metadata.csv', 'rb')
    }
    
    # Send training request
    response = requests.post(f"{BASE_URL}/train", files=files)
    
    if response.status_code == 200:
        result = response.json()
        print(f"✓ Training successful!")
        print(f"  - Users: {result['n_users']}")
        print(f"  - Items: {result['n_items']}")
        print(f"  - Interactions: {result['n_interactions']}")
    else:
        print(f"✗ Training failed: {response.text}")
    
    # Close files
    for f in files.values():
        f.close()
    
    return response.status_code == 200


def get_recommendations(user_id, method='hybrid', top_k=10):
    """Get recommendations for a user"""
    print(f"\n=== Getting {method.capitalize()} Recommendations for {user_id} ===")
    
    payload = {
        "user_id": user_id,
        "top_k": top_k,
        "method": method
    }
    
    response = requests.post(f"{BASE_URL}/recommend", json=payload)
    
    if response.status_code == 200:
        result = response.json()
        print(f"✓ Top {top_k} recommendations:")
        for i, rec in enumerate(result['recommendations'], 1):
            print(f"  {i}. {rec['item_id']} (score: {rec['score']:.4f})")
    else:
        print(f"✗ Request failed: {response.text}")
    
    return response.json() if response.status_code == 200 else None


def get_cold_start_recommendations():
    """Get recommendations for a new user (cold-start)"""
    print("\n=== Cold-Start Recommendations ===")
    
    payload = {
        "item_features": {
            "feature_0": 0.8,
            "feature_1": 0.6,
            "feature_2": 0.9,
            "feature_3": 0.5,
            "feature_4": 0.7
        },
        "top_k": 5
    }
    
    response = requests.post(f"{BASE_URL}/recommend/cold-start", json=payload)
    
    if response.status_code == 200:
        result = response.json()
        print("✓ Cold-start recommendations:")
        for i, rec in enumerate(result['recommendations'], 1):
            print(f"  {i}. {rec['item_id']} (score: {rec['score']:.4f})")
    else:
        print(f"✗ Request failed: {response.text}")


def evaluate_model():
    """Evaluate the model on test data"""
    print("\n=== Evaluating Model ===")
    
    files = {
        'test_file': open('sample_data/test_interactions.csv', 'rb')
    }
    
    params = {
        'k_values': '5,10,20',
        'methods': 'collaborative,content,hybrid'
    }
    
    response = requests.post(f"{BASE_URL}/evaluate", files=files, params=params)
    
    if response.status_code == 200:
        result = response.json()
        print("✓ Evaluation results:")
        for metric_result in result['results']:
            print(f"\n  Method: {metric_result['method']}, k={metric_result['k']}")
            print(f"    Precision@k: {metric_result['precision@k']:.4f}")
            print(f"    Recall@k: {metric_result['recall@k']:.4f}")
            print(f"    F1@k: {metric_result['f1@k']:.4f}")
            print(f"    MAP@k: {metric_result['map@k']:.4f}")
            print(f"    NDCG@k: {metric_result['ndcg@k']:.4f}")
    else:
        print(f"✗ Evaluation failed: {response.text}")
    
    files['test_file'].close()


def get_model_info():
    """Get information about the current model"""
    print("\n=== Model Information ===")
    
    response = requests.get(f"{BASE_URL}/model/info")
    
    if response.status_code == 200:
        info = response.json()
        print("✓ Model info:")
        print(f"  - Trained: {info['is_trained']}")
        print(f"  - Users: {info['n_users']}")
        print(f"  - Items: {info['n_items']}")
        print(f"  - Latent factors: {info['n_factors']}")
        print(f"  - Has metadata: {info['has_metadata']}")
        print(f"  - Supports cold-start: {info['supports_cold_start']}")
    else:
        print(f"✗ Request failed: {response.text}")


def main():
    """Run complete example workflow"""
    print("=" * 60)
    print("Recommendation API Example")
    print("=" * 60)
    
    # Check if API is running
    try:
        response = requests.get(BASE_URL)
        if response.status_code != 200:
            print("✗ API is not running. Please start the server first:")
            print("  python api_server.py")
            return
    except requests.exceptions.ConnectionError:
        print("✗ Cannot connect to API. Please start the server first:")
        print("  python api_server.py")
        return
    
    print("✓ API is running\n")
    
    # Train model
    if not train_model():
        print("\nTraining failed. Exiting.")
        return
    
    # Get model info
    get_model_info()
    
    # Get recommendations for different users using different methods
    test_users = ['user_0', 'user_10', 'user_25']
    
    for user in test_users:
        get_recommendations(user, method='collaborative', top_k=5)
    
    get_recommendations('user_0', method='content', top_k=5)
    get_recommendations('user_0', method='hybrid', top_k=5)
    
    # Cold-start recommendations
    get_cold_start_recommendations()
    
    # Evaluate model
    evaluate_model()
    
    print("\n" + "=" * 60)
    print("Example completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()