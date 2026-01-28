"""
Generate evaluation report for the recommendation system
"""

import pandas as pd
import numpy as np
from recommendation_engine import RecommendationEngine
from evaluation import RecommendationEvaluator
import os


def generate_evaluation_report():
    """Generate comprehensive evaluation report"""
    
    print("=" * 80)
    print("RECOMMENDATION SYSTEM EVALUATION REPORT")
    print("=" * 80)
    
    # Load data
    print("\n1. Loading Data...")
    train_data = pd.read_csv('sample_data/train_interactions.csv')
    test_data = pd.read_csv('sample_data/test_interactions.csv')
    metadata = pd.read_csv('sample_data/item_metadata.csv')
    
    print(f"   - Training interactions: {len(train_data)}")
    print(f"   - Test interactions: {len(test_data)}")
    print(f"   - Users: {train_data['user_id'].nunique()}")
    print(f"   - Items: {train_data['item_id'].nunique()}")
    print(f"   - Average rating: {train_data['rating'].mean():.2f}")
    
    # Train model
    print("\n2. Training Model...")
    engine = RecommendationEngine(n_factors=50, random_state=42)
    engine.prepare_data(train_data, metadata)
    engine.train()
    print("   ✓ Model trained successfully")
    
    # Save model
    os.makedirs('models', exist_ok=True)
    engine.save_model('models/recommendation_model.pkl')
    print("   ✓ Model saved to models/recommendation_model.pkl")
    
    # Evaluate
    print("\n3. Evaluating Performance...")
    evaluator = RecommendationEvaluator(engine)
    
    k_values = [5, 10, 20]
    methods = ['collaborative', 'content', 'hybrid']
    
    report = evaluator.generate_report(test_data, k_values, methods)
    
    print("\n4. Evaluation Results:")
    print("-" * 80)
    
    # Format and display results
    for method in methods:
        method_data = report[report['method'] == method]
        print(f"\n   Method: {method.upper()}")
        print(f"   Evaluated users: {method_data['evaluated_users'].iloc[0]}")
        print()
        
        for _, row in method_data.iterrows():
            k = row['k']
            print(f"   k = {k}:")
            print(f"      Precision@{k}: {row['precision@k']:.4f}")
            print(f"      Recall@{k}:    {row['recall@k']:.4f}")
            print(f"      F1@{k}:        {row['f1@k']:.4f}")
            print(f"      MAP@{k}:       {row['map@k']:.4f}")
            print(f"      NDCG@{k}:      {row['ndcg@k']:.4f}")
            print()
    
    # Save detailed report
    report_path = 'evaluation_report.csv'
    report.to_csv(report_path, index=False)
    print(f"\n5. Detailed report saved to {report_path}")
    
    # Sample recommendations
    print("\n6. Sample Recommendations:")
    print("-" * 80)
    
    sample_users = train_data['user_id'].unique()[:3]
    
    for user_id in sample_users:
        print(f"\n   User: {user_id}")
        
        # Get user's history
        user_history = train_data[train_data['user_id'] == user_id]
        print(f"   History ({len(user_history)} items):")
        for _, row in user_history.head(3).iterrows():
            print(f"      - {row['item_id']} (rating: {row['rating']})")
        
        # Get recommendations
        recs = engine.recommend_hybrid(user_id, top_k=5)
        print(f"   Top 5 Hybrid Recommendations:")
        for i, (item_id, score) in enumerate(recs, 1):
            print(f"      {i}. {item_id} (score: {score:.4f})")
    
    # Cold-start example
    print("\n7. Cold-Start Recommendation Example:")
    print("-" * 80)
    print("   For a new user with feature preferences:")
    
    item_features = {
        'feature_0': 0.8,
        'feature_1': 0.6,
        'feature_2': 0.9,
        'feature_3': 0.5,
        'feature_4': 0.7
    }
    print(f"   Features: {item_features}")
    
    cold_recs = engine.recommend_cold_start(item_features, top_k=5)
    print("\n   Top 5 Recommendations:")
    for i, (item_id, score) in enumerate(cold_recs, 1):
        print(f"      {i}. {item_id} (score: {score:.4f})")
    
    # Summary statistics
    print("\n8. Summary Statistics:")
    print("-" * 80)
    
    best_method = report.loc[report['ndcg@k'].idxmax()]
    print(f"   Best performing method: {best_method['method'].upper()} at k={int(best_method['k'])}")
    print(f"   NDCG@k: {best_method['ndcg@k']:.4f}")
    
    avg_metrics = report.groupby('method')[['precision@k', 'recall@k', 'ndcg@k']].mean()
    print("\n   Average metrics across all k values:")
    for method in methods:
        print(f"      {method.upper()}:")
        print(f"         Avg Precision: {avg_metrics.loc[method, 'precision@k']:.4f}")
        print(f"         Avg Recall:    {avg_metrics.loc[method, 'recall@k']:.4f}")
        print(f"         Avg NDCG:      {avg_metrics.loc[method, 'ndcg@k']:.4f}")
    
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    
    return report


if __name__ == '__main__':
    report = generate_evaluation_report()