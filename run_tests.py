"""
Simple test runner for the recommendation system (without pytest)
"""

import pandas as pd
import numpy as np
import os
import tempfile
from recommendation_engine import RecommendationEngine
from evaluation import RecommendationEvaluator


def test_initialization():
    """Test engine initialization"""
    engine = RecommendationEngine(n_factors=10, random_state=42)
    assert engine.n_factors == 10
    assert engine.random_state == 42
    assert not engine.is_trained
    print("✓ test_initialization passed")


def test_prepare_data():
    """Test data preparation"""
    data = {
        'user_id': ['u1', 'u1', 'u2', 'u2'],
        'item_id': ['i1', 'i2', 'i1', 'i3'],
        'rating': [5.0, 4.0, 3.0, 5.0]
    }
    interactions = pd.DataFrame(data)
    
    metadata = pd.DataFrame({
        'item_id': ['i1', 'i2', 'i3'],
        'feature1': [1.0, 0.8, 0.9]
    })
    
    engine = RecommendationEngine()
    engine.prepare_data(interactions, metadata)
    
    assert engine.user_item_matrix is not None
    assert len(engine.user_id_map) == 2
    assert len(engine.item_id_map) == 3
    assert engine.item_features is not None
    print("✓ test_prepare_data passed")


def test_training():
    """Test model training"""
    data = {
        'user_id': ['u1', 'u1', 'u2', 'u2', 'u3'],
        'item_id': ['i1', 'i2', 'i1', 'i3', 'i2'],
        'rating': [5.0, 4.0, 3.0, 5.0, 4.0]
    }
    interactions = pd.DataFrame(data)
    
    engine = RecommendationEngine(n_factors=5)
    engine.prepare_data(interactions)
    engine.train()
    
    assert engine.is_trained
    assert engine.user_factors is not None
    assert engine.item_factors is not None
    print("✓ test_training passed")


def test_collaborative_recommendations():
    """Test collaborative filtering recommendations"""
    data = {
        'user_id': ['u1', 'u1', 'u1', 'u2', 'u2', 'u3', 'u3'],
        'item_id': ['i1', 'i2', 'i3', 'i1', 'i4', 'i2', 'i3'],
        'rating': [5.0, 4.0, 3.0, 5.0, 4.0, 3.0, 5.0]
    }
    interactions = pd.DataFrame(data)
    
    engine = RecommendationEngine(n_factors=5)
    engine.prepare_data(interactions)
    engine.train()
    
    recs = engine.recommend_collaborative('u1', top_k=2)
    
    assert len(recs) <= 2
    assert all(isinstance(item_id, str) for item_id, _ in recs)
    assert all(isinstance(score, float) for _, score in recs)
    
    # Check sorting
    scores = [score for _, score in recs]
    assert scores == sorted(scores, reverse=True)
    print("✓ test_collaborative_recommendations passed")


def test_precision_recall():
    """Test precision and recall calculations"""
    data = {
        'user_id': ['u1', 'u1', 'u1', 'u2', 'u2', 'u3', 'u3'],
        'item_id': ['i1', 'i2', 'i3', 'i1', 'i4', 'i2', 'i5'],
        'rating': [5.0, 4.0, 3.0, 5.0, 4.0, 3.0, 5.0]
    }
    interactions = pd.DataFrame(data)
    
    engine = RecommendationEngine(n_factors=3)
    engine.prepare_data(interactions)
    engine.train()
    
    evaluator = RecommendationEvaluator(engine)
    
    recommendations = ['i1', 'i2', 'i3', 'i4', 'i5']
    relevant_items = ['i2', 'i4', 'i6']
    
    precision = evaluator.precision_at_k(recommendations, relevant_items, k=5)
    recall = evaluator.recall_at_k(recommendations, relevant_items, k=5)
    
    assert abs(precision - 2/5) < 1e-6  # 2 hits out of 5
    assert abs(recall - 2/3) < 1e-6     # 2 hits out of 3 relevant
    print("✓ test_precision_recall passed")


def test_save_and_load():
    """Test model saving and loading"""
    data = {
        'user_id': ['u1', 'u1', 'u2', 'u2'],
        'item_id': ['i1', 'i2', 'i1', 'i3'],
        'rating': [5.0, 4.0, 3.0, 5.0]
    }
    interactions = pd.DataFrame(data)
    
    engine = RecommendationEngine(n_factors=5)
    engine.prepare_data(interactions)
    engine.train()
    
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, 'test_model.pkl')
        
        # Save
        engine.save_model(model_path)
        assert os.path.exists(model_path)
        
        # Load
        loaded_engine = RecommendationEngine.load_model(model_path)
        
        assert loaded_engine.is_trained
        assert loaded_engine.n_factors == engine.n_factors
        assert len(loaded_engine.user_id_map) == len(engine.user_id_map)
        
        # Compare predictions
        orig_recs = engine.recommend_collaborative('u1', top_k=3)
        loaded_recs = loaded_engine.recommend_collaborative('u1', top_k=3)
        
        assert orig_recs == loaded_recs
    
    print("✓ test_save_and_load passed")


def test_cold_start():
    """Test cold-start recommendations"""
    data = {
        'user_id': ['u1', 'u1', 'u2'],
        'item_id': ['i1', 'i2', 'i1'],
        'rating': [5.0, 4.0, 3.0]
    }
    interactions = pd.DataFrame(data)
    
    metadata = pd.DataFrame({
        'item_id': ['i1', 'i2'],
        'feature1': [0.9, 0.8],
        'feature2': [0.5, 0.6]
    })
    
    engine = RecommendationEngine(n_factors=3)
    engine.prepare_data(interactions, metadata)
    engine.train()
    
    item_features = {'feature1': 0.85, 'feature2': 0.55}
    recs = engine.recommend_cold_start(item_features, top_k=2)
    
    assert len(recs) <= 2
    assert all(isinstance(item_id, str) for item_id, _ in recs)
    print("✓ test_cold_start passed")


def test_content_based():
    """Test content-based recommendations"""
    data = {
        'user_id': ['u1', 'u1', 'u2'],
        'item_id': ['i1', 'i2', 'i1'],
        'rating': [5.0, 4.0, 3.0]
    }
    interactions = pd.DataFrame(data)
    
    metadata = pd.DataFrame({
        'item_id': ['i1', 'i2', 'i3'],
        'feature1': [0.9, 0.8, 0.85]
    })
    
    engine = RecommendationEngine(n_factors=3)
    engine.prepare_data(interactions, metadata)
    engine.train()
    
    recs = engine.recommend_content_based('u1', top_k=2)
    assert len(recs) <= 2
    print("✓ test_content_based passed")


def test_hybrid():
    """Test hybrid recommendations"""
    data = {
        'user_id': ['u1', 'u1', 'u2', 'u2'],
        'item_id': ['i1', 'i2', 'i1', 'i3'],
        'rating': [5.0, 4.0, 3.0, 5.0]
    }
    interactions = pd.DataFrame(data)
    
    metadata = pd.DataFrame({
        'item_id': ['i1', 'i2', 'i3'],
        'feature1': [0.9, 0.8, 0.85]
    })
    
    engine = RecommendationEngine(n_factors=3)
    engine.prepare_data(interactions, metadata)
    engine.train()
    
    recs = engine.recommend_hybrid('u1', top_k=2)
    assert len(recs) <= 2
    print("✓ test_hybrid passed")


def run_all_tests():
    """Run all tests"""
    print("=" * 60)
    print("Running Recommendation System Tests")
    print("=" * 60)
    print()
    
    tests = [
        test_initialization,
        test_prepare_data,
        test_training,
        test_collaborative_recommendations,
        test_precision_recall,
        test_save_and_load,
        test_cold_start,
        test_content_based,
        test_hybrid
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"✗ {test.__name__} failed: {str(e)}")
            failed += 1
    
    print()
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    exit(0 if success else 1)