"""
Unit tests for the recommendation engine
"""

import pytest
import numpy as np
import pandas as pd
import os
import tempfile
from recommendation_engine import RecommendationEngine
from evaluation import RecommendationEvaluator


@pytest.fixture
def sample_interactions():
    """Create sample interaction data"""
    data = {
        'user_id': ['u1', 'u1', 'u1', 'u2', 'u2', 'u3', 'u3', 'u3', 'u4', 'u4'],
        'item_id': ['i1', 'i2', 'i3', 'i1', 'i4', 'i2', 'i3', 'i5', 'i1', 'i5'],
        'rating': [5.0, 4.0, 3.0, 5.0, 4.0, 3.0, 5.0, 4.0, 2.0, 5.0]
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_metadata():
    """Create sample item metadata"""
    data = {
        'item_id': ['i1', 'i2', 'i3', 'i4', 'i5'],
        'feature1': [1.0, 0.8, 0.9, 0.7, 0.85],
        'feature2': [0.5, 0.6, 0.55, 0.4, 0.65]
    }
    return pd.DataFrame(data)


@pytest.fixture
def trained_engine(sample_interactions, sample_metadata):
    """Create and train a recommendation engine"""
    engine = RecommendationEngine(n_factors=5, random_state=42)
    engine.prepare_data(sample_interactions, sample_metadata)
    engine.train()
    return engine


class TestRecommendationEngine:
    """Test cases for RecommendationEngine"""
    
    def test_initialization(self):
        """Test engine initialization"""
        engine = RecommendationEngine(n_factors=10, random_state=42)
        assert engine.n_factors == 10
        assert engine.random_state == 42
        assert not engine.is_trained
    
    def test_prepare_data(self, sample_interactions, sample_metadata):
        """Test data preparation"""
        engine = RecommendationEngine()
        engine.prepare_data(sample_interactions, sample_metadata)
        
        assert engine.user_item_matrix is not None
        assert len(engine.user_id_map) == 4  # 4 unique users
        assert len(engine.item_id_map) == 5  # 5 unique items
        assert engine.item_features is not None
        assert engine.item_similarity_matrix is not None
    
    def test_prepare_data_without_metadata(self, sample_interactions):
        """Test data preparation without metadata"""
        engine = RecommendationEngine()
        engine.prepare_data(sample_interactions, None)
        
        assert engine.user_item_matrix is not None
        assert engine.item_features is None
        assert engine.item_similarity_matrix is None
    
    def test_training(self, sample_interactions):
        """Test model training"""
        engine = RecommendationEngine(n_factors=5)
        engine.prepare_data(sample_interactions)
        engine.train()
        
        assert engine.is_trained
        assert engine.user_factors is not None
        assert engine.item_factors is not None
        assert engine.user_factors.shape[0] == 4  # 4 users
        assert engine.item_factors.shape[0] == 5  # 5 items
        assert engine.user_factors.shape[1] == 5  # n_factors
    
    def test_predict_rating(self, trained_engine):
        """Test rating prediction"""
        rating = trained_engine.predict_rating('u1', 'i1')
        assert isinstance(rating, float)
        assert rating >= 0  # Predicted ratings should be non-negative
    
    def test_predict_rating_unknown_user(self, trained_engine):
        """Test rating prediction for unknown user"""
        rating = trained_engine.predict_rating('unknown_user', 'i1')
        assert rating == 0.0
    
    def test_collaborative_recommendations(self, trained_engine):
        """Test collaborative filtering recommendations"""
        recs = trained_engine.recommend_collaborative('u1', top_k=3)
        
        assert len(recs) <= 3
        assert all(isinstance(item_id, str) for item_id, _ in recs)
        assert all(isinstance(score, float) for _, score in recs)
        
        # Check that recommendations are sorted by score
        scores = [score for _, score in recs]
        assert scores == sorted(scores, reverse=True)
    
    def test_collaborative_recommendations_exclude_seen(self, trained_engine):
        """Test that seen items are excluded from recommendations"""
        recs = trained_engine.recommend_collaborative('u1', top_k=5, exclude_seen=True)
        rec_items = [item_id for item_id, _ in recs]
        
        # User u1 has seen items i1, i2, i3
        assert 'i1' not in rec_items
        assert 'i2' not in rec_items
        assert 'i3' not in rec_items
    
    def test_content_based_recommendations(self, trained_engine):
        """Test content-based recommendations"""
        recs = trained_engine.recommend_content_based('u1', top_k=3)
        
        assert len(recs) <= 3
        assert all(isinstance(item_id, str) for item_id, _ in recs)
        assert all(isinstance(score, float) for _, score in recs)
    
    def test_hybrid_recommendations(self, trained_engine):
        """Test hybrid recommendations"""
        recs = trained_engine.recommend_hybrid('u1', top_k=3, cf_weight=0.7)
        
        assert len(recs) <= 3
        assert all(isinstance(item_id, str) for item_id, _ in recs)
        assert all(isinstance(score, float) for _, score in recs)
    
    def test_cold_start_recommendations(self, trained_engine):
        """Test cold-start recommendations"""
        item_features = {'feature1': 0.9, 'feature2': 0.6}
        recs = trained_engine.recommend_cold_start(item_features, top_k=3)
        
        assert len(recs) <= 3
        assert all(isinstance(item_id, str) for item_id, _ in recs)
        assert all(isinstance(score, float) for _, score in recs)
    
    def test_save_and_load_model(self, trained_engine):
        """Test model saving and loading"""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, 'test_model.pkl')
            
            # Save model
            trained_engine.save_model(model_path)
            assert os.path.exists(model_path)
            
            # Load model
            loaded_engine = RecommendationEngine.load_model(model_path)
            
            assert loaded_engine.is_trained
            assert loaded_engine.n_factors == trained_engine.n_factors
            assert len(loaded_engine.user_id_map) == len(trained_engine.user_id_map)
            assert len(loaded_engine.item_id_map) == len(trained_engine.item_id_map)
            
            # Compare recommendations
            original_recs = trained_engine.recommend_collaborative('u1', top_k=5)
            loaded_recs = loaded_engine.recommend_collaborative('u1', top_k=5)
            
            assert original_recs == loaded_recs


class TestRecommendationEvaluator:
    """Test cases for RecommendationEvaluator"""
    
    def test_precision_at_k(self, trained_engine):
        """Test precision@k calculation"""
        evaluator = RecommendationEvaluator(trained_engine)
        
        recommendations = ['i1', 'i2', 'i3', 'i4', 'i5']
        relevant_items = ['i2', 'i4', 'i6']
        
        precision = evaluator.precision_at_k(recommendations, relevant_items, k=5)
        assert precision == 2 / 5  # 2 hits out of 5 recommendations
        
        precision = evaluator.precision_at_k(recommendations, relevant_items, k=3)
        assert precision == 1 / 3  # 1 hit out of 3 recommendations
    
    def test_recall_at_k(self, trained_engine):
        """Test recall@k calculation"""
        evaluator = RecommendationEvaluator(trained_engine)
        
        recommendations = ['i1', 'i2', 'i3', 'i4', 'i5']
        relevant_items = ['i2', 'i4', 'i6']
        
        recall = evaluator.recall_at_k(recommendations, relevant_items, k=5)
        assert recall == 2 / 3  # 2 hits out of 3 relevant items
    
    def test_f1_at_k(self, trained_engine):
        """Test F1@k calculation"""
        evaluator = RecommendationEvaluator(trained_engine)
        
        recommendations = ['i1', 'i2', 'i3', 'i4', 'i5']
        relevant_items = ['i2', 'i4', 'i6']
        
        f1 = evaluator.f1_at_k(recommendations, relevant_items, k=5)
        precision = 2 / 5
        recall = 2 / 3
        expected_f1 = 2 * (precision * recall) / (precision + recall)
        
        assert abs(f1 - expected_f1) < 1e-6
    
    def test_map_at_k(self, trained_engine):
        """Test MAP@k calculation"""
        evaluator = RecommendationEvaluator(trained_engine)
        
        recommendations = ['i1', 'i2', 'i3', 'i4', 'i5']
        relevant_items = ['i2', 'i4']
        
        map_score = evaluator.mean_average_precision_at_k(recommendations, relevant_items, k=5)
        
        # i2 is at position 2 (index 1): precision = 1/2
        # i4 is at position 4 (index 3): precision = 2/4
        # MAP = (1/2 + 2/4) / 2 = 0.5
        assert abs(map_score - 0.5) < 1e-6
    
    def test_ndcg_at_k(self, trained_engine):
        """Test NDCG@k calculation"""
        evaluator = RecommendationEvaluator(trained_engine)
        
        recommendations = ['i1', 'i2', 'i3', 'i4', 'i5']
        relevant_items = ['i2', 'i4']
        
        ndcg = evaluator.ndcg_at_k(recommendations, relevant_items, k=5)
        
        assert 0 <= ndcg <= 1
        assert isinstance(ndcg, float)
    
    def test_evaluate_user(self, trained_engine):
        """Test single user evaluation"""
        evaluator = RecommendationEvaluator(trained_engine)
        
        test_items = ['i4', 'i5']
        results = evaluator.evaluate_user('u1', test_items, k_values=[3, 5])
        
        assert 'precision' in results
        assert 'recall' in results
        assert 'f1' in results
        assert 'map' in results
        assert 'ndcg' in results
        
        assert 3 in results['precision']
        assert 5 in results['precision']
    
    def test_evaluate_dataset(self, trained_engine, sample_interactions):
        """Test dataset evaluation"""
        evaluator = RecommendationEvaluator(trained_engine)
        
        # Create test data
        test_data = sample_interactions.sample(n=5, random_state=42)
        
        results = evaluator.evaluate_dataset(test_data, k_values=[3, 5])
        
        assert 'precision' in results
        assert 'recall' in results
        assert 'evaluated_users' in results
        
        assert isinstance(results['evaluated_users'], int)
        assert results['evaluated_users'] >= 0
    
    def test_coverage(self, trained_engine):
        """Test catalog coverage calculation"""
        evaluator = RecommendationEvaluator(trained_engine)
        
        recommendations_dict = {
            'u1': ['i1', 'i2', 'i3'],
            'u2': ['i2', 'i4', 'i5'],
            'u3': ['i1', 'i5']
        }
        
        coverage = evaluator.coverage(recommendations_dict)
        
        # All 5 items are recommended
        assert coverage == 1.0
    
    def test_generate_report(self, trained_engine, sample_interactions):
        """Test report generation"""
        evaluator = RecommendationEvaluator(trained_engine)
        
        test_data = sample_interactions.sample(n=5, random_state=42)
        report = evaluator.generate_report(test_data, k_values=[5], methods=['collaborative'])
        
        assert isinstance(report, pd.DataFrame)
        assert 'method' in report.columns
        assert 'k' in report.columns
        assert 'precision@k' in report.columns
        assert 'recall@k' in report.columns


class TestEdgeCases:
    """Test edge cases and error handling"""
    
    def test_empty_recommendations(self, trained_engine):
        """Test with unknown user"""
        recs = trained_engine.recommend_collaborative('unknown_user', top_k=5)
        assert recs == []
    
    def test_zero_k(self, trained_engine):
        """Test with k=0"""
        evaluator = RecommendationEvaluator(trained_engine)
        precision = evaluator.precision_at_k(['i1'], ['i1'], k=0)
        assert precision == 0.0
    
    def test_empty_relevant_items(self, trained_engine):
        """Test with empty relevant items"""
        evaluator = RecommendationEvaluator(trained_engine)
        recall = evaluator.recall_at_k(['i1', 'i2'], [], k=5)
        assert recall == 0.0
    
    def test_no_metadata_content_based(self, sample_interactions):
        """Test content-based recommendations without metadata"""
        engine = RecommendationEngine()
        engine.prepare_data(sample_interactions, None)
        engine.train()
        
        recs = engine.recommend_content_based('u1', top_k=5)
        assert recs == []


if __name__ == '__main__':
    pytest.main([__file__, '-v'])