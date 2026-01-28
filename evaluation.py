"""
Evaluation Module
Implements precision@k, recall@k, and other recommendation metrics
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from recommendation_engine import RecommendationEngine


class RecommendationEvaluator:
    """
    Evaluator for recommendation systems
    """
    
    def __init__(self, engine: RecommendationEngine):
        """
        Initialize evaluator with a recommendation engine
        
        Args:
            engine: Trained RecommendationEngine instance
        """
        self.engine = engine
    
    def precision_at_k(self, recommendations: List[str], relevant_items: List[str], k: int) -> float:
        """
        Calculate precision@k
        
        Args:
            recommendations: List of recommended item IDs
            relevant_items: List of relevant (ground truth) item IDs
            k: Number of top recommendations to consider
            
        Returns:
            Precision@k score
        """
        if k == 0 or len(recommendations) == 0:
            return 0.0
        
        top_k_recs = recommendations[:k]
        relevant_set = set(relevant_items)
        
        hits = sum(1 for item in top_k_recs if item in relevant_set)
        
        return hits / k
    
    def recall_at_k(self, recommendations: List[str], relevant_items: List[str], k: int) -> float:
        """
        Calculate recall@k
        
        Args:
            recommendations: List of recommended item IDs
            relevant_items: List of relevant (ground truth) item IDs
            k: Number of top recommendations to consider
            
        Returns:
            Recall@k score
        """
        if len(relevant_items) == 0 or len(recommendations) == 0:
            return 0.0
        
        top_k_recs = recommendations[:k]
        relevant_set = set(relevant_items)
        
        hits = sum(1 for item in top_k_recs if item in relevant_set)
        
        return hits / len(relevant_items)
    
    def f1_at_k(self, recommendations: List[str], relevant_items: List[str], k: int) -> float:
        """
        Calculate F1@k score
        
        Args:
            recommendations: List of recommended item IDs
            relevant_items: List of relevant (ground truth) item IDs
            k: Number of top recommendations to consider
            
        Returns:
            F1@k score
        """
        precision = self.precision_at_k(recommendations, relevant_items, k)
        recall = self.recall_at_k(recommendations, relevant_items, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    def mean_average_precision_at_k(self, recommendations: List[str], 
                                   relevant_items: List[str], k: int) -> float:
        """
        Calculate Mean Average Precision@k (MAP@k)
        
        Args:
            recommendations: List of recommended item IDs
            relevant_items: List of relevant (ground truth) item IDs
            k: Number of top recommendations to consider
            
        Returns:
            MAP@k score
        """
        if len(relevant_items) == 0 or len(recommendations) == 0:
            return 0.0
        
        top_k_recs = recommendations[:k]
        relevant_set = set(relevant_items)
        
        precision_sum = 0.0
        hits = 0
        
        for i, item in enumerate(top_k_recs):
            if item in relevant_set:
                hits += 1
                precision_at_i = hits / (i + 1)
                precision_sum += precision_at_i
        
        if hits == 0:
            return 0.0
        
        return precision_sum / min(len(relevant_items), k)
    
    def ndcg_at_k(self, recommendations: List[str], relevant_items: List[str], k: int) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain@k (NDCG@k)
        
        Args:
            recommendations: List of recommended item IDs
            relevant_items: List of relevant (ground truth) item IDs
            k: Number of top recommendations to consider
            
        Returns:
            NDCG@k score
        """
        if len(relevant_items) == 0 or len(recommendations) == 0:
            return 0.0
        
        top_k_recs = recommendations[:k]
        relevant_set = set(relevant_items)
        
        # Calculate DCG
        dcg = 0.0
        for i, item in enumerate(top_k_recs):
            if item in relevant_set:
                dcg += 1.0 / np.log2(i + 2)  # i+2 because index starts at 0
        
        # Calculate IDCG (ideal DCG)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant_items), k)))
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def evaluate_user(self, user_id: str, test_items: List[str], k_values: List[int] = [5, 10, 20],
                     method: str = 'collaborative') -> Dict[str, Dict[int, float]]:
        """
        Evaluate recommendations for a single user
        
        Args:
            user_id: User identifier
            test_items: Ground truth items for testing
            k_values: List of k values to evaluate
            method: Recommendation method ('collaborative', 'content', 'hybrid')
            
        Returns:
            Dictionary of metrics for each k value
        """
        # Get recommendations
        if method == 'collaborative':
            recs = self.engine.recommend_collaborative(user_id, top_k=max(k_values))
        elif method == 'content':
            recs = self.engine.recommend_content_based(user_id, top_k=max(k_values))
        elif method == 'hybrid':
            recs = self.engine.recommend_hybrid(user_id, top_k=max(k_values))
        else:
            raise ValueError(f"Unknown method: {method}")
        
        rec_items = [item_id for item_id, _ in recs]
        
        results = {
            'precision': {},
            'recall': {},
            'f1': {},
            'map': {},
            'ndcg': {}
        }
        
        for k in k_values:
            results['precision'][k] = self.precision_at_k(rec_items, test_items, k)
            results['recall'][k] = self.recall_at_k(rec_items, test_items, k)
            results['f1'][k] = self.f1_at_k(rec_items, test_items, k)
            results['map'][k] = self.mean_average_precision_at_k(rec_items, test_items, k)
            results['ndcg'][k] = self.ndcg_at_k(rec_items, test_items, k)
        
        return results
    
    def evaluate_dataset(self, test_data: pd.DataFrame, k_values: List[int] = [5, 10, 20],
                        method: str = 'collaborative', min_test_items: int = 1) -> Dict[str, Dict[int, float]]:
        """
        Evaluate recommendations across entire test dataset
        
        Args:
            test_data: DataFrame with columns ['user_id', 'item_id', 'rating']
            k_values: List of k values to evaluate
            method: Recommendation method ('collaborative', 'content', 'hybrid')
            min_test_items: Minimum number of test items required for a user
            
        Returns:
            Dictionary of averaged metrics for each k value
        """
        # Group test items by user
        user_test_items = test_data.groupby('user_id')['item_id'].apply(list).to_dict()
        
        all_results = {
            'precision': {k: [] for k in k_values},
            'recall': {k: [] for k in k_values},
            'f1': {k: [] for k in k_values},
            'map': {k: [] for k in k_values},
            'ndcg': {k: [] for k in k_values}
        }
        
        evaluated_users = 0
        
        for user_id, test_items in user_test_items.items():
            # Skip users with too few test items
            if len(test_items) < min_test_items:
                continue
            
            # Skip users not in training set
            if user_id not in self.engine.user_id_map:
                continue
            
            user_results = self.evaluate_user(user_id, test_items, k_values, method)
            
            for metric in all_results:
                for k in k_values:
                    all_results[metric][k].append(user_results[metric][k])
            
            evaluated_users += 1
        
        # Calculate averages
        averaged_results = {
            'precision': {},
            'recall': {},
            'f1': {},
            'map': {},
            'ndcg': {},
            'evaluated_users': evaluated_users
        }
        
        for metric in ['precision', 'recall', 'f1', 'map', 'ndcg']:
            for k in k_values:
                if len(all_results[metric][k]) > 0:
                    averaged_results[metric][k] = np.mean(all_results[metric][k])
                else:
                    averaged_results[metric][k] = 0.0
        
        return averaged_results
    
    def coverage(self, recommendations_dict: Dict[str, List[str]]) -> float:
        """
        Calculate catalog coverage (percentage of items recommended)
        
        Args:
            recommendations_dict: Dictionary mapping user_id to list of recommended items
            
        Returns:
            Coverage score (0 to 1)
        """
        all_items = set(self.engine.item_id_map.keys())
        recommended_items = set()
        
        for recs in recommendations_dict.values():
            recommended_items.update(recs)
        
        if len(all_items) == 0:
            return 0.0
        
        return len(recommended_items) / len(all_items)
    
    def generate_report(self, test_data: pd.DataFrame, k_values: List[int] = [5, 10, 20],
                       methods: List[str] = ['collaborative', 'content', 'hybrid']) -> pd.DataFrame:
        """
        Generate comprehensive evaluation report
        
        Args:
            test_data: DataFrame with test interactions
            k_values: List of k values to evaluate
            methods: List of methods to evaluate
            
        Returns:
            DataFrame with evaluation results
        """
        results = []
        
        for method in methods:
            method_results = self.evaluate_dataset(test_data, k_values, method)
            
            for k in k_values:
                results.append({
                    'method': method,
                    'k': k,
                    'precision@k': method_results['precision'][k],
                    'recall@k': method_results['recall'][k],
                    'f1@k': method_results['f1'][k],
                    'map@k': method_results['map'][k],
                    'ndcg@k': method_results['ndcg'][k],
                    'evaluated_users': method_results['evaluated_users']
                })
        
        return pd.DataFrame(results)
