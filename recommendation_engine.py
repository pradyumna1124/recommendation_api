"""
Recommendation Engine Module
Implements collaborative filtering (matrix factorization) and content-based filtering
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import pickle
import os


class RecommendationEngine:
    """
    Hybrid recommendation engine combining collaborative filtering and content-based methods
    """
    
    def __init__(self, n_factors: int = 50, random_state: int = 42):
        """
        Initialize the recommendation engine
        
        Args:
            n_factors: Number of latent factors for matrix factorization
            random_state: Random seed for reproducibility
        """
        self.n_factors = n_factors
        self.random_state = random_state
        
        # Collaborative filtering components
        self.svd_model = TruncatedSVD(n_components=n_factors, random_state=random_state)
        self.user_factors = None
        self.item_factors = None
        
        # Content-based components
        self.item_features = None
        self.item_similarity_matrix = None
        
        # Data storage
        self.user_item_matrix = None
        self.user_id_map = {}  # Maps user IDs to matrix indices
        self.item_id_map = {}  # Maps item IDs to matrix indices
        self.reverse_user_map = {}
        self.reverse_item_map = {}
        
        # Metadata for cold-start
        self.item_metadata = None
        
        self.is_trained = False
    
    def prepare_data(self, interactions: pd.DataFrame, item_metadata: Optional[pd.DataFrame] = None):
        """
        Prepare interaction data for training
        
        Args:
            interactions: DataFrame with columns ['user_id', 'item_id', 'rating']
            item_metadata: Optional DataFrame with item features for content-based filtering
        """
        # Create user and item mappings
        unique_users = interactions['user_id'].unique()
        unique_items = interactions['item_id'].unique()
        
        self.user_id_map = {uid: idx for idx, uid in enumerate(unique_users)}
        self.item_id_map = {iid: idx for idx, iid in enumerate(unique_items)}
        self.reverse_user_map = {idx: uid for uid, idx in self.user_id_map.items()}
        self.reverse_item_map = {idx: iid for iid, idx in self.item_id_map.items()}
        
        # Create user-item matrix
        n_users = len(unique_users)
        n_items = len(unique_items)
        
        row_indices = interactions['user_id'].map(self.user_id_map).values
        col_indices = interactions['item_id'].map(self.item_id_map).values
        ratings = interactions['rating'].values
        
        self.user_item_matrix = csr_matrix(
            (ratings, (row_indices, col_indices)),
            shape=(n_users, n_items)
        )
        
        # Store item metadata for cold-start handling
        if item_metadata is not None:
            self.item_metadata = item_metadata
            self._prepare_content_based_features()
    
    def _prepare_content_based_features(self):
        """
        Prepare content-based features from item metadata
        """
        if self.item_metadata is None:
            return
        
        # Ensure item_metadata has 'item_id' column
        if 'item_id' not in self.item_metadata.columns:
            raise ValueError("item_metadata must have 'item_id' column")
        
        # Create feature matrix aligned with item_id_map
        feature_cols = [col for col in self.item_metadata.columns if col != 'item_id']
        
        n_items = len(self.item_id_map)
        n_features = len(feature_cols)
        
        self.item_features = np.zeros((n_items, n_features))
        
        for idx, iid in self.reverse_item_map.items():
            item_data = self.item_metadata[self.item_metadata['item_id'] == iid]
            if not item_data.empty:
                self.item_features[idx] = item_data[feature_cols].values[0]
        
        # Compute item similarity matrix
        self.item_similarity_matrix = cosine_similarity(self.item_features)
    
    def train(self):
        """
        Train the collaborative filtering model using matrix factorization
        """
        if self.user_item_matrix is None:
            raise ValueError("Data not prepared. Call prepare_data() first.")
        
        # Adjust n_components to not exceed matrix dimensions
        n_components = min(self.n_factors, self.user_item_matrix.shape[0] - 1, 
                          self.user_item_matrix.shape[1] - 1)
        
        if n_components < 1:
            raise ValueError("Insufficient data for matrix factorization")
        
        # Update SVD model with adjusted components
        self.svd_model = TruncatedSVD(n_components=n_components, random_state=self.random_state)
        
        # Perform SVD on user-item matrix
        self.user_factors = self.svd_model.fit_transform(self.user_item_matrix)
        self.item_factors = self.svd_model.components_.T
        
        self.is_trained = True
    
    def predict_rating(self, user_id: str, item_id: str) -> float:
        """
        Predict rating for a user-item pair using collaborative filtering
        
        Args:
            user_id: User identifier
            item_id: Item identifier
            
        Returns:
            Predicted rating
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        if user_id not in self.user_id_map or item_id not in self.item_id_map:
            return 0.0  # Return neutral rating for unknown users/items
        
        user_idx = self.user_id_map[user_id]
        item_idx = self.item_id_map[item_id]
        
        predicted_rating = np.dot(self.user_factors[user_idx], self.item_factors[item_idx])
        return float(predicted_rating)
    
    def recommend_collaborative(self, user_id: str, top_k: int = 10, 
                               exclude_seen: bool = True) -> List[Tuple[str, float]]:
        """
        Generate recommendations using collaborative filtering
        
        Args:
            user_id: User identifier
            top_k: Number of recommendations to return
            exclude_seen: Whether to exclude items user has already interacted with
            
        Returns:
            List of (item_id, score) tuples
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        if user_id not in self.user_id_map:
            return []
        
        user_idx = self.user_id_map[user_id]
        
        # Compute scores for all items
        scores = np.dot(self.user_factors[user_idx], self.item_factors.T)
        
        # Exclude already seen items if requested
        if exclude_seen:
            seen_items = self.user_item_matrix[user_idx].nonzero()[1]
            scores[seen_items] = -np.inf
        
        # Get top-k items
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        recommendations = [
            (self.reverse_item_map[idx], float(scores[idx]))
            for idx in top_indices
        ]
        
        return recommendations
    
    def recommend_content_based(self, user_id: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Generate recommendations using content-based filtering based on user's history
        
        Args:
            user_id: User identifier
            top_k: Number of recommendations to return
            
        Returns:
            List of (item_id, score) tuples
        """
        if self.item_similarity_matrix is None:
            return []
        
        if user_id not in self.user_id_map:
            return []
        
        user_idx = self.user_id_map[user_id]
        
        # Get items user has interacted with
        user_items = self.user_item_matrix[user_idx].nonzero()[1]
        
        if len(user_items) == 0:
            return []
        
        # Get ratings for user's items
        user_ratings = self.user_item_matrix[user_idx, user_items].toarray().flatten()
        
        # Compute weighted similarity scores
        similarity_scores = np.zeros(len(self.item_id_map))
        
        for item_idx, rating in zip(user_items, user_ratings):
            similarity_scores += self.item_similarity_matrix[item_idx] * rating
        
        # Normalize by number of interactions
        similarity_scores /= len(user_items)
        
        # Exclude items user has already seen
        similarity_scores[user_items] = -np.inf
        
        # Get top-k items
        top_indices = np.argsort(similarity_scores)[::-1][:top_k]
        
        recommendations = [
            (self.reverse_item_map[idx], float(similarity_scores[idx]))
            for idx in top_indices
        ]
        
        return recommendations
    
    def recommend_hybrid(self, user_id: str, top_k: int = 10, 
                        cf_weight: float = 0.7) -> List[Tuple[str, float]]:
        """
        Generate hybrid recommendations combining collaborative and content-based filtering
        
        Args:
            user_id: User identifier
            top_k: Number of recommendations to return
            cf_weight: Weight for collaborative filtering (1 - cf_weight for content-based)
            
        Returns:
            List of (item_id, score) tuples
        """
        cf_recs = self.recommend_collaborative(user_id, top_k * 2)
        cb_recs = self.recommend_content_based(user_id, top_k * 2)
        
        # Combine scores
        combined_scores = {}
        
        for item_id, score in cf_recs:
            combined_scores[item_id] = score * cf_weight
        
        for item_id, score in cb_recs:
            if item_id in combined_scores:
                combined_scores[item_id] += score * (1 - cf_weight)
            else:
                combined_scores[item_id] = score * (1 - cf_weight)
        
        # Sort and return top-k
        sorted_items = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:top_k]
    
    def recommend_cold_start(self, item_features: Dict, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Handle cold-start problem for new users using item metadata
        
        Args:
            item_features: Dictionary of feature values for items user might like
            top_k: Number of recommendations to return
            
        Returns:
            List of (item_id, score) tuples
        """
        if self.item_features is None or self.item_similarity_matrix is None:
            return []
        
        # Convert input features to vector
        feature_cols = [col for col in self.item_metadata.columns if col != 'item_id']
        input_vector = np.array([item_features.get(col, 0) for col in feature_cols])
        
        # Compute similarity with all items
        similarities = cosine_similarity([input_vector], self.item_features)[0]
        
        # Get top-k items
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        recommendations = [
            (self.reverse_item_map[idx], float(similarities[idx]))
            for idx in top_indices
        ]
        
        return recommendations
    
    def save_model(self, filepath: str):
        """
        Save the trained model to disk
        
        Args:
            filepath: Path to save the model
        """
        model_data = {
            'n_factors': self.n_factors,
            'random_state': self.random_state,
            'user_factors': self.user_factors,
            'item_factors': self.item_factors,
            'item_features': self.item_features,
            'item_similarity_matrix': self.item_similarity_matrix,
            'user_id_map': self.user_id_map,
            'item_id_map': self.item_id_map,
            'reverse_user_map': self.reverse_user_map,
            'reverse_item_map': self.reverse_item_map,
            'user_item_matrix': self.user_item_matrix,
            'item_metadata': self.item_metadata,
            'is_trained': self.is_trained,
            'svd_model': self.svd_model
        }
        
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    @classmethod
    def load_model(cls, filepath: str) -> 'RecommendationEngine':
        """
        Load a trained model from disk
        
        Args:
            filepath: Path to the saved model
            
        Returns:
            Loaded RecommendationEngine instance
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        engine = cls(
            n_factors=model_data['n_factors'],
            random_state=model_data['random_state']
        )
        
        engine.user_factors = model_data['user_factors']
        engine.item_factors = model_data['item_factors']
        engine.item_features = model_data['item_features']
        engine.item_similarity_matrix = model_data['item_similarity_matrix']
        engine.user_id_map = model_data['user_id_map']
        engine.item_id_map = model_data['item_id_map']
        engine.reverse_user_map = model_data['reverse_user_map']
        engine.reverse_item_map = model_data['reverse_item_map']
        engine.user_item_matrix = model_data['user_item_matrix']
        engine.item_metadata = model_data['item_metadata']
        engine.is_trained = model_data['is_trained']
        engine.svd_model = model_data['svd_model']
        
        return engine
