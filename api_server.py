"""
FastAPI Server for Recommendation API
Provides endpoints for training and getting recommendations
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import pandas as pd
import numpy as np
from recommendation_engine import RecommendationEngine
from evaluation import RecommendationEvaluator
import os
import io

app = FastAPI(
    title="Personalized Recommendation API",
    description="API for personalized product recommendations using collaborative and content-based filtering",
    version="1.0.0"
)

# Global variables for model
engine: Optional[RecommendationEngine] = None
MODEL_PATH = "models/recommendation_model.pkl"


# Pydantic models for request/response
class TrainingRequest(BaseModel):
    """Request model for training endpoint"""
    n_factors: int = Field(default=50, description="Number of latent factors for matrix factorization")
    random_state: int = Field(default=42, description="Random seed for reproducibility")


class RecommendationRequest(BaseModel):
    """Request model for recommendation endpoint"""
    user_id: str = Field(..., description="User identifier")
    top_k: int = Field(default=10, description="Number of recommendations to return", ge=1, le=100)
    method: str = Field(default="hybrid", description="Recommendation method: collaborative, content, or hybrid")
    exclude_seen: bool = Field(default=True, description="Exclude items user has already interacted with")


class ColdStartRequest(BaseModel):
    """Request model for cold-start recommendations"""
    item_features: Dict[str, float] = Field(..., description="Feature values for item preferences")
    top_k: int = Field(default=10, description="Number of recommendations to return", ge=1, le=100)


class RecommendationResponse(BaseModel):
    """Response model for recommendations"""
    user_id: Optional[str] = None
    recommendations: List[Dict[str, float]] = Field(..., description="List of recommended items with scores")
    method: str = Field(..., description="Method used for recommendations")


class TrainingResponse(BaseModel):
    """Response model for training"""
    status: str
    message: str
    n_users: int
    n_items: int
    n_interactions: int


class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str
    model_loaded: bool
    model_trained: bool


@app.get("/", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint
    """
    return HealthResponse(
        status="healthy",
        model_loaded=engine is not None,
        model_trained=engine.is_trained if engine else False
    )


@app.post("/train", response_model=TrainingResponse)
async def train_model(
    interactions_file: UploadFile = File(..., description="CSV file with user-item interactions"),
    metadata_file: Optional[UploadFile] = File(None, description="Optional CSV file with item metadata"),
    config: TrainingRequest = TrainingRequest()
):
    """
    Train the recommendation model
    
    Required CSV format for interactions:
    - user_id, item_id, rating
    
    Optional CSV format for metadata:
    - item_id, feature1, feature2, ...
    """
    global engine
    
    try:
        # Read interactions data
        interactions_content = await interactions_file.read()
        interactions_df = pd.read_csv(io.BytesIO(interactions_content))
        
        # Validate interactions data
        required_cols = ['user_id', 'item_id', 'rating']
        if not all(col in interactions_df.columns for col in required_cols):
            raise HTTPException(
                status_code=400,
                detail=f"Interactions file must contain columns: {required_cols}"
            )
        
        # Read metadata if provided
        metadata_df = None
        if metadata_file:
            metadata_content = await metadata_file.read()
            metadata_df = pd.read_csv(io.BytesIO(metadata_content))
            
            if 'item_id' not in metadata_df.columns:
                raise HTTPException(
                    status_code=400,
                    detail="Metadata file must contain 'item_id' column"
                )
        
        # Initialize and train engine
        engine = RecommendationEngine(
            n_factors=config.n_factors,
            random_state=config.random_state
        )
        
        engine.prepare_data(interactions_df, metadata_df)
        engine.train()
        
        # Save model
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        engine.save_model(MODEL_PATH)
        
        return TrainingResponse(
            status="success",
            message="Model trained successfully",
            n_users=len(engine.user_id_map),
            n_items=len(engine.item_id_map),
            n_interactions=len(interactions_df)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")


@app.post("/recommend", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest):
    """
    Get personalized recommendations for a user
    
    Methods:
    - collaborative: Collaborative filtering using matrix factorization
    - content: Content-based filtering using item metadata
    - hybrid: Combination of collaborative and content-based (default)
    """
    global engine
    
    if engine is None or not engine.is_trained:
        raise HTTPException(
            status_code=400,
            detail="Model not trained. Please train the model first using /train endpoint."
        )
    
    try:
        # Get recommendations based on method
        if request.method == "collaborative":
            recs = engine.recommend_collaborative(
                request.user_id,
                top_k=request.top_k,
                exclude_seen=request.exclude_seen
            )
        elif request.method == "content":
            recs = engine.recommend_content_based(
                request.user_id,
                top_k=request.top_k
            )
        elif request.method == "hybrid":
            recs = engine.recommend_hybrid(
                request.user_id,
                top_k=request.top_k
            )
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid method: {request.method}. Must be 'collaborative', 'content', or 'hybrid'."
            )
        
        # Format recommendations
        recommendations = [
            {"item_id": item_id, "score": score}
            for item_id, score in recs
        ]
        
        return RecommendationResponse(
            user_id=request.user_id,
            recommendations=recommendations,
            method=request.method
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {str(e)}")


@app.post("/recommend/cold-start", response_model=RecommendationResponse)
async def get_cold_start_recommendations(request: ColdStartRequest):
    """
    Get recommendations for new users (cold-start) based on item preferences
    
    Requires item metadata to be provided during training.
    """
    global engine
    
    if engine is None or not engine.is_trained:
        raise HTTPException(
            status_code=400,
            detail="Model not trained. Please train the model first using /train endpoint."
        )
    
    if engine.item_features is None:
        raise HTTPException(
            status_code=400,
            detail="Item metadata not available. Train with metadata to use cold-start recommendations."
        )
    
    try:
        recs = engine.recommend_cold_start(
            request.item_features,
            top_k=request.top_k
        )
        
        recommendations = [
            {"item_id": item_id, "score": score}
            for item_id, score in recs
        ]
        
        return RecommendationResponse(
            recommendations=recommendations,
            method="cold-start"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cold-start recommendation failed: {str(e)}")


@app.post("/evaluate")
async def evaluate_model(
    test_file: UploadFile = File(..., description="CSV file with test interactions"),
    k_values: str = "5,10,20",
    methods: str = "collaborative,content,hybrid"
):
    """
    Evaluate the model on test data
    
    Returns precision@k, recall@k, F1@k, MAP@k, and NDCG@k metrics
    """
    global engine
    
    if engine is None or not engine.is_trained:
        raise HTTPException(
            status_code=400,
            detail="Model not trained. Please train the model first using /train endpoint."
        )
    
    try:
        # Read test data
        test_content = await test_file.read()
        test_df = pd.read_csv(io.BytesIO(test_content))
        
        # Validate test data
        required_cols = ['user_id', 'item_id', 'rating']
        if not all(col in test_df.columns for col in required_cols):
            raise HTTPException(
                status_code=400,
                detail=f"Test file must contain columns: {required_cols}"
            )
        
        # Parse parameters
        k_list = [int(k.strip()) for k in k_values.split(',')]
        methods_list = [m.strip() for m in methods.split(',')]
        
        # Evaluate
        evaluator = RecommendationEvaluator(engine)
        report = evaluator.generate_report(test_df, k_list, methods_list)
        
        return {
            "status": "success",
            "results": report.to_dict(orient='records')
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")


@app.get("/model/info")
async def get_model_info():
    """
    Get information about the current model
    """
    global engine
    
    if engine is None:
        raise HTTPException(status_code=400, detail="No model loaded")
    
    return {
        "is_trained": engine.is_trained,
        "n_users": len(engine.user_id_map),
        "n_items": len(engine.item_id_map),
        "n_factors": engine.n_factors,
        "has_metadata": engine.item_metadata is not None,
        "supports_cold_start": engine.item_features is not None
    }


@app.post("/model/load")
async def load_model(model_path: str = MODEL_PATH):
    """
    Load a previously saved model
    """
    global engine
    
    if not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail=f"Model file not found: {model_path}")
    
    try:
        engine = RecommendationEngine.load_model(model_path)
        
        return {
            "status": "success",
            "message": "Model loaded successfully",
            "n_users": len(engine.user_id_map),
            "n_items": len(engine.item_id_map)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
