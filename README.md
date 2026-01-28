# Personalized Recommendation API

A production-ready recommendation system API implementing collaborative filtering (matrix factorization) and content-based filtering methods. Handles cold-start problems using item metadata and provides comprehensive evaluation metrics.

## Features

- **Collaborative Filtering**: Matrix factorization using Truncated SVD for personalized recommendations
- **Content-Based Filtering**: Item similarity using cosine similarity on metadata features
- **Hybrid Approach**: Combines collaborative and content-based methods for improved accuracy
- **Cold-Start Handling**: Recommendations for new users based on item preferences
- **Comprehensive Evaluation**: Precision@k, Recall@k, F1@k, MAP@k, NDCG@k metrics
- **REST API**: FastAPI server with complete documentation
- **Persistent Storage**: Save and load trained models
- **Modular Design**: Clean separation of concerns with extensive testing

## Technologies

- **Python 3.8+**
- **scikit-learn**: Machine learning and matrix factorization
- **NumPy/Pandas**: Data processing and numerical computations
- **FastAPI**: High-performance API framework
- **pytest**: Comprehensive unit and integration testing

## Project Structure

```
recommendation_api/
├── recommendation_engine.py    # Core recommendation logic
├── evaluation.py               # Evaluation metrics (precision@k, recall@k, etc.)
├── api_server.py              # FastAPI server with endpoints
├── generate_sample_data.py    # Sample data generation
├── example_usage.py           # Usage examples
├── test_recommendation.py     # Unit tests for engine
├── test_api.py               # API integration tests
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── sample_data/              # Sample datasets (generated)
    ├── train_interactions.csv
    ├── test_interactions.csv
    └── item_metadata.csv
```

## Installation

### 1. Clone or Download the Project

```bash
cd recommendation_api
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Generate Sample Data

```bash
python generate_sample_data.py
```

This creates:
- `sample_data/train_interactions.csv` - Training interactions (800 samples)
- `sample_data/test_interactions.csv` - Test interactions (200 samples)
- `sample_data/item_metadata.csv` - Item features for content-based filtering

### 2. Start the API Server

```bash
python api_server.py
```

The server will start at `http://localhost:8000`

### 3. Run Example Usage

In a new terminal:

```bash
python example_usage.py
```

This will:
- Train the model
- Get recommendations using different methods
- Demonstrate cold-start recommendations
- Evaluate the model performance

## API Endpoints

### Health Check
```http
GET /
```

### Train Model
```http
POST /train
Content-Type: multipart/form-data

Files:
- interactions_file: CSV with columns [user_id, item_id, rating]
- metadata_file: (Optional) CSV with columns [item_id, feature1, feature2, ...]
```

Example using curl:
```bash
curl -X POST "http://localhost:8000/train" \
  -F "interactions_file=@sample_data/train_interactions.csv" \
  -F "metadata_file=@sample_data/item_metadata.csv"
```

### Get Recommendations
```http
POST /recommend
Content-Type: application/json

{
  "user_id": "user_0",
  "top_k": 10,
  "method": "hybrid",  // "collaborative", "content", or "hybrid"
  "exclude_seen": true
}
```

Example using curl:
```bash
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_0", "top_k": 10, "method": "hybrid"}'
```

### Cold-Start Recommendations
```http
POST /recommend/cold-start
Content-Type: application/json

{
  "item_features": {
    "feature_0": 0.8,
    "feature_1": 0.6
  },
  "top_k": 10
}
```

### Evaluate Model
```http
POST /evaluate
Content-Type: multipart/form-data

Files:
- test_file: CSV with test interactions

Params:
- k_values: "5,10,20"
- methods: "collaborative,content,hybrid"
```

### Get Model Info
```http
GET /model/info
```

### Load Saved Model
```http
POST /model/load?model_path=models/recommendation_model.pkl
```

## API Documentation

Once the server is running, visit:
- Interactive docs: http://localhost:8000/docs
- Alternative docs: http://localhost:8000/redoc

## Usage Examples

### Python Client Example

```python
import requests

# Train model
with open('sample_data/train_interactions.csv', 'rb') as f1, \
     open('sample_data/item_metadata.csv', 'rb') as f2:
    files = {
        'interactions_file': f1,
        'metadata_file': f2
    }
    response = requests.post('http://localhost:8000/train', files=files)
    print(response.json())

# Get recommendations
payload = {
    "user_id": "user_0",
    "top_k": 10,
    "method": "hybrid"
}
response = requests.post('http://localhost:8000/recommend', json=payload)
recommendations = response.json()
print(recommendations)
```

### Direct Engine Usage

```python
from recommendation_engine import RecommendationEngine
import pandas as pd

# Load data
interactions = pd.read_csv('sample_data/train_interactions.csv')
metadata = pd.read_csv('sample_data/item_metadata.csv')

# Initialize and train
engine = RecommendationEngine(n_factors=50, random_state=42)
engine.prepare_data(interactions, metadata)
engine.train()

# Get recommendations
recs = engine.recommend_hybrid('user_0', top_k=10)
for item_id, score in recs:
    print(f"{item_id}: {score:.4f}")

# Save model
engine.save_model('models/my_model.pkl')

# Load model
loaded_engine = RecommendationEngine.load_model('models/my_model.pkl')
```

## Recommendation Methods

### 1. Collaborative Filtering
Uses matrix factorization (Truncated SVD) to learn latent user and item factors.

**When to use:**
- You have substantial user-item interaction data
- Users with similar tastes should get similar recommendations
- Best for established users with interaction history

**Pros:**
- Discovers hidden patterns in user behavior
- No item metadata required
- Handles diverse item catalogs

**Cons:**
- Cannot recommend to new users (cold-start problem)
- Requires sufficient interaction data

### 2. Content-Based Filtering
Uses item metadata to find similar items based on features.

**When to use:**
- Rich item metadata is available
- New items need recommendations immediately
- Recommendations should be explainable based on features

**Pros:**
- No cold-start problem for new users
- Works with limited interaction data
- Explainable recommendations

**Cons:**
- Limited by quality of item metadata
- May create filter bubbles (only similar items)
- Requires feature engineering

### 3. Hybrid Method (Recommended)
Combines collaborative and content-based filtering (default 70% collaborative, 30% content).

**When to use:**
- Best of both worlds for most use cases
- Have both interaction data and item metadata
- Want robust recommendations

**Pros:**
- Balances personalization and diversity
- Handles both established and new users
- More robust than single methods

## Evaluation Metrics

The system provides comprehensive evaluation:

### Precision@k
Proportion of recommended items that are relevant.
```
Precision@k = (# relevant items in top-k) / k
```

### Recall@k
Proportion of relevant items that are recommended.
```
Recall@k = (# relevant items in top-k) / (total # relevant items)
```

### F1@k
Harmonic mean of precision and recall.
```
F1@k = 2 * (Precision@k * Recall@k) / (Precision@k + Recall@k)
```

### MAP@k (Mean Average Precision)
Average precision across all recommendation positions.

### NDCG@k (Normalized Discounted Cumulative Gain)
Measures ranking quality with position-based discounting.

### Example Evaluation

```python
from evaluation import RecommendationEvaluator
import pandas as pd

# Load test data
test_data = pd.read_csv('sample_data/test_interactions.csv')

# Evaluate
evaluator = RecommendationEvaluator(engine)
report = evaluator.generate_report(
    test_data,
    k_values=[5, 10, 20],
    methods=['collaborative', 'content', 'hybrid']
)

print(report)
```

## Testing

### Run All Tests

```bash
# Run unit tests
pytest test_recommendation.py -v

# Run API integration tests
pytest test_api.py -v

# Run all tests with coverage
pytest --cov=. --cov-report=html
```

### Test Categories

1. **Unit Tests** (`test_recommendation.py`):
   - RecommendationEngine functionality
   - Evaluation metrics
   - Edge cases and error handling

2. **Integration Tests** (`test_api.py`):
   - API endpoints
   - Request/response validation
   - End-to-end workflows

### Example Test Run

```bash
$ pytest test_recommendation.py -v

test_recommendation.py::TestRecommendationEngine::test_initialization PASSED
test_recommendation.py::TestRecommendationEngine::test_prepare_data PASSED
test_recommendation.py::TestRecommendationEngine::test_training PASSED
test_recommendation.py::TestRecommendationEngine::test_collaborative_recommendations PASSED
test_recommendation.py::TestRecommendationEvaluator::test_precision_at_k PASSED
test_recommendation.py::TestRecommendationEvaluator::test_recall_at_k PASSED
...
```

## Configuration

### Model Parameters

```python
engine = RecommendationEngine(
    n_factors=50,        # Number of latent factors (10-100)
    random_state=42      # For reproducibility
)
```

**n_factors**: Higher values capture more complexity but may overfit with limited data.
- Small datasets: 10-30
- Medium datasets: 30-50
- Large datasets: 50-100

### Hybrid Weight

```python
# 70% collaborative, 30% content-based
recs = engine.recommend_hybrid(user_id, top_k=10, cf_weight=0.7)
```

Adjust `cf_weight` based on:
- More interaction data → Higher cf_weight (0.7-0.9)
- Rich item metadata → Lower cf_weight (0.3-0.5)
- Balanced approach → cf_weight=0.5

## Data Format

### Interactions CSV
```csv
user_id,item_id,rating
user_0,item_5,5.0
user_0,item_12,4.0
user_1,item_3,3.0
```

**Requirements:**
- `user_id`: String identifier for users
- `item_id`: String identifier for items
- `rating`: Numerical rating (typically 1-5 or implicit 0/1)

### Item Metadata CSV
```csv
item_id,feature_0,feature_1,feature_2
item_0,0.85,0.62,0.91
item_1,0.73,0.45,0.88
```

**Requirements:**
- `item_id`: Must match item_id in interactions
- Features can be:
  - Numerical attributes (price, popularity)
  - Encoded categorical features (one-hot)
  - Embeddings from other models

## Performance Optimization

### Tips for Large Datasets

1. **Reduce n_factors** if memory is limited
2. **Batch processing** for recommendations
3. **Pre-compute** item similarities for content-based filtering
4. **Use sparse matrices** (automatically handled)
5. **Cache** frequently requested recommendations

### Scaling Recommendations

```python
# Batch recommendations
user_ids = ['user_0', 'user_1', 'user_2']
batch_recs = {}
for user_id in user_ids:
    batch_recs[user_id] = engine.recommend_hybrid(user_id, top_k=10)
```

## Troubleshooting

### Common Issues

**Issue**: Model not trained error
```
Solution: Call /train endpoint before requesting recommendations
```

**Issue**: Cold-start recommendations fail
```
Solution: Ensure item metadata was provided during training
```

**Issue**: Poor recommendation quality
```
Solutions:
- Increase n_factors (but watch for overfitting)
- Collect more interaction data
- Improve item metadata quality
- Adjust hybrid cf_weight
```

**Issue**: Evaluation metrics are zero
```
Solutions:
- Ensure test users exist in training data
- Check that test items overlap with training items
- Increase min_test_items parameter
```

## Advanced Features

### Custom Similarity Metrics

Extend the engine for domain-specific needs:

```python
from recommendation_engine import RecommendationEngine

class CustomEngine(RecommendationEngine):
    def custom_similarity(self, item1, item2):
        # Implement custom similarity logic
        pass
```

### A/B Testing

```python
# Compare methods
methods = ['collaborative', 'content', 'hybrid']
results = {}

for method in methods:
    recs = engine.recommend(user_id, method=method)
    results[method] = evaluate_recommendations(recs)
```

## Production Deployment

### Docker Deployment

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Environment Variables

```bash
export MODEL_PATH=/data/models/recommendation_model.pkl
export LOG_LEVEL=INFO
```

### Health Monitoring

```bash
# Check API health
curl http://localhost:8000/

# Monitor model performance
curl http://localhost:8000/model/info
```

## License

This project is provided as-is for educational and commercial use.

## Support

For issues or questions:
1. Check the API documentation at `/docs`
2. Review example usage in `example_usage.py`
3. Run tests to verify setup: `pytest -v`

## Changelog

### v1.0.0 (Current)
- Initial release
- Collaborative filtering with matrix factorization
- Content-based filtering with item metadata
- Hybrid recommendations
- Cold-start handling
- Comprehensive evaluation metrics
- REST API with FastAPI
- Complete test suite
