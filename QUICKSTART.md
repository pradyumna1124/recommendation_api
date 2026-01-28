# Quick Start Guide - Personalized Recommendation API

## 🚀 Get Started in 5 Minutes

### Step 1: Install Dependencies (1 minute)
```bash
cd recommendation_api
pip install -r requirements.txt
```

### Step 2: Generate Sample Data (30 seconds)
```bash
python generate_sample_data.py
```
Output: Creates `sample_data/` with training data, test data, and item metadata

### Step 3: Run Tests (30 seconds)
```bash
python run_tests.py
```
Expected: ✅ All 9 tests passing

### Step 4: Generate Evaluation Report (1 minute)
```bash
python generate_evaluation_report.py
```
This will:
- Train the model on sample data
- Evaluate performance metrics
- Save model to `models/recommendation_model.pkl`
- Create `evaluation_report.csv`

### Step 5: Start API Server (30 seconds)
```bash
python api_server.py
```
Server starts at: http://localhost:8000
API docs: http://localhost:8000/docs

### Step 6: Run Example Client (1 minute)
Open a new terminal:
```bash
python example_usage.py
```
This demonstrates:
- Training the model via API
- Getting recommendations (collaborative, content, hybrid)
- Cold-start recommendations
- Model evaluation

## 📊 What You Get

### Files Created:
```
sample_data/
├── train_interactions.csv    (718 interactions)
├── test_interactions.csv     (180 interactions)
└── item_metadata.csv         (50 items)

models/
└── recommendation_model.pkl  (trained model)

evaluation_report.csv          (performance metrics)
```

### Sample Output:
```
User: user_51
Top 5 Hybrid Recommendations:
  1. item_6 (score: 0.8183)
  2. item_7 (score: 0.8142)
  3. item_21 (score: 0.8126)
  4. item_32 (score: 0.8113)
  5. item_35 (score: 0.8092)
```

### Performance Metrics:
| Method | k | Precision@k | Recall@k | NDCG@k |
|--------|---|-------------|----------|--------|
| Collaborative | 10 | 0.0581 | 0.2975 | 0.1655 |
| Content | 10 | 0.0558 | 0.2266 | 0.1236 |
| Hybrid | 10 | 0.0558 | 0.2266 | 0.1236 |

## 🎯 Key Features Demonstrated

✅ **Collaborative Filtering**: Matrix factorization with 50 latent factors  
✅ **Content-Based Filtering**: Item similarity using metadata  
✅ **Hybrid Method**: Combines both approaches  
✅ **Cold-Start Handling**: Recommendations for new users  
✅ **Evaluation Metrics**: Precision@k, Recall@k, MAP@k, NDCG@k  
✅ **REST API**: FastAPI with complete documentation  
✅ **Model Persistence**: Save and load trained models  

## 🔍 API Quick Reference

### Train Model
```bash
curl -X POST "http://localhost:8000/train" \
  -F "interactions_file=@sample_data/train_interactions.csv" \
  -F "metadata_file=@sample_data/item_metadata.csv"
```

### Get Recommendations
```bash
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_0", "top_k": 10, "method": "hybrid"}'
```

### Evaluate Model
```bash
curl -X POST "http://localhost:8000/evaluate" \
  -F "test_file=@sample_data/test_interactions.csv"
```

## 📚 Next Steps

1. **Read the full README.md** for detailed documentation
2. **Check PROJECT_SUMMARY.md** for technical overview
3. **Explore the code** in `recommendation_engine.py` and `evaluation.py`
4. **Run tests** with your own data
5. **Customize** the model parameters and methods

## 🐛 Troubleshooting

**Issue**: Module not found errors  
**Solution**: `pip install -r requirements.txt`

**Issue**: Port 8000 already in use  
**Solution**: Change port in `api_server.py` (line at bottom)

**Issue**: Poor recommendation quality  
**Solution**: 
- Increase `n_factors` in training
- Add more interaction data
- Improve item metadata quality

## 📞 Support

- API Documentation: http://localhost:8000/docs
- Example Usage: See `example_usage.py`
- Tests: Run `python run_tests.py`

## ✨ Features at a Glance

| Feature | File | Lines |
|---------|------|-------|
| Recommendation Engine | recommendation_engine.py | 485 |
| Evaluation Metrics | evaluation.py | 312 |
| REST API Server | api_server.py | 355 |
| Unit Tests | test_recommendation.py | 367 |
| API Tests | test_api.py | 259 |
| Documentation | README.md | 458 |

**Total**: ~2,500 lines of production-ready code

---

🎉 **You're all set!** Start building personalized recommendations for your application.
