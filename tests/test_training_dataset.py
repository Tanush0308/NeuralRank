import pytest
from ml.training.dataset import RankingDataset
from sentence_transformers import InputExample
import os

def test_dataset_cache(tmp_path):
    dataset_handler = RankingDataset(processed_dir=str(tmp_path))
    
    # Create mock examples
    train_ex = [InputExample(texts=["query1", "doc1"], label=1.0)]
    val_ex = [InputExample(texts=["query2", "doc2"], label=0.0)]
    
    # Save cache
    dataset_handler.save_cache(train_ex, dataset_handler.train_file)
    dataset_handler.save_cache(val_ex, dataset_handler.val_file)
    
    assert dataset_handler.train_file.exists()
    assert dataset_handler.val_file.exists()
    
    mock_config = {
        "negative_sampling": {
            "negatives_per_query": 5,
            "bm25_pool_size": 100,
            "use_cross_encoder_mining": False
        },
        "data": {
            "max_samples": 10
        }
    }
    
    # Write metadata to trigger cache loading correctly
    import json
    metadata = {
        "strategy": "advanced-v2",
        "negatives_per_query": mock_config["negative_sampling"]["negatives_per_query"],
        "bm25_pool_size": mock_config["negative_sampling"]["bm25_pool_size"],
        "cross_encoder_mining": mock_config["negative_sampling"]["use_cross_encoder_mining"],
        "max_samples": mock_config["data"]["max_samples"]
    }
    with open(dataset_handler.metadata_file, "w") as f:
        json.dump(metadata, f)
        
    # Load cache
    loaded_train, loaded_val = dataset_handler.load_dataset(config=mock_config)
    
    assert len(loaded_train) == 1
    assert loaded_train[0].texts[0] == "query1"
    assert loaded_train[0].label == 1.0
    
    assert len(loaded_val) == 1
    assert loaded_val[0].texts[0] == "query2"
    assert loaded_val[0].label == 0.0
