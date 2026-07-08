import yaml
from pathlib import Path

from backend.core.config import PROJECT_ROOT
from backend.core.logger import logger


def export_to_onnx():
    """
    Export NeuralRank PyTorch Cross Encoder checkpoint
    into ONNX format.

    Safe export:
    - keeps existing project config loading
    - overwrites old ONNX files safely
    - saves tokenizer
    - creates neuralrank.onnx for ONNXNeuralRanker
    """

    # -------------------------------
    # Load ranking config
    # -------------------------------

    config_path = PROJECT_ROOT / "backend/config/ranking_config.yaml"

    with open(config_path, "r") as f:
        ranking_config = yaml.safe_load(f)


    ranker_cfg = ranking_config["neural_ranker"]


    if ranker_cfg.get("model_source") == "local":
        model_name = ranker_cfg.get(
            "model_path",
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
    else:
        model_name = ranker_cfg.get(
            "model_name",
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )


    logger.info(
        f"Loading and exporting PyTorch model {model_name} to ONNX using Optimum..."
    )


    # -------------------------------
    # Import ONNX dependencies
    # -------------------------------

    from optimum.onnxruntime import ORTModelForSequenceClassification
    from transformers import AutoTokenizer


    # -------------------------------
    # Output directory
    # -------------------------------

    output_dir = PROJECT_ROOT / "models/onnx"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # -------------------------------
    # Export model
    # -------------------------------

    ort_model = ORTModelForSequenceClassification.from_pretrained(
        model_name,
        export=True
    )


    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )


    # -------------------------------
    # Save ONNX + tokenizer
    # -------------------------------

    ort_model.save_pretrained(
        str(output_dir)
    )


    tokenizer.save_pretrained(
        str(output_dir)
    )


    # -------------------------------
    # Rename ONNX safely
    # -------------------------------

    source_file = output_dir / "model.onnx"

    target_file = output_dir / "neuralrank.onnx"


    if source_file.exists():

        # Windows safe overwrite fix
        if target_file.exists():

            logger.info(
                "Existing neuralrank.onnx found. Removing old file..."
            )

            target_file.unlink()


        source_file.rename(
            target_file
        )


    logger.info(
        f"ONNX export completed successfully: {target_file}"
    )



if __name__ == "__main__":

    export_to_onnx()