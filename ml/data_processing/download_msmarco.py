import json
from datasets import load_dataset
from backend.core.config import settings, PROJECT_ROOT


DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"


def download_and_process():

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        f"Loading dataset {settings.dataset_name}..."
    )


    # Tevatron/msmarco-passage uses default config
    dataset = load_dataset(
        settings.dataset_name,
        split="train"
    )


    print(dataset)
    print(dataset.column_names)


    passages_file = PROCESSED_DIR / "passages.jsonl"
    queries_file = PROCESSED_DIR / "queries.jsonl"
    qrels_file = PROCESSED_DIR / "qrels.jsonl"


    print(
        f"Creating {settings.dataset_passages} passages..."
    )


    doc_counter = 0
    query_counter = 0


    with open(
        passages_file,
        "w",
        encoding="utf-8"
    ) as passages, open(
        queries_file,
        "w",
        encoding="utf-8"
    ) as queries, open(
        qrels_file,
        "w",
        encoding="utf-8"
    ) as qrels:


        for row in dataset:


            query_id = str(
                query_counter
            )


            query_record = {
                "query_id": query_id,

                "query_text": row["query"]
            }


            queries.write(
                json.dumps(query_record)
                +
                "\n"
            )


            # Positive passages
            for passage in row["positive_passages"]:


                doc_id = str(
                    doc_counter
                )


                passage_record = {
                    "doc_id": doc_id,

                    "title": passage.get(
                        "title",
                        ""
                    ),

                    "text": passage["text"]
                }


                passages.write(
                    json.dumps(passage_record)
                    +
                    "\n"
                )


                qrel_record = {
                    "query_id": query_id,

                    "doc_id": doc_id,

                    "relevance_score": 1
                }


                qrels.write(
                    json.dumps(qrel_record)
                    +
                    "\n"
                )


                doc_counter += 1


            # Negative passages
            for passage in row["negative_passages"]:


                if doc_counter >= settings.dataset_passages:
                    break


                doc_id = str(
                    doc_counter
                )


                passage_record = {
                    "doc_id": doc_id,

                    "title": passage.get(
                        "title",
                        ""
                    ),

                    "text": passage["text"]
                }


                passages.write(
                    json.dumps(passage_record)
                    +
                    "\n"
                )


                doc_counter += 1


            query_counter += 1


            if (
                doc_counter >= settings.dataset_passages
                or
                query_counter >= settings.dataset_queries
            ):
                break


    print(
        "Dataset processing completed"
    )

    print(
        f"Saved passages: {doc_counter}"
    )

    print(
        f"Saved queries: {query_counter}"
    )

    print(
        f"Location: {PROCESSED_DIR}"
    )



if __name__ == "__main__":

    download_and_process()