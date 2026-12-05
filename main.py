from __future__ import annotations

import argparse
from pathlib import Path

from src.data_loader import Flickr8kDataLoader
from src.evaluate import run_full_evaluation
from src.keyword_extractor import TfidfKeywordExtractor, build_keyword_dataframe
from src.preprocess import CaptionPreprocessor
from src.utils import ensure_project_directories


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract top descriptive keywords from Flickr8k captions using TF-IDF."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Directory containing the extracted Flickr8k dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory where result files will be stored.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of keywords to extract per image document.",
    )
    parser.add_argument(
        "--disable-lemmatization",
        action="store_true",
        help="Disable WordNet lemmatization during preprocessing.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5,
        help="Number of sample records to print in the terminal.",
    )
    return parser.parse_args()


def determine_min_df(number_of_documents: int, include_bigrams: bool) -> int:
    """Use a slightly stricter minimum document frequency for larger corpora."""
    if number_of_documents < 100:
        return 1
    if include_bigrams:
        return 2
    return 1


def main() -> None:
    args = parse_arguments()
    project_root = Path(__file__).resolve().parent
    ensure_project_directories(project_root)

    data_loader = Flickr8kDataLoader(project_root / args.data_dir)
    caption_df = data_loader.load_captions()
    image_documents_df = data_loader.build_image_documents(caption_df)

    preprocessor = CaptionPreprocessor(use_lemmatization=not args.disable_lemmatization)
    processed_df = preprocessor.preprocess_image_documents(image_documents_df)
    processed_df = processed_df[processed_df["processed_text"].str.strip().str.len() > 0].reset_index(drop=True)

    if processed_df.empty:
        raise ValueError("All processed documents are empty. Check the dataset and preprocessing settings.")

    documents = processed_df["processed_text"].tolist()
    unigram_extractor = TfidfKeywordExtractor(
        top_k=args.top_k,
        ngram_range=(1, 1),
        min_df=determine_min_df(len(documents), include_bigrams=False),
        max_df=0.85,
    )
    bigram_extractor = TfidfKeywordExtractor(
        top_k=args.top_k,
        ngram_range=(1, 2),
        min_df=determine_min_df(len(documents), include_bigrams=True),
        max_df=0.85,
    )

    unigram_keywords, unigram_scores = unigram_extractor.extract_keywords(documents)
    bigram_keywords, bigram_scores = bigram_extractor.extract_keywords(documents)

    unigram_df = build_keyword_dataframe(processed_df, unigram_keywords, unigram_scores, model_name="unigram")
    bigram_df = build_keyword_dataframe(
        processed_df,
        bigram_keywords,
        bigram_scores,
        model_name="unigram_bigram",
    )

    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    unigram_save_columns = [
        "image_id",
        "caption_count",
        "original_captions",
        "processed_text",
        "top_5_keywords",
        "keyword_scores",
        "model",
    ]
    bigram_save_columns = unigram_save_columns.copy()

    unigram_df[unigram_save_columns].to_csv(output_dir / "keywords_unigram.csv", index=False)
    bigram_df[bigram_save_columns].to_csv(output_dir / "keywords_unigram_bigram.csv", index=False)

    comparison_output_df = unigram_df[
        ["image_id", "original_captions", "processed_text", "top_5_keywords", "keyword_scores"]
    ].rename(
        columns={
            "top_5_keywords": "unigram_keywords",
            "keyword_scores": "unigram_keyword_scores",
        }
    )
    comparison_output_df = comparison_output_df.merge(
        bigram_df[["image_id", "top_5_keywords", "keyword_scores"]].rename(
            columns={
                "top_5_keywords": "unigram_bigram_keywords",
                "keyword_scores": "unigram_bigram_keyword_scores",
            }
        ),
        on="image_id",
        how="left",
    )
    comparison_output_df.to_csv(output_dir / "keyword_comparison.csv", index=False)

    evaluation_summary, comparison_metrics_df, qualitative_samples_df = run_full_evaluation(
        unigram_df=unigram_df,
        bigram_df=bigram_df,
        output_dir=output_dir,
    )

    print("\nFlickr8k Keyword Extraction Completed")
    print("=" * 50)
    print(f"Caption file loaded successfully from: {data_loader.locate_caption_file()}")
    print(f"Total caption rows: {len(caption_df)}")
    print(f"Total image documents: {len(processed_df)}")
    print(f"Output directory: {output_dir}")
    print("\nEvaluation snapshot:")
    print(
        f"Unigram average keyword score: "
        f"{evaluation_summary['unigram']['average_keyword_score']}"
    )
    print(
        f"Unigram+Bigram average keyword score: "
        f"{evaluation_summary['unigram_bigram']['average_keyword_score']}"
    )
    print(
        f"Unigram average caption coverage: "
        f"{evaluation_summary['unigram']['average_caption_coverage']}"
    )
    print(
        f"Unigram+Bigram average caption coverage: "
        f"{evaluation_summary['unigram_bigram']['average_caption_coverage']}"
    )

    print("\nSample extracted keywords:")
    for _, row in unigram_df.head(args.sample_size).iterrows():
        print(f"\nImage ID: {row['image_id']}")
        print(f"Original captions: {row['original_captions']}")
        print(f"Processed text: {row['processed_text']}")
        print(f"Top keywords (unigram): {row['top_5_keywords']}")

    print("\nSample unigram vs unigram+bigram comparison:")
    for _, row in qualitative_samples_df.head(min(args.sample_size, len(qualitative_samples_df))).iterrows():
        print(f"\nImage ID: {row['image_id']}")
        print(f"Unigram keywords: {row['unigram_keywords']}")
        print(f"Unigram+Bigram keywords: {row['unigram_bigram_keywords']}")


if __name__ == "__main__":
    main()
