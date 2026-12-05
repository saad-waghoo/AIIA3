from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

from src.utils import ensure_directory, safe_mean, save_json


def evaluate_keyword_quality(result_df: pd.DataFrame, model_name: str) -> dict:
    """Compute simple but meaningful evaluation metrics for keyword extraction."""
    vocabulary_coverage_scores = []
    caption_coverage_scores = []
    token_frequency_share_scores = []
    phrase_keyword_ratios = []
    average_keyword_scores = []

    for _, row in result_df.iterrows():
        keyword_tokens = _flatten_keyword_tokens(row["keyword_list"])
        unique_document_tokens = set(row["processed_text"].split())
        document_tokens = row["processed_text"].split()
        processed_captions = row["processed_caption_list"]

        if unique_document_tokens:
            vocabulary_coverage_scores.append(
                len(unique_document_tokens.intersection(keyword_tokens)) / len(unique_document_tokens)
            )
        else:
            vocabulary_coverage_scores.append(0.0)

        if document_tokens:
            token_frequency_share_scores.append(
                sum(1 for token in document_tokens if token in keyword_tokens) / len(document_tokens)
            )
        else:
            token_frequency_share_scores.append(0.0)

        if processed_captions:
            covered_captions = sum(
                1 for caption in processed_captions if set(caption.split()).intersection(keyword_tokens)
            )
            caption_coverage_scores.append(covered_captions / len(processed_captions))
        else:
            caption_coverage_scores.append(0.0)

        if row["keyword_list"]:
            phrase_keyword_ratios.append(
                sum(1 for keyword in row["keyword_list"] if " " in keyword) / len(row["keyword_list"])
            )
        else:
            phrase_keyword_ratios.append(0.0)

        average_keyword_scores.append(safe_mean(row["keyword_score_list"]))

    keyword_counter = Counter(
        keyword for keyword_list in result_df["keyword_list"] for keyword in keyword_list
    )

    metrics = {
        "model_name": model_name,
        "number_of_images": int(len(result_df)),
        "average_captions_per_image": round(float(result_df["caption_count"].mean()), 4),
        "average_processed_tokens_per_image": round(
            float(result_df["processed_text"].str.split().apply(len).mean()), 4
        ),
        "average_keyword_score": round(safe_mean(average_keyword_scores), 4),
        "average_vocabulary_coverage": round(safe_mean(vocabulary_coverage_scores), 4),
        "average_caption_coverage": round(safe_mean(caption_coverage_scores), 4),
        "average_token_frequency_share": round(safe_mean(token_frequency_share_scores), 4),
        "average_phrase_keyword_ratio": round(safe_mean(phrase_keyword_ratios), 4),
        "top_corpus_keywords": [
            {"keyword": keyword, "count": count} for keyword, count in keyword_counter.most_common(15)
        ],
    }
    return metrics


def build_model_comparison(unigram_metrics: dict, bigram_metrics: dict) -> pd.DataFrame:
    """Prepare a compact dataframe for model comparison."""
    comparison_records = []
    for metrics in [unigram_metrics, bigram_metrics]:
        comparison_records.append(
            {
                "model": metrics["model_name"],
                "average_keyword_score": metrics["average_keyword_score"],
                "average_vocabulary_coverage": metrics["average_vocabulary_coverage"],
                "average_caption_coverage": metrics["average_caption_coverage"],
                "average_token_frequency_share": metrics["average_token_frequency_share"],
                "average_phrase_keyword_ratio": metrics["average_phrase_keyword_ratio"],
            }
        )

    return pd.DataFrame(comparison_records)


def create_qualitative_samples(
    unigram_df: pd.DataFrame,
    bigram_df: pd.DataFrame,
    sample_size: int = 10,
) -> pd.DataFrame:
    """Create a side-by-side file for qualitative inspection."""
    unigram_sample = unigram_df[
        ["image_id", "original_captions", "processed_text", "top_5_keywords", "keyword_scores"]
    ].rename(
        columns={
            "top_5_keywords": "unigram_keywords",
            "keyword_scores": "unigram_keyword_scores",
        }
    )
    bigram_sample = bigram_df[["image_id", "top_5_keywords", "keyword_scores"]].rename(
        columns={
            "top_5_keywords": "unigram_bigram_keywords",
            "keyword_scores": "unigram_bigram_keyword_scores",
        }
    )

    merged = unigram_sample.merge(bigram_sample, on="image_id", how="left")
    return merged.head(sample_size)


def save_visualizations(
    unigram_metrics: dict,
    bigram_metrics: dict,
    comparison_df: pd.DataFrame,
    figure_dir: str | Path,
) -> None:
    """Save simple charts for the report and presentation."""
    figure_path = ensure_directory(figure_dir)

    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        return

    sns.set_theme(style="whitegrid")

    _plot_top_keywords(
        unigram_metrics,
        figure_path / "top_keywords_unigram.png",
        title="Top Extracted Keywords - Unigram TF-IDF",
        plt_module=plt,
        sns_module=sns,
    )
    _plot_top_keywords(
        bigram_metrics,
        figure_path / "top_keywords_unigram_bigram.png",
        title="Top Extracted Keywords - Unigram + Bigram TF-IDF",
        plt_module=plt,
        sns_module=sns,
    )
    _plot_model_comparison(
        comparison_df,
        figure_path / "model_comparison.png",
        plt_module=plt,
        sns_module=sns,
    )


def _plot_top_keywords(metrics: dict, output_path: Path, title: str, plt_module, sns_module) -> None:
    keyword_df = pd.DataFrame(metrics["top_corpus_keywords"])
    if keyword_df.empty:
        return

    keyword_df = keyword_df.copy()
    keyword_df["keyword_label"] = keyword_df["keyword"]
    figure, axis = plt_module.subplots(figsize=(10, 6))
    sns_module.barplot(
        data=keyword_df,
        x="count",
        y="keyword",
        hue="keyword_label",
        dodge=False,
        palette="Blues_r",
        legend=False,
        ax=axis,
    )
    axis.set_title(title)
    axis.set_xlabel("Frequency in extracted keyword sets")
    axis.set_ylabel("Keyword")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt_module.close(figure)


def _plot_model_comparison(comparison_df: pd.DataFrame, output_path: Path, plt_module, sns_module) -> None:
    long_df = comparison_df.melt(
        id_vars="model",
        value_vars=[
            "average_keyword_score",
            "average_caption_coverage",
            "average_token_frequency_share",
        ],
        var_name="metric",
        value_name="value",
    )

    figure, axis = plt_module.subplots(figsize=(10, 6))
    sns_module.barplot(data=long_df, x="metric", y="value", hue="model", ax=axis)
    axis.set_title("Model Comparison on Evaluation Metrics")
    axis.set_xlabel("Metric")
    axis.set_ylabel("Score")
    axis.tick_params(axis="x", rotation=15)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt_module.close(figure)


def run_full_evaluation(
    unigram_df: pd.DataFrame,
    bigram_df: pd.DataFrame,
    output_dir: str | Path,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Run evaluation, save artifacts, and return the key results."""
    output_path = ensure_directory(output_dir)
    sample_dir = ensure_directory(output_path / "samples")
    figure_dir = ensure_directory(output_path / "figures")

    unigram_metrics = evaluate_keyword_quality(unigram_df, model_name="unigram")
    bigram_metrics = evaluate_keyword_quality(bigram_df, model_name="unigram_bigram")
    comparison_df = build_model_comparison(unigram_metrics, bigram_metrics)
    qualitative_samples_df = create_qualitative_samples(unigram_df, bigram_df)

    summary = {
        "unigram": unigram_metrics,
        "unigram_bigram": bigram_metrics,
        "interpretation": {
            "average_keyword_score": "Higher values indicate that the selected keywords receive stronger TF-IDF importance.",
            "average_vocabulary_coverage": "Shows how much of the image document vocabulary is represented by the extracted keyword tokens.",
            "average_caption_coverage": "Indicates how consistently the extracted keywords appear across the multiple captions of the same image.",
            "average_token_frequency_share": "Measures how much of the cleaned document is made up of extracted keyword tokens.",
            "average_phrase_keyword_ratio": "Useful when comparing unigram and bigram models because it captures phrase usage.",
        },
    }

    save_json(summary, output_path / "evaluation_summary.json")
    comparison_df.to_csv(output_path / "model_comparison_metrics.csv", index=False)
    qualitative_samples_df.to_csv(sample_dir / "qualitative_samples.csv", index=False)

    save_visualizations(unigram_metrics, bigram_metrics, comparison_df, figure_dir)
    return summary, comparison_df, qualitative_samples_df


def _flatten_keyword_tokens(keywords: list[str]) -> set[str]:
    tokens = set()
    for keyword in keywords:
        tokens.update(keyword.split())
    return tokens
