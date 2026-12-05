from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


class Flickr8kDataLoader:
    """Load and standardize caption data from common Flickr8k file layouts."""

    CANDIDATE_CAPTION_FILES = [
        "captions.txt",
        "captions.csv",
        "Flickr8k.token.txt",
        "flickr8k_captions.txt",
        "results.csv",
    ]

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)

    def locate_caption_file(self) -> Path:
        """Find the caption file inside the provided data directory."""
        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"Data directory not found: {self.data_dir}. "
                "Place the extracted Flickr8k dataset inside data/raw."
            )

        for candidate_name in self.CANDIDATE_CAPTION_FILES:
            matches = sorted(self.data_dir.rglob(candidate_name))
            if matches:
                return matches[0]

        for file_path in sorted(self.data_dir.rglob("*")):
            if not file_path.is_file():
                continue
            lower_name = file_path.name.lower()
            if file_path.suffix.lower() in {".txt", ".csv"} and (
                "caption" in lower_name or "token" in lower_name
            ):
                return file_path

        raise FileNotFoundError(
            "No caption file was found inside data/raw. "
            "Expected files such as captions.txt or Flickr8k.token.txt."
        )

    def load_captions(self) -> pd.DataFrame:
        """Load captions and return a normalized dataframe."""
        caption_path = self.locate_caption_file()

        if caption_path.suffix.lower() == ".csv" or self._looks_like_csv(caption_path):
            captions_df = self._load_csv_caption_file(caption_path)
        else:
            captions_df = self._load_text_caption_file(caption_path)

        captions_df["image_id"] = (
            captions_df["image_id"].astype(str).str.strip().str.replace(r"#\d+$", "", regex=True)
        )
        captions_df["caption"] = captions_df["caption"].astype(str).str.strip()
        captions_df = captions_df[captions_df["caption"].str.len() > 0].copy()

        captions_df["caption_id"] = captions_df.groupby("image_id").cumcount()
        return captions_df[["image_id", "caption_id", "caption"]].reset_index(drop=True)

    def build_image_documents(self, captions_df: pd.DataFrame) -> pd.DataFrame:
        """Merge the five captions of each image into one image-level document."""
        grouped = captions_df.groupby("image_id")["caption"].apply(list).reset_index(name="original_captions")
        grouped["original_captions"] = grouped["original_captions"].apply(self._deduplicate_preserve_order)
        grouped["combined_caption"] = grouped["original_captions"].apply(" ".join)
        grouped["caption_count"] = grouped["original_captions"].apply(len)
        return grouped[["image_id", "caption_count", "original_captions", "combined_caption"]]

    @staticmethod
    def _deduplicate_preserve_order(captions: list[str]) -> list[str]:
        """Remove exact duplicate captions while preserving the original order."""
        seen = set()
        deduplicated = []

        for caption in captions:
            normalized = caption.strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                deduplicated.append(normalized)

        return deduplicated

    @staticmethod
    def _looks_like_csv(file_path: Path) -> bool:
        """Detect whether a .txt file is actually comma-separated."""
        try:
            first_line = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
        except IndexError:
            return False
        return "," in first_line and "caption" in first_line.lower()

    def _load_csv_caption_file(self, file_path: Path) -> pd.DataFrame:
        """Load caption data from CSV-like layouts."""
        dataframe = pd.read_csv(file_path, keep_default_na=False)

        if dataframe.empty:
            raise ValueError(f"The caption file is empty: {file_path}")

        normalized_columns = {column.lower().strip(): column for column in dataframe.columns}
        image_column = self._find_matching_column(
            normalized_columns,
            candidates=["image", "image_name", "filename", "image_id"],
        )
        caption_column = self._find_matching_column(
            normalized_columns,
            candidates=["caption", "comment", "text", "sentence", "description"],
        )

        if image_column is None or caption_column is None:
            if len(dataframe.columns) >= 2:
                image_column = dataframe.columns[0]
                caption_column = dataframe.columns[1]
            else:
                raise ValueError(
                    f"Could not detect image and caption columns in {file_path}. "
                    "Expected columns like image/caption."
                )

        parsed = dataframe.rename(columns={image_column: "image_id", caption_column: "caption"})
        return parsed[["image_id", "caption"]].copy()

    @staticmethod
    def _find_matching_column(
        normalized_columns: dict[str, str],
        candidates: list[str],
    ) -> str | None:
        for candidate in candidates:
            if candidate in normalized_columns:
                return normalized_columns[candidate]
        return None

    def _load_text_caption_file(self, file_path: Path) -> pd.DataFrame:
        """Load caption data from the classic Flickr8k.token.txt format."""
        lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        records: list[dict[str, str]] = []

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            if stripped.lower().startswith(("image\tcaption", "image,caption")):
                continue

            if "\t" in stripped:
                identifier, caption = stripped.split("\t", 1)
            else:
                match = re.match(
                    r"^(?P<identifier>.+?(?:\.jpg|\.jpeg|\.png))(?:#\d+)?\s+(?P<caption>.+)$",
                    stripped,
                    flags=re.IGNORECASE,
                )
                if not match:
                    continue
                identifier = match.group("identifier")
                caption = match.group("caption")

            image_id = re.sub(r"#\d+$", "", identifier.strip())
            records.append({"image_id": image_id, "caption": caption.strip()})

        if not records:
            raise ValueError(
                f"No valid caption lines were parsed from {file_path}. "
                "Check whether the file matches Flickr8k caption formats."
            )

        return pd.DataFrame(records)
