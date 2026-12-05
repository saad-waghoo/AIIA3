# NLP-Based Keyword Extraction from Flickr8k Image Captions

## Overview
This project extracts the top 5 descriptive keywords from Flickr8k image captions using a TF-IDF based NLP pipeline.

## Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn

## Project Structure
```text
AIIA3/
├── data/raw/
├── demo_frontend/
├── src/
├── demo_app.py
├── main.py
├── requirements.txt
└── README.md
```

## Dataset
- Dataset: Flickr8k
- Source: https://www.kaggle.com/datasets/adityajn105/flickr8k

Place the extracted dataset inside `data/raw/`.

Accepted caption file formats include:
- `captions.txt`
- `captions.csv`
- `Flickr8k.token.txt`

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run The Keyword Extraction Pipeline
```bash
python3 main.py
```

This generates output files inside `outputs/`.

Main output files:
- `outputs/keywords_unigram.csv`
- `outputs/keywords_unigram_bigram.csv`
- `outputs/keyword_comparison.csv`
- `outputs/evaluation_summary.json`

## Run The Demo Website
```bash
python3 demo_app.py --port 8001
```

Then open:
```text
http://127.0.0.1:8001
```

## What The Project Does
1. Loads Flickr8k captions
2. Merges captions image-wise
3. Preprocesses the text
4. Applies TF-IDF
5. Extracts top 5 keywords per image
6. Compares unigram and unigram+bigram outputs

## Notes
- This project works on Flickr8k captions, not on arbitrary uploaded images.
- The demo frontend is only for viewing dataset images, captions, and extracted keywords.
