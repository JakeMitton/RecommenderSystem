# Recommender Systems in Practice
### CSCI 491 Senior Research Project — Vancouver Island University

A survey and implementation of recommender system techniques applied to Steam game reviews. This project implements a hybrid recommender system combining BPR collaborative filtering with a content-based cosine similarity component.

## Project Overview
This system was built as part of an undergraduate honours thesis supervised by Professor Huizhu Liu. It explores collaborative filtering, content-based filtering, and hybrid approaches evaluated on a Steam game reviews dataset.

## Data
- **Steam Reviews Dataset** — sourced from Kaggle at [Kaggle Dataset](https://www.kaggle.com/datasets/kieranpoc/steam-reviews)
- **Steam Store API** — game features (genres, categories, platforms) collected via the Steam Store API

## Acknowledgements
- [Cornac](https://github.com/PreferredAI/cornac) — recommender systems framework used for collaborative filtering models
- [Salah et al. (2020)](https://jmlr.org/papers/v21/19-805.html) — Cornac: A Comparative Framework for Multimodal Recommender Systems
- [Kaggle Dataset](https://www.kaggle.com/datasets/kieranpoc/steam-reviews) - Dataset posted on Kaggle by KieranPO'C

## Requirements
```bash
pip install -r requirements.txt
```

## Usage
1. Run `preprocessing.py` to filter and prepare the dataset, note preprocessing.py calls get_attributes.py which runs the Steam Store API
2. Run `splitting.py` to generate train/test splits
3. Run `main.py` to train models and evaluate results

## License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.