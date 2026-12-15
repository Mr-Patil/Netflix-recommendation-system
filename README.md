# Netflix Recommendation System

MSc capstone: a **hybrid recommender** that combines what similar users liked with what a title is about.

## Approach
- **Collaborative filtering:** SVD matrix factorisation (Surprise library), evaluated with 5-fold cross-validation
- **Content-based filtering:** TF-IDF on title metadata with cosine similarity
- **Hybrid:** blends both, with fuzzy title matching so users can type an approximate name

## Results
SVD collaborative filtering: **average RMSE 0.87, MAE 0.70** over 5 folds.

## Files
| File | Contents |
|---|---|
| `Cpstone notebook.ipynb` | Full analysis and models |
| `final code.py` | Recommender as a script (`get_hybrid_recommendations`) |
| `Literature review_Mangesh Patil.pdf` | Background research |
| `RESULT AND ANALYSIS_Mangesh Patil.pdf` | Results write-up |
| `PosterPresentation.pdf` | Project poster |

## Run it
```bash
pip install pandas numpy scikit-learn scikit-surprise fuzzywuzzy tqdm
python "final code.py"
```

## Tools
Python, Surprise, scikit-learn, pandas
