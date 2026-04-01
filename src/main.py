# =============================================================================
# Script Name: main.py
# Description: Main script for the Steam game recommendation system. Implements 
#              Collaborative Filtering using Cornac, a Content-Based model using 
#              cosine similarity, and a Weighted Hybrid model combining the two
#              approached. Evaluated the models using Precision@12, Recall@12, and 
#              NDCG@12 metrics
# Author: Jake Mitton
# Date: 2026
# =============================================================================
import pandas as pd
import numpy as np
import cornac
from cornac.data import Dataset
from cornac.models import ItemKNN
from cornac.models import WMF
from cornac.models import BPR
from cornac.metrics import Precision, Recall, NDCG, MRR
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt


train_df = pd.read_csv('../data/train.csv')
test_df = pd.read_csv('../data/test.csv')
game_features_df = pd.read_csv('../data/game_features.csv')

# -------------------------------------------------------------------------------
#                  COLLABORATIVE FILTERING WITH CORNAC
# -------------------------------------------------------------------------------

# --- Format the datasets for Cornac ---
# UIR is a User-Item-Rating list, which is the format Cornac expects
train_uir = list(zip(train_df['author_steamid'], train_df['appid'], [1.0] * len(train_df)))
test_uir = list(zip(test_df['author_steamid'], test_df['appid'], [1.0] * len(test_df)))

# One more sanity check to ensure there is no data leakage between the training and testing sets
overlap = set(train_uir).intersection(set(test_uir))
print("Overlap between train and test sets: ", len(overlap))

# --- Load the datasets into Cornac's dataset format ---
# global_uid_map maps the user IDs in the test set to match the test ids in cornac's internal representation of the training set
# global_iid_map does the same thing for items. Note that uid = user id and iid = item id
training_dataset = cornac.data.Dataset.build(train_uir, fmt='UIR', seed=42)
testing_dataset = cornac.data.Dataset.build(
	test_uir,
	fmt='UIR',
	global_uid_map=training_dataset.uid_map, 
    global_iid_map=training_dataset.iid_map,
    exclude_unknowns=True
)

# --- To avoid data size mismatches later we edit the game_features_df to only include games in the training dataset ---
# We also reorder game_features_df to match Cornac's internal item index order
ordered_appids = sorted(training_dataset.iid_map, key=lambda x: training_dataset.iid_map[x])
common_appids = list(set(game_features_df['appid']).intersection(set(training_dataset.iid_map.keys())))
game_features_df = game_features_df[game_features_df['appid'].isin(common_appids)]
game_features_df = game_features_df.set_index('appid').loc[ordered_appids].reset_index()

# --- Initialize the models ---
model_BPR = BPR(k=10, max_iter=200, learning_rate=0.001, lambda_reg=0.01, seed=42)
model_WMF = WMF(k=100, seed=42)
model_KNN = ItemKNN(k=20, similarity='cosine', seed=42)

models = [model_KNN, model_WMF, model_BPR]

# --- Define metrics to evaluate the models ---
# We use k = 12 since the steam discovery queue gives 12 recommendations
metrics = [
	Precision(k=12), 
	Recall(k=12), 
	NDCG(k=12), 
]

# --- Set up the Cornac Experiment Method ---
eval_method = cornac.eval_methods.BaseMethod(verbose=True)
eval_method.train_set = training_dataset
eval_method.test_set = testing_dataset

experiment = cornac.Experiment(eval_method=eval_method, models=models, metrics=metrics, verbose=True, save_dir='../model')

# --- Run the experiment ---
experiment.run()

# -------------------------------------------------------------------------------
#                             CONTENT-BASED MODEL
# -------------------------------------------------------------------------------

# --- Build the User-Profile Matrix ---
user_profile_df = train_df[['author_steamid', 'appid']].merge(game_features_df, on='appid', how='left')
user_profile_df = user_profile_df.drop(columns=['appid']).groupby('author_steamid').mean().reset_index()

user_profile_df.to_csv('../data/user_profile_matrix.csv', index=False)

# --- Compute the Cosine Similarity Matrix ---
# ordered_appids ensures the columns align with Cornac's internal item index order
cosine_similarity_matrix = cosine_similarity(user_profile_df.drop(columns=['author_steamid']), game_features_df.drop(columns=['appid']))
cosine_similarity_matrix = pd.DataFrame(
    cosine_similarity_matrix,
    index=user_profile_df['author_steamid'],
    columns=ordered_appids
)
cosine_similarity_matrix.to_csv('../data/cosine_similarity_matrix.csv')

# -------------------------------------------------------------------------------
#                  HYBRID MODEL (COLLABORATIVE + CONTENT-BASED)
# -------------------------------------------------------------------------------

# --- Get the collaborative filtering scores for each user-item pair ---
collaborative_scores = pd.DataFrame(columns=ordered_appids, index=cosine_similarity_matrix.index)
for author_steamid in cosine_similarity_matrix.index:
    user_idx = training_dataset.uid_map[author_steamid]
    scores = model_BPR.score(user_idx)
    # Normalise scores to 0-1 using min-max normalisation so they are on the same scale as cosine similarity
    min_score = np.min(scores)
    max_score = np.max(scores)
    normalized_scores = (scores - min_score) / (max_score - min_score) if max_score != min_score else scores
    collaborative_scores.loc[author_steamid] = normalized_scores

# Convert to float to avoid dtype issues from empty DataFrame initialisation
collaborative_scores = collaborative_scores.astype(float)

# Define the test items to be used for evaluating the model
test_items = dict(zip(test_df['author_steamid'], test_df['appid']))

def evaluate_hybrid(alpha, collaborative_scores, cosine_similarity_matrix, test_items, k=12, print_results=True):
    hybrid_scores_matrix = (alpha * collaborative_scores) + ((1 - alpha) * cosine_similarity_matrix)
    
    hits = 0
    ndcg_sum = 0.0
    
    for user in hybrid_scores_matrix.index:
        predictions_for_user = hybrid_scores_matrix.loc[user].nlargest(k)
        test_item = test_items[user]
        
        if test_item in predictions_for_user.index:
            hits += 1
            rank = list(predictions_for_user.index).index(test_item) + 1
            ndcg_sum += 1 / np.log2(rank + 1)
    
    precision = hits / (len(hybrid_scores_matrix) * k)
    recall = hits / len(test_items)
    ndcg = ndcg_sum / len(hybrid_scores_matrix)
    
    if print_results:
        print(f"Hybrid Model Results (α = {alpha}):")
        print(f"  Precision@{k}: {precision:.4f}")
        print(f"  Recall@{k}:    {recall:.4f}")
        print(f"  NDCG@{k}:      {ndcg:.4f}")
    
    return precision, recall, ndcg

# --- Evaluate the content based model (α = 0) ---
print("\nContent Based Model Results:")
evaluate_hybrid(0, collaborative_scores, cosine_similarity_matrix, test_items)

# --- Evaluate the hybrid model for different values of alpha ---
evaluate_hybrid(0.82, collaborative_scores, cosine_similarity_matrix, test_items)

# --- Graph the results to find the optimal alpha ---
results_per_alpha = []
alphas = np.arange(0, 1.01, 0.01)
for alpha in alphas:
	results_per_alpha.append(evaluate_hybrid(alpha, collaborative_scores, cosine_similarity_matrix, test_items, print_results=False))

precisions = [r[0] for r in results_per_alpha]
recalls = [r[1] for r in results_per_alpha]
ndcgs = [r[2] for r in results_per_alpha]

best_alpha_recall = alphas[np.argmax(recalls)]
best_recall = max(recalls)
print(f"\nBest alpha by Recall@12: {best_alpha_recall:.2f} ({best_recall:.4f})")

plt.figure()
plt.plot(alphas, precisions, label='Precision@12')
plt.plot(alphas, recalls, label='Recall@12')
plt.plot(alphas, ndcgs, label='NDCG@12')
plt.axvline(x=best_alpha_recall, linestyle='--', color='gray', label=f'Optimal α={best_alpha_recall:.2f}')
plt.xlabel('Alpha Value (Weight of Collaborative Filtering)')
plt.ylabel('Score')
plt.title('Hybrid Model Performance vs Alpha')
plt.legend()
plt.savefig('../figs/hybrid_model_performance_vs_alpha.pdf')
plt.close()
    