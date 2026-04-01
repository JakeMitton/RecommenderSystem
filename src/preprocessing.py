# =============================================================================
# Script Name: preprocessing.py
# Description: Preprocesses the raw review data by filtering top 500 most reviewed games,
#			   applying k-filtering to restrict dataset to users and games with minimum 3 
# 			   reviews and ensures all games have features aquired by generate_features.py
# Author: Jake Mitton
# Date: 2026
# =============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import subprocess

initial_df = pd.read_csv('../data/initial_data.csv')
filtered_df = initial_df[['appid', 'game', 'author_steamid', 'voted_up', 'timestamp_created']]

# --- Statistics for Reviews Per Game ---
# Label should be in the format "Pre Filter" or "Post Filter"
def get_stats_for_that_data(df, label, reviews_per_game_file, reviews_per_user_file, game_histogram_file, user_histogram_file, scale_histogram):
	print(label + " Statistics:")
	reviews_per_game = df.groupby('appid').size()
	reviews_per_user = df.groupby('author_steamid').size()

	print("\nReviews Per Game Statistics:")
	print(reviews_per_game.describe())
	reviews_per_game.describe().to_csv("../metric_data/" + reviews_per_game_file + ".csv", index=False)
	plt.figure()
	plt.hist(reviews_per_game, bins=50)
	plt.xlabel('Number of Reviews')
	plt.ylabel('Number of Games')
	if scale_histogram:
		plt.yscale('log')
	plt.title('Number of Reviews per Game (' + label + ')')
	plt.savefig('../figs/' + game_histogram_file + '.pdf')
	plt.close()

	# --- Statistics for Reviews Per User ---
	print("\nReviews Per User Statistics:")
	print(reviews_per_user.describe())
	reviews_per_user.describe().to_csv("../metric_data/" + reviews_per_user_file + ".csv", index=False)
	plt.figure()
	plt.hist(reviews_per_user, bins=50)
	plt.xlabel('Number of Reviews')
	plt.ylabel('Number of Users')
	if scale_histogram:
		plt.yscale('log')
	plt.title('Number of Reviews per User (' + label + ')')
	plt.savefig('../figs/' + user_histogram_file + '.pdf')
	plt.close()

	# --- Calculate and print sparsity ---
	num_games = df['appid'].nunique()
	num_users = df['author_steamid'].nunique()
	num_reviews = len(df)
	sparsity = 1 - (num_reviews / (num_games * num_users))
	print(f"\nSparsity: {sparsity * 100:.6f}%")

get_stats_for_that_data(filtered_df, "Pre Filter", "pre_filter_reviews_per_game_stats", "pre_filter_reviews_per_user_stats", "pre_filter_reviews_per_game_histogram", "pre_filter_reviews_per_user_histogram", True)

# --- Filter Games to only keep the top 500 most reviewed ---
reviews_per_game = filtered_df.groupby('appid').size()
top_games = reviews_per_game.nlargest(500)
filtered_df = filtered_df[filtered_df['appid'].isin(top_games.index)]

# --- Compute an elbow plot to determine the ideal value of k for k-filtering ---
# first we need to recompute the reviews_per_user after cutting down the dataset
reviews_per_user = filtered_df.groupby('author_steamid').size()

users_with_k_reviews = []

for k in range(1, 11):
	new_users_with_k_reviews = {
		'k' : k,
		'num_users_with_k_reviews' : (reviews_per_user >= k).sum()
	}
	users_with_k_reviews.append(new_users_with_k_reviews)

pd.DataFrame(users_with_k_reviews).to_csv('../metric_data/users_with_k_reviews.csv', index=False)
print("\nUsers with at least k Reviews:")
print(pd.DataFrame(users_with_k_reviews).to_string(index=False))

plt.figure()
plt.plot([k['k'] for k in users_with_k_reviews], [num_user['num_users_with_k_reviews'] for num_user in users_with_k_reviews])
plt.xlabel('k (Minimum Number of Reviews per User)')
plt.ylabel('Number of Users with at least k Reviews')
plt.title('Elbow Plot for k-filtering')
plt.xticks(range(1, 11))
plt.savefig('../figs/elbow_plot_k_filtering.pdf')
plt.close()

# --- Iteratively filter data to only keep users with a minimum of k = 3 reviews ---

def filter_that_data(df):
	n = 0
	valid_users = {}
	reviews_per_user = df.groupby('author_steamid').size()
	valid_users[n] = reviews_per_user[reviews_per_user >= 3].index

	valid_games = {}
	reviews_per_game = df.groupby('appid').size()
	valid_games[n] = reviews_per_game[reviews_per_game >= 3].index

	while True:
		n += 1

		reviews_per_user = df.groupby('author_steamid').size()
		valid_users[n] = reviews_per_user[reviews_per_user >= 3].index
		df = df[df['author_steamid'].isin(valid_users[n])]

		reviews_per_game = df.groupby('appid').size()
		valid_games[n] = reviews_per_game[reviews_per_game >= 3].index
		df = df[df['appid'].isin(valid_games[n])]

		if ((len(valid_users[n]) == len(valid_users[n-1])) and (len(valid_games[n]) == len(valid_games[n-1]))):
			break

	return df

filtered_df = filter_that_data(filtered_df)

# --- Now we recompute the statistics to get a sense of the data before and after filtering ---
# --- Statistics for Reviews Per Game ---
get_stats_for_that_data(filtered_df, "Post First Filering", "post_filter_reviews_per_game_stats", "post_filter_reviews_per_user_stats", "post_filter_reviews_per_game_histogram", "post_filter_reviews_per_user_histogram", False)

# --- Run the get_attributes.py script to fetch game features for the games we are keeping ---
# first save the filtered dataset so that get_attributes uses the correct current data.
filtered_df.to_csv('../data/dataset.csv', index=False)
# then run get attributes to get the features of the games
subprocess.run(['python3', 'get_attributes.py'], check=True)
# get_attributes saves the features matrix to the data folder so we can import it for the next steps
game_features_df = pd.read_csv('../data/game_features.csv')

# --- Check the games against the game_features dataset to ensure we have features for all the games we are keeping ---
missing_games = filtered_df[~filtered_df['appid'].isin(game_features_df['appid'])]
print(f"\nGames missing from feature matrix: {missing_games['appid'].nunique()}")

failed_appids_df = pd.read_csv('../data/failed_ids.csv')
invalid_appids_df = pd.read_csv('../data/invalid_ids.csv')

bad_appids = set(failed_appids_df['appid']).union(set(invalid_appids_df['appid']))
num_missing_games_with_bad_appids = missing_games[missing_games['appid'].isin(bad_appids)]['appid'].nunique()
print(f"Games missing from feature matrix with bad appids: {num_missing_games_with_bad_appids}")

num_missing_games_not_in_bad_appids = missing_games[~missing_games['appid'].isin(bad_appids)]['appid'].nunique()
print(f"Missing games not in failed or invalid lists: {num_missing_games_not_in_bad_appids}")

# --- Drop the missing games from the review dataset ---
filtered_df = filtered_df[filtered_df['appid'].isin(game_features_df['appid'])]

# --- Drop games with 0 reviews ---
filtered_df = filtered_df[filtered_df['voted_up'] == True]

# --- Redo the filtering to ensure no users or games fell below the threshold after droppping the missing games ---
filtered_df = filter_that_data(filtered_df)

# --- Now we recompute the statistics to get a sense of the data before and after another round of filtering ---
# --- Statistics for Reviews Per Game ---
get_stats_for_that_data(filtered_df, "Post Final Filter", "post_final_filter_reviews_per_game_stats", "post_final_filter_reviews_per_user_stats", "post_final_filter_reviews_per_game_histogram", "post_final_filter_reviews_per_user_histogram", False)

# --- Finally, we drop the unnecessary game feature data ---
game_features_df = game_features_df[game_features_df['appid'].isin(filtered_df['appid'].unique())]
game_features_df.to_csv('../data/game_features.csv', index=False)

# --- Save the filtered dataset for use in the model ---
filtered_df.to_csv('../data/dataset.csv', index=False)