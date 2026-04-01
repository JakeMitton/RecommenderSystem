# =============================================================================
# Script Name: split.py
# Description: Splits the filtered dataset into training and testing sets
#			   using local temporal splitting (aka "leave one out" based on 
#			   date_created). 	
# Author: Jake Mitton
# Date: 2026
# =============================================================================
import pandas as pd

df = pd.read_csv('../data/dataset.csv')

# idxmax() returns the row index of the most recent review for each user
test_idx = df.groupby('author_steamid')['timestamp_created'].idxmax()
# loc will select the rows corresponding to those indices, giving us the most recent review for each user
test_df = df.loc[test_idx]
# drop removes the rows corresponding to the indices in test_idx
train_df = df.drop(test_idx)

train_keys = train_df['appid'].astype(str) + '_' + train_df['author_steamid'].astype(str)
test_keys = test_df['appid'].astype(str) + '_' + test_df['author_steamid'].astype(str)

overlap = train_keys.isin(test_keys).sum()
print("Overlap between train and test sets: ", overlap)

missing_users = (~test_df['author_steamid'].isin(train_df['author_steamid'])).sum()
print("Number of users in test set not in train set: ", missing_users)

train_df.to_csv('../data/train.csv', index=False)
test_df.to_csv('../data/test.csv', index=False)