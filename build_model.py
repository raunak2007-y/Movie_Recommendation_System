import ast
import os
import pickle
import sys

import pandas as pd
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# work from the folder that contains this file
os.chdir(os.path.dirname(os.path.abspath(__file__)))

for file in ['tmdb_5000_movies.csv', 'tmdb_5000_credits.csv']:
    if not os.path.exists(file):
        sys.exit('Missing file: ' + file + ' (copy it next to build_model.py)')

movies = pd.read_csv('tmdb_5000_movies.csv')
credits = pd.read_csv('tmdb_5000_credits.csv')

movies = movies.merge(credits, on='title')
movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
movies = movies.dropna().reset_index(drop=True)


def get_names(text, limit=None):
    return [x['name'].replace(' ', '') for x in ast.literal_eval(text)][:limit]


def get_director(text):
    return [x['name'].replace(' ', '') for x in ast.literal_eval(text) if x['job'] == 'Director']


tags = (movies['overview'].str.split()
        + movies['genres'].apply(get_names)
        + movies['keywords'].apply(get_names)
        + movies['cast'].apply(get_names, limit=3)
        + movies['crew'].apply(get_director))

ps = PorterStemmer()
movies['tags'] = tags.apply(lambda words: ' '.join(ps.stem(w.lower()) for w in words))
new = movies[['movie_id', 'title', 'tags']]

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new['tags'])
similarity = cosine_similarity(vectors)

os.makedirs('model', exist_ok=True)
with open('model/movie_list.pkl', 'wb') as f:
    pickle.dump(new, f)
with open('model/similarity.pkl', 'wb') as f:
    pickle.dump(similarity, f)

print('Model files created')