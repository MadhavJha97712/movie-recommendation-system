# Content-Based Movie Recommendation System
# Dataset: TMDB 5000 Movies Dataset

# Install if needed:
# pip install pandas numpy scikit-learn

import pandas as pd
import numpy as np
import ast
import string


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load Dataset
movies = pd.read_csv(r"C:\Users\Madhav Kashyap\OneDrive\Coding\Skybrisk Internship\task 4\tmdb_5000_movies.csv")
credits = pd.read_csv(r"C:\Users\Madhav Kashyap\OneDrive\Coding\Skybrisk Internship\task 4\tmdb_5000_credits.csv")
# Merge datasets
movies = movies.merge(credits, on="title")

# Select required columns
movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast']]

# Drop null values
movies.dropna(inplace=True)


# Convert JSON columns to list

def convert(text):
    L = []
    for i in ast.literal_eval(text):
        L.append(i['name'])
    return L

movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)
movies['cast'] = movies['cast'].apply(convert)


# Clean overview text

movies['overview'] = movies['overview'].apply(lambda x: x.split())


# Create tags column

movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast']

# Join words into sentence
movies['tags'] = movies['tags'].apply(lambda x: " ".join(x))

# Lowercase
movies['tags'] = movies['tags'].apply(lambda x: x.lower())

# Final dataframe
new_df = movies[['movie_id', 'title', 'tags']]

# Vectorization

tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
vectors = tfidf.fit_transform(new_df['tags']).toarray()


# Cosine Similarity

similarity = cosine_similarity(vectors)


# Recommendation Function

def recommend(movie):
    movie = movie.lower()
    
    if movie not in new_df['title'].str.lower().values:
        print("Movie not found!")
        return
    
    index = new_df[new_df['title'].str.lower() == movie].index[0]

    distances = list(enumerate(similarity[index]))
    movies_list = sorted(distances, reverse=True, key=lambda x: x[1])[1:6]

    print(f"\nTop 5 recommendations for {movie.title()}:\n")
    
    for i in movies_list:
        print(new_df.iloc[i[0]].title)


# Example

recommend("Avatar")