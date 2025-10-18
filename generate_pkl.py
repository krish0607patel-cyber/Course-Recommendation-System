import pandas as pd
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

# Step 1: Load your dataset
df = pd.read_csv('dataset_course_recommndation.csv')  

df['tags'] = (
    df['Course Name'].fillna('') + ' ' +
    df['Course Description'].fillna('') + ' ' +
    df['Skills'].fillna('') + ' ' +
    df['Category'].fillna('') + ' ' +
    df['University'].fillna('') + ' ' +
    df['Language'].fillna('')
)

# Step 3: Text vectorization using CountVectorizer
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(df['tags']).toarray()

# Step 4: Calculate cosine similarity matrix
similarity = cosine_similarity(vectors)

# Step 5: Create Models folder if it doesn't exist
os.makedirs('Models', exist_ok=True)

# Step 6: Save similarity matrix
with open('Models/similarity.pkl', 'wb') as f:
    pickle.dump(similarity, f)

# Step 7: Save course list with titles and categories
with open('Models/course_list.pkl', 'wb') as f:
    pickle.dump(df[['Course Name', 'Category']], f)

# Step 8: Save the full course data
with open('Models/courses.pkl', 'wb') as f:
    pickle.dump(df, f)

print("✅ .pkl files successfully created and saved to 'Models/' folder.")