from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# STEP 1: Load and clean dataset
df = pd.read_csv("dataset_course_recommndation.csv")
df.columns = df.columns.str.strip()
df = df[['Course Name', 'University', 'Difficulty Level', 'Course Rating',
         'Course Duration', 'Course Description', 'Skills', 'Category',
         'Language', 'Certificate', 'Course URL']].dropna()

# STEP 2: Clean fields
df['Course Name'] = df['Course Name'].str.replace(' ', ',', regex=False)\
                                     .str.replace(':', '', regex=False)\
                                     .str.replace(',,', ',', regex=False)\
                                     .str.strip()

df['Course Description'] = df['Course Description'].str.replace(' ', ',', regex=False)\
                                                   .str.replace(',,', ',', regex=False)\
                                                   .str.replace(':', '', regex=False)\
                                                   .str.replace('_', '', regex=False)\
                                                   .str.replace('(', '', regex=False)\
                                                   .str.replace(')', '', regex=False)\
                                                   .str.strip()

df['Skills'] = df['Skills'].str.replace('(', '', regex=False)\
                           .str.replace(')', '', regex=False)\
                           .str.strip()

df['Category'] = df['Category'].str.strip()

# STEP 3: Combine for matching
df['combined'] = (df['Course Name'] + ' ' +
                  df['Course Description'] + ' ' +
                  df['Skills'] + ' ' +
                  df['Category']).str.lower()

# STEP 4: Vectorization
vectorizer = CountVectorizer(stop_words='english')
vector_matrix = vectorizer.fit_transform(df['combined'])

# STEP 5: Recommend Function with fallback logic
def recommend(interest, category):
    interest = interest.lower()
    category = category.lower()

    # Filter for category
    filtered_df = df[df['Category'].str.lower() == category]

    if not filtered_df.empty:
        filtered_matrix = vectorizer.transform(filtered_df['combined'])
        interest_vector = vectorizer.transform([interest])
        scores = cosine_similarity(interest_vector, filtered_matrix).flatten()
        top_indices = scores.argsort()[::-1][:6]

        recommended = []
        for idx in top_indices:
            row = filtered_df.iloc[idx]
            recommended.append({
                'Course Name': row['Course Name'].replace(',', ' '),
                'University': row['University'],
                'Difficulty Level': row['Difficulty Level'],
                'Course Rating': row['Course Rating'],
                'Course Duration': row['Course Duration'],
                'Course Description': row['Course Description'].replace(',', ' '),
                'Skills': row['Skills'],
                'Category': row['Category'],
                'Language': row['Language'],
                'Certificate': row['Certificate'],
                'URL': row['Course URL']
            })
        if recommended:
            return recommended

    # Fallback: interest-only (ignore category)
    interest_vector = vectorizer.transform([interest])
    scores = cosine_similarity(interest_vector, vector_matrix).flatten()
    top_indices = scores.argsort()[::-1][:6]

    fallback_recommended = []
    for idx in top_indices:
        row = df.iloc[idx]
        fallback_recommended.append({
            'Course Name': row['Course Name'].replace(',', ' '),
            'University': row['University'],
            'Difficulty Level': row['Difficulty Level'],
            'Course Rating': row['Course Rating'],
            'Course Duration': row['Course Duration'],
            'Course Description': row['Course Description'].replace(',', ' '),
            'Skills': row['Skills'],
            'Category': row['Category'],
            'Language': row['Language'],
            'Certificate': row['Certificate'],
            'URL': row['Course URL']
        })
    return fallback_recommended

# STEP 6: Routes
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/recommend", methods=["POST"])
def recommend_route():
    user_input = request.form["interest"]
    category = request.form["category"]
    results = recommend(user_input, category)

    if results:
        return render_template("index.html", recommendations=results)
    else:
        return render_template("index.html", error="No matching courses found.")

# STEP 7: Run App
if __name__ == "__main__":
    app.run(debug=True)
