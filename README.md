Course Recommendation System
A web-based, content-based recommendation system that suggests online courses to users based on their interests. This project is built with Python, Flask, and scikit-learn. 
The application provides a simple interface where a user can enter a topic or skill they are interested in (e.g., "Python programming") and select a general category. The backend then computes and returns a list of the top 5 most relevant courses from its dataset.

Features
- Content-Based Filtering: Recommends courses by analyzing and comparing their textual content (name, description, skills, etc.).
- Dynamic Web Interface: Built with Flask and HTML/CSS, allowing users to interact with the model in real-time.
- Text Preprocessing: Implements a text-cleaning pipeline to create a unified "tag" for each course, improving recommendation accuracy.
- Vector-Based Similarity: Uses CountVectorizer (Bag of Words) and Cosine Similarity from scikit-learn to find the mathematical similarity between user input and available courses.

How It Works: The Methodology
This project uses a Content-Based Filtering approach. The core idea is: "If a user likes an item, they will also like other items that are similar to it." Here is the step-by-step process, as implemented in app.py:
1. Load Data: The dataset_course_recommndation.csv file is loaded into a Pandas DataFrame.

2. Data Cleaning: Any rows with missing values are dropped to ensure data quality. Key text fields are cleaned to remove punctuation and extra spaces.

3. Feature Engineering (Tag Creation): To create a single, comprehensive text document for each course, several key columns are combined into one new column called "tags":
- Course Name
- Course Description
- Skills
- Category
- University
- Language

4. Text Vectorization: The entire "tags" corpus is transformed into a numerical sparse matrix using CountVectorizer. This process:
- Converts all text to lowercase.
- Removes English stop-words (e.g., "the", "is", "a").
- Tokenizes the text and counts the frequency of each word for each course.
- The result is a matrix where rows are courses and columns are unique words.

5. Model Building (Cosine Similarity): The cosine_similarity function is used to compute the similarity score between all pairs of courses in the vector matrix. This creates a large similarity matrix where matrix[i][j] holds the similarity score between course i and course j.

6. Making a Recommendation:
- When a user submits a query (e.g., "python data science"), their text is vectorized using the same CountVectorizer that was fitted on the course data.
- The cosine similarity is calculated between the user's vector and the vectors of all courses.
- The system sorts the courses by their similarity score in descending order.
- The top 5 courses are selected and returned to the user.
- A simple category filter is also applied to refine the results.
 
Tech Stack
- Backend: Flask
- Machine Learning / Data Science: scikit-learn, Pandas
- Frontend: HTML5, CSS3
- Core Language: Python 3

Project Structure :- 
├── app.py                            # Main Flask application, contains all backend logic
├── dataset_course_recommndation.csv    # The raw dataset of courses
├── course_recommendation_system.ipynb  # Jupyter Notebook for experimentation and model development
├── generate_pkl.py                   # (Optional) Script to pre-compute models
├── Models/                             # (Optional) Folder for storing .pkl files
│   ├── course_list.pkl
│   ├── courses.pkl
│   └── similarity.pkl
└── templates/
    └── index.html                    # The HTML frontend for the web app
(Note: The live app.py builds the model from the CSV on startup. The Models folder and .pkl files represent a pre-computed version of the model from the development notebook.)

- How to Run This Project Locally
Follow these steps to get the project running on your local machine.

Prerequisites
Python 3.7 or newer

pip (Python package installer)

Installation & Setup
1. Clone the repository:
 Bash
- git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
  cd YOUR_REPOSITORY_NAME

2. Create a virtual environment:
Bash
# For Windows
python -m venv venv
.\venv\Scripts\activate
# For macOS/Linux
python3 -m venv venv
source venv/bin/activate

3. Install the required libraries:
Bash
pip install flask pandas scikit-learn

Running the Application
1. Start the Flask server:
Bash
python app.py

2. View in your browser: Once the server is running, you will see output in your terminal. Open your web browser and go to: http://127.0.0.1:5000
You should now see the Course Recommendation System running!
