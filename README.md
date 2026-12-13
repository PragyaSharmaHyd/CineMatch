
# CineMatch 🍿
An AI-Powered Movie Recommendation System

## Overview
CineMatch is an AI-powered movie recommendation application that helps users discover movies based on their interests, preferences, and movie ratings.

The system combines content-based filtering, semantic search, and large language models (LLMs) to recommend movies through an interactive chatbot.

This project was developed for CPSC 481 - Artificial Intelligence at California State University, Fullerton.

## Features
- Interactive chatbot interface
- Natural-language movie recommendations
- Similar movie recommendations based on genres and tags
- Semantic search using sentence embeddings
- Personalized rating-based recommendations in the backend
- AI-generated explanations for recommended movies
- Database containing 9,742 movies
- New Chat functionality and loading indicator

## Technologies Used
- Frontend: React, JavaScript, CSS, Vite
- Backend: Python, FastAPI
- Database: SQLite
- Libraries: pandas, NumPy, scikit-learn, SciPy, sentence-transformers, OpenAI Python SDK
- AI and ML Algorithms: TF-IDF, Cosine Similarity, Content-Based Filtering, Sentence Transformers (all-MiniLM-L6-v2), Natural Language Processing (NLP), NRP Managed LLMs (Qwen3)

## Dataset
MovieLens Dataset
The project uses the MovieLens dataset, which contains movie titles, genres, user ratings, and tags.
https://grouplens.org/datasets/movielens/

## Recommendation Methods

### Content-Based Filtering
Uses TF-IDF and cosine similarity to recommend similar movies
based on weighted genre and tag features.

### Semantic Search
Uses sentence embeddings to identify movies that match
the meaning of a user's natural-language request.

### Personalized Recommendations
Builds a preference profile based on user movie ratings
to recommend movies that match individual interests.

### LLM-Assisted Recommendations
Uses an NRP-managed LLM to extract genres, themes, moods,
and keywords from user requests. The recommendation model
retrieves relevant movies from the database, and the LLM
generates explanations for the recommendations.

## How It Works
1. The user describes what kind of movie they want to watch.
2. React sends the request to the FastAPI backend.
3. The LLM extracts the user's movie preferences.
4. Semantic search identifies and ranks relevant movies.
5. The LLM generates explanations for the recommendations.
6. The top five movies are displayed in the chatbot.

## Performance Evaluation
The recommendation system uses the following evaluation metrics:
- Precision@K
- Recall@K
- The evaluation script is located in `backend/evaluations/evaluate_recommendations.py`.

Data preprocessing and recommendation experiments are located in the `notebooks/` directory.

## Installation and Setup

### Prerequisites
- Python 3.12
- Node.js and npm
- Git
- NRP API credentials

### Clone the Repository

```bash
git clone https://github.com/PragyaSharmaHyd/CineMatch.git
cd CineMatch
```

### Backend

Python 3.12 is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create the environment configuration file:

```bash
cp backend/.env.example backend/.env
```

Open `backend/.env` and enter your NRP API credentials:

```env
NRP_API_KEY=your_api_key
NRP_BASE_URL=your_nrp_base_url
NRP_MODEL=qwen3
```

Start the backend:

```bash
cd backend
python -m uvicorn app.main:app --reload
```

Backend: http://localhost:8000

API Documentation: http://localhost:8000/docs

### Frontend

Open a separate terminal from the project root.

```bash
cd frontend
npm install
npm run dev
```

Frontend: http://localhost:5173

Keep both the frontend and backend running while using the application.
The first recommendation request may take longer because the sentence transformer model needs to download and initialize.

## Example Queries
- Recommend a funny movie I can watch with my family.
- I want a mystery movie with an unexpected ending.
- Recommend a science-fiction movie about space exploration.

## Limitations
- Recommendation quality depends on available movie metadata.
- LLM functionality requires access to the NRP API.
- Chat history is stored temporarily during the current session.
  
## Contributors
- Dhara Panchal
- Pragya Sharma