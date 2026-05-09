import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

@st.cache_resource
def build_recommendation_system():
    """Build TF-IDF model and cosine similarity matrix from CSV data"""
    try:
        # Load anime dataset
        anime_df = pd.read_csv('anime.csv')
        
        # Create content features (genre + type)
        anime_df['content'] = anime_df['genre'].fillna('') + ' ' + anime_df['type'].fillna('')
        
        # Build TF-IDF vectorizer
        tfidf = TfidfVectorizer(max_features=5000, stop_words='english', 
                                strip_accents='unicode', lowercase=True)
        tfidf_matrix = tfidf.fit_transform(anime_df['content'])
        
        # Compute cosine similarity matrix
        cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
        
        # Create title-to-index mapping
        indices = pd.Series(anime_df.index, index=anime_df['name']).drop_duplicates()
        
        return anime_df, cosine_sim, indices, tfidf_matrix
    except Exception as e:
        st.error(f"Error building recommendation system: {str(e)}")
        return None, None, None, None

def get_recommendations(title, n_recommendations=10):
    """Get anime recommendations based on content similarity"""
    anime_df, cosine_sim, indices, _ = build_recommendation_system()
    
    if anime_df is None:
        return None
    
    # Check if anime exists
    if title not in indices.index:
        return None
    
    try:
        idx = indices[title]
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:n_recommendations+1]
        
        anime_indices = [i[0] for i in sim_scores]
        similarity_scores = [i[1] for i in sim_scores]
        
        recommendations = anime_df.iloc[anime_indices][['name', 'genre', 'type', 'rating']].copy()
        recommendations['similarity_score'] = similarity_scores
        
        return recommendations
    except Exception as e:
        st.error(f"Error getting recommendations: {str(e)}")
        return None

# Streamlit UI
st.set_page_config(page_title='Anime Recommendation System', layout='wide')

st.title('🎬 Anime Recommendation System')
st.markdown('---')
st.write('Discover anime recommendations based on **genre**, **type**, and **content similarity**.')

# Load data for statistics
try:
    anime_df, cosine_sim, indices, tfidf_matrix = build_recommendation_system()
    
    if anime_df is not None:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric('Total Anime', len(anime_df))
        with col2:
            st.metric('Avg Rating', f"{anime_df['rating'].mean():.2f}")
        with col3:
            st.metric('Unique Genres', anime_df['genre'].nunique())
        
        st.markdown('---')
        
        # Recommendation input
        selected_anime = st.selectbox('Select an anime to get recommendations:', 
                                     sorted(anime_df['name'].unique()), 
                                     key='anime_select')
        
        n_recs = st.slider('Number of recommendations:', 5, 20, 10)
        
        if st.button('🔍 Get Recommendations', use_container_width=True):
            recommendations = get_recommendations(selected_anime, n_recommendations=n_recs)
            
            if recommendations is not None and len(recommendations) > 0:
                st.success(f'✅ Found {len(recommendations)} recommendations for **{selected_anime}**!')
                st.markdown('---')
                
                # Display recommendations
                for idx, (_, rec) in enumerate(recommendations.iterrows(), 1):
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"**{idx}. {rec['name']}**")
                        st.caption(f"Genre: {rec['genre']} | Type: {rec['type']} | Rating: {rec['rating']}")
                    with col2:
                        st.metric('Similarity', f"{rec['similarity_score']:.3f}")
                
                # Display as table
                st.markdown('---')
                st.subheader('Detailed Recommendations Table')
                display_df = recommendations[['name', 'genre', 'type', 'rating', 'similarity_score']].copy()
                display_df['similarity_score'] = display_df['similarity_score'].apply(lambda x: f'{x:.4f}')
                st.dataframe(display_df, use_container_width=True)
            else:
                st.error(f'❌ Anime "{selected_anime}" not found in the database.')
    else:
        st.error('Failed to load recommendation system')
        
except Exception as e:
    st.error(f"Application error: {str(e)}")
