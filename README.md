# Intelligent Food Classification and Personalized Recipe Recommendation

Machine Learning and Data Mining II Project.

Recipes are classified by diet (vegan / vegetarian / non-vegetarian) and calories.
Nutrients are estimated from ingredients of the recipe.
The app can also recommend recipes based on many factors (popularity, content-based, item KNN, SVD and a hybrid).
Streamlit app included.

## Setup (Windows)
    py -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

## Data
Data is not stored in this repository (size and licences). See data/README.md for the three datasets and where to put them.

## Rebuild
    py scripts\run_preprocessing_foodcom.py
    py scripts\run_normalization.py
    py scripts\run_split.py
    py scripts\run_epicurious.py
    py scripts\build_usda_lookup.py

Then run the notebooks in notebooks/ in order (07_recipe_analyzer, then 08_recommender). They save the models used by the app.

## Run the app
    streamlit run app\app.py

## Results
Tables are in reports/results and figures in reports/figures.
