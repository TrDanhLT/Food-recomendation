"""Food classification and recipe recommendation (Streamlit).

Run from the project root:   streamlit run app/app.py
Needs the models saved by notebooks 07 and 08 (folder models/).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT))

import altair as alt
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st
from sklearn.preprocessing import normalize

from src.epicurious import parse_ingredient_lines
from src.features import rule_flag_matrix

st.set_page_config(page_title="Food classification and recommendation", layout="wide")

REG_PATH = ROOT / "models/regression/nutrition_models.joblib"
CLS_PATH = ROOT / "models/classification/diet_models.joblib"
REC_PATH = ROOT / "models/recommendation/recommender_bundle.joblib"
RESULTS = ROOT / "reports/results"
FIGURES = ROOT / "reports/figures"

NUTRIENT_LABELS = {"fat_pdv": "Total fat", "sugar_pdv": "Sugar", "sodium_pdv": "Sodium",
                   "protein_pdv": "Protein", "satfat_pdv": "Saturated fat", "carbs_pdv": "Carbohydrates"}
EXAMPLES = {
    "Pancakes": "2 cups all-purpose flour\n1 3/4 cups milk\n2 large eggs\n3 tablespoons butter, melted\n"
                "2 tablespoons sugar\n1 tablespoon baking powder\n1/2 teaspoon salt",
    "Lentil curry": "1 cup red lentils\n1 onion, chopped\n2 cloves garlic\n1 can coconut milk\n"
                    "1 tablespoon curry powder\n2 tablespoons vegetable oil\nsalt",
    "Chicken stir fry": "1 pound chicken breast, sliced\n2 tablespoons soy sauce\n1 tablespoon vegetable oil\n"
                        "1 red bell pepper\n2 cups broccoli florets\n1 tablespoon cornstarch\n2 cloves garlic",
}


# ----------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading models ...")
def load_model(path_str):
    path = Path(path_str)
    return joblib.load(path) if path.exists() else None


@st.cache_data
def read_csv(path_str):
    path = Path(path_str)
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_usda():
    for p in (ROOT / "data/processed/usda_lookup_verified.csv", ROOT / "data/sample/usda_lookup_verified.csv"):
        if p.exists():
            return pd.read_csv(p).set_index("ingredient")
    return None


def need(bundle, notebook):
    if bundle is None:
        st.error(f"This page needs a saved model that was not found. Run {notebook} completely (it saves the model "
                 "into the models/ folder), then reload this page.")
        st.stop()
    return bundle


# ----------------------------------------------------------------------------- classification
def analyze(recipe_text):
    ingredients = parse_ingredient_lines([l.strip() for l in recipe_text.splitlines() if l.strip()])
    if not ingredients:
        return None
    reg = need(load_model(str(REG_PATH)), "notebook 07")
    cls = need(load_model(str(CLS_PATH)), "notebook 07")
    nutrients = np.expm1(np.clip(reg["ridge"].predict(reg["vec"].transform([ingredients])), 0, None))[0]
    xc = sp.hstack([cls["vec"].transform([ingredients]), rule_flag_matrix([ingredients])]).tocsr()
    p_vegan = dict(zip(cls["vegan"].classes_, cls["vegan"].predict_proba(xc)[0]))
    p_diet = dict(zip(cls["diet"].classes_, cls["diet"].predict_proba(xc)[0]))
    low, high = reg["calorie_thresholds"]
    kcal = float(nutrients[0])
    return {"ingredients": ingredients, "kcal": kcal,
            "calorie_class": "low" if kcal <= low else ("medium" if kcal <= high else "high"),
            "thresholds": (low, high), "p_vegan": float(p_vegan["vegan"]), "p_diet": p_diet,
            "nutrients": {NUTRIENT_LABELS[t]: float(v) for t, v in zip(reg["targets"][1:], nutrients[1:])}}


def page_classification():
    st.header("Food classification", anchor=False)
    st.write("Enter the ingredients of a recipe, one per line. Amounts and cooking words are ignored. "
             "The models estimate the recipe's diet and nutrition from the ingredient list alone.")
    cols = st.columns(len(EXAMPLES))
    for col, (title, text) in zip(cols, EXAMPLES.items()):
        if col.button(f"Example: {title}"):
            st.session_state["recipe_text"] = text
    text = st.text_area("Ingredients (one per line)", key="recipe_text", height=220)
    if not st.button("Analyze recipe", type="primary"):
        return
    res = analyze(text)
    if res is None:
        st.warning("No ingredients recognised. Write one ingredient per line.")
        return

    st.subheader("Result", anchor=False)
    c1, c2, c3 = st.columns(3)
    best_diet = max(res["p_diet"], key=res["p_diet"].get)
    c1.metric("Dietary class", best_diet.capitalize(), f"{res['p_diet'][best_diet]:.0%} confidence", delta_color="off")
    c2.metric("Vegan?", "Yes" if res["p_vegan"] >= 0.5 else "No", f"{res['p_vegan']:.0%} probability of vegan", delta_color="off")
    c3.metric("Calorie class", res["calorie_class"].capitalize(), f"About {res['kcal']:.0f} kcal (rough)", delta_color="off")

    left, right = st.columns(2)
    with left:
        st.markdown("**Dietary class probabilities**")
        chart_df = pd.DataFrame({
            "Dietary class": [k.capitalize() for k in res["p_diet"]],
            "Probability": list(res["p_diet"].values()),
        })
        chart = (
            alt.Chart(chart_df)
            .mark_bar()
            .encode(
                x=alt.X("Dietary class:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Probability:Q", title="Probability"),
            )
        )
        st.altair_chart(chart, width="stretch")
    with right:
        st.markdown("**Estimated nutrients (% of daily value, per serving)**")
        table = pd.DataFrame({"Estimate": res["nutrients"]}).round(0).astype(int)
        st.dataframe(table, width="stretch")

    st.markdown("**Ingredients understood:** " + ", ".join(res["ingredients"]))
    usda = load_usda()
    if usda is not None:
        known = [i for i in res["ingredients"] if i in usda.index]
        if known:
            with st.expander("Reference nutrition per 100 g (USDA FoodData Central) for recognised ingredients"):
                usda_view = usda.loc[known, ["usda_description", "kcal", "protein_g", "fat_g", "carb_g", "fiber_g"]].copy()
                usda_view.index = usda_view.index.map(str.capitalize)
                usda_view.index.name = "Ingredient"
                usda_view = usda_view.rename(columns={
                    "usda_description": "USDA description",
                    "kcal": "kcal",
                    "protein_g": "Protein (grams)",
                    "fat_g": "Fat (grams)",
                    "carb_g": "Carbohydrates (grams)",
                    "fiber_g": "Fiber (grams)",
                })
                st.dataframe(usda_view, width="stretch")
    with st.expander("How reliable is this?"):
        st.write("The data lists ingredients but not quantities, so the same ingredients in different amounts get "
                 "the same estimate. Diet predictions are limited by noisy labels in the source data, and the "
                 "calorie estimate is rough. The Model performance page has the measured errors.")
        reg_table = read_csv(str(RESULTS / "nutrition_regression.csv"))
        if reg_table is not None:
            r = reg_table[(reg_table["model"] == "Ridge") & (reg_table["target"] == "calories")]
            if len(r):
                st.write(f"On held-out recipes the calorie estimate has a median error of "
                         f"{r['median_abs_error'].iloc[0]:.0f} kcal and a mean error of {r['MAE'].iloc[0]:.0f} kcal.")


# ----------------------------------------------------------------------------- recommendation
def zs(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / (v.std() + 1e-9)


def hybrid_scores(bundle, liked_idx):
    n = bundle["S"].shape[0]
    H = sp.csr_matrix((np.ones(len(liked_idx), dtype=np.float32), (np.zeros(len(liked_idx), dtype=int), liked_idx)),
                      shape=(1, n))
    W = bundle["weights"]
    total = W["Popularity"] * zs(bundle["pop"])
    if W.get("Content-based", 0) > 0:
        profile = normalize((H / max(float(H.sum()), 1.0)) @ bundle["V"])
        total += W["Content-based"] * zs((profile @ bundle["V"].T).toarray()[0])
    if W.get("Item KNN", 0) > 0:
        total += W["Item KNN"] * zs((H @ bundle["S"]).toarray()[0])
    if W.get("SVD", 0) > 0:
        svd = bundle["svd"]
        total += W["SVD"] * zs((svd.transform(normalize(H)) @ svd.components_)[0])
    return total


def ingredient_scores(bundle, names):
    return (bundle["tfidf"].transform([names]) @ bundle["V"].T).toarray()[0]


def filter_mask(items, diet, calorie_class, max_minutes):
    mask = np.ones(len(items), dtype=bool)
    if diet == "Vegan":
        mask &= items["diet_rule"].eq("vegan").to_numpy()
    elif diet == "Vegetarian (includes vegan)":
        mask &= items["diet_rule"].isin(["vegan", "vegetarian"]).to_numpy()
    elif diet == "Non-vegetarian":
        mask &= items["diet_rule"].eq("non-vegetarian").to_numpy()
    if calorie_class != "Any":
        mask &= items["calorie_label"].eq(calorie_class.lower()).to_numpy()
    mask &= (items["minutes"] <= max_minutes).to_numpy()
    return mask


def show_recipe(rank, row, score_label, why):
    title = f"{rank}. {row['name'].capitalize()}  ({int(row['minutes'])} min, {score_label})"
    with st.expander(title):
        st.markdown(f"*{why}*")
        a, b, c = st.columns(3)
        a.metric("Diet (keyword rule)", row["diet_rule"].capitalize())
        b.metric("Calorie class", row["calorie_label"].capitalize())
        c.metric("Calories (kcal)", f"{row['calories']:.0f}")
        nut = pd.DataFrame({"% daily value": {NUTRIENT_LABELS[k]: row[k] for k in NUTRIENT_LABELS}}).round(0).astype(int)
        st.dataframe(nut.T, width="stretch")
        st.markdown("**Ingredients:** " + ", ".join(row["ingredients_norm"]))
        steps = row["steps"]
        if isinstance(steps, (list, tuple, np.ndarray)) and len(steps):
            st.markdown("**Instructions**")
            for i, step in enumerate(steps, 1):
                st.write(f"{i}. {step}")


def page_recommendation():
    st.header("Recipe recommendation", anchor=False)
    bundle = need(load_model(str(REC_PATH)), "notebook 08 (the last step saves the recommender)")
    items = bundle["items"]
    st.write(f"{len(items):,} recipes available. Choose how you want to search, set your preferences, "
             "and get a ranked list.")

    mode = st.radio("Search by", ["Ingredients I have", "Recipes I like"], horizontal=True)
    f1, f2, f3, f4 = st.columns(4)
    diet = f1.selectbox("Dietary preference", ["Any", "Vegan", "Vegetarian (includes vegan)", "Non-vegetarian"])
    calorie_class = f2.selectbox("Calorie class", ["Any", "Low", "Medium", "High"])
    max_minutes = f3.slider("Maximum cooking time (minutes)", 5, 300, 300, step=5)
    k = f4.slider("Number of results", 3, 20, 8)
    st.caption("Diet labels in this list come from an ingredient keyword rule and are an approximation. "
               "Calorie classes are tertiles of the recipe data.")
    mask = filter_mask(items, diet, calorie_class, max_minutes)

    if mode == "Ingredients I have":
        text = st.text_area("Ingredients you have (one per line)", height=150, key="have_text",
                            placeholder="chicken breast\ngarlic\nlemon juice\nrice")
        if st.button("Find recipes", type="primary"):
            names = parse_ingredient_lines([l.strip() for l in text.splitlines() if l.strip()])
            if not names:
                st.warning("No ingredients recognised.")
                return
            st.write("Ingredients understood: " + ", ".join(names))
            score = ingredient_scores(bundle, names)
            score[~mask] = -np.inf
            top = [i for i in np.argsort(-score)[:k] if np.isfinite(score[i])]
            if not top:
                st.info("No recipe matches these filters. Try relaxing them.")
            for rank, i in enumerate(top, 1):
                row = items.iloc[i]
                used = [n for n in names if n in set(row["ingredients_norm"])]
                why = (f"Uses {len(used)} of your {len(names)} ingredients ({', '.join(used)})." if used
                       else "Similar ingredient profile (TF-IDF cosine similarity).")
                show_recipe(rank, row, f"similarity {score[i]:.2f}", why)
    else:
        if "liked" not in st.session_state:
            st.session_state["liked"] = []
        query = st.text_input("Search for a recipe you liked (part of its name)")
        if query:
            hits = np.where(items["name"].str.lower().str.contains(query.lower(), regex=False))[0][:30]
            if len(hits):
                choice = st.selectbox("Matches", list(hits), format_func=lambda i: items.iloc[i]["name"].capitalize())
                if st.button("Add to my liked recipes") and int(choice) not in st.session_state["liked"]:
                    st.session_state["liked"].append(int(choice))
            else:
                st.info("No recipe with that text in its name.")
        liked = st.session_state["liked"]
        st.write("**My liked recipes:** " + (", ".join(items.iloc[i]["name"].capitalize() for i in liked) if liked else "None yet"))
        if liked and st.button("Clear my list"):
            st.session_state["liked"] = []
            st.rerun()
        if st.button("Recommend", type="primary"):
            if not liked:
                st.warning("Add at least one recipe you liked. Without a history the list would simply be the most popular recipes.")
                return
            score = hybrid_scores(bundle, np.array(liked))
            score[liked] = -np.inf
            score[~mask] = -np.inf
            top = [i for i in np.argsort(-score)[:k] if np.isfinite(score[i])]
            if not top:
                st.info("No recipe matches these filters. Try relaxing them.")
            sims = bundle["S"][liked]
            for rank, i in enumerate(top, 1):
                col = sims[:, i].toarray().ravel()
                why = (f"Similar to your liked recipe '{items.iloc[liked[int(col.argmax())]]['name'].capitalize()}' "
                       "(people who liked it also liked this one)." if col.max() > 0
                       else "Combines overall popularity with how similar its ingredients are to what you liked.")
                show_recipe(rank, items.iloc[i], f"score {score[i]:.2f}", why)


# ----------------------------------------------------------------------------- performance
def show_table(file_name, title, note=None):
    df = read_csv(str(RESULTS / file_name))
    if df is None:
        return
    st.markdown(f"**{title}**")
    if note:
        st.caption(note)
    st.dataframe(df.round(3), width="stretch")


def show_figure(file_name, caption):
    path = FIGURES / file_name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


def page_performance():
    st.header("Model performance", anchor=False)
    st.write("All numbers come from held-out data, never from the data the models were trained on. "
             "Files are read from reports/results and reports/figures.")
    t1, t2, t3, t4, t5 = st.tabs(["Diet classification", "Calorie class", "Nutrition regression",
                                  "Recommendation", "Data overview"])
    with t1:
        st.write("Vegan / non-vegan (Task 2) and vegan / vegetarian / non-vegetarian (Task 3). "
                 "Macro F1 is the headline metric because the classes are imbalanced. "
                 "'Rule baseline' is a hand-written ingredient keyword dictionary.")
        show_table("vegan_words_rules_models.csv", "Vegan or not: word features plus rule flags (best configuration)")
        show_table("diet_words_rules_models.csv", "Dietary class: word features plus rule flags (best configuration)")
        show_table("vegan_models.csv", "Vegan or not: exact ingredient strings (first attempt)",
                   "Models trained on Food.com; 'Epicurious' rows are a different website.")
        show_figure("confusion_vegan_words_rules.png", "Confusion matrices, vegan or not (Food.com test)")
        show_figure("confusion_diet_words_rules.png", "Confusion matrices, dietary class (Food.com test)")
    with t2:
        show_table("calorie_models.csv", "Calorie class (low / medium / high), raw scale",
                   "A: nutrition only, B: ingredients only, C: both.")
        show_table("calorie_models_logscale.csv", "Same experiment with log-transformed inputs (worse for linear models)")
        show_table("calorie_class_from_ingredients.csv", "Calorie class from ingredients only: two routes")
        show_figure("confusion_calorie.png", "Best model per experiment")
    with t3:
        show_table("nutrition_regression.csv", "Nutrient estimates from ingredients (R2 on the log scale, errors in original units)")
        show_table("nutrition_feature_ablation.csv", "Do title words and cooking steps help?")
        show_figure("nutrition_pred_vs_actual.png", "Predicted vs actual calories")
        show_figure("nutrition_learning_curve.png", "Learning curve")
        show_figure("ridge_calorie_coefficients.png", "Ingredients that raise or lower predicted calories")
    with t4:
        st.write("Time-based split: models only see likes that happened before the period they are tested on.")
        show_table("recommender_test.csv", "Test results (precision, recall, NDCG and hit rate at 10)",
                   "avg_log_pop: how popular the recommended recipes are. coverage: share of recipes recommended to anyone.")
        show_table("recommender_tuning.csv", "Tuning on the validation period")
        show_figure("recommender_ndcg.png", "NDCG@10 with 95% confidence intervals")
        show_figure("recommender_by_history.png", "Quality by amount of user history")
    with t5:
        for name, cap in [("02_class_balance.png", "Class balance"), ("01_calorie_distribution.png", "Calorie distribution"),
                          ("04_interaction_sparsity.png", "Interaction sparsity"), ("07_correlations.png", "Correlations"),
                          ("08_calories_by_diet.png", "Calories by dietary class")]:
            show_figure(name, cap)


# ----------------------------------------------------------------------------- home
def page_home():
    st.title("Intelligent food classification and personalized recipe recommendation", anchor=False)
    st.write("A university project for Machine Learning and Data Mining. Two machine learning tasks, one app:")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Classification", anchor=False)
        st.write("Type the ingredients of a recipe. The app predicts whether it is **vegan**, its **dietary class** "
                 "(vegan, vegetarian, non-vegetarian), its **calorie class** and an estimate of its **nutrients**.")
    with c2:
        st.subheader("Recommendation", anchor=False)
        st.write("Find recipes from the **ingredients you have** or from **recipes you like**, with filters for diet, "
                 "calories and cooking time. The ranking combines popularity, ingredient similarity and what "
                 "other users liked.")
    st.subheader("Data", anchor=False)
    st.write("Food.com recipes and ratings (main dataset), Epicurious recipes (external check of the diet "
             "classifiers) and USDA FoodData Central (reference nutrition per ingredient).")
    st.subheader("Good to know", anchor=False)
    st.write("- The recipe data has no ingredient quantities, so nutrient estimates are rough.\n"
             "- Diet labels in the source data are noisy, which limits every model trained on them.\n"
             "- On this sparse rating data, plain popularity is a strong baseline. See Model performance for the comparison.")


PAGES = {"Home": page_home, "Food classification": page_classification,
         "Recipe recommendation": page_recommendation, "Model performance": page_performance}
choice = st.sidebar.radio("Page", list(PAGES))
PAGES[choice]()
