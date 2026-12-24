\# Data



Raw and processed data are NOT stored in this repository (size and licensing).

Download the datasets and place them as follows.



| Dataset | Source | Put in |

|---|---|---|

| Food.com Recipes and Interactions | Kaggle: shuyangli94/food-com-recipes-and-user-interactions | data/raw/foodcom/ (RAW\_recipes.csv, RAW\_interactions.csv) |

| Epicurious recipes with nutrition | Kaggle: "Epicurious - Recipes with Rating and Nutrition" | data/raw/epicurious/ |

| USDA FoodData Central, SR Legacy (CSV) | https://fdc.nal.usda.gov/download-datasets | data/external/usda/sr\_legacy/ |



Licences:
- Food.com: Kaggle page states "Data files © Original Authors" (author: Shuyang Li, UCSD). Used for academic purposes only, not redistributed.
- Epicurious: Kaggle page lists no author or licence information. Used for academic purposes only, not redistributed.
- USDA FoodData Central: public domain (CC0), per USDA.



\## Rebuild order

&#x20;   py scripts\\run\_preprocessing\_foodcom.py

&#x20;   py scripts\\run\_normalization.py

&#x20;   py scripts\\run\_split.py

&#x20;   py scripts\\run\_epicurious.py

&#x20;   py scripts\\build\_usda\_lookup.py



`data/sample/` holds tiny extracts for a quick look (ingredient lists and numbers only).

