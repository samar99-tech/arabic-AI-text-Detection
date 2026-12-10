Detection of AI-Generated Arabic Text: A Data Mining Approach

Objective:
- build a binary classifier to differentiate between human-written abstracts and AI-generated

Dataset:
KFUPM-JRCAI/arabic-generated-abstracts (Hugging Face)
contains three subsets:
- by_polishing: (2851 samples) models polish existing human abstracts
- from_title: (2963 samples) free-form generation from titles only
- from_title_and_content: (2574 samples) content-aware generation using both title and paper content 

- each sample contains the  original human abstracts and generated versions from 4 models :allam, jais, llama, and openai

Project Structure:
'data/raw/' contains original untouched dataset(raw_data.csv)
'data/processed/" contains processed_data.csv, train.csv, val.csv and test.csv
'notebooks/' contains dataloading.ipynb, preprocessing_eda, feature_engineering and modeling (Google Colab)
'src/' contains reusable scripts
'models/' contains trained models
'reports/' contains figures and presentaion
'doc/' contains documentation
'requirements.txt' contains python packages 

setup
pip install -r requirements.txt

status
- phase 1: project setup and acquisition [x]
- phase 2: data preprocessing and EDA [x]
- phase 3: feature engineering [x]
- phase 4: modele building, training and evaluation [x]
- phase 5: analysis, interpretation and reporting [x]

