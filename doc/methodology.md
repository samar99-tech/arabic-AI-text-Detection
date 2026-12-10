Methodology 
Phase 1: data acquisition and initial exploration
- download the KFUPM-JRCAI/arabic-generated-abstracts dataset using the Hugging Face 'datasets' library in Google Colab
- dataset structure: 3 subsets (by_polishing: 2851 / from_title: 2963 / from_title_and_content: 2574 rows), each with five columns
- selected subset: from_title_and_content
- labeling: one text per row with binary (human = 0, AI = 1) and a source column.
- quality check: no missing values, no blanks, only 3 duplicates(in jais source AI model)
- class distribution: 10296 AI vs 2574 human

Phase 2: data preprocessing and EDA
- duplicates: the 3 duplicates and thier original were currpted jais output (reeated commas), so all 4 copies were removed (12870 to 12866 texts)
- tashkeel removal: using the pyarabic library
- normalization: unify alif, hamza and alif maqsura, then remove tatweel and non-Arabic characters
- stopwords removal: using the NLTK and Arabic-Stopwords lists together
- stemming: using the ISRI stemmer
- the original text and the result of each step were saved in processed_data.csv
- statistical summary (averages)
| class | word count | word length | setnence length | type-token ratio |5
| --- | --- | --- | --- | --- |
| human | 119.164 | 5.234 | 58.916 | 0.815 |
| AI | 104.465 | 5.441 | 19.742 | 0.767 |
n-grams: AI texts repeat the same opening phrases such as( "يتناول البحث" ) 2714 times and ( "يهدف البحث" ) 2385 times
figures: bar chart of text statistics, text length distribution and a word cloud for each class

findings:
human texts have longer sentences and richer vocaboluray than AI texts

Phase 3: feature engineering
data split: stratified split into three parts (random_state = 42), so each part keeps the same class ratio
five stylometric features were extracted (averages on the training set):

| part | percentage | texts | human | AI |
| --- | --- | --- | --- | --- |
| train | 70% | 9006 | 1802 | 7204 |
| validation | 15% | 1930 | 386 | 1544 |
| test | 15% | 1930 | 386 | 1544 |



| the feature | how it was calculated | calculated on | human | AI |
| --- | --- | --- | --- | --- |
| f15 hapax legomena ratio | words that appear once / total words | normalized text | 0.575 | 0.595 |
| f35 total paragraphs | number of non-empty lines | original text | 1.000 | 1.559 |
| f57 top-50 count | number of words found in the top 50 predictions of the AraGPT2 | original text | 107.873 | 97.129 |
| f79 burstiness | standard deviation / mean of sentence length | original text | 0.327 | 0.261 |
| f101 diacritic presence ratio | diacritized characters / total characters | original text | 0.0053 | 0.0043 |

the features were saved in train.csv, val.csv, and test

Phase 4: model building, training and evaluation
imbalanced classes:
handled with equal priors in Naive Bayes and balanced class weights in Random Forest and SVM. macro F1was used as the main metric beacuse the classes are imbalanced : a model that always predicts AI would reach 80% accuracy, while mactro F1 gives both classes equal weight
