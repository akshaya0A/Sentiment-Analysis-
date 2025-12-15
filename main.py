import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from vader_analysis import get_vader_scores
from roberta_analysis import get_roberta_scores

plt.style.use('ggplot')

# Load data
df = pd.read_csv('./data/Reviews.csv')
df = df.head(500)  # optional subset for speed

# Quick EDA
ax = df['Score'].value_counts().sort_index().plot(kind='bar',
                                                  title='Count of Reviews by Stars',
                                                  figsize=(10, 5))
ax.set_xlabel('Review Stars')
plt.show()

# Run VADER
vader_results = get_vader_scores(df)

# Run RoBERTa
roberta_results = get_roberta_scores(df)

# Merge both results
merged_results = pd.merge(vader_results, roberta_results, on=['Id', 'Text', 'Score', 'ProductId', 'UserId', 'ProfileName',
                                                               'HelpfulnessNumerator', 'HelpfulnessDenominator', 'Time', 'Summary'], suffixes=('_vader', '_roberta'))

# Plot comparison
sns.pairplot(data=merged_results,
             vars=['neg', 'neu', 'pos', 'roberta_neg', 'roberta_neu', 'roberta_pos'],
             hue='Score',
             palette='tab10')
plt.show()

# Example: positive 1-star review according to RoBERTa
print(merged_results.query('Score == 1').sort_values('roberta_pos', ascending=False)['Text'].values[0])
