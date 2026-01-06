
from transformers import pipeline
import pandas as pd

#sample data
data = pd.DataFrame({
    'feedback': [
        "The order came two days late.",
        "I think your prices are too high.",
        "Customer service was super helpful and polite.",
        "I love how easy it is to track my delivery.",
        "The website kept crashing when I tried to pay."
    ]
})

#define topics
topics = ["delivery", "pricing", "customer service", "website", "product quality"]

#classification model
classifier = pipeline("zero-shot-classification",
                      model="facebook/bart-large-mnli")

#text automation
def label_topic(text):
    result = classifier(text, topics)
    return result['labels'][0], result['scores'][0]  # top topic + confidence

data[['topic', 'confidence']] = data['feedback'].apply(
    lambda x: pd.Series(label_topic(x))
)

#output
print(data)
data.to_csv("labeled_topics.csv", index=False)
print("\nTopic labels saved as labeled_topics.csv")
