import dotenv
from transformers import pipeline

dotenv.load_dotenv()

class Analyzer:
    def __init__(self):
        self.classifier = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")     

        self.messages = [
            {
            'role': 'system',
            'content': 'classify the sentiment of the text as positive, negative, or neutral.'
        },
        {
            'role': 'user',
            'content': 'I absolutely loved this restaurant.'
        },
        {
            'role': 'assistant',
            'content': 'sentiment: positive'
        },
        {
            'role': 'user',
            'content': 'The wait time was way too long.'
        },
        {
            'role': 'assistant',
            'content': 'sentiment: negative'
        },
        {
            'role': 'user',
            'content': 'It was average experience, nothing special.'
        },
        {
            'role': 'assistant',
            'content': 'sentiment: neutral'
        }
        ]

    def sentiment_analysis(self, text):
        labels = ['finance', 'health', 'sports']
        result = self.classifier(text, candidate_labels=labels)

        return result


def main():
    analyzer = Analyzer()

    print(analyzer.sentiment_analysis("Fitness activities are great for our body.") )


if __name__ == "__main__":
    main()
