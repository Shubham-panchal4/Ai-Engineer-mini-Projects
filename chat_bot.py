import dotenv
import os
import time
from openai import OpenAI
from transformers import AutoTokenizer

dotenv.load_dotenv()


class chat_bot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1"
        )

        self.messages = [{
            'role': 'system',
            'content': '''You are a helpful assistant.
            Your name is Neon_bot.
            Introduce yourself in the first message.
            Give short and helpful answers.'''
        }]

        self.Total_tokens = 0

        self.iteration = 0

        self.model = 'openai/gpt-oss-120b'
        self.settings = {} 

    def trim_messages(self, max_number=4):
        if len(self.messages) < max_number:
            return

        system_message = [m for m in self.messages if m['role'] == 'system']
        other_message = [m for m in self.messages if m['role'] != 'system']

        trimmed_messages = other_message[-max_number:]
        self.messages = [*system_message, *trimmed_messages]

    def summarize_messages(self):
        if self.iteration % 5 != 0:
            return

        system_message = [m for m in self.messages if m['role'] == 'system']
        other_message = [m for m in self.messages if m['role'] != 'system']

        early_messages, last_messages = (
            other_message[0:5], other_message[5:])

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-120b',
            messages=[
                {
                    'role': 'system',
                    'content': 'Summerize these messages consisely, keeping key facts and decisions.'
                }, *early_messages
            ]
        )

        summerized_message = {
            'role': 'system',
            'content': f'''This is summary of five early messages: 
            {response.choices[0].message.content}'''
        }

        self.messages = [*system_message, summerized_message, *last_messages]

        print("\nSummarization was suc")

    def stream_reply(self, message):
        """Yield the reply piece by piece and keep the history updated."""
        self.messages.append({
            'role': 'user',
            'content': message
        })

        response = self.llm.chat.completions.create(
            model=self.model,
            messages=self.messages,
            stream=True,
            stream_options={"include_usage": True},
            **self.settings
        )

        response_text = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    response_text += delta
                    yield delta

            if chunk.usage:
                self.Total_tokens += chunk.usage.total_tokens

        self.messages.append({
            'role': 'assistant',
            'content': response_text
        })

        self.summarize_messages()

    def bot(self, message):
        print("Bot : ", end='', flush=True)
        response_text = ""
        for delta in self.stream_reply(message):
            print(delta, end='', flush=True)
            response_text += delta
            time.sleep(0.04)

        print()
        return response_text

    def chat(self):
        encoding = AutoTokenizer.from_pretrained(
            "HuggingFaceTB/SmolLM2-360M-Instruct"
        )

        while True:
            self.iteration += 1
            user_input = input("User: ").strip().lower()

            if user_input == 'q':
                print("Exiting the chat. Goodbye!")
                break

            token_count = len(encoding.encode(user_input))
            print(token_count)

            self.bot(user_input)

    def report(self):
        for message in self.messages:
            print(message)

        print(f"Total tokens used in this session: {self.Total_tokens}")


def main():
    bot = chat_bot()
    bot.chat()
    bot.report()


if __name__ == "__main__":
    main()