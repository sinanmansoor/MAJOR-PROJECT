# chatbot.py
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load pre-trained DialoGPT model
MODEL_NAME = "microsoft/DialoGPT-small"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

print("\n🤖 Anxiety Support Chatbot")
print("I am here to listen and provide emotional support.")
print("Type 'quit' to exit.\n")

chat_history_ids = None

while True:
    # Take user input
    user_input = input("You: ").strip()

    if user_input.lower() in ["quit", "exit", "bye"]:
        print("Bot: Take care! Remember, you're not alone. 💛")
        break

    # Encode user input with attention mask
    new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors='pt')
    attention_mask = torch.ones(new_input_ids.shape, dtype=torch.long)

    # Append conversation history
    bot_input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1) if chat_history_ids is not None else new_input_ids
    attention_mask = torch.ones(bot_input_ids.shape, dtype=torch.long)

    # Generate bot response
    chat_history_ids = model.generate(
        bot_input_ids,
        attention_mask=attention_mask,  # ✅ FIXED
        max_length=150,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.8
    )

    # Decode response
    bot_response = tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)

    if bot_response.strip() == "":
        bot_response = "I'm here for you. Can you tell me more about what you're feeling?"

    print(f"Bot: {bot_response}")
