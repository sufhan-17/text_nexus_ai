from transformers import T5Tokenizer, T5ForConditionalGeneration

# Load the fine-tuned model and tokenizer
model = T5ForConditionalGeneration.from_pretrained("./t5_paraphraser_model")  # or wherever your model is saved
tokenizer = T5Tokenizer.from_pretrained("./t5_paraphraser_model")


# Input sentence to paraphrase
sentence = "Self-driving cars use CNNs to process real-time video data," \
" identifying objects like cars, pedestrians, and road signs. " \
"Pathfinding algorithms such as  Dijkstra’s find the safest, " \
"most efficient routes by representing the environment as a graph, where intersections are nodes and roads are edges."
input_text = "paraphrase: " + sentence

# Tokenize
input_ids = tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)

# Generate paraphrased sentence
outputs = model.generate(
    input_ids=input_ids,
    max_length=256,
    num_beams=5,
    num_return_sequences=1,
    no_repeat_ngram_size=2,
    early_stopping=True
)

# Decode and print
paraphrased_sentence = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("Original:", sentence)
print("Paraphrased:", paraphrased_sentence)
