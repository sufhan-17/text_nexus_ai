# humanizer.py
import random
import re
import pandas as pd
import nltk
from nltk.corpus import wordnet
from nltk.tokenize import word_tokenize
from sentence_transformers import SentenceTransformer, util

# Make sure NLTK resources are available
nltk.download("punkt", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

class Humanizer:
    def __init__(self, synonyms_path=None):
        # Load sentence transformer for similarity
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

        # Load synonyms dataset if provided
        self.synonyms_df = None
        if synonyms_path and pd is not None:
            try:
                self.synonyms_df = pd.read_csv("chatgpt_paraphrases.csv")
                print("✅ Synonyms dataset loaded")
            except Exception as e:
                print(f"⚠️ Could not load synonyms dataset: {e}")

    def pick_most_natural(self, original, candidates):
        """Pick the candidate closest to original but not too robotic"""
        if not candidates:
            return original

        orig_emb = self.model.encode(original, convert_to_tensor=True)
        cand_embs = self.model.encode(candidates, convert_to_tensor=True)

        similarities = util.pytorch_cos_sim(orig_emb, cand_embs)[0]
        scores = similarities.cpu().tolist()

        # Prefer moderately close ones (not exact copy, not too far)
        best_idx, best_score = 0, -1
        for i, score in enumerate(scores):
            if 0.65 <= score <= 0.88 and score > best_score:
                best_score = score
                best_idx = i

        return candidates[best_idx]

    def synonym_substitution(self, text):
        """Replace some stiff words with smoother synonyms"""
        words = word_tokenize(text)
        new_words = []
        for word in words:
            # Randomly replace longer/complex words
            if len(word) > 6 and word.isalpha() and random.random() < 0.25:
                synonyms = []
                for syn in wordnet.synsets(word):
                    for lemma in syn.lemmas():
                        synonym = lemma.name().replace("_", " ")
                        if synonym.lower() != word.lower() and len(synonym) < len(word)+4:
                            synonyms.append(synonym)
                if synonyms:
                    replacement = random.choice(synonyms)
                    new_words.append(replacement)
                else:
                    new_words.append(word)
            else:
                new_words.append(word)
        return " ".join(new_words)

    def polish_text(self, text):
        """Polish phrasing: contractions, tone, small tweaks"""
        text = text.replace("do not", "don’t")
        text = text.replace("cannot", "can’t")
        text = text.replace("will not", "won’t")
        text = re.sub(r"\bis not\b", "isn’t", text)
        text = re.sub(r"\bare not\b", "aren’t", text)
        text = re.sub(r"\bhas not\b", "hasn’t", text)

        # Make tone a bit smoother
        text = text.replace("utilize", "use")
        text = text.replace("individuals", "people")
        text = text.replace("commence", "start")
        return text

    def humanize(self, original, candidates):
        """Full pipeline: pick best → simplify → polish"""
        best = self.pick_most_natural(original, candidates)
        simplified = self.synonym_substitution(best)
        polished = self.polish_text(simplified)
        return polished
