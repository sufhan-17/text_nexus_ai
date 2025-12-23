# Paraphraser Module
import logging
import time
import os
import random
import re
import string
from pathlib import Path

class T5ParaphrasingService:
    """Production paraphrasing service using T5 model"""
    
    def __init__(self):
        self.models_loaded = False
        self.device = torch.device("cpu")  # Force CPU-only operation
        self.t5_model = None
        self.t5_tokenizer = None
        self.sentence_model = None
        self.synonyms_df = None
        self.model_path = self._detect_model_path()
        self.model_load_error = None
        
        self.load_models()

    def load_models(self):
        """Load all available models"""
        try:
            logger.info("Loading paraphrasing models...")

            if TRANSFORMERS_AVAILABLE:
                logger.info(f"Using device: {self.device} (CPU-only mode)")
                self.load_t5_model()

            if NLTK_AVAILABLE:
                self.download_nltk_data()

            if SENTENCE_TRANSFORMERS_AVAILABLE:
                try:
                    self.sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                    logger.info("Sentence transformer loaded")
                except Exception as e:
                    logger.warning(f"Could not load sentence transformer: {e}")
                    self.sentence_model = None

            if PANDAS_AVAILABLE:
                self.load_synonyms_dataset()

            self.models_loaded = True
            logger.info("Service initialization complete")
        except Exception as e:
            logger.error(f"Error loading models: {str(e)}")
            self.models_loaded = False

    def _detect_model_path(self):
        """Return a directory containing a valid T5 model (config.json present)."""
        candidates = [
            Path("model/t5_paraphraser_model"),
            Path("model"),
        ]
        for path in candidates:
            if (path / "config.json").exists() and (path / "tokenizer_config.json").exists():
                return path
        return Path("model/t5_paraphraser_model")

    def load_t5_model(self):
        """Load the specified T5 paraphrasing model (CPU-only)."""
        # Use ONLY the specified model as per requirements
        model_id = "humarin/chatgpt_paraphraser_on_T5_base"
        
        try:
            logger.info(f"Loading model: {model_id}")
            self.t5_tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.t5_model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
            self.t5_model.to(self.device)
            self.t5_model.eval()
            logger.info(f"T5 model loaded successfully from: {model_id}")
            self.model_load_error = None
        except Exception as e:
            self.model_load_error = str(e)
            logger.error(f"Failed to load T5 model from {model_id}: {e}")
            self.t5_model = None
            self.t5_tokenizer = None

    def download_nltk_data(self):
        """Download required NLTK datasets with correct resource paths"""
        if not NLTK_AVAILABLE:
            return
            
        resource_map = {
            'punkt': 'tokenizers/punkt',
            'wordnet': 'corpora/wordnet',
            'averaged_perceptron_tagger': 'taggers/averaged_perceptron_tagger',
        }
        for dataset, resource_path in resource_map.items():
            try:
                nltk.data.find(resource_path)
            except LookupError:
                logger.info(f"Downloading NLTK dataset: {dataset}")
                try:
                    nltk.download(dataset, quiet=True)
                except Exception as e:
                    logger.warning(f"Could not download {dataset}: {e}")
        # Attempt newer tagger if classic tagger unavailable
        try:
            nltk.data.find('taggers/averaged_perceptron_tagger')
        except LookupError:
            try:
                nltk.download('averaged_perceptron_tagger_eng', quiet=True)
            except Exception:
                pass

    def load_synonyms_dataset(self):
        """Load synonyms CSV if available"""
        try:
            synonyms_path = Path("data/synonyms.csv")
            if synonyms_path.exists():
                self.synonyms_df = pd.read_csv(synonyms_path)
                logger.info("Synonyms dataset loaded")
            else:
                self.synonyms_df = None
        except Exception as e:
            logger.warning(f"Could not load synonyms dataset: {str(e)}")
            self.synonyms_df = None

    def _restore_original_formatting(self, original_text, paraphrased_text):
        """Restore the original formatting, capitalization, and structure"""
        try:
            if original_text.strip() == paraphrased_text.strip():
                return paraphrased_text
            
            cleaned_para = re.sub(r'\s+', ' ', paraphrased_text.strip())
            
            # Ensure first letter is capitalized like original
            if original_text and original_text[0].isupper() and cleaned_para:
                cleaned_para = cleaned_para[0].upper() + cleaned_para[1:]
            
            # Ensure proper sentence capitalization
            cleaned_para = re.sub(r'([.!?]+\s*)([a-z])', lambda m: m.group(1) + m.group(2).upper(), cleaned_para)
            
            # Handle ending punctuation
            if original_text.rstrip()[-1:] in '.!?' and cleaned_para and cleaned_para.rstrip()[-1:] not in '.!?':
                cleaned_para = cleaned_para.rstrip() + original_text.rstrip()[-1]
            
            return cleaned_para
            
        except Exception as e:
            logger.warning(f"Formatting restoration failed: {e}")
            return paraphrased_text

    def t5_paraphrase(self, text, mode="standard"):
        """Use T5 model for paraphrasing with tone support"""
        if not self.t5_model or not self.t5_tokenizer:
            return self.simple_word_replacement(text, mode)

        try:
            # Use tone_engine for proper prompt engineering
            from utils.tone_engine import ToneEngine
            tone_engine = ToneEngine(
                model=self.t5_model,
                tokenizer=self.t5_tokenizer,
                device=self.device
            )
            
            # Map mode to tone (for backward compatibility)
            tone_map = {
                'formal': 'formal',
                'informal': 'informal',
                'creative': 'creative',
                'standard': 'creative',
                'shorten': 'creative',
                'expand': 'creative'
            }
            tone = tone_map.get(mode, 'creative')
            
            # Use tone engine for paraphrasing
            paraphrased = tone_engine.paraphrase_long_text(text, tone)
            logger.info(f"Tone engine returned: {paraphrased[:100]}...")
            return paraphrased  # Return directly without formatting restoration for now

        except Exception as e:
            logger.error(f"T5 error: {str(e)}")
            return self.simple_word_replacement(text, mode)

    def _get_generation_params(self, mode):
        """Get generation parameters based on mode (with strong defaults)."""
        base_params = {
            'max_length': 256,
            'num_beams': 5,
            'num_return_sequences': 1,
            'no_repeat_ngram_size': 2,
            'early_stopping': True,
            'temperature': 1.2,
            'top_p': 0.9,
            'top_k': 50,
            'do_sample': True,
            'pad_token_id': self.t5_tokenizer.pad_token_id,
        }
        if mode == "shorten":
            base_params.update({'max_length': 128})
        elif mode == "expand":
            base_params.update({'max_length': 384})
        elif mode == "formal":
            base_params.update({'num_beams': 8, 'temperature': 1.0, 'top_p': 0.85})
        return base_params

    def _phrase_tweaks(self, text):
        """Apply simple phrase-level paraphrasing tweaks."""
        replacements = [
            (r"\bin order to\b", "to"),
            (r"\bsuch as\b", "like"),
            (r"\bis able to\b", "can"),
            (r"\butilize\b", "use"),
            (r"\bcommence\b", "begin"),
            (r"\bmoreover\b", "also"),
            (r"\btherefore\b", "so"),
        ]
        tweaked = text
        for pattern, repl in replacements:
            tweaked = re.sub(pattern, repl, tweaked, flags=re.IGNORECASE)
        # Fix spaces before punctuation
        tweaked = re.sub(r"\s+([,.;:!?])", r"\\1", tweaked)
        return tweaked

    def simple_word_replacement(self, text, mode="standard"):
        """Fallback paraphrasing using word replacements"""
        if not NLTK_AVAILABLE:
            return text
            
        try:
            # Phrase-level tweaks first
            working_text = self._phrase_tweaks(text)

            def generate_once(source_text, rate, min_len):
                tokens = word_tokenize(source_text)
                tagged = pos_tag(tokens)
                new_tokens = []
                changed_any = False
                longest_candidate_idx = -1
                longest_candidate_len = -1
                candidates_info = []  # (idx, word, synonyms)

                for i, (tok, tag) in enumerate(tagged):
                    if tok.isalpha() and len(tok) >= min_len and random.random() < rate and tag[0] in {"J", "N", "V", "R"}:
                        syns = []
                        for syn in wordnet.synsets(tok):
                            for lemma in syn.lemmas():
                                s = lemma.name().replace("_", " ")
                                if s.lower() != tok.lower():
                                    syns.append(s)
                        if syns:
                            candidates_info.append((i, tok, syns))
                            if len(tok) > longest_candidate_len:
                                longest_candidate_len = len(tok)
                                longest_candidate_idx = i
                            replacement = random.choice(syns)
                            if tok.isupper():
                                replacement = replacement.upper()
                            elif tok[0].isupper():
                                replacement = replacement.capitalize()
                            new_tokens.append(replacement)
                            changed_any = True
                            continue
                    new_tokens.append(tok)

                # Ensure at least one change: force replace the longest eligible token if none changed
                if not changed_any and candidates_info:
                    i, tok, syns = max(candidates_info, key=lambda t: len(t[1]))
                    forced = random.choice(syns)
                    if tok.isupper():
                        forced = forced.upper()
                    elif tok[0].isupper():
                        forced = forced.capitalize()
                    new_tokens[i] = forced
                    changed_any = True

                # Detokenize with simple rules
                result = " ".join(new_tokens)
                result = re.sub(r"\s+([,.;:!?])", r"\\1", result)
                return result, changed_any

            # Try increasingly aggressive passes
            configs = [
                ( {"standard": 0.35, "creative": 0.55, "formal": 0.25, "shorten": 0.25, "expand": 0.45}.get(mode, 0.35), 4 ),
                ( {"standard": 0.5,  "creative": 0.7,  "formal": 0.35, "shorten": 0.35, "expand": 0.55}.get(mode, 0.5), 3 ),
                ( {"standard": 0.7,  "creative": 0.85, "formal": 0.5,  "shorten": 0.5,  "expand": 0.7 }.get(mode, 0.7), 2 ),
            ]

            attempt = working_text
            changed = False
            for rate, min_len in configs:
                attempt, changed = generate_once(attempt, rate, min_len)
                if changed:
                    break

            result = self._restore_original_formatting(text, attempt)
            # If still identical after formatting, append a minor tweak
            if result.strip() == text.strip():
                result = self._phrase_tweaks(result)
            return result
            
        except Exception as e:
            logger.error(f"Simple replacement error: {str(e)}")
            return text

    def paraphrase(self, text, mode="standard"):
        """Main paraphrasing entry point"""
        if not text.strip():
            return text

        if self.t5_model and self.t5_tokenizer:
            return self.t5_paraphrase(text, mode)
        else:
            return self.simple_word_replacement(text, mode)

    def get_paraphrases(self, text, modes=None):
        """Get paraphrases for multiple modes"""
        if modes is None:
            modes = ["standard", "creative", "formal"]
            
        results = {}
        for mode in modes:
            try:
                results[mode] = self.paraphrase(text, mode)
            except Exception as e:
                logger.error(f"Error in mode {mode}: {str(e)}")
                results[mode] = text
                
        return results

    def pick_best(self, original_text, candidates_dict):
        """Pick the best candidate using similarity if available, otherwise heuristic."""
        try:
            candidates = [v for v in candidates_dict.values() if isinstance(v, str) and v.strip()]
            if not candidates:
                return original_text

            # Try humaniser if available (optional dependency)
            try:
                from utils.humaniser import Humanizer  # lazy import to avoid hard dep on startup
                humaniser = Humanizer()
                return humaniser.humanize(original_text, candidates)
            except Exception:
                pass

            # Try sentence-transformers if available
            if SENTENCE_TRANSFORMERS_AVAILABLE:
                if self.sentence_model is None:
                    try:
                        self.sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                    except Exception:
                        self.sentence_model = None
                if self.sentence_model is not None:
                    orig_emb = self.sentence_model.encode(original_text, convert_to_tensor=True)
                    cand_embs = self.sentence_model.encode(candidates, convert_to_tensor=True)
                    sims = util.pytorch_cos_sim(orig_emb, cand_embs)[0].cpu().tolist()
                    best_idx = max(range(len(sims)), key=lambda i: sims[i])
                    return candidates[best_idx]

            # Heuristic fallback: choose the candidate with most different length (but not empty)
            def change_ratio(a, b):
                return abs(len(a) - len(b)) / max(1, len(a))
            candidates_sorted = sorted(candidates, key=lambda c: change_ratio(original_text, c), reverse=True)
            return candidates_sorted[0]
        except Exception:
            return original_text


# Initialize service
paraphrasing_service = None
grammar_service = None
summarizer_service = None

def initialize_service():
    global paraphrasing_service, grammar_service, summarizer_service
    
    # Initialize Paraphrasing Service
    try:
        logger.info("Initializing Paraphrasing Service...")
        paraphrasing_service = T5ParaphrasingService()
        if TRANSFORMERS_AVAILABLE and (paraphrasing_service.t5_model is None or paraphrasing_service.t5_tokenizer is None):
            logger.error("T5 model failed to load.")
    except Exception as e:
        logger.error(f"Failed to initialize Paraphrasing Service: {str(e)}")

    # Initialize Grammar Service
    try:
        logger.info("Initializing Grammar Service...")
        from utils.grammar_checker import GrammarServiceVennify
        grammar_service = GrammarServiceVennify()
    except Exception as e:
        logger.error(f"Failed to initialize Grammar Service: {str(e)}")

    # Initialize Summarizer Service
    try:
        logger.info("Initializing Summarizer Service...")
        from utils.summarizer import SummarizerService
        summarizer_service = SummarizerService()
    except Exception as e:
        logger.error(f"Failed to initialize Summarizer Service: {str(e)}")

initialize_service()
